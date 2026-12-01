"""루미 1.2 — 격자 판정기 G(GPU) + 사람 선호 감광(합집합·시간 고정) + 교차 재검사.

웹플레이어 `colab/b2_video.py` 의 `process_b2(..., version="1.2")` 에서 호출된다. 입출력 계약은 1.0/1.1 과 같다:
  반환 dict = {"kind": "video"|"detection", "danger_segments": [...], "verified_strengths": [...], "output_path"?, "hazard_types"?}

판정(원본·재검사 공통)
  휘도·적색 깜빡임, 휘도·적색 연장, 정지·동적 공간 패턴 = G (ITU-R BT.1702-3, 픽셀 측정 → 격자 근거, GPU: PyTorch + CuPy)
    · 패턴: 1–10 cpd + 가장자리 씨앗 "판단 불가" 처리 (2026-11-30, 사람 라벨 4 명 평가 후 — 민감도 0.30 → 0.60, 일상 영상 오탐 0/296)
  빠른 장면 전환 = 팀원 판정기(Partial B2 사본, 같은 패키지 안 lumi_judge) · 교집합 = 휘도 ∧ 적색 깜빡임 프레임
감광(사람 평가 4 명, 정지 프레임 쌍 92 쌍 — 합집합+시간 고정이 가장 자연스럽다고 선택됨, 승률 0.77)
  마스크 = (팀원 판 부드러운 마스크) ∪ (G2 픽셀 마스크) → ±0.5 초 시간 고정. 실패하면 시간 고정 없는 합집합.
  감광률 10–90 % 를 이분 탐색, 선형광 곱셈(적색은 R 채널 추가), H.264 로 인코딩한 파일을 다시 판정.
  관문: 선택한 위험 유형에 대해 G 가 아무것도 못 찾고, 팀원 판정기의 깜빡임 계열도 아무것도 못 찾아야 통과(교차 재검사).
긴 영상: 20 초 조각으로 판정(조각 경계의 첫 전이는 놓칠 수 있음 — 구현 선택). 분석 폭 ≤ 640.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ("휘도 플래시", "교집합", "빠른 장면 전환", "적색 플래시", "휘도 연장", "적색 연장", "정적 공간 패턴", "동적 공간 패턴")
V1_FLASHY = ("휘도 플래시", "적색 플래시", "휘도 연장", "적색 연장", "교집합", "빠른 장면 전환")
CHUNK_S, MAX_W = 20.0, 640
PATTERN_CPD_LO = 1.0                                                     # 1–10 cpd 유지(하한 제거는 일상 영상 오탐 83/296 — checks/judge/pattern_configs.md)
PERCENTS = list(range(10, 91, 10))


def _device(device):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" or not torch.cuda.is_available():
        raise ValueError("루미 1.2 는 CUDA GPU 가 필요합니다(G 패턴 확인 커널이 CuPy).")
    return device


def _read_chunks(path, fps, ranges=None):
    """원본을 읽어 분석 폭(≤ 640)으로 줄인 BGR 조각 (시작 프레임, 조각) 을 차례로 낸다.
    ranges = [(a, b), …] 이면 그 프레임 범위만(나머지는 디코드만 하고 버림) — 재검사 가속."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    n = max(1, int(round(CHUNK_S * fps)))
    buf, start, i = [], None, 0
    inside = (lambda k: True) if ranges is None else (lambda k: any(a <= k < b for a, b in ranges))
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if inside(i):
                if start is None or (buf and start + len(buf) != i):
                    if buf:
                        yield start, np.stack(buf)
                    buf, start = [], i
                h, w = f.shape[:2]
                if w > MAX_W:
                    f = cv2.resize(f, (MAX_W, int(round(h * MAX_W / w))), interpolation=cv2.INTER_AREA)
                buf.append(f)
                if len(buf) == n:
                    yield start, np.stack(buf); buf, start = [], None
            i += 1
        if buf:
            yield start, np.stack(buf)
    finally:
        cap.release()


def _dilate(mask, k):
    import numpy as np
    T = len(mask)
    cs = np.r_[0, np.cumsum(mask.astype(int))]
    i = np.arange(T)
    return (cs[np.minimum(T, i + k + 1)] - cs[np.maximum(0, i - k)]) > 0


def _g2(x, fps, f1, f2, pm, G, sig_unused=None):
    """G2 픽셀 마스크(감광 비교 1·2 단계와 같은 정의): 위험 창에서 화면 전이와 같은 방향으로 전이했고 픽셀 자신이 1 초에 4 번
    (연장 구간 2 번) 이상 전이한 픽셀 ±0.25 초 · 패턴은 줄무늬 픽셀 · 채운 뒤 바깥만 부드럽게."""
    import cv2
    import numpy as np
    import torch
    from lumi_judge import grid_flash as GF
    from lumi_judge.grid_pattern import pixels_per_degree, VIEW_DEFAULT
    from lumi_synth.measure import extended_flash
    T, h, w = x.shape[:3]
    ppd = float(pixels_per_degree(w, h, 0.0, VIEW_DEFAULT))
    hold = max(1, int(round(0.25 * fps)))
    xt = torch.from_numpy(np.ascontiguousarray(x)).cuda()

    def flash_mask(signed, r):
        e = r["transitions"]
        win = r["hazard_frames"].copy(); exw = np.zeros_like(win)
        ex = extended_flash(e, fps)
        if ex["extended_dangerous"]:
            exw = _dilate(ex["extended_frames"].astype(bool), int(round(5 * fps))) & ~win
            win |= exw
        M = np.zeros((T, h, w), np.float32)
        if not win.any():
            return M
        nz = (signed != 0).to(torch.int16)
        cs = torch.cat([torch.zeros_like(nz[:1]), torch.cumsum(nz, 0)])
        half = max(1, int(round(fps / 2)))
        for t in np.flatnonzero((e != 0) & win):
            lo = max(0, t - GF.concurrency_frames(fps) + 1)
            need = 2 if exw[t] else 4
            flick = (cs[min(T, t + half + 1)] - cs[max(0, t - half)]) >= need
            part = ((signed[lo:t + 1] == int(e[t])).any(0) & flick).float().cpu().numpy()
            a, b = max(0, t - hold), min(T, t + hold + 1)
            M[a:b] = np.maximum(M[a:b], part[None])
        return M

    lum = GF.luminance_cd(xt)
    M = flash_mask(GF.pixel_transitions(lum), f1)
    R = flash_mask(GF.red_transitions(xt)[0], f2)
    if pm["p1"] or pm["p2"]:
        step = max(1, int(round(0.25 * fps))); last = None
        for t in range(T):
            if t % step == 0:
                b = G.frame(lum[t], maps=True, area_min=0.25)
                last = b.get("mask") if b.get("is_pat") else None
            if last is not None:
                M[t] = np.maximum(M[t], last.astype(np.float32))
    del xt, lum; torch.cuda.empty_cache()
    kc = max(1, int(round(0.3 * ppd))) | 1; kd = max(1, int(round(0.15 * ppd))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)); kerd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    sig = 0.15 * ppd

    def post(A):
        if not A.any():
            return A
        out = np.empty_like(A)
        for t in range(T):
            if A[t].any():
                b = cv2.dilate(cv2.morphologyEx((A[t] > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, ker), kerd).astype(np.float32)
                out[t] = np.maximum(cv2.GaussianBlur(b, (0, 0), sig), (A[t] > 0.5).astype(np.float32))
            else:
                out[t] = A[t]
        n = max(1, int(round(0.2 * fps)))
        kern = np.r_[np.linspace(0, 1, n + 1), np.linspace(1, 0, n + 1)[1:]]
        lv = out.max((1, 2))
        env = np.clip(np.convolve(lv, kern, "same")[:T] / kern.max(), 0, 1)
        idx = np.arange(T)
        prev = np.maximum.accumulate(np.where(lv > 0, idx, -1))
        nxt = np.minimum.accumulate(np.where(lv > 0, idx, T)[::-1])[::-1]
        for t in np.flatnonzero(lv == 0):
            src = prev[t] if prev[t] >= 0 and (nxt[t] >= T or t - prev[t] <= nxt[t] - t) else (nxt[t] if nxt[t] < T else -1)
            if src >= 0 and env[t] > 0:
                out[t] = out[src] * env[t]
        return np.clip(out, 0, 1)
    return post(M), post(R)


def analyze(path, fps, hazard_labels, device, *, masks=False, on_chunk=None, ranges=None, total=None):
    """판정(+ 감광 마스크). 반환 {"labels": {label: bool[T]}, "v1_flashy": bool[T], "T", "size", "mask"(U, uint8 ½ 해상도), "red"}."""
    import cv2
    import numpy as np
    import torch
    import lumi_judge as J
    import lumi_judge.pipeline as JP
    from lumi_judge import grid_flash as GF
    from lumi_judge.grid_pattern import GridPatternJudge
    from lumi_judge.grid_motion import judge_pattern_motion
    from lumi_synth.measure import extended_flash
    JP.SKIP_PATTERN = True                                                      # B2 는 깜빡임·장면 전환만(패턴은 G)
    lab = {l: [] for l in LABELS}; flashy = []; U = []; RED = []; T = 0; size = None; starts = []
    for a0, x in _read_chunks(path, fps, ranges):
        n, h, w = x.shape[:3]; size = (w, h); T += n; starts.append((a0, n))
        f1 = GF.judge_luminance(x, fps, device=device); f2 = GF.judge_red(x, fps, device=device)
        z = np.zeros(n, bool)
        cur = {l: z.copy() for l in LABELS}
        cur["휘도 플래시"] = f1["hazard_frames"] if f1["dangerous"] else z.copy()
        cur["적색 플래시"] = f2["hazard_frames"] if f2["dangerous"] else z.copy()
        cur["교집합"] = cur["휘도 플래시"] & cur["적색 플래시"]
        for f, name in ((f1, "휘도 연장"), (f2, "적색 연장")):
            if not f["dangerous"]:
                ex = extended_flash(f["transitions"], fps)
                if ex["extended_dangerous"]:
                    cur[name] = _dilate(ex["extended_frames"].astype(bool), int(round(5 * fps)))[:n]
        G = GridPatternJudge(h, w, cpd_lo=PATTERN_CPD_LO)
        k_t = max(1, int(fps // 30))                                            # 30 fps 넘는 영상은 패턴만 시간 솎음(깜빡임은 원래 fps)
        pm = judge_pattern_motion(x[::k_t], fps / k_t, G=G)
        if k_t > 1:
            for key in ("p1_frames", "p2_frames"):
                pm[key] = np.repeat(np.asarray(pm[key], bool), k_t)[:n]
        if pm["p1"]:
            p1f = np.asarray(pm["p1_frames"], bool)                              # G 규칙(1 초 창 안 0.5 초 이상)을 만족하는 창의 프레임만 구간으로
            win = max(1, int(math.ceil(fps - 1e-9))); need = int(math.ceil(0.5 * fps - 1e-9))
            cs = np.r_[0, np.cumsum(p1f)]; q = np.zeros(n, bool)
            for s0 in np.flatnonzero(cs[np.minimum(np.arange(n) + win, n)] - cs[:n] >= need):
                q[s0:s0 + win] |= p1f[s0:s0 + win]
            cur["정적 공간 패턴"] = q
        if pm["p2"]:
            cur["동적 공간 패턴"] = np.asarray(pm["p2_frames"], bool)
        r = J.analyze_frames(list(x), fps, device=device, mask_config=J.PartialMaskConfig(), collect_masks=masks)
        fm = {k: np.asarray(v, bool)[:n] for k, v in r.frame_masks.items()}
        cur["빠른 장면 전환"] = fm.get("빠른 장면 전환", z.copy())
        fl = z.copy()
        for l in V1_FLASHY:
            if l in hazard_labels and l in fm:
                fl |= fm[l]
        for l in LABELS:
            lab[l].append(cur[l])
        flashy.append(fl)
        if masks:
            hh, ww = max(1, h // 2), max(1, w // 2)
            V = np.zeros((n, hh, ww), np.uint8)
            if r.weight_masks_u8 is not None:
                for t in range(n):
                    V[t] = cv2.resize(np.asarray(r.weight_masks_u8[t]), (ww, hh), interpolation=cv2.INTER_AREA)
            M, Rm = _g2(x, fps, f1, f2, pm, G)
            sc = cur["빠른 장면 전환"]
            H = np.stack([cv2.resize((M[t] * 255).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_AREA) for t in range(n)])
            H = np.maximum(H, np.where(sc[:, None, None], V, 0).astype(np.uint8))
            U.append(np.maximum(V, H))
            RED.append(np.stack([cv2.resize((Rm[t] * 255).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_AREA) for t in range(n)]))
            del M, Rm, H, V
        del r, x; torch.cuda.empty_cache()
        if on_chunk:
            on_chunk(T)
    if ranges is not None:                                                      # 범위 판정 → 전체 길이 배열로(범위 밖 = 감광으로 바뀌지 않은 프레임 = 원본 판정과 무관)
        N = int(total)
        full = {l: np.zeros(N, bool) for l in LABELS}; fl = np.zeros(N, bool)
        for (a0, n), *vals in zip(starts, *[lab[l] for l in LABELS], flashy):
            for l, v in zip(LABELS, vals[:-1]):
                full[l][a0:a0 + n] = v
            fl[a0:a0 + n] = vals[-1]
        return {"labels": full, "v1_flashy": fl, "T": N, "size": size, "checked_frames": T}
    out = {"labels": {l: np.concatenate(v) if v else np.zeros(0, bool) for l, v in lab.items()},
           "v1_flashy": np.concatenate(flashy) if flashy else np.zeros(0, bool), "T": T, "size": size}
    if masks:
        out["mask"] = np.concatenate(U); out["red"] = np.concatenate(RED)
    return out


def hold(M8, fps, sec=0.5):
    import numpy as np
    k = max(1, int(round(sec * fps))); T = len(M8); out = np.empty_like(M8)
    for t in range(T):
        out[t] = M8[max(0, t - k):min(T, t + k + 1)].max(0)
    return out


def segments(res, fps, hazard_labels):
    import numpy as np
    out = []
    for l in hazard_labels:
        m = res["labels"].get(l)
        if m is None or not m.any():
            continue
        gap = max(1, int(round(0.5 * fps)))                                      # 0.5 초 이내로 떨어진 구간은 하나로(건너뛰기 버튼이 잘게 쪼개지지 않게)
        m = m.copy(); idx = np.flatnonzero(m)
        for a_, b_ in zip(idx[:-1], idx[1:]):
            if 1 < b_ - a_ <= gap:
                m[a_:b_] = True
        d = np.diff(np.r_[0, m.astype(int), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.append({"start": a / fps, "end": b / fps, "risk": l})
    return sorted(out, key=lambda s: (s["start"], s["risk"]))


def passes(res, hazard_labels):
    return not any(res["labels"][l].any() for l in hazard_labels) and not res["v1_flashy"].any()


def render(source, target, fps, M8, R8, percent, encoder_factory, timing, on_frame=None):
    import cv2
    import numpy as np
    from lumi_judge.mask_ops import apply_partial_b2_dimming_bgr
    s = 1.0 - percent / 100.0
    cap = cv2.VideoCapture(str(source))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        with encoder_factory(source, target, width, height, fps, timing, on_frame) as write_frame:
            for t in range(len(M8)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("감광 후보를 만들 때 원본 프레임을 읽을 수 없습니다.")
                if percent and (M8[t].any() or R8[t].any()):
                    frame = apply_partial_b2_dimming_bgr(frame, s, M8[t], s, R8[t])   # 적색 추가 감광은 적색 마스크만(12-01 수정: 전체 마스크까지 넣어 빨강이 두 번 어두워져 청록으로 변색)
                write_frame(frame)
    finally:
        cap.release()


def process_lumi12(source, destination, analysis_mode, hazard_types, *, report, deadline, helpers):
    """helpers = b2_video 의 probe·source_timing·candidate_encoder·AnalysisProgress (플레이어와 같은 인코딩·시간축)."""
    from tempfile import TemporaryDirectory
    from time import monotonic
    import shutil
    if analysis_mode not in {"detect", "verify"}:
        raise ValueError("지원하지 않는 루미 분석 모드입니다.")
    verify = analysis_mode == "verify"
    source, destination = Path(source), Path(destination)
    ffmpeg = shutil.which("ffmpeg") if verify else None
    if verify and not ffmpeg:
        raise ValueError("루미 1.2 보정 영상 인코딩에는 FFmpeg가 필요합니다.")
    progress = helpers["AnalysisProgress"](report)
    progress.update(0, "원본 영상 확인 중")
    frame_count, fps = helpers["probe"](source)
    timing = helpers["source_timing"](source) if verify else None
    device = _device(os.getenv("LUMI_B2_DEVICE", "auto"))
    labels = LABELS
    scope = {}
    if hazard_types is not None:
        if not isinstance(hazard_types, (list, tuple)) or not hazard_types or not set(hazard_types).issubset(LABELS):
            raise ValueError("선택한 위험 유형을 이 루미 모델에서 검사할 수 없어요.")
        labels = tuple(dict.fromkeys(hazard_types)); scope["hazard_types"] = list(labels)
    tick = lambda a, b, stage: (lambda done: progress.update(a + (b - a) * min(done, frame_count) // max(1, frame_count), stage))
    orig = analyze(source, fps, labels, device, masks=verify, on_chunk=tick(2, 30 if verify else 94, "원본 검사 중"))
    if orig["T"] != frame_count:
        raise ValueError("루미 1.2 원본 분석의 프레임 수가 영상 정보와 다릅니다.")
    segs = segments(orig, fps, labels)
    if not verify:
        progress.update(97, "원본 검사 결과 정리 중")
        return {"kind": "detection", "danger_segments": segs, "verified_strengths": [], **scope}
    import numpy as np
    flagged = any(orig["labels"][l].any() for l in labels) or orig["v1_flashy"].any()
    act = (orig["mask"].reshape(len(orig["mask"]), -1).max(1) > 0) | (orig["red"].reshape(len(orig["red"]), -1).max(1) > 0) | orig["v1_flashy"]
    for l in labels:
        act |= orig["labels"][l]
    act = _dilate(act, int(round(5 * fps)))                                     # 연장 깜빡임 5 초 창까지 여유
    d_ = np.diff(np.r_[0, act.astype(int), 0]); ranges = list(zip(np.flatnonzero(d_ == 1), np.flatnonzero(d_ == -1)))
    families = [("합집합·시간 고정", hold(orig["mask"], fps), hold(orig["red"], fps) if orig["red"].any() else orig["red"]),
                ("합집합", orig["mask"], orig["red"])]
    has_mask = bool(orig["mask"].any() or orig["red"].any())

    def enc(src, target, width, height, fps_, timing_, on_frame):
        return helpers["candidate_encoder"](src, target, width, height, fps_, ffmpeg, timing_, on_frame=on_frame)

    verified = []
    with TemporaryDirectory(prefix="lumi12-", dir=destination.parent) as directory:
        work = Path(directory)
        tried = {}

        def test(fam, M8, R8, p, a, b):
            path = work / f"{fam}-{p}.mp4"
            render(source, path, fps, M8, R8, p, enc, timing, on_frame=tick(a, (a + b) // 2, f"감광 {p}% 후보 생성 중"))
            n_enc, fps_enc = helpers["probe"](path)
            if n_enc != frame_count or abs(fps_enc - fps) > .001:
                raise ValueError("루미 1.2 후보의 시간축이 원본과 일치하지 않습니다.")
            chk = analyze(path, fps, labels, device, masks=False, ranges=ranges if p else None, total=frame_count,
                          on_chunk=tick((a + b) // 2, b, f"감광 {p}% 후보 재검사 중"))
            ok = passes(chk, labels)
            tried[(fam, p)] = (ok, path)
            if not ok:
                path.unlink(missing_ok=True)
            return ok

        if not flagged or not has_mask:
            # 위험이 없거나(0 % 후보 하나만 검사) 마스크가 비면 0 % 를 그대로 검증
            fam, M8, R8 = families[1]
            if test(fam, M8, R8, 0, 32, 96):
                verified.append((0, tried[(fam, 0)][1]))
        else:
            slot = 0
            for fam, M8, R8 in families:
                if deadline - monotonic() < 60:
                    break
                lo, hi = 0, len(PERCENTS) - 1
                a = 32 + 60 * slot // 8; b = 32 + 60 * (slot + 1) // 8; slot += 1
                if not test(fam, M8, R8, PERCENTS[hi], a, b):
                    continue
                best = hi
                while lo < hi and deadline - monotonic() > 60:
                    mid = (lo + hi) // 2
                    a = 32 + 60 * slot // 8; b = 32 + 60 * (slot + 1) // 8; slot = min(slot + 1, 7)
                    if test(fam, M8, R8, PERCENTS[mid], a, b):
                        best, hi = mid, mid
                    else:
                        lo = mid + 1
                verified = sorted((p, path) for (f, p), (ok, path) in tried.items() if f == fam and ok)
                break
        progress.update(97, "검증 결과 저장 중")
        out = []
        for i, (p, path) in enumerate(verified):
            target = destination if i == 0 else destination.with_name(f"strength-{p}.mp4")
            path.replace(target)
            out.append({"reduction_percent": p, "output_path": str(target)})
    result = {"danger_segments": segs, "verified_strengths": out, **scope}
    if out:
        return {"kind": "video", "output_path": str(destination), "processed_danger_segments": [], **result}
    return {"kind": "detection", **result}
