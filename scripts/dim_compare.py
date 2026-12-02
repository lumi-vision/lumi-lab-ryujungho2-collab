"""감광 비교 1 단계 — v1 · v2 · G 의 위험 마스크로 같은 감광기를 돌리고, 교차 재판정을 통과하는 가장 약한 세기를 찾아 비교.

    python scripts/dim_compare.py [--only lum_flash,pattern]

대상: 벤치마크의 big1 합성 위험 7 종(정답 = layers.npz 의 생성 빛 층 A·B → 마스크 정확도 측정 가능).
마스크
  v1 / v2 : 팀원 판 analyze_frames(collect_masks=True) 의 weight_masks_u8 (팀원 판 고유의 부드러운 시공간 마스크 그대로)
  G       : 휘도·적색 깜빡임 hazard_mask × 위험 프레임(0.2 초 램프) ∪ 패턴 근거 칸(정적·변화) — 0.5° 가우시안 가장자리
감광기(셋 공통, 팀원 코드 mask_ops.apply_partial_b2_dimming_bgr — 선형광 곱셈, 적색은 R 채널 추가 감쇠)
  세기 s ∈ {0.7, 0.5, 0.35, 0.25, 0.15, 0.08} (선형광 배율, 약 → 강)을 차례로 시도, **G 와 v1 원본이 모두 '위험 없음'** 이 되는 첫 s 채택
지표: 통과 여부 · s · 감광 화면 비율 · 전체 빛 손실 · 정답 위험 영역 덮음(재현)·감광 중 정답 안 비율(정밀) · 위험 밖 PSNR · 마스크 시간 흔들림
출력: checks/dimming/stage1.md · stage1.json · stills/<clip>.png (정지 프레임 전후). 영상 재생 없음.
⚠️ 자연스러움은 아직 사람 평가 전 — 여기 지표는 '객관 1 차 순위'로만 부른다.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from lumi_judge.cpu_limit import limit_cpu  # noqa: E402
limit_cpu()
from bench_run import decode  # noqa: E402
import lumi_judge as J  # noqa: E402
from lumi_judge.mask_ops import apply_partial_b2_dimming_bgr  # noqa: E402

OUT = ROOT / "checks" / "dimming"
STILLS = ROOT / "data" / "dimming_stills"   # 정지 이미지는 깃 제외 폴더(바탕에 South 2021 장면 섞임 — 재배포 금지, 12-02)
KINDS = {"lum_flash": "000", "red_flash": "000", "lum_ext": "000", "red_ext": "000", "scene": "000", "intersection": "000", "pattern": "003"}
LEVELS = [0.7, 0.5, 0.35, 0.25, 0.15, 0.08]
CFG_V1 = J.PartialMaskConfig()
CFG_V2 = dataclasses.replace(J.PartialMaskConfig(), pattern_area_from_mask=True, pattern_area_radial=True)


def v1_labels(x, fps, cfg=CFG_V1, masks=False):
    r = J.analyze_frames(list(x), fps, device="cuda", mask_config=cfg, collect_masks=masks)
    torch.cuda.empty_cache()
    return r


def g_labels(x, fps):
    from lumi_judge.grid_judge import judge_video
    return judge_video(x, fps)["labels"]


def up(m, h, w):
    return cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def mask_v1(x, fps, cfg):
    r = v1_labels(x, fps, cfg, masks=True)
    T, h, w = x.shape[:3]
    if r.weight_masks_u8 is None:
        return np.zeros((T, h, w), np.float32), sorted(r.active_labels)
    m = np.stack([up(r.weight_masks_u8[t] / 255.0, h, w) for t in range(T)])
    return m, sorted(r.active_labels)


def ramp(hz: np.ndarray, fps: float, sec: float = 0.2):
    n = max(1, int(round(sec * fps)))
    k = np.r_[np.linspace(0, 1, n + 1)[1:], np.linspace(1, 0, n + 1)[1:]]       # 앞뒤로 퍼지는 삼각 램프
    v = np.convolve(hz.astype(float), np.ones(2 * n + 1), "same") > 0             # 위험 ±n 프레임
    s = np.convolve(hz.astype(float), k / k.max(), "same")
    return np.clip(np.where(hz, 1.0, s * v), 0, 1)


def mask_g(x, fps):
    from lumi_judge import grid_flash as GF
    from lumi_judge.grid_judge import judge_video
    from lumi_judge.grid_pattern import pixels_per_degree, VIEW_DEFAULT, GridPatternJudge
    from lumi_judge.grid_motion import judge_pattern_motion
    T, h, w = x.shape[:3]
    M = np.zeros((T, h, w), np.float32)
    f1 = GF.judge_luminance(x, fps); f2 = GF.judge_red(x, fps)
    red = np.zeros((T, h, w), np.float32)
    for f, dst in ((f1, M), (f2, red)):
        if f["dangerous"]:
            r = ramp(f["hazard_frames"], fps)
            dst += r[:, None, None] * f["hazard_mask"].astype(np.float32)[None]
    G = GridPatternJudge(h, w)
    pm = judge_pattern_motion(x, fps, G=G)
    for key, cells_k in (("p1", ("static", "change")), ("p2", ("change",))):
        b = pm["best1" if key == "p1" else "best2"]
        if pm[key] and b:
            cm = np.zeros((G.rows, G.cols), np.float32)
            for kk in cells_k:
                for rr, cc in b["cells"][kk]:
                    cm[rr, cc] = 1.0
            M = np.maximum(M, cv2.resize(cm, (w, h), interpolation=cv2.INTER_NEAREST)[None])
    sig = float(0.5 * pixels_per_degree(w, h, 0.0, VIEW_DEFAULT))                   # 0.5° 가장자리
    feather = lambda a: np.stack([cv2.GaussianBlur(a[t], (0, 0), sig) if a[t].any() else a[t] for t in range(T)])
    return np.clip(feather(M), 0, 1), np.clip(feather(red), 0, 1), judge_video(x, fps)["labels"]


def mask_g2(x, fps):
    """G2 — 픽셀 마스크: 위험 창(1 초 기준 + 연장 5 초 기준)에서 **그 프레임에 화면 전이와 같은 방향으로 전이한 픽셀**만,
    ±0.25 초 유지 + 0.2 초 램프, 0.1° 닫기·0.25° 가장자리. 패턴은 GridPatternJudge.frame(maps=True) 의 줄무늬 픽셀(0.25 초마다, 유지)."""
    from lumi_judge import grid_flash as GF
    from lumi_judge.grid_judge import judge_video
    from lumi_judge.grid_pattern import pixels_per_degree, VIEW_DEFAULT, GridPatternJudge
    from lumi_judge.grid_motion import judge_pattern_motion
    sys.path.insert(0, str(ROOT / "src"))
    from lumi_synth.measure import extended_flash
    T, h, w = x.shape[:3]
    ppd = float(pixels_per_degree(w, h, 0.0, VIEW_DEFAULT))
    hold = max(1, int(round(0.25 * fps)))
    xt = torch.from_numpy(np.ascontiguousarray(x)).cuda()

    def flash_mask(signed, r):
        e = r["transitions"]
        win = r["hazard_frames"].copy()
        exw = np.zeros_like(win)
        ex = extended_flash(e, fps)
        if ex["extended_dangerous"]:
            ef = ex["extended_frames"].astype(bool)                                  # 실패 판정 프레임 → 그 판정의 5 초 창 전체로 넓힘
            k5 = int(round(5 * fps))
            cse = np.r_[0, np.cumsum(ef)]
            ii = np.arange(T)
            exw = (cse[np.minimum(T, ii + k5 + 1)] - cse[np.maximum(0, ii - k5)] > 0) & ~win
            win |= exw
        M = np.zeros((T, h, w), np.float32)
        if not win.any():
            return M
        nz = (signed != 0).to(torch.int16)
        cs = torch.cat([torch.zeros_like(nz[:1]), torch.cumsum(nz, 0)])
        half = max(1, int(round(fps / 2)))
        for t in np.flatnonzero((e != 0) & win):
            lo = max(0, t - GF.concurrency_frames(fps) + 1)
            need = 2 if exw[t] else 4                                                # 1 초 기준: 4 번(팀원 판 flash_min_reversals_1s) · 연장(초당 2–3 회): 2 번
            flick = (cs[min(T, t + half + 1)] - cs[max(0, t - half)]) >= need
            part = ((signed[lo:t + 1] == int(e[t])).any(0) & flick).float().cpu().numpy()
            a, b = max(0, t - hold), min(T, t + hold + 1)
            M[a:b] = np.maximum(M[a:b], part[None])
        return M

    lum = GF.luminance_cd(xt)
    M = flash_mask(GF.pixel_transitions(lum), GF.judge_luminance(x, fps))
    from lumi_judge.grid_flash import red_transitions
    R = flash_mask(red_transitions(xt)[0], GF.judge_red(x, fps))
    G = GridPatternJudge(h, w)
    pm = judge_pattern_motion(x, fps, G=G)
    if pm["p1"] or pm["p2"]:
        step = max(1, int(round(0.25 * fps)))
        last = None
        for t in range(T):
            if t % step == 0:
                b = G.frame(lum[t], maps=True, area_min=0.25)
                last = b.get("mask") if b.get("is_pat") else None
            if last is not None:
                M[t] = np.maximum(M[t], last.astype(np.float32))
    del xt, lum; torch.cuda.empty_cache()
    # 채운 뒤 바깥으로만 부드럽게(2026-11-29 Kaya 에서 수정 — 흩어진 전이 픽셀을 흐리면 안쪽 가중치가 0.35–0.7 로 떨어져 감광 부족):
    # 이진화 → 0.3° 닫기 → 0.15° 넓히기 → 0.15° 가우시안 → 안쪽은 1 유지
    kc = max(1, int(round(0.3 * ppd))) | 1; kd = max(1, int(round(0.15 * ppd))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)); kerd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    sig = 0.15 * ppd

    def fill(a):
        b = cv2.dilate(cv2.morphologyEx((a > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, ker), kerd).astype(np.float32)
        return cv2.GaussianBlur(b, (0, 0), sig)

    def post(A):
        if not A.any():
            return A
        out = np.stack([np.maximum(fill(A[t]), (A[t] > 0.5).astype(np.float32)) if A[t].any() else A[t] for t in range(T)])
        n = max(1, int(round(0.2 * fps)))                                       # 시간 램프: 앞뒤 0.2 초 선형
        kern = np.r_[np.linspace(0, 1, n + 1), np.linspace(1, 0, n + 1)[1:]]
        lv = out.max((1, 2))
        env = np.clip(np.convolve(lv, kern, "same") / kern.max(), 0, 1)
        prev = np.maximum.accumulate(np.where(lv > 0, np.arange(T), -1)); nxt = np.minimum.accumulate(np.where(lv > 0, np.arange(T), T)[::-1])[::-1]
        for t in np.flatnonzero(lv == 0):                                        # 마스크 없는 프레임은 가까운 마스크를 램프 세기로
            src = prev[t] if prev[t] >= 0 and (nxt[t] >= T or t - prev[t] <= nxt[t] - t) else (nxt[t] if nxt[t] < T else -1)
            if src >= 0 and env[t] > 0:
                out[t] = out[src] * env[t]
        return np.clip(out, 0, 1)
    return post(M), post(R), judge_video(x, fps)["labels"]


def dim(x, M, R, s):
    out = np.empty_like(x)
    mg = (M * 255).round().astype(np.uint8); mr = (R * 255).round().astype(np.uint8)   # 12-01 수정: 적색 마스크만(이전엔 전체 마스크 포함 → 빨강 이중 감광·청록 변색)
    for t in range(len(x)):
        out[t] = apply_partial_b2_dimming_bgr(x[t], s, mg[t], s, mr[t]) if (mg[t].any() or mr[t].any()) else x[t]
    return out


def lin(x):
    c = x.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def metrics(x, y, M, R, gt):
    T, h, w = x.shape[:3]
    mult = 1 - np.maximum(M, R)                                                     # 대략적 감광 지도(세기 무관 위치)
    dimmed = np.abs(y.astype(np.int16) - x.astype(np.int16)).max(-1) > 2            # 실제로 바뀐 픽셀
    g = np.stack([up(gt[t] > 0, h, w) > 0.5 for t in range(min(T, len(gt)))]) if gt is not None else None
    foot = g.any(0) if g is not None else None                                       # 위험이 한 번이라도 있던 자리
    lx, ly = lin(x).mean(), lin(y).mean()
    d = {"dim_area_pct": round(100 * float(dimmed.mean()), 2), "light_loss_pct": round(100 * float(1 - ly / max(lx, 1e-9)), 2),
         "mask_jitter": round(float(np.abs(np.diff(mult, axis=0)).mean()) * 100, 3)}
    if g is not None:
        dm = dimmed[:len(g)]
        d["gt_recall_pct"] = round(100 * float((dm & g).sum() / max(1, g.sum())), 1)
        d["gt_precision_pct"] = round(100 * float((dm & foot[None]).sum() / max(1, dm.sum())), 1)   # 감광한 곳이 위험 자리 안인가
        out = ~np.broadcast_to(foot[None], g.shape)
        mse = float(((x[:len(g)].astype(np.float32) - y[:len(g)].astype(np.float32)) ** 2).mean(-1)[out].mean())
        d["psnr_outside_db"] = round(10 * np.log10(255 ** 2 / mse), 1) if mse > 0 else 99.0
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    only = set(filter(None, a.only.split(",")))
    STILLS.mkdir(parents=True, exist_ok=True)
    res = []
    for k, n in KINDS.items():
        if only and k not in only:
            continue
        p = ROOT / f"data/benchmark/big1/val_{k}_hazard_{n}.mp4"
        x, fps = decode(p)
        # 정답 = 생성 레시피가 더한 빛의 층(out = clean·A + B) — 판정기와 독립. (labels.npz 'weight' 는 v1 마스크라 순환 → 쓰지 않음, LESSONS A18)
        Lz = np.load(ROOT / f"data/hazard7/big1/val/val_{k}_hazard_{n}.layers.npz")
        gt = ((Lz["A"].astype(np.float32) < 0.98).any(-1) | (Lz["B"].astype(np.float32) > 0.02).any(-1))
        masks = {}
        M, lab = mask_v1(x, fps, CFG_V1); masks["v1"] = (M, np.zeros_like(M), lab)
        # v2 는 패턴 '판정'의 면적 조건만 다르고 마스크는 v1 과 같음 — 1 단계(7 종)에서 v1 과 지표 완전 동일 확인 → 생략
        Mg, Rg, lab = mask_g(x, fps); masks["G"] = (Mg, Rg, lab)
        Mg, Rg, lab = mask_g2(x, fps); masks["G2"] = (Mg, Rg, lab)
        tg = int(np.argmax(gt.reshape(len(gt), -1).sum(1)))
        row = {"clip": k, "fps": fps, "frames": len(x)}
        panels = [("원본", x[min(tg, len(x) - 1)])]
        for j, (M, R, lab0) in masks.items():
            t0 = time.time()
            rec = {"labels_before": lab0, "mask_area_pct": round(100 * float((np.maximum(M, R) > 0.05).mean()), 2)}
            if not lab0 or (M.max() == 0 and R.max() == 0):
                rec.update(passed=False, s=None, note="마스크 없음(그 판정기가 위험을 못 찾음)")
            else:
                for s in LEVELS:
                    y = dim(x, M, R, s)
                    gl = g_labels(y, fps); vl = sorted(v1_labels(y, fps).active_labels)
                    if not gl and not vl:
                        rec.update(passed=True, s=s, **metrics(x, y, M, R, gt))
                        panels.append((f"{j} s={s}", y[min(tg, len(y) - 1)]))
                        break
                    rec["last_fail"] = {"s": s, "G": gl, "v1": vl}
                else:
                    rec.update(passed=False, s=None, note="가장 강한 세기에서도 재판정 실패")
            rec["sec"] = round(time.time() - t0, 1)
            row[j] = rec
            print(f"  {k:13s} {j:3s} {json.dumps(rec, ensure_ascii=False)}", flush=True)
        im = np.concatenate([cv2.putText(cv2.resize(f, (384, 216)).copy(), t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (5, 183, 242), 2) for t, f in panels], 1)
        cv2.imwrite(str(STILLS / f"{k}.png"), im)
        res.append(row)
        del x; torch.cuda.empty_cache()
    (OUT / "stage1.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
