"""6–8.5 cpd 위험 패턴 합성 데이터셋 (이미지 모델용, 위험만, 중복 없이 20 만 장) — 2026-11-30 사용자 결정.

    python scripts/make_pattern_dataset.py prep            # 원본 프레임 640×360 · 분할 마스크
    python scripts/make_pattern_dataset.py gen --n 200000  # 합성 (재개 가능)
    python scripts/make_pattern_dataset.py sheet           # 확인용 정지 프레임 모음

조건(사용자 결정, 12-01 갱신): 640×360 · 15.6″ 56 cm · **6–8 cpd** · 쌍 ≥ 6 · **측정 대비 ≥ 40 cd/m²** · 면적 ≥ 25 % = 위험(정지/동적 구분 없이 보수적으로).
물리 한계: 이 조건의 1 도당 픽셀 18.3–18.7 → 나이퀴스트 9.2–9.3 cpd. 10 cpd 는 그릴 수 없고 9 cpd 근처는 앨리어싱 → **6.0–8.5 cpd** 로 생성.
원본(이전 데이터셋과 겹치지 않는 새 영상): Tears of Steel(CC BY, 실사·사람) · DAVIS 2017 trainval/test-dev/test-challenge(실제 사람·동물·사물, 비상업 연구).
분할: DAVIS trainval = 사람이 그린 정답 · 나머지 = torchvision Mask R-CNN v2(COCO, 점수 ≥ 0.6).
합성(자연스럽게): 배치 = 배경(사람·사물이 앞을 가림) · 판(벽·화면처럼 큰 영역, 앞 사물이 가림) · 전경(옷·사물 표면). 원본 음영 유지(국소 밝기 비), 원본 색조 반영.
  무늬 = 직선(임의 방향) · 물결 직선 · 동심원 · 체커, 사각파(막대), 4 배 과표본 후 면적 평균(앤티에일리어싱).
  밝기: 어두운 막대 2–100 cd/m²(< 160), 차 40–120 cd/m², 밝은 막대 ≤ 200(화면 최대). 저장 PNG(무손실 — JPEG 는 2–3 px 줄무늬를 뭉갬).
레시피 검증(판정기 아님 — 사용자 요청대로 판정기 실행 안 함): 그린 결과에서 ① 영역 안 국소 대비 중앙값 ≥ 25 cd/m² ② 주된 주파수가 의도 ±12 %(앨리어싱 없음, 동심원 제외)
  ③ 보이는 면적 ≥ 27 % ④ 영역 안 어딘가 폭 ≥ 6 주기(쌍 ≥ 6). 못 미치면 버리고 다시.
출력: data/pattern_synth_6_8cpd/images/<묶음>/<id>.png · masks/<묶음>/<id>.png(보이는 무늬 영역) · meta_all.jsonl(merge) · README: docs/datasets/pattern_synth_6_8cpd_README.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from lumi_judge.grid_pattern import pixels_per_degree  # noqa: E402

W, H = 640, 360
VIEW = (15.6, 56.0)
OUT = ROOT / "data" / "pattern_synth_6_8cpd"
SRC = ROOT / "data" / "sources_new"
FR = SRC / "frames"                     # 640×360 원본 프레임(JPEG q95 — 무늬가 아니라 바탕) + 마스크
CPD_LO, CPD_HI = 6.0, 8.0                 # 2026-12-01 사용자 결정: 6–8 cpd(EF 합의 범위 안)
SS = 4
WHITE = 200.0


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def enc(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def Y_of(rgb_lin):
    return 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]


# ───────────────────────── prep ─────────────────────────
def prep():
    import av
    import torchvision
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
    FR.mkdir(parents=True, exist_ok=True)
    index = []
    # DAVIS
    dv = SRC / "davis"
    for split_dir in sorted(dv.glob("DAVIS-2017-*-480p")):
        base = next(split_dir.rglob("JPEGImages")) / "480p"
        ann = base.parent.parent / "Annotations" / "480p"
        full_ann = "trainval" in split_dir.name
        for vid in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in sorted(vid.glob("*.jpg")):
                a = ann / vid.name / (f.stem + ".png")
                index.append({"src": "davis", "video": f"davis/{vid.name}", "path": str(f), "ann": str(a) if (full_ann and a.exists()) else None})
    # Tears of Steel
    tos = ROOT / "data/phase1_2_sources/tears_of_steel/tears_of_steel_720p.mov"
    out_t = FR / "tos"; out_t.mkdir(parents=True, exist_ok=True)
    with av.open(str(tos)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            img = fr.to_ndarray(format="bgr24")                          # 1280×534 → 가운데 16:9 (949×534) → 640×360
            h0, w0 = img.shape[:2]; cw = int(round(h0 * 16 / 9)); x0 = (w0 - cw) // 2
            img = cv2.resize(img[:, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
            y = Y_of(lin(img[..., ::-1] / 255.0)) * WHITE
            if y.mean() < 8 or y.std() < 6:                                # 검은 화면·자막·크레딧 제외
                continue
            p = out_t / f"{i:06d}.jpg"
            if not p.exists():
                cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            shot = i // 48                                                  # 2 초 단위 '영상'(분할 단위)
            index.append({"src": "tos", "video": f"tos/{shot:04d}", "path": str(p), "ann": None})
    print("원본 프레임", len(index), flush=True)
    # 분할: DAVIS trainval 은 정답, 나머지는 Mask R-CNN
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).cuda().eval()
    md = FR / "masks"; md.mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(index):
        mp = md / (hashlib.md5(r["path"].encode()).hexdigest()[:16] + ".png")
        r["mask"] = str(mp)
        if mp.exists():
            continue
        img = cv2.imread(r["path"])
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        if r["ann"]:
            from PIL import Image                                          # 팔레트 PNG — 색인 그대로(cv2 는 BGR 로 풀어 객체를 잃음, 2026-12-03 버그)
            a = np.array(Image.open(r["ann"]))
            lab = cv2.resize(a.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        else:
            with torch.no_grad():
                t = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255
                o = model([t])[0]
            lab = np.zeros((H, W), np.uint8)
            keep = (o["scores"] >= 0.6).nonzero().flatten().tolist()[:20]
            for j, q in enumerate(keep, 1):
                m = (o["masks"][q, 0] > 0.5).cpu().numpy()
                lab[m & (lab == 0)] = j
        cv2.imwrite(str(mp), lab)
        if k % 2000 == 0:
            print(f"  분할 {k}/{len(index)}", flush=True)
    (FR / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print("prep 완료", len(index))


# ───────────────────────── gen ─────────────────────────
PPD = {a: pixels_per_degree(W, H, float(a), VIEW) for a in range(0, 181)}


def ppd_at(theta):
    return PPD[int(round(theta)) % 181]


def pattern(kind, rng, dev):
    """4 배 과표본에서 사각파 무늬 → 640×360 면적 평균. 반환 (밝은 쪽 비율 P[H,W] float, 파라미터)."""
    ys = (torch.arange(H * SS, device=dev, dtype=torch.float32) + 0.5) / SS
    xs = (torch.arange(W * SS, device=dev, dtype=torch.float32) + 0.5) / SS
    Y_, X_ = torch.meshgrid(ys, xs, indexing="ij")
    cpd = float(rng.uniform(CPD_LO, CPD_HI))
    prm = {"kind": kind, "cpd": round(cpd, 3)}
    if kind in ("straight", "wavy", "checker"):
        th = float(rng.uniform(0, 180)); prm["angle"] = round(th, 1)
        per = ppd_at(th) / cpd; prm["period_px"] = round(per, 3)
        a = math.radians(th)
        u = X_ * math.cos(a) + Y_ * math.sin(a); v = -X_ * math.sin(a) + Y_ * math.cos(a)
        if kind == "wavy":
            lam = float(rng.uniform(60, 160)); amp = min(1.5 * per, 0.25 * lam / (2 * math.pi))   # 국소 기울기 ≤ 0.25 → 주기 변화 ≤ 3 %
            u = u + amp * torch.sin(2 * math.pi * v / lam + float(rng.uniform(0, 6.3)))
            prm.update(wave_lambda=round(lam, 1), wave_amp=round(amp, 2))
        ph = float(rng.uniform(0, 1))
        s1 = torch.frac(u / per + ph) < 0.5
        if kind == "checker":
            per2 = ppd_at(th + 90) / cpd
            s2 = torch.frac(v / per2 + float(rng.uniform(0, 1))) < 0.5
            s1 = s1 ^ s2
    else:                                                                    # concentric
        cx, cy = float(rng.uniform(0, W)), float(rng.uniform(0, H))
        per = (PPD[0] + PPD[90]) / 2 / cpd; prm.update(center=[round(cx), round(cy)], period_px=round(per, 3))
        r = torch.hypot(X_ - cx, Y_ - cy)
        s1 = torch.frac(r / per + float(rng.uniform(0, 1))) < 0.5
    P = torch.nn.functional.avg_pool2d(s1.float()[None, None], SS)[0, 0]
    return P.cpu().numpy(), prm


def region(lab, mode, rng):
    fg = lab > 0
    if mode == "fg":
        ids, cnt = np.unique(lab[fg], return_counts=True)
        if len(ids) == 0:
            return None
        order = ids[np.argsort(-cnt)]
        m = np.zeros_like(fg)
        for i in order:                                                     # 큰 사물부터 면적 30 % 넘을 때까지
            m |= lab == i
            if m.mean() >= 0.30:
                return m
        return None
    if mode == "bg":                                                         # 앞에 사람·사물이 있어야(가림이 있어야) 배경 배치
        if fg.mean() < 0.03:
            return None
        m = ~fg
        return m if m.mean() >= 0.30 else None
    # panel: 큰 판(벽·화면) — 둥근 사각형/타원, 회전, 앞 사물이 가림
    for _ in range(20):
        cx, cy = rng.uniform(0.25, 0.75) * W, rng.uniform(0.25, 0.75) * H
        aw, ah = rng.uniform(0.45, 1.0) * W, rng.uniform(0.45, 1.0) * H
        ang = rng.uniform(-25, 25)
        m = np.zeros((H, W), np.uint8)
        box = cv2.boxPoints(((cx, cy), (aw, ah), ang)).astype(np.int32)
        if rng.random() < 0.5:
            cv2.fillPoly(m, [box], 1)
        else:
            cv2.ellipse(m, ((cx, cy), (aw, ah), ang), 1, -1)
        m = m.astype(bool) & ~fg
        if m.mean() >= 0.30:
            return m
    return None


def compose(img_bgr, lab, rng, dev):
    """한 장 합성 → (결과 BGR uint8, 보이는 무늬 마스크, 파라미터) 또는 None(레시피 검증 실패)."""
    mode = rng.choice(["bg", "panel", "fg"], p=[0.35, 0.35, 0.3])
    m = region(lab, mode, rng)
    if m is None:
        mode = "panel"; m = region(lab, mode, rng)
        if m is None:
            return None
    kind = rng.choice(["straight", "wavy", "concentric", "checker"], p=[0.35, 0.25, 0.2, 0.2])
    P, prm = pattern(kind, rng, dev)
    src_lin = lin(img_bgr[..., ::-1] / 255.0)
    Ys = Y_of(src_lin) * WHITE
    # 장면 위에 새기기(v2, 2026-11-30 시범 확인 후): 바탕 밝기 = 살짝 흐린 원래 밝기(물체·조명·윤곽 유지)를 허용 범위로 옮김,
    # 무늬 = 바탕 ± ΔL/2. 허용 범위: 어두운 막대 ≥ 1 이고 < 160, 밝은 막대 ≤ 200 → 대비 ΔL 은 레시피 그대로 보장.
    dL = float(rng.uniform(55.0, 110.0))                                     # 2026-12-01: 측정 대비 ≥ 40 이 되도록(앤티에일리어싱 감쇠 여유)
    lo, hi = dL / 2 + 1.0, min(WHITE - dL / 2, 160.0 + dL / 2 - 1.0)
    base = cv2.GaussianBlur(Ys, (0, 0), 1.5)
    b0, b1 = np.percentile(base[m], 2), np.percentile(base[m], 98)
    span = float(rng.uniform(0.5, 1.0)) * (hi - lo)                          # 원래 명암 폭을 얼마나 살릴지
    off = float(rng.uniform(lo, hi - span))
    base_m = off + span * np.clip((base - b0) / max(b1 - b0, 1e-3), 0, 1)
    Lp = base_m + dL * (P - 0.5)
    # 색: 원래 색도 유지(채도 비율 조절), 휘도만 Lp
    chroma = src_lin / np.maximum(Y_of(src_lin), 1e-3)[..., None]
    sat = float(rng.uniform(0.3, 1.0))
    c = sat * chroma + (1 - sat)
    c = c / np.maximum(Y_of(c), 1e-3)[..., None]
    rgb = np.clip((Lp / WHITE)[..., None] * c, 0, 1)
    Ld, Lb = float(np.median((base_m - dL / 2)[m])), float(np.median((base_m + dL / 2)[m]))
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)
    a = np.where(m, np.maximum(a, 0.5), a * (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
    out_lin = src_lin * (1 - a[..., None]) + rgb * a[..., None]
    out = (enc(out_lin) * 255 + 0.5).astype(np.uint8)[..., ::-1]
    # ── 레시피 검증(판정기 아님) ──
    Yo = Y_of(lin(out[..., ::-1] / 255.0)) * WHITE
    per = prm["period_px"]; k = max(3, int(math.ceil(per)) + 1)
    core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if core.mean() < 0.25 or m.mean() < 0.27:
        return None
    t = torch.from_numpy(Yo).to(dev)[None, None]
    lc = (torch.nn.functional.max_pool2d(t, k, 1, k // 2) + torch.nn.functional.max_pool2d(-t, k, 1, k // 2))[0, 0, :H, :W].cpu().numpy()
    contrast = float(np.median(lc[core]))
    if contrast < 40.0:                                                      # 2026-12-01 사용자 결정: 대비 40 cd/m² 이상
        return None
    wide = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * per) | 1,) * 2)).any()
    if not wide:
        return None
    if kind != "concentric":                                                 # 주된 주파수 = 의도(앨리어싱 없음)
        z = (Yo - Yo[m].mean()) * core * np.outer(np.hanning(H), np.hanning(W))
        F = np.abs(np.fft.rfft2(z)); F[0, 0] = 0
        fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.rfftfreq(W)[None, :]
        i = np.unravel_index(np.argmax(F), F.shape)
        f_peak = math.hypot(fy[i[0], 0], fx[0, i[1]])                       # 주기/px
        f_want = 1.0 / per
        if kind == "checker":
            ok = abs(f_peak * math.sqrt(2) - f_want) / f_want < 0.15 or abs(f_peak - f_want) / f_want < 0.12
        else:
            ok = abs(f_peak - f_want) / f_want < 0.12
        if not ok:
            return None
    prm.update(mode=mode, L_dark=round(Ld, 1), L_bright=round(Lb, 1), area=round(float(m.mean()), 4), measured_contrast=round(contrast, 1),
               saturation=round(sat, 2))
    return out, m, prm


def gen(n_total, seed=20261130, start=None, end=None):
    """start/end 가 있으면 그 번호 구간만(병렬 작업자) — meta_<start>.jsonl 에 기록, 구간 안에서 재개. 없으면 0 부터 meta.jsonl."""
    cv2.setNumThreads(2)
    idx = json.loads((FR / "index.json").read_text(encoding="utf-8"))
    vids = sorted({r["video"] for r in idx})
    val = set(random.Random(seed).sample(vids, max(1, len(vids) // 10)))
    (OUT / "images").mkdir(parents=True, exist_ok=True); (OUT / "masks").mkdir(parents=True, exist_ok=True)
    meta_p = OUT / ("meta.jsonl" if start is None else f"meta_{start:06d}.jsonl")
    done = sum(1 for _ in open(meta_p, encoding="utf-8")) if meta_p.exists() else 0
    if start is not None:
        done += start; n_total = end
    seen = set()
    if meta_p.exists():
        for l in open(meta_p, encoding="utf-8"):
            seen.add(json.loads(l)["md5"])
    dev = "cuda"
    rng = np.random.default_rng(seed + done + (0 if start is None else 7919 * (start + 1)))
    order = np.random.default_rng(seed).permutation(len(idx))
    k = done; tries = 0
    with open(meta_p, "a", encoding="utf-8") as fm:
        while k < n_total:
            r = idx[int(order[(k + tries) % len(order)])]
            img = cv2.resize(cv2.imread(r["path"]), (W, H), interpolation=cv2.INTER_AREA)
            lab = cv2.imread(r["mask"], cv2.IMREAD_UNCHANGED)
            res = compose(img, lab, rng, dev)
            if res is None:
                tries += 1
                continue
            out, m, prm = res
            h = hashlib.md5(out.tobytes()).hexdigest()
            if h in seen:
                tries += 1
                continue
            seen.add(h)
            sid = f"{k:06d}"; b = f"{k // 10000:02d}"
            (OUT / "images" / b).mkdir(exist_ok=True); (OUT / "masks" / b).mkdir(exist_ok=True)
            cv2.imwrite(str(OUT / "images" / b / f"{sid}.png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(str(OUT / "masks" / b / f"{sid}.png"), (m * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9])
            rec = {"id": sid, "image": f"images/{b}/{sid}.png", "mask": f"masks/{b}/{sid}.png", "label": "위험",
                   "source": r["src"], "video": r["video"], "frame": Path(r["path"]).name,
                   "md5": h, **prm}
            fm.write(json.dumps(rec, ensure_ascii=False) + "\n")
            k += 1
            if k % 1000 == 0:
                fm.flush(); print(f"  {k}/{n_total} (버림 {tries})", flush=True)
    print("gen 완료", k, "버림", tries)


def merge():
    """작업자별 meta 를 합쳐 meta_all.jsonl — 번호 순, 이미지 해시 전체 중복 검사."""
    recs = []
    for p in sorted(OUT.glob("meta*.jsonl")):
        if p.name == "meta_all.jsonl":
            continue
        recs += [json.loads(l) for l in open(p, encoding="utf-8")]
    recs.sort(key=lambda r: r["id"])
    ids = [r["id"] for r in recs]; md5 = [r["md5"] for r in recs]
    dup_id = len(ids) - len(set(ids)); dup_md5 = len(md5) - len(set(md5))
    miss = [r["id"] for r in recs if not (OUT / r["image"]).exists()]
    with open(OUT / "meta_all.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            r.pop("split", None)                                               # 12-01 사용자 결정: 학습/검증 구분 칸 없이 넘김(나누기는 받는 쪽, video 단위 권장)
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    print("합계", len(recs), "번호 중복", dup_id, "이미지 중복", dup_md5, "파일 없음", len(miss))


def sheet(n=24):
    recs = [json.loads(l) for l in open(OUT / "meta.jsonl", encoding="utf-8")][:n]
    tiles = []
    for r in recs:
        im = cv2.imread(str(OUT / r["image"]))
        cv2.putText(im, f"{r['kind']} {r['cpd']}cpd {r['mode']} {int(100 * r['area'])}% dL{r['measured_contrast']:.0f}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (5, 183, 242), 2)
        tiles.append(im)
    rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
    cv2.imwrite(str(OUT / "sheet.png"), np.concatenate(rows, 0))
    print(OUT / "sheet.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--start", type=int); ap.add_argument("--end", type=int)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    {"prep": prep, "gen": lambda: gen(a.n, start=a.start, end=a.end), "sheet": sheet, "merge": merge}[a.cmd]()
