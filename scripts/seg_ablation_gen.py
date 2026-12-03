"""분할(가림) 기여 검증용 합성 — 사전 등록 docs/PREREG_SEG_ABLATION_2026-12-03.md §2.
A 도형 덮기 · B 도형+새기기 · C 분할+새기기. 무늬 표본기·레시피 검증은 make_pattern_dataset.py 와 같음.
    python scripts/seg_ablation_gen.py --arm A --split train --start 0 --end 4500
양성:근접 음성 = 2:1 (번호 i % 3 == 2 가 근접 음성). 깨끗한 음성은 학습 때 원본 프레임에서 바로 뽑음.
"""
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
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import make_pattern_dataset as MP  # noqa: E402

W, H, WHITE = MP.W, MP.H, MP.WHITE
OUT = ROOT / "data" / "seg_ablation"
SEED = 20261203


def splits():
    idx = json.loads((MP.FR / "index.json").read_text(encoding="utf-8"))
    vids = sorted({r["video"] for r in idx})
    rnd = random.Random(SEED); rnd.shuffle(vids)
    n_te = int(len(vids) * 0.3); test = set(vids[:n_te]); rest = vids[n_te:]
    val = set(rest[:max(1, len(rest) // 10)]); train = set(rest) - val
    out = {"train": [], "val": [], "test": []}
    for r in idx:
        out["test" if r["video"] in test else "val" if r["video"] in val else "train"].append(r)
    return out


def panel_shape(rng):
    for _ in range(20):
        cx, cy = rng.uniform(0.25, 0.75) * W, rng.uniform(0.25, 0.75) * H
        aw, ah = rng.uniform(0.45, 1.0) * W, rng.uniform(0.45, 1.0) * H
        ang = rng.uniform(-25, 25)
        m = np.zeros((H, W), np.uint8)
        if rng.random() < 0.5:
            cv2.fillPoly(m, [cv2.boxPoints(((cx, cy), (aw, ah), ang)).astype(np.int32)], 1)
        else:
            cv2.ellipse(m, ((cx, cy), (aw, ah), ang), 1, -1)
        m = m.astype(bool)
        if m.mean() >= 0.30:
            return m
    return None


def compose(img_bgr, lab, rng, dev, arm, neg):
    if arm == "C":
        mode = rng.choice(["bg", "panel", "fg"], p=[0.35, 0.35, 0.3])
        m = MP.region(lab, mode, rng)
        if m is None:
            mode = "panel"; m = MP.region(lab, mode, rng)
    else:
        mode = "shape"; m = panel_shape(rng)
    if m is None:
        return None
    kind = rng.choice(["straight", "wavy", "concentric", "checker"], p=[0.35, 0.25, 0.2, 0.2])
    P, prm = MP.pattern(kind, rng, dev)
    src_lin = MP.lin(img_bgr[..., ::-1] / 255.0)
    Ys = MP.Y_of(src_lin) * WHITE
    dL = float(rng.uniform(5.0, 15.0)) if neg else float(rng.uniform(55.0, 110.0))
    lo, hi = dL / 2 + 1.0, min(WHITE - dL / 2, 160.0 + dL / 2 - 1.0)
    span = float(rng.uniform(0.5, 1.0)) * (hi - lo)
    off = float(rng.uniform(lo, hi - span))
    sat = float(rng.uniform(0.3, 1.0))
    if arm == "A":                                                            # 평평한 밝기 + 무작위 색(장면 무시)
        base_m = np.full((H, W), off + span * float(rng.uniform(0, 1)), np.float32)
        col = rng.uniform(0.15, 1.0, 3); col = col / max(MP.Y_of(col), 1e-3)
        c = sat * col[None, None, :] + (1 - sat)
        c = np.broadcast_to(c / max(MP.Y_of(c[0, 0]), 1e-3), (H, W, 3))
    else:                                                                     # 장면 위에 새기기(20만 장과 같음)
        base = cv2.GaussianBlur(Ys, (0, 0), 1.5)
        b0, b1 = np.percentile(base[m], 2), np.percentile(base[m], 98)
        base_m = off + span * np.clip((base - b0) / max(b1 - b0, 1e-3), 0, 1)
        chroma = src_lin / np.maximum(MP.Y_of(src_lin), 1e-3)[..., None]
        c = sat * chroma + (1 - sat)
        c = c / np.maximum(MP.Y_of(c), 1e-3)[..., None]
    Lp = base_m + dL * (P - 0.5)
    rgb = np.clip((Lp / WHITE)[..., None] * c, 0, 1)
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)
    a = np.where(m, np.maximum(a, 0.5), a * (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
    out_lin = src_lin * (1 - a[..., None]) + rgb * a[..., None]
    out = (MP.enc(out_lin) * 255 + 0.5).astype(np.uint8)[..., ::-1]
    # 레시피 검증
    Yo = MP.Y_of(MP.lin(out[..., ::-1] / 255.0)) * WHITE
    per = prm["period_px"]; k = max(3, int(math.ceil(per)) + 1)
    core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if core.mean() < 0.25 or m.mean() < 0.27:
        return None
    t = torch.from_numpy(Yo).to(dev)[None, None]
    lc = (torch.nn.functional.max_pool2d(t, k, 1, k // 2) + torch.nn.functional.max_pool2d(-t, k, 1, k // 2))[0, 0, :H, :W].cpu().numpy()
    contrast = float(np.median(lc[core]))
    if neg:
        if contrast >= 20.0:
            return None
    else:
        if contrast < 40.0:
            return None
        if not cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * per) | 1,) * 2)).any():
            return None
        if kind != "concentric":
            z = (Yo - Yo[m].mean()) * core * np.outer(np.hanning(H), np.hanning(W))
            F = np.abs(np.fft.rfft2(z)); F[0, 0] = 0
            fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.rfftfreq(W)[None, :]
            i = np.unravel_index(np.argmax(F), F.shape)
            f_peak = math.hypot(fy[i[0], 0], fx[0, i[1]]); f_want = 1.0 / per
            ok = abs(f_peak - f_want) / f_want < 0.12 or (kind == "checker" and abs(f_peak * math.sqrt(2) - f_want) / f_want < 0.15)
            if not ok:
                return None
    prm.update(mode=mode, area=round(float(m.mean()), 4), measured_contrast=round(contrast, 1))
    return out, m, prm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True)
    a = ap.parse_args()
    cv2.setNumThreads(2)
    pool = splits()[a.split]
    d = OUT / a.arm / a.split; (d / "img").mkdir(parents=True, exist_ok=True); (d / "mask").mkdir(parents=True, exist_ok=True)
    meta_p = d / f"meta_{a.start:06d}.jsonl"
    done = sum(1 for _ in open(meta_p, encoding="utf-8")) if meta_p.exists() else 0
    # 원본 순서는 팔과 무관하게 같음(같은 프레임 풀에서 같은 순서로 시도)
    order = np.random.default_rng(SEED + {"train": 0, "val": 1, "test": 2}[a.split]).permutation(len(pool))
    rng = np.random.default_rng(SEED * 7 + ord(a.arm) * 1000 + a.start + done)
    k = a.start + done; tries = 0
    with open(meta_p, "a", encoding="utf-8") as fm:
        while k < a.end:
            r = pool[int(order[(k * 3 + tries) % len(order)])]
            img = cv2.resize(cv2.imread(r["path"]), (W, H), interpolation=cv2.INTER_AREA)
            lab = cv2.imread(r["mask"], cv2.IMREAD_UNCHANGED)
            neg = k % 3 == 2
            res = compose(img, lab, rng, "cuda", a.arm, neg)
            if res is None:
                tries += 1; continue
            out, m, prm = res
            sid = f"{k:06d}"
            cv2.imwrite(str(d / "img" / f"{sid}.png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(str(d / "mask" / f"{sid}.png"), (m * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9])
            fm.write(json.dumps({"id": sid, "y": 0 if neg else 1, "near_neg": neg, "src": r["path"], "seg": r["mask"],
                                 "video": r["video"], **prm}, ensure_ascii=False) + "\n")
            k += 1
            if k % 500 == 0:
                fm.flush(); print(a.arm, a.split, k, "버림", tries, flush=True)
    print("완료", a.arm, a.split, a.start, a.end, "버림", tries)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
