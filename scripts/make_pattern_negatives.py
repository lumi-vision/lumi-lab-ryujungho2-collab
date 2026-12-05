"""패턴 20만 장의 짝 — 안전(음성) 묶음 (2026-12-05).
목적: 위험 20만 장이 Tears of Steel·DAVIS 배경에만 있어 '배경 출처 = 위험'이라는 지름길이 생김 → 같은 원본 프레임으로 안전 이미지를 만들어
같은 배경이 위험·안전 양쪽에 나오게 한다(모델이 줄무늬를 봐야만 맞힘).
종류(원본 프레임 하나당 하나씩):
  clean      : 20만 장에 쓴 원본 프레임 그대로(640×360) — G 판정기로 패턴이 잡힌 프레임은 뺌(filter 단계)
  near_lowc  : 같은 방식(분할·가림·장면 위 새기기, 6–8 cpd)인데 측정 대비 < 20 cd/m² (그리는 대비 5–15)
  near_small : 같은 방식, 측정 대비 ≥ 40 인데 보이는 무늬 면적 5–15 % (기준 25 % 미만)
    python scripts/make_pattern_negatives.py gen --start 0 --end 2000      # 병렬 작업자
    python scripts/make_pattern_negatives.py filter                           # clean 을 G 로 거름 + merge
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import make_pattern_dataset as MP  # noqa: E402  (최종 생성기 — DAVIS 마스크 읽기 수정본)

W, H, WHITE = MP.W, MP.H, MP.WHITE
POS = ROOT / "data" / "pattern_synth_6_8cpd"
OUT = ROOT / "data" / "pattern_synth_6_8cpd_neg"
SEED = 20261205


def frames_used():
    """20만 장에 쓰인 (video, frame) → 원본 경로·분할 마스크."""
    idx = json.loads((MP.FR / "index.json").read_text(encoding="utf-8"))
    by = {(r["video"], Path(r["path"]).name): r for r in idx}
    seen, out = set(), []
    for l in open(POS / "meta_all.jsonl", encoding="utf-8"):
        m = json.loads(l); k = (m["video"], m["frame"])
        if k not in seen and k in by:
            seen.add(k); out.append({**by[k], "frame": m["frame"]})
    out.sort(key=lambda r: (r["video"], r["frame"]))
    return out


def small_region(lab, rng):
    """보이는 면적 5–15 % 의 판(사각형·타원), 앞 사람·사물이 가림."""
    fg = lab > 0
    for _ in range(30):
        tgt = rng.uniform(0.05, 0.15)
        aw = math.sqrt(tgt * W * H * rng.uniform(0.6, 1.6)); ah = tgt * W * H / aw
        cx, cy = rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H
        m = np.zeros((H, W), np.uint8); ang = rng.uniform(-25, 25)
        if rng.random() < 0.5:
            cv2.fillPoly(m, [cv2.boxPoints(((cx, cy), (aw, ah), ang)).astype(np.int32)], 1)
        else:
            cv2.ellipse(m, ((cx, cy), (aw, ah), ang), 1, -1)
        m = m.astype(bool) & ~fg
        if 0.05 <= m.mean() <= 0.15:
            return m
    return None


def compose(img, lab, rng, kind, dev):
    if kind == "near_lowc":
        mode = rng.choice(["bg", "panel", "fg"], p=[0.35, 0.35, 0.3]); m = MP.region(lab, mode, rng)
        if m is None:
            mode = "panel"; m = MP.region(lab, mode, rng)
        dL = float(rng.uniform(5.0, 15.0))
    else:
        mode = "small"; m = small_region(lab, rng); dL = float(rng.uniform(55.0, 110.0))
    if m is None:
        return None
    pk = rng.choice(["straight", "wavy", "concentric", "checker"], p=[0.35, 0.25, 0.2, 0.2])
    P, prm = MP.pattern(pk, rng, dev)
    src = MP.lin(img[..., ::-1] / 255.0); Ys = MP.Y_of(src) * WHITE
    lo, hi = dL / 2 + 1.0, min(WHITE - dL / 2, 160.0 + dL / 2 - 1.0)
    base = cv2.GaussianBlur(Ys, (0, 0), 1.5); b0, b1 = np.percentile(base[m], 2), np.percentile(base[m], 98)
    span = float(rng.uniform(0.5, 1.0)) * (hi - lo); off = float(rng.uniform(lo, hi - span))
    base_m = off + span * np.clip((base - b0) / max(b1 - b0, 1e-3), 0, 1)
    Lp = base_m + dL * (P - 0.5)
    chroma = src / np.maximum(MP.Y_of(src), 1e-3)[..., None]; sat = float(rng.uniform(0.3, 1.0))
    c = sat * chroma + (1 - sat); c = c / np.maximum(MP.Y_of(c), 1e-3)[..., None]
    rgb = np.clip((Lp / WHITE)[..., None] * c, 0, 1)
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)
    a = np.where(m, np.maximum(a, 0.5), a * (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
    out = (MP.enc(src * (1 - a[..., None]) + rgb * a[..., None]) * 255 + 0.5).astype(np.uint8)[..., ::-1]
    # 검증 — 안전이 확실한 것만
    Yo = MP.Y_of(MP.lin(out[..., ::-1] / 255.0)) * WHITE
    per = prm["period_px"]; k = max(3, int(math.ceil(per)) + 1)
    core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if core.sum() < 200:
        return None
    t = torch.from_numpy(Yo).to(dev)[None, None]
    lc = (torch.nn.functional.max_pool2d(t, k, 1, k // 2) + torch.nn.functional.max_pool2d(-t, k, 1, k // 2))[0, 0, :H, :W].cpu().numpy()
    con = float(np.median(lc[core])); area = float(m.mean())
    if kind == "near_lowc" and not (con < 20.0 and area >= 0.27):
        return None
    if kind == "near_small" and not (con >= 40.0 and area <= 0.15):
        return None
    prm.update(mode=mode, area=round(area, 4), measured_contrast=round(con, 1), saturation=round(sat, 2))
    return out, m, prm


def gen(start, end):
    cv2.setNumThreads(2)
    F = frames_used()[start:end]
    (OUT / "images").mkdir(parents=True, exist_ok=True); (OUT / "masks").mkdir(parents=True, exist_ok=True)
    mp_ = OUT / f"meta_{start:06d}.jsonl"
    done = {json.loads(l)["id"] for l in open(mp_, encoding="utf-8")} if mp_.exists() else set()
    rng = np.random.default_rng(SEED + start)
    with open(mp_, "a", encoding="utf-8") as fm:
        for i, r in enumerate(F):
            n = start + i; img = cv2.resize(cv2.imread(r["path"]), (W, H), interpolation=cv2.INTER_AREA)
            lab = cv2.imread(r["mask"], cv2.IMREAD_UNCHANGED)
            for kind in ("clean", "near_lowc", "near_small"):
                sid = f"{kind[0]}{kind[-1] if kind != 'clean' else ''}{n:06d}"
                if sid in done:
                    continue
                if kind == "clean":
                    out, m, prm = img, None, {"mode": "none"}
                else:
                    res = None
                    for _ in range(8):
                        res = compose(img, lab, rng, kind, "cuda")
                        if res is not None:
                            break
                    if res is None:
                        continue
                    out, m, prm = res
                b = f"{n // 5000:02d}"
                (OUT / "images" / b).mkdir(exist_ok=True)
                ip = f"images/{b}/{sid}.png"; cv2.imwrite(str(OUT / ip), out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                rec = {"id": sid, "image": ip, "label": "안전", "neg_kind": kind, "source": r["src"], "video": r["video"], "frame": r["frame"],
                       "md5": hashlib.md5(out.tobytes()).hexdigest(), **prm}
                if m is not None:
                    (OUT / "masks" / b).mkdir(exist_ok=True); mk = f"masks/{b}/{sid}.png"
                    cv2.imwrite(str(OUT / mk), (m * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9]); rec["mask"] = mk
                fm.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                fm.flush(); print(start, i, len(F), flush=True)
    print("완료", start, end)


def filt():
    """clean 을 G(루미 1.2.1 판정기, 면적 > 25 % 기준)로 판정 — 패턴이 잡히면 뺌. 근접 음성도 확인 표본으로 G 결과 기록."""
    sys.path.insert(0, str(ROOT / "deliver" / "lumi12"))
    from lumi_judge import grid_pattern as GP
    from lumi_judge.grid_flash import luminance_cd
    rows = []
    for p in sorted(OUT.glob("meta_0*.jsonl")):
        rows += [json.loads(l) for l in open(p, encoding="utf-8")]
    G = GP.GridPatternJudge(H, W, cpd_lo=1.0)
    keep, drop = [], 0
    for i, r in enumerate(rows):
        if r["neg_kind"] == "clean" or i % 20 == 0:
            x = torch.from_numpy(cv2.imread(str(OUT / r["image"])))[None].cuda()
            b = G.frame(luminance_cd(x)[0], area_min=0.25)
            r["G_pattern"] = bool(b["is_pat"]); r["G_area"] = round(float(b["area"]), 4)
            if r["neg_kind"] == "clean" and r["G_pattern"]:
                drop += 1; continue
        keep.append(r)
        if i % 5000 == 0:
            print("거름", i, len(rows), flush=True)
    seen, out = set(), []
    for r in keep:
        if r["md5"] in seen:
            continue
        seen.add(r["md5"]); out.append(r)
    with open(OUT / "meta_all.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("최종", len(out), Counter(r["neg_kind"] for r in out), "G 로 뺀 clean", drop,
          "근접 음성 표본 중 G 패턴", sum(1 for r in out if r["neg_kind"] != "clean" and r.get("G_pattern")), "/", sum(1 for r in out if r["neg_kind"] != "clean" and "G_pattern" in r))


def filt_near():
    """근접 음성 전부를 G 로 판정 — G 가 패턴 위험(면적 > 25 %)이라 하면 뺌(작은 면적은 G 가 격자 단위로 면적을 크게 봐서 일부 걸림). meta_all 다시 씀."""
    sys.path.insert(0, str(ROOT / "deliver" / "lumi12"))
    from lumi_judge import grid_pattern as GP
    from lumi_judge.grid_flash import luminance_cd
    rows = [json.loads(l) for l in open(OUT / "meta_all.jsonl", encoding="utf-8")]
    G = GP.GridPatternJudge(H, W, cpd_lo=1.0); out = []; drop = {"near_lowc": 0, "near_small": 0}
    for i, r in enumerate(rows):
        if r["neg_kind"] != "clean" and "G_pattern" not in r:
            x = torch.from_numpy(cv2.imread(str(OUT / r["image"])))[None].cuda()
            b = G.frame(luminance_cd(x)[0], area_min=0.25)
            r["G_pattern"] = bool(b["is_pat"]); r["G_area"] = round(float(b["area"]), 4)
        if r["neg_kind"] != "clean" and r["G_pattern"]:
            drop[r["neg_kind"]] += 1; continue
        out.append(r)
        if i % 5000 == 0:
            print("근접 거름", i, len(rows), flush=True)
    with open(OUT / "meta_all.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    from collections import Counter
    print("최종", len(out), Counter(r["neg_kind"] for r in out), "G 로 뺀 근접 음성", drop)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=10 ** 9)
    a = ap.parse_args()
    {"gen": lambda: gen(a.start, a.end), "filter": filt, "filter_near": filt_near}[a.cmd]()
