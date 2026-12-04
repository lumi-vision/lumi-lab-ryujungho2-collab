"""기존 보정 방법 비교 — 사전 등록 lab docs/PREREG_BASELINES_2026-12-04.md.
    python run_baselines.py select                 # 대상 목록(패턴 100 · 깜빡임 60)
    python run_baselines.py fgfit                  # FlashGuard 근사 계수(hazard7 학습 분할, 의도 라벨)
    python run_baselines.py run <방법> <세트>       # 방법: apple kaya ffmpeg flashguard globaldim lumi121 lumi122 · 세트: pattern flash
    python run_baselines.py eval <세트>
출력: 실험용/기준선비교/<세트>/<방법>/<id>.mp4 · 평가 결과 실험용/기준선비교/<세트>_평가.json·.md
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = EXP / "기준선비교"
LAB = Path(r"C:\dev\lumi-vision\lumi-lab-ryujungho2-collab")
PY = LAB / ".venv/Scripts/python.exe"
FF = LAB / ".venv/Lib/site-packages/static_ffmpeg/bin/win32"
SCR = Path(r"C:\Users\thefi\AppData\Local\Temp\claude\9519414f725d5b3e\fe5741e2-09db-47a3-9a09-bfd8713a71f9\scratchpad")
PLAYER = {"lumi121": SCR / "lumi_player/웹플레이어", "lumi122": SCR / "lumi_player122/웹플레이어"}
H7 = LAB / "data/hazard7/big1"
METHODS = ["apple", "kaya", "ffmpeg", "flashguard", "globaldim", "lumi121", "lumi122"]
FG_DARK, FG_ALPHA, FG_THR = 0.7, 0.5, 0.5        # FlashGuard: 논문 '위험 섬광은 휘도 70 % 근처' 가정, 반투명 평균색 0.5, 확률 문턱 0.5


def frames(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="bgr24") for f in c.decode(video=0)])


def rate(p):
    with av.open(str(p)) as c:
        return c.streams.video[0].average_rate


def write(p, F, r):
    p.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(p), "w") as c:
        s = c.add_stream("libx264", rate=r); s.width, s.height, s.pix_fmt = F.shape[2], F.shape[1], "yuv420p"; s.options = {"crf": "18"}
        for f in F:
            for q in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="bgr24")):
                c.mux(q)
        for q in s.encode():
            c.mux(q)


def lin(x):
    c = x.astype(np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def enc(l):
    l = np.clip(l, 0, 1)
    return (np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def lum(x):
    l = lin(x[..., ::-1]); return 200 * (0.2126 * l[..., 0] + 0.7152 * l[..., 1] + 0.0722 * l[..., 2])


# ───────── 대상 ─────────
def select():
    OUT.mkdir(exist_ok=True)
    man = [json.loads(l) for l in open(EXP / "실험용 합성 영상/manifest.jsonl", encoding="utf-8")]
    pat = [{"id": m["id"], "src": str(EXP / "실험용 합성 영상" / f"{m['id']}.mp4"), "gt": str(EXP / "실험용 합성 영상" / f"{m['id']}.gt.npz"),
            "control": m["control"], "period_px": m["period_px"]} for m in man]
    R = [json.loads(l) for l in open(H7 / "val/gen.jsonl", encoding="utf-8")]
    rnd = random.Random(20261204); fl = []
    for k in ("lum_flash", "red_flash", "lum_ext", "red_ext", "scene", "intersection"):
        hz = sorted(r["id"] for r in R if r["kind"] == k and r["intent"] == "hazard"); nr = sorted(r["id"] for r in R if r["kind"] == k and r["intent"] == "near")
        for sid, ctl in [(s, False) for s in rnd.sample(hz, 8)] + [(s, True) for s in rnd.sample(nr, 2)]:
            fl.append({"id": sid, "kind": k, "src": str(H7 / "val" / f"{sid}.mp4"), "layers": str(H7 / "val" / f"{sid}.layers.npz"), "control": ctl})
    json.dump({"pattern": pat, "flash": fl}, open(OUT / "대상.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("패턴", len(pat), "깜빡임", len(fl))


def items(s):
    return json.load(open(OUT / "대상.json", encoding="utf-8"))[s]


# ───────── FlashGuard 근사 ─────────
def fg_feature(F, fps):
    sys.path.insert(0, str(LAB / "src"))
    from lumi_synth.baselines import flashguard as FG
    small = np.stack([cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA) for f in F])
    d = FG.features(small, fps)                                   # [T-1,H,W] CIELAB 변화율
    return float(np.max(d.reshape(len(d), -1).mean(1)))           # 클립 값 = 시간 최대(화면 평균) — 문서의 '클립 단위 라벨'에 맞춘 선택


def fgfit():
    sys.path.insert(0, str(LAB / "src"))
    from lumi_synth.baselines import flashguard as FG
    T = [json.loads(l) for l in open(H7 / "train/gen.jsonl", encoding="utf-8")]
    rnd = random.Random(20261204)
    T = [r for r in T if r["kind"] != "pattern"]
    pick = rnd.sample([r for r in T if r["intent"] == "hazard"], 150) + rnd.sample([r for r in T if r["intent"] == "near"], 150)
    x, y = [], []
    for r in pick:
        p = H7 / "train" / f"{r['id']}.mp4"
        if not p.exists():
            continue
        x.append(fg_feature(frames(p), float(rate(p)))); y.append(1 if r["intent"] == "hazard" else 0)
    m = FG.fit_logistic(np.array(x), np.array(y))
    m.update(n=len(y), feature="시간 최대(화면 평균 CIELAB 변화율, 160×90)", labels="hazard7 학습 분할 생성 의도(판정기 미사용)")
    json.dump(m, open(OUT / "flashguard_계수.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(m)


# ───────── 방법 실행 ─────────
def run(method, s):
    env = dict(os.environ, PYTHONUTF8="1", PATH=str(FF) + os.pathsep + os.environ["PATH"])
    for it in items(s):
        dst = OUT / s / method / f"{it['id']}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = Path(it["src"])
        if method == "apple":
            sys.path.insert(0, str(HERE)); import apple_vfr_py as A
            A.run(src, dst)
        elif method == "kaya":
            p = subprocess.run([str(PY), str(HERE / "kaya_run.py"), str(src), str(dst)], capture_output=True, text=True, encoding="utf-8", env=env)
            ok = dst.exists() and _nframes(dst) > 1
            if not ok:                                            # 원본 코드: 위험을 못 찾으면 빈 영상을 씀(배열 전체를 한 프레임으로) → '보정 없음 = 원본'
                shutil.copyfile(src, dst); (dst.with_suffix(".identity")).write_text((p.stdout or "")[-300:], encoding="utf-8")
        elif method == "ffmpeg":
            subprocess.run([str(FF / "ffmpeg.exe"), "-y", "-v", "error", "-i", str(src), "-vf", "photosensitivity", "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)
        elif method == "flashguard":
            sys.path.insert(0, str(LAB / "src")); from lumi_synth.baselines import flashguard as FG
            cf = json.load(open(OUT / "flashguard_계수.json", encoding="utf-8"))
            F = frames(src); r = rate(src)
            a = FG.analyze(F, float(r), cf["coefficient"], cf["intercept"], threshold=FG_THR)
            write(dst, FG.mitigate(F, a["masks"], FG_DARK, FG_ALPHA), r)
        elif method == "globaldim":
            rj = OUT / s / "lumi121" / f"{it['id']}.json"
            res = json.loads(rj.read_text(encoding="utf-8")) if rj.exists() else {}
            pct = ([v["reduction_percent"] for v in res.get("verified_strengths") or []] or [0])[0]
            F = frames(src); r = rate(src); fps = float(r); n = len(F)
            on = np.zeros(n, bool)
            for g in res.get("danger_segments") or []:
                on[max(0, int(g["start"] * fps)):min(n, int(math.ceil(g["end"] * fps)))] = True
            k = 1 - pct / 100
            write(dst, np.stack([enc(lin(f) * k) if on[t] and pct else f for t, f in enumerate(F)]), r)
        elif method in ("lumi121", "lumi122"):
            pre = {"lumi121": EXP / "실험용 판정후 보정 영상", "lumi122": EXP / "실험용 판정후 보정 영상 1.2.2"}[method] / it["id"]
            if s == "pattern" and (pre / "result.json").exists():
                out = json.loads((pre / "result.json").read_text(encoding="utf-8"))
                if (pre / "result.mp4").exists():
                    shutil.copyfile(pre / "result.mp4", dst)
            else:
                p = subprocess.run([str(PY), str(PLAYER[method] / "colab/b2_video.py"), str(src), str(dst), "1.2", "verify"],
                                   capture_output=True, text=True, encoding="utf-8", env=env, cwd=str(PLAYER[method]))
                try:
                    out = json.loads(p.stdout)
                except ValueError:
                    out = {"error": (p.stderr or "")[-400:]}
            dst.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            if not dst.exists():                                   # 보정본이 없으면(위험 없음·실패) 원본 그대로가 사용자에게 가는 것
                shutil.copyfile(src, dst)
        print(method, s, it["id"], flush=True)


def _nframes(p):
    try:
        with av.open(str(p)) as c:
            return sum(1 for _ in c.decode(video=0))
    except Exception:  # noqa: BLE001
        return 0


# ───────── 평가 ─────────
def stats(Y, m, per):
    k = max(3, int(math.ceil(per)) + 1); t = torch.from_numpy(Y)[None, None]
    mx = torch.nn.functional.max_pool2d(t, k, 1, k // 2)[0, 0, :Y.shape[0], :Y.shape[1]].numpy()
    mn = -torch.nn.functional.max_pool2d(-t, k, 1, k // 2)[0, 0, :Y.shape[0], :Y.shape[1]].numpy()
    core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    d = (mx - mn)[core]; mi = ((mx - mn) / np.maximum(mx + mn, 1e-3))[core]
    return float(np.median(mi)), float((d >= 20).mean())


def psnr(a, b, m):
    if m.sum() == 0:
        return float("nan")
    e = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(-1)[m].mean()
    return float(10 * np.log10(255 ** 2 / max(e, 1e-6)))


def evaluate(s):
    sys.path.insert(0, str(LAB / "deliver/lumi12")); import engine as E
    sys.path.insert(0, str(HERE)); import apple_vfr_py as A
    rows = []
    for it in items(s):
        X = frames(it["src"]); fps = float(rate(it["src"]))
        if s == "pattern":
            G = np.unpackbits(np.load(it["gt"])["mask"], axis=-1)[..., :X.shape[2]].astype(bool)
        else:
            L = np.load(it["layers"]); A_ = L["A"].astype(np.float32); B_ = L["B"].astype(np.float32)
            g = (np.abs(A_ - 1).max(-1) > 0.02) | (B_.max(-1) > 0.02)
            G = np.stack([cv2.resize(x.astype(np.uint8), (X.shape[2], X.shape[1]), interpolation=cv2.INTER_NEAREST).astype(bool) for x in g])
        for meth in METHODS:
            p = OUT / s / meth / f"{it['id']}.mp4"
            if not p.exists():
                continue
            Y = frames(p); n = min(len(X), len(Y), len(G))
            r = E.analyze(str(p), fps, list(E.LABELS), "cuda", masks=False)
            labs = sorted(k for k, v in r["labels"].items() if np.asarray(v).any())
            risk, _ = A.run(p)
            row = {"set": s, "id": it["id"], "method": meth, "control": it["control"], "frames": [len(X), len(Y)],
                   "G_left": labs, "B2_left": bool(np.asarray(r["v1_flashy"]).any()),
                   "pattern_left": any("패턴" in x for x in labs), "flash_left": any(x in labs for x in ("휘도 플래시", "적색 플래시", "휘도 연장", "적색 연장", "교집합", "빠른 장면 전환")) or bool(np.asarray(r["v1_flashy"]).any()),
                   "apple_left": bool((risk > 0).any()), "apple_risk_frac": float((risk > 0).mean()),
                   "brightness": float(lin(Y[:n]).mean() / max(lin(X[:n]).mean(), 1e-6)),
                   "psnr_outside": float(np.nanmean([psnr(Y[t], X[t], ~G[t]) for t in range(0, n, max(1, n // 12))])),
                   "changed_frac": float(np.mean([(np.abs(Y[t].astype(int) - X[t].astype(int)).max(-1) > 12).mean() for t in range(0, n, max(1, n // 12))]))}
            if s == "pattern" and not it["control"]:
                mi, f20 = [], []
                for t in (12, 36, 60):
                    if t < n:
                        a, b = stats(lum(Y[t]), G[t], it["period_px"]); mi.append(a); f20.append(b)
                row["michelson"] = float(np.median(mi)); row["f20"] = float(np.median(f20))
            rows.append(row); print(s, it["id"], meth, row["G_left"], row["apple_left"], round(row.get("michelson", -1), 3), flush=True)
    json.dump(rows, open(OUT / f"{s}_평가.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(s, rows)


def report(s, rows):
    med = lambda v: float(np.nanmedian(v)) if len(v) else float("nan")
    L = [f"# 기존 보정 방법 비교 — {s} 세트 (사전 등록 PREREG_BASELINES_2026-12-04)", "",
         "| 방법 | 영상 | G∧B2 위험 남음 | 패턴 남음 | 깜빡임 남음(G·B2) | Apple 위험 남음 | 상대 대비 중앙 | 차이≥20 비율 | 위험 밖 PSNR | 밝기 비 | 대조: 바뀐 픽셀 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for meth in METHODS:
        hz = [r for r in rows if r["method"] == meth and not r["control"]]; ct = [r for r in rows if r["method"] == meth and r["control"]]
        if not hz:
            continue
        f = lambda k: f"{sum(bool(r[k]) for r in hz)}/{len(hz)}"
        anyl = sum(bool(r["G_left"]) or r["B2_left"] for r in hz)
        L.append(f"| {meth} | {len(hz)} | {anyl}/{len(hz)} | {f('pattern_left')} | {f('flash_left')} | {f('apple_left')} | "
                 f"{med([r['michelson'] for r in hz if 'michelson' in r]):.3f} | {med([r['f20'] for r in hz if 'f20' in r]):.2f} | "
                 f"{med([r['psnr_outside'] for r in hz]):.1f} | {med([r['brightness'] for r in hz]):.2f} | {med([r['changed_frac'] for r in ct]):.3f} |")
    (OUT / f"{s}_평가.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1]
    if c == "select":
        select()
    elif c == "fgfit":
        fgfit()
    elif c == "run":
        run(sys.argv[2], sys.argv[3])
    elif c == "eval":
        evaluate(sys.argv[2])
