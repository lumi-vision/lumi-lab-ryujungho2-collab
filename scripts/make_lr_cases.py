"""로지스틱 회귀(M4, flash) 오류 사례 정지 프레임 모음 — 놓친 것(라벨 깜빡임·M4 낮음) 8 · 오탐(라벨 없음·M4 높음) 8. 정지 프레임만(재생 없음).
    python scripts/make_lr_cases.py <out_dir>
"""
import csv, json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from eval_real_hazards import decode
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(ROOT / "data/report_lr/oof_predictions.csv", encoding="utf-8-sig")))
ps = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/fftml/pspal.jsonl", encoding="utf-8") if l.strip()}
src = ROOT / "data/real/south2021/social-media-study-gifs"; files = {p.stem: p for p in src.iterdir()}
fn = sorted([r for r in rows if r["label_flash"] == "flash"], key=lambda r: float(r["flash_M4"]))[:8]
fp = sorted([r for r in rows if r["label_flash"] != "flash"], key=lambda r: -float(r["flash_M4"]))[:8]
index = []
for kind, rs in (("FN", fn), ("FP", fp)):
    for r in rs:
        k = r["id"].split(":", 1)[1]
        x, fps = decode(files[k])
        idx = np.linspace(0, len(x) - 1, min(8, len(x))).round().astype(int)
        tiles = [cv2.resize(x[i], (200, int(200 * x.shape[1] / x.shape[2]))) for i in idx]
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in tiles]
        for t, i in zip(tiles, idx):
            cv2.putText(t, f"{i / fps:.2f}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        m = np.hstack(tiles)
        p = ps.get(k, {})
        cap = (f"{kind} {k} | label flash={r['label_flash']} | M4 OOF {float(r['flash_M4']):.2f} | ITU rule max flashes/s {r['m0_score']} | "
               f"PSPal re-impl flashes {p.get('flash_n_loop')} (allowed {p.get('allowed')}) | {len(x)} frames @ {fps:.1f} fps")
        bar = np.full((22, m.shape[1], 3), 24, np.uint8)
        cv2.putText(bar, cap, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        fname = f"{kind}_{k}.png"
        cv2.imwrite(str(OUT / fname), np.vstack([bar, m]))
        index.append({"kind": kind, "id": k, "file": fname, "M4": float(r["flash_M4"]), "M0": r["m0_score"], "frames": len(x), "fps": fps,
                      "pspal": p.get("flash_n_loop"), "allowed": p.get("allowed")})
(OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(index))
