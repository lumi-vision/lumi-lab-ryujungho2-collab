"""패턴 20만 장이 루미 1.2.1 판정기(G)로도 위험인가 — 무작위 표본 검증 (2026-12-04).
판정기는 deliver/lumi12/lumi_judge (1.2.1 전달본 그대로, cpd 1–10, 가장자리 씨앗 '판단 불가'). 정지 이미지라 0.5 초 지속은 자동 충족 → 한 장 판정.
데이터셋 기준(면적 ≥ 25 %, 팀 결정)과 G 정지 패턴 기준(면적 > 40 %, ITU)을 둘 다 본다. 압축 없이 PNG 그대로 판정(mp4 는 2–3 px 무늬를 뭉갬).
    python scripts/verify_pattern_dataset_G.py --n 1000
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deliver" / "lumi12"))
from lumi_judge import grid_pattern as GP  # noqa: E402
from lumi_judge.grid_flash import luminance_cd  # noqa: E402

D = ROOT / "data" / "pattern_synth_6_8cpd"
OUT = ROOT / "checks" / "pattern_dataset"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1000); a = ap.parse_args()
    assert "deliver" in GP.__file__, GP.__file__
    rec = [json.loads(l) for l in open(D / "meta_all.jsonl", encoding="utf-8")]
    pick = random.Random(20261204).sample(rec, a.n)
    G = GP.GridPatternJudge(360, 640, cpd_lo=1.0)
    rows = []
    for i, r in enumerate(pick):
        x = torch.from_numpy(cv2.imread(str(D / r["image"])))[None].cuda()
        lum = luminance_cd(x)[0]
        b = G.frame(lum, area_min=0.25)
        rows.append({"id": r["id"], "kind": r["kind"], "mode": r["mode"], "source": r["source"], "cpd": r["cpd"], "area": r["area"],
                     "contrast": r["measured_contrast"], "G_pat25": bool(b["is_pat"]), "G_pat40": bool(b["is_pat"] and b["area"] > 0.40),
                     "G_area": round(float(b["area"]), 4), "G_pairs": int(b["pairs"]), "G_cpd": round(float(b["cpd"]), 2)})
        if (i + 1) % 200 == 0:
            print(i + 1, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_G_1_2_1.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")

    def rate(sel, k):
        return f"{sum(r[k] for r in sel)}/{len(sel)} ({100 * np.mean([r[k] for r in sel]):.1f} %)" if sel else "–"
    L = ["# 패턴 20만 장 — 루미 1.2.1 판정기(G)로 검증 (무작위 %d 장, 시드 20261204)" % a.n, "",
         "> `scripts/verify_pattern_dataset_G.py` · 판정기 = `deliver/lumi12/lumi_judge`(1.2.1 그대로) · PNG 무손실 그대로 판정 · 원자료 `verify_G_1_2_1.json`",
         "> **G25** = 줄무늬 확인(쌍 ≥ 6) + 면적 > 25 % (데이터셋 기준) · **G40** = 면적 > 40 % (G 의 정지 패턴 기준 = 1.2.1 이 실제로 '위험'이라 하는 것)", "",
         "| 묶음 | 개수 | G25 위험 | G40 위험 |", "|---|---|---|---|", f"| 전체 | {len(rows)} | {rate(rows, 'G_pat25')} | {rate(rows, 'G_pat40')} |"]
    for nm, f in [("데이터 면적 25–40 %", lambda r: r["area"] < 0.40), ("데이터 면적 ≥ 40 %", lambda r: r["area"] >= 0.40)]:
        s = [r for r in rows if f(r)]; L.append(f"| {nm} | {len(s)} | {rate(s, 'G_pat25')} | {rate(s, 'G_pat40')} |")
    for key, title in [("kind", "무늬"), ("mode", "배치"), ("source", "원본")]:
        for v, _ in Counter(r[key] for r in rows).most_common():
            s = [r for r in rows if r[key] == v]; L.append(f"| {title}: {v} | {len(s)} | {rate(s, 'G_pat25')} | {rate(s, 'G_pat40')} |")
    miss = [r for r in rows if not r["G_pat25"]]
    L += ["", f"## G25 를 못 받은 {len(miss)} 장", ""]
    if miss:
        L += [f"- 무늬: {dict(Counter(r['kind'] for r in miss))} · 배치: {dict(Counter(r['mode'] for r in miss))}",
              f"- 데이터 대비 중앙 {np.median([r['contrast'] for r in miss]):.1f} (전체 {np.median([r['contrast'] for r in rows]):.1f}) · 데이터 면적 중앙 {np.median([r['area'] for r in miss]):.3f} (전체 {np.median([r['area'] for r in rows]):.3f})",
              f"- G 가 찾은 면적이 0 인 것 {sum(r['G_area'] == 0 for r in miss)} 장 (줄무늬 후보 자체를 못 찾음)"]
    ok = [r for r in rows if r["G_pat25"]]
    if ok:
        L += ["", f"G 가 잰 값(위험 판정분): cpd 중앙 {np.median([r['G_cpd'] for r in ok]):.2f} (데이터 {np.median([r['cpd'] for r in ok]):.2f}) · 쌍 중앙 {np.median([r['G_pairs'] for r in ok]):.0f} · G 면적 중앙 {np.median([r['G_area'] for r in ok]):.3f} (데이터 {np.median([r['area'] for r in ok]):.3f})"]
    (OUT / "verify_G_1_2_1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
