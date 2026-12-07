"""G 가 팀원 시험 세트의 위험 라벨을 왜 놓치나 — 단계별 분해 + 면적 계산 대안의 효과 (2026-12-08).
G.frame(area_min=0) 으로 모든 영역을 확인까지 보내 regions = [(원면적, 확인 비율, 경로 수)] 를 얻고:
  S0 후보 칸 없음(영역 0) · S1 확인 가능한 영역 없음 · 그 외는 영역별 값으로 아래 규칙을 다시 계산
  R0 현재  : max(원면적 × 확인비율) > 0.40 (그리고 그 영역 쌍 ≥ 6)
  R1 합집합: Σ(원면적 × 확인비율) > 0.40          — 쪼개진 영역 합치기
  R2 곱 제거: max(원면적 | 확인비율 ≥ 0.5) > 0.40 — 확인비율을 곱하지 않고 문턱으로만
  R3 R1+R2 : Σ(원면적 | 확인비율 ≥ 0.5) > 0.40
위험 라벨 전체 + 안전 라벨 무작위 6,000 장(오탐 비용). 이미지는 띠 제거(crop_bars). 판정기 = deliver/lumi12 (= 웹 2.0).
    python scripts/diag_g_misses.py ZIP CSV
"""
import csv
import json
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "deliver" / "lumi12"), str(ROOT / "scripts")]
from lumi_judge.grid_flash import luminance_cd  # noqa: E402
from lumi_judge.grid_pattern import GridPatternJudge, AREA_MIN  # noqa: E402
from eval_team_testset import crop_bars  # noqa: E402

OUT = ROOT / "checks" / "team_testset"


def main(zp, cp):
    rows = [r for r in csv.DictReader(open(cp, encoding="utf-8-sig")) if r["aug_type"] == "orig" and r["split"] == "test"]
    pos = [r for r in rows if r["label"] == "1"]; neg = [r for r in rows if r["label"] == "0"]
    random.seed(20261208); sample = pos + random.sample(neg, 6000)
    z = zipfile.ZipFile(zp); cache = {}; out = open(OUT / "diag_g.jsonl", "w", encoding="utf-8")
    with torch.inference_mode():
        for i, r in enumerate(sample):
            im, _ = crop_bars(cv2.imdecode(np.frombuffer(z.read(r["cache_rel_path"]), np.uint8), cv2.IMREAD_COLOR))
            h, w = im.shape[:2]
            if (h, w) not in cache:
                if len(cache) >= 12:
                    cache.clear(); torch.cuda.empty_cache()
                cache[(h, w)] = GridPatternJudge(h, w, cpd_lo=1.0)
            G = cache[(h, w)]
            lum = luminance_cd(torch.from_numpy(np.ascontiguousarray(im))[None].cuda())[0]
            b = G.frame(lum, area_min=1e-6)
            b0 = G.frame(lum)
            out.write(json.dumps({"path": r["cache_rel_path"], "label": int(r["label"]), "ls": r["label_source"], "src": r["source_name"],
                                  "g": bool(b0["is_pat"]), "regions": [[float(a), float(v), int(n)] for a, v, n in b["regions"]],
                                  "best_pairs": int(b["pairs"])}, ensure_ascii=False) + "\n")
            if i % 1000 == 0:
                print(i, len(sample), flush=True)
    out.close()
    report()


def report():
    rs = [json.loads(l) for l in open(OUT / "diag_g.jsonl", encoding="utf-8")]
    def rules(reg):
        av = [a * v for a, v, _ in reg]; ok = [a for a, v, _ in reg if v >= 0.5]
        return {"R0": max(av, default=0) > AREA_MIN, "R1": sum(av) > AREA_MIN, "R2": max(ok, default=0) > AREA_MIN, "R3": sum(ok) > AREA_MIN}
    L = ["# G 놓침 분해 (팀원 시험 세트, 위험 라벨 전체 + 안전 무작위 6,000)", ""]
    P = [r for r in rs if r["label"] == 1]; N = [r for r in rs if r["label"] == 0]
    s0 = sum(not r["regions"] for r in P)
    big = [r for r in P if r["regions"] and max(a for a, _, _ in r["regions"]) > AREA_MIN]
    L += [f"- 위험 {len(P):,} 장 중 G 통과 {sum(r['g'] for r in P):,}",
          f"- S0/S1 줄무늬 영역 자체가 없음(후보 칸 부족 또는 확인 경로 없음): {s0:,} ({s0 / len(P):.1%})",
          f"- 원면적 > 40 % 인 영역이 있는데 놓침: {sum(not r['g'] for r in big):,} / {len(big):,}",
          f"- 원면적이 모든 영역에서 ≤ 40 %: {sum(1 for r in P if r['regions'] and max(a for a, _, _ in r['regions']) <= AREA_MIN):,}", "",
          "| 규칙 | 위험 라벨 재현율 | 안전 표본 오탐률 |", "|---|---|---|"]
    for k, nm in [("R0", "R0 현재(최대 영역 × 확인비율)"), ("R1", "R1 영역 합집합"), ("R2", "R2 확인비율 곱 제거(≥ 0.5 문턱)"), ("R3", "R3 합집합 + 곱 제거")]:
        L.append(f"| {nm} | {np.mean([rules(r['regions'])[k] for r in P]):.1%} | {np.mean([rules(r['regions'])[k] for r in N]):.2%} |")
    L += ["", "## 라벨 출처별 재현율 (R0 → R3)", "", "| label_source | 장수 | R0 | R3 | 영역 없음 |", "|---|---|---|---|---|"]
    for s in sorted({r["ls"] for r in P}):
        S = [r for r in P if r["ls"] == s]
        L.append(f"| {s} | {len(S)} | {np.mean([rules(r['regions'])['R0'] for r in S]):.1%} | {np.mean([rules(r['regions'])['R3'] for r in S]):.1%} | {np.mean([not r['regions'] for r in S]):.1%} |")
    (OUT / "diag_g.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    report() if sys.argv[1] == "report" else main(sys.argv[1], sys.argv[2])
