"""eval_team_testset_v11.py 결과 → 팀원 1.1 보고 재현 여부 + manifest 값이 1.1 엔진 출력인지(라벨 출처) 확인.
    python scripts/report_team_testset_v11.py CSV [raw|crop ...]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "checks" / "team_testset"
T11 = {"TN": 50363, "FP": 313, "FN": 471, "TP": 832}


def cm(y, p):
    return {"TN": int((~y & ~p).sum()), "FP": int((~y & p).sum()), "FN": int((y & ~p).sum()), "TP": int((y & p).sum())}


def fmt(name, c):
    P = c["TP"] + c["FN"]; N = c["TN"] + c["FP"]
    return (f"| {name} | {c['TN']:,} | {c['FP']:,} ({c['FP'] / N:.1%}) | {c['FN']:,} ({c['FN'] / P:.1%}) | {c['TP']:,} ({c['TP'] / P:.1%}) "
            f"| {(c['TP'] / P + c['TN'] / N) / 2:.3f} |")


def main(cp, modes):
    man = {r["cache_rel_path"]: r for r in csv.DictReader(open(cp, encoding="utf-8-sig")) if r["split"] == "test" and r["aug_type"] == "orig"}
    L = ["# 팀원 1.1 보고 재현 시험 — 루미 1.1 엔진(웹플레이어 lumi11/vdcoreps)을 시험 세트 프레임 단독으로 (2026-12-08)", "",
         "| 판정 | TN | FP | FN | TP | 균형 정확도 |", "|---|---|---|---|---|---|", fmt("**팀원 1.1 보고**", T11)]
    extra = []
    for m in modes:
        rs = [json.loads(l) for l in open(D / f"frames_v11_{m}.jsonl", encoding="utf-8")]
        err = sum("error" in r for r in rs); rs = [r for r in rs if "error" not in r]
        y = np.array([r["label"] == 1 for r in rs]); st = np.array([r[m]["st"] for r in rs]); dy = np.array([r[m]["dy"] for r in rs])
        L.append(fmt(f"1.1 엔진 · {m} · 정지 패턴", cm(y, st)))
        L.append(fmt(f"1.1 엔진 · {m} · 정지 ∨ 동적", cm(y, st | dy)))
        a = np.array([r[m]["area"] for r in rs]); pr = np.array([r[m]["pairs"] for r in rs]); cpd = np.array([r[m]["cpd"] for r in rs])
        ma = np.array([float(man[r["path"]]["pattern_area"] or 0) for r in rs]); mp = np.array([float(man[r["path"]]["pattern_pairs"] or 0) for r in rs])
        mc = np.array([float(man[r["path"]]["pattern_cpd"] or 0) for r in rs])
        ms = np.array([man[r["path"]]["is_static_pattern"] == "True" for r in rs])
        extra += [f"- {m} (판정 {len(rs):,} 장, 오류 {err}): manifest `pattern_area` 와 r = {np.corrcoef(a, ma)[0, 1]:.3f} "
                  f"(완전 일치 {np.mean(np.isclose(a, ma, atol=1e-3)):.1%}) · `pattern_pairs` r = {np.corrcoef(pr, mp)[0, 1]:.3f} "
                  f"(일치 {np.mean(pr == mp):.1%}) · `pattern_cpd` 일치 {np.mean(np.isclose(cpd, mc, atol=0.05)):.1%} · "
                  f"1.1 정지 판정 = 라벨 일치 {np.mean(st == ms):.1%}"]
    L += ["", "## manifest 값이 1.1 엔진 출력인가 (라벨 출처 단서)", ""] + extra
    (D / "result_v11.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2:] or ["raw"])
