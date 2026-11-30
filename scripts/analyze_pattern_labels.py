"""실제 영상 패턴 사람 라벨로 판정기 비교 — 사전 등록 docs/PREREG_PATTERN_LABELS_2026-11-29.md (+ 변경 기록 2026-11-30).

    python scripts/analyze_pattern_labels.py

입력: data/responses/pattern_labels/*.json (라벨러 이름 → R1… 익명화, 류정호 = R1), data/label_viewer/key.json, checks/labels/v2_results.json
정답(주): 4 명 중 3 명 이상 같은 ⑤(위험/안전). 판정기 출력 = '정적/변화 공간 패턴' 라벨 유무.
지표: 민감도·특이도·정확도(Wilson 95 %) · McNemar 정확 검정(양측, 3 쌍 Holm) · Fleiss κ · 짝별 Cohen κ · 보조 정답(항목 규칙) · 라벨러별 단독 정답.
출력: checks/labels/pattern_labels_result.md · .json (영상·프레임 없음)
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
P = {"정적 공간 패턴", "변화 공간 패턴"}
CATS = ["위험", "안전", "애매"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def cohen(a, b, cats):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fleiss(rows, cats):
    N, n = len(rows), len(rows[0])
    M = np.array([[r.count(c) for c in cats] for r in rows], float)
    Pi = ((M * M).sum(1) - n) / (n * (n - 1)); pj = M.sum(0) / (N * n)
    Pb, Pe = Pi.mean(), (pj ** 2).sum()
    return (Pb - Pe) / (1 - Pe)


def rule_truth(a):
    if a.get("stripe") != "예" or a.get("pairs") != "예":
        return "안전" if a.get("stripe") == "아니오" or a.get("pairs") == "아니오" else "애매"
    m, ar = a.get("motion"), a.get("area")
    if m == "정지" and ar == "40 % 초과":
        return "위험"
    if m == "진동·반전·점멸·방향 바뀜" and ar in ("25–40 %", "40 % 초과"):
        return "위험"
    if m in ("판단 불가", None) or a.get("area") is None:
        return "애매"
    return "안전"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted((ROOT / "data/responses/pattern_labels").glob("*.json"))
    raw = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    raw.sort(key=lambda d: (d["labeler"] != "류정호", d["labeler"]))
    R = {f"R{i + 1}": d["labels"] for i, d in enumerate(raw)}
    key = json.loads((ROOT / "data/label_viewer/key.json").read_text(encoding="utf-8"))["key"]
    v2 = json.loads((ROOT / "checks/labels/v2_results.json").read_text(encoding="utf-8"))
    lids = sorted(key)
    ov = {r: [R[r].get(l, {}).get("overall", "애매") or "애매" for l in lids] for r in R}
    res = {"raters": list(R), "n_items": len(lids),
           "missing_overall": {r: sum(R[r].get(l, {}).get("overall") is None for l in lids) for r in R},
           "dist_overall": {r: dict(Counter(ov[r])) for r in R},
           "fleiss_kappa_overall": round(fleiss([[ov[r][i] for r in R] for i in range(len(lids))], CATS), 3),
           "cohen_pairs_overall": {f"{a}-{b}": round(cohen(ov[a], ov[b], CATS), 3) for a, b in itertools.combinations(R, 2)}}
    st = {r: [R[r].get(l, {}).get("stripe", "애매") or "애매" for l in lids] for r in R}
    res["fleiss_kappa_stripe"] = round(fleiss([[st[r][i] for r in R] for i in range(len(lids))], ["예", "아니오", "애매"]), 3)
    # 정답
    truth = {}
    for i, l in enumerate(lids):
        c = Counter(ov[r][i] for r in R)
        top, k = c.most_common(1)[0]
        if top in ("위험", "안전") and k >= 3:
            truth[l] = top
    res["n_truth"] = len(truth); res["truth_dist"] = dict(Counter(truth.values()))
    rt = {}
    for l in lids:
        c = Counter(rule_truth(R[r].get(l, {})) for r in R)
        top, k = c.most_common(1)[0]
        if top in ("위험", "안전") and k >= 3:
            rt[l] = top
    res["n_rule_truth"] = len(rt); res["rule_truth_dist"] = dict(Counter(rt.values()))
    res["rule_vs_overall_agree"] = round(np.mean([rt[l] == truth[l] for l in truth if l in rt]), 3) if truth else None
    # 판정기 출력
    def out(j, l):
        k = key[l]
        if j == "v1":
            return bool(P & set(k["v1"] or []))
        if j == "G":
            return bool(P & set(k["G"]))
        return bool(P & set(v2.get(k["id"], {}).get(j) or []))
    judges = ["v1", "v2", "v2_enh", "G"]

    def score(T):
        S = {}
        for j in judges:
            tp = sum(out(j, l) and T[l] == "위험" for l in T); fn = sum((not out(j, l)) and T[l] == "위험" for l in T)
            tn = sum((not out(j, l)) and T[l] == "안전" for l in T); fp = sum(out(j, l) and T[l] == "안전" for l in T)
            se, sl, sh = wilson(tp, tp + fn); sp, pl, ph = wilson(tn, tn + fp); ac, al, ah = wilson(tp + tn, len(T))
            S[j] = {"TP": tp, "FN": fn, "TN": tn, "FP": fp, "sens": [round(se, 3), round(sl, 3), round(sh, 3)],
                    "spec": [round(sp, 3), round(pl, 3), round(ph, 3)], "acc": [round(ac, 3), round(al, 3), round(ah, 3)]}
        return S
    res["main"] = score(truth)
    corr = {j: {l: out(j, l) == (truth[l] == "위험") for l in truth} for j in judges}
    mc, raw_p = {}, []
    for a, b in (("v1", "v2"), ("v1", "G"), ("v2", "G")):
        b_ = sum(corr[a][l] and not corr[b][l] for l in truth); c_ = sum(corr[b][l] and not corr[a][l] for l in truth)
        p = binomtest(b_, b_ + c_, 0.5).pvalue if b_ + c_ else 1.0
        mc[f"{a}_vs_{b}"] = {"a_only_correct": b_, "b_only_correct": c_, "p": p}; raw_p.append((f"{a}_vs_{b}", p))
    order = sorted(raw_p, key=lambda x: x[1]); m = len(order); prev = 0
    for i, (k, p) in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * p)); prev = adj; mc[k]["p_holm"] = round(adj, 4); mc[k]["p"] = round(mc[k]["p"], 4)
    res["mcnemar"] = mc
    res["rule_truth_scores"] = score(rt)
    res["per_rater"] = {r: {j: s["acc"][0] for j, s in score({l: ov[r][i] for i, l in enumerate(lids) if ov[r][i] in ("위험", "안전")}).items()} for r in R}
    # 하위: ① 아니오(질감) 다수 영상에서 판정기별 패턴 비율 · 대조군
    tex = [l for i, l in enumerate(lids) if Counter(st[r][i] for r in R)["아니오"] >= 3]
    res["texture_items"] = len(tex)
    res["texture_flag_rate"] = {j: round(np.mean([out(j, l) for l in tex]), 3) if tex else None for j in judges}
    ctrl = [l for l in lids if not (P & set(key[l]["G"])) and not (P & set(key[l]["v1"] or [])) and not any("패턴" in x for x in key[l]["src_label"])]
    res["control_n"] = len(ctrl); res["control_truth"] = dict(Counter(truth.get(l, "제외") for l in ctrl))
    res["by_origin"] = {}
    for o in ("kaya", "south", "user"):
        T = {l: v for l, v in truth.items() if key[l]["id"].startswith(o)}
        if T:
            res["by_origin"][o] = {"n": len(T), "dist": dict(Counter(T.values())), "acc": {j: s["acc"][0] for j, s in score(T).items()}}
    out_p = ROOT / "checks/labels"
    (out_p / "pattern_labels_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
