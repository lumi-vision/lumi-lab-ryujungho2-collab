"""감광 자연스러움 쌍 평가 — 평가자 4 명 (사전 등록 docs/PREREG_NATURALNESS_PAIRS_2026-11-30.md + 변경 기록 2026-11-30).

    python scripts/analyze_natural_multi.py

평가자별 적합 + 합동 적합(영상 단위 leave-one-clip-out) · 기준선 B0(빛 손실 작은 쪽) · 영상 단위 짝지은 부트스트랩 ·
짝별 Cohen κ · Fleiss κ · 재검사 일치 · 영상별 1 위 후보의 평가자 간 일치 · 출처별 승률. 이름 → R1(류정호)…
출력: checks/naturalness/multi_result.json · .md
"""
from __future__ import annotations

import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_natural_pairs import KEY, FAM, FEAT, cand_feat, design  # noqa: E402
from analyze_pattern_labels import cohen, fleiss  # noqa: E402


def load_all():
    raw = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((ROOT / "data/responses/naturalness").glob("*.json"))]
    raw.sort(key=lambda d: (d["rater"] != "류정호", d["rater"]))
    out = {}
    for i, d in enumerate(raw):
        rows = []
        for pid, a in d["answers"].items():
            k = KEY["pairs"][pid]
            rows.append({"pid": pid, "sid": k["sid"], "A": k["A"], "B": k["B"], "v": a["v"], "repeat": k["repeat"], "repeat_of": k.get("repeat_of")})
        out[f"R{i + 1}"] = rows
    return out


def evaluate(rows, seed=20261130):
    X, y, w, g = design(rows)
    sd = X.std(0) + 1e-9; Xs = X / sd
    clips = sorted(set(g)); pred = np.zeros(len(y))
    for c in clips:
        tr, te = g != c, g == c
        pred[te] = LogisticRegression(fit_intercept=False, C=1.0).fit(Xs[tr], y[tr], sample_weight=w[tr]).predict_proba(Xs[te])[:, 1]
    H = w == 1.0
    am = ((pred > 0.5) == (y == 1)).astype(float)
    b0 = np.where(X[:, 0] == 0, 0.5, ((X[:, 0] < 0) == (y == 1)).astype(float))
    rng = np.random.default_rng(seed); cid = np.array([clips.index(c) for c in g]); diffs = []
    for _ in range(2000):
        pick = rng.choice(len(clips), len(clips), replace=True)
        idx = np.concatenate([np.flatnonzero((cid == k) & H) for k in pick])
        if len(idx):
            diffs.append(am[idx].mean() - b0[idx].mean())
    full = LogisticRegression(fit_intercept=False, C=1.0).fit(Xs, y, sample_weight=w)
    return {"n_hard": int(H.sum()), "acc_model": round(float(am[H].mean()), 3), "acc_B0": round(float(b0[H].mean()), 3),
            "diff_CI95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
            "weights_std": {k: round(float(v), 3) for k, v in zip(FEAT, full.coef_[0])}}


def top1(rows):
    pts = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r["repeat"]:
            continue
        s = {"A": 1.0, "B": 0.0, "=": 0.5}[r["v"]]
        pts[r["sid"]][r["A"]] += s; pts[r["sid"]][r["B"]] += 1 - s
    return {sid: max(d, key=lambda k: (d[k], -k)) for sid, d in pts.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    R = load_all()
    res = {"raters": list(R), "n_answers": {r: len(v) for r, v in R.items()}}
    res["per_rater"] = {r: evaluate(v) for r, v in R.items()}
    pooled = [dict(x, sid=x["sid"]) for v in R.values() for x in v]
    res["pooled"] = evaluate(pooled)
    # 재검사
    rt = {}
    for r, v in R.items():
        first = {x["pid"]: x["v"] for x in v if not x["repeat"]}
        ag = [first[x["repeat_of"]] == {"A": "B", "B": "A", "=": "="}[x["v"]] for x in v if x["repeat"] and x["repeat_of"] in first]
        rt[r] = [round(float(np.mean(ag)), 3), len(ag)] if ag else None
    res["retest"] = rt
    # 평가자 간
    pids = sorted(set.intersection(*[{x["pid"] for x in v if not x["repeat"]} for v in R.values()]))
    ans = {r: {x["pid"]: x["v"] for x in v} for r, v in R.items()}
    res["n_common_pairs"] = len(pids)
    res["cohen_pairs"] = {f"{a}-{b}": round(cohen([ans[a][p] for p in pids], [ans[b][p] for p in pids], ["A", "B", "="]), 3) for a, b in itertools.combinations(R, 2)}
    res["cohen_mean"] = round(float(np.mean(list(res["cohen_pairs"].values()))), 3)
    res["fleiss"] = round(fleiss([[ans[r][p] for r in R] for p in pids], ["A", "B", "="]), 3)
    T = {r: top1(v) for r, v in R.items()}
    sids = sorted(set.intersection(*[set(t) for t in T.values()]))
    pair_ag = [np.mean([T[a][s] == T[b][s] for s in sids]) for a, b in itertools.combinations(R, 2)]
    res["top1_pairwise_agreement"] = round(float(np.mean(pair_ag)), 3)
    maj = {}
    for s in sids:
        c = Counter(T[r][s] for r in R); top, k = c.most_common(1)[0]
        g = KEY["sets"][s]["groups"][top]
        maj[KEY["sets"][s]["clip"]] = {"top": "+".join(g["cands"]), "votes": k}
    res["top1_majority_by_clip"] = maj
    # 출처별 승률(합동)
    wins = defaultdict(lambda: [0.0, 0])
    for x in pooled:
        if x["repeat"]:
            continue
        _, ca = cand_feat(x["sid"], x["A"]); _, cb = cand_feat(x["sid"], x["B"])
        fa = FAM[ca[0]] + ("·고정" if ca[0].endswith("h") else ""); fb = FAM[cb[0]] + ("·고정" if cb[0].endswith("h") else "")
        s = {"A": 1.0, "B": 0.0, "=": 0.5}[x["v"]]
        wins[fa][0] += s; wins[fa][1] += 1; wins[fb][0] += 1 - s; wins[fb][1] += 1
    res["win_rate_pooled"] = {k: [round(v[0] / v[1], 3), v[1]] for k, v in sorted(wins.items(), key=lambda kv: -kv[1][0] / kv[1][1])}
    p = res["pooled"]
    res["prereg_verdict_ml2"] = "ML ② 의미 있음" if p["acc_model"] > p["acc_B0"] and p["diff_CI95"][0] > 0 else "ML ② 주장 안 함"
    st = all(v and v[0] >= 0.7 for v in rt.values()) and res["cohen_mean"] >= 0.4 and res["top1_pairwise_agreement"] >= 0.7
    res["stable_for_playback"] = {"retest>=0.7_all": all(v and v[0] >= 0.7 for v in rt.values()), "kappa>=0.4": res["cohen_mean"] >= 0.4,
                                  "top1>=0.7": res["top1_pairwise_agreement"] >= 0.7, "all": st}
    (ROOT / "checks/naturalness/multi_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
