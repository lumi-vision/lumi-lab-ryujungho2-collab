"""감광 자연스러움 쌍 평가 분석 — 사전 등록 docs/PREREG_NATURALNESS_PAIRS_2026-11-30.md 그대로.

    python scripts/analyze_natural_pairs.py <평가 JSON> [...]

모델: P(A ≻ B) = σ(w·(f(A) − f(B))), L2 로지스틱(절편 없음, C = 1). 비슷함 = 양쪽 0.5 가중.
특징 f: 빛 손실 % · 감광 면적 % · 세기 s · 마스크 흔들림 · 시간 고정(Hh·Uh) · 출처(v1 계열 / G2 계열 / 합집합, 원-핫 — 기준 = v1 계열).
검증: 영상 단위 leave-one-clip-out, 동점 제외 정확도 · 기준선 B0(빛 손실 작은 쪽) · B1(감광 면적 작은 쪽) · 영상 단위 짝지은 부트스트랩 2000.
출력: checks/naturalness/pairs_<평가자>.md · .json (영상·프레임 없음)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
KEY = json.loads((ROOT / "data/natural_pairs/key.json").read_text(encoding="utf-8"))
FAM = {"v1": "v1", "H": "G2", "Hh": "G2", "G2": "G2", "U": "U", "Uh": "U"}
FEAT = ["light_loss", "dim_area", "s", "jitter", "held", "fam_G2", "fam_U"]


def cand_feat(sid, gi):
    g = KEY["sets"][sid]["groups"][gi]
    c = g["cands"][0]; m = g["meta"][c]
    fam = FAM[c]
    return np.array([m["light_loss_pct"], m["dim_area_pct"], m["s"], m.get("mask_jitter") or 0.0,
                     float(c.endswith("h")), float(fam == "G2"), float(fam == "U")], float), g["cands"]


def load(paths):
    rows = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        for pid, a in d["answers"].items():
            k = KEY["pairs"][pid]
            rows.append({"rater": d.get("rater") or Path(p).stem, "pid": pid, "sid": k["sid"], "A": k["A"], "B": k["B"],
                         "v": a["v"], "repeat": k["repeat"], "repeat_of": k.get("repeat_of")})
    return rows


def design(rows):
    X, y, w, g = [], [], [], []
    for r in rows:
        if r["repeat"]:
            continue
        fa, _ = cand_feat(r["sid"], r["A"]); fb, _ = cand_feat(r["sid"], r["B"])
        d = fa - fb
        if r["v"] == "=":
            X += [d, d]; y += [1, 0]; w += [0.5, 0.5]; g += [r["sid"]] * 2
        else:
            X.append(d); y.append(1 if r["v"] == "A" else 0); w.append(1.0); g.append(r["sid"])
    return np.array(X), np.array(y), np.array(w), np.array(g)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = load(sys.argv[1:])
    rater = "R1"                                                                    # 공개 저장소: 평가자 이름 대신 번호
    X, y, w, g = design(rows)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = X / sd                                                                     # 차이 특징은 평균 0 근처 — 척도만 맞춤
    hard = w == 1.0
    clips = sorted(set(g))
    pred = np.zeros(len(y))
    for c in clips:
        tr, te = g != c, g == c
        m = LogisticRegression(fit_intercept=False, C=1.0).fit(Xs[tr], y[tr], sample_weight=w[tr])
        pred[te] = m.predict_proba(Xs[te])[:, 1]
    acc_m = (pred > 0.5) == (y == 1)
    b0 = (X[:, 0] < 0) == (y == 1)                                                  # 빛 손실 작은 쪽(A 가 작으면 A)
    b1 = (X[:, 1] < 0) == (y == 1)
    tie0 = X[:, 0] == 0; tie1 = X[:, 1] == 0
    b0 = np.where(tie0, 0.5, b0.astype(float)); b1 = np.where(tie1, 0.5, b1.astype(float))
    H = hard
    res = {"rater": rater, "n_pairs": int(sum(not r["repeat"] for r in rows)), "n_ties": int(sum(r["v"] == "=" and not r["repeat"] for r in rows)),
           "acc_model": float(acc_m[H].mean()), "acc_B0_lightloss": float(b0[H].mean()), "acc_B1_area": float(b1[H].mean())}
    rng = np.random.default_rng(20261130)
    diffs = []
    cid = np.array([clips.index(c) for c in g])
    for _ in range(2000):
        pick = rng.choice(len(clips), len(clips), replace=True)
        idx = np.concatenate([np.flatnonzero((cid == k) & H) for k in pick])
        if len(idx):
            diffs.append(acc_m[idx].mean() - b0[idx].mean())
    res["diff_model_minus_B0_CI95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    full = LogisticRegression(fit_intercept=False, C=1.0).fit(Xs, y, sample_weight=w)
    res["weights_std"] = dict(zip(FEAT, map(float, full.coef_[0])))
    # 재검사
    first = {r["pid"]: r for r in rows if not r["repeat"]}
    agree = []
    for r in rows:
        if r["repeat"] and r["repeat_of"] in first:
            o = first[r["repeat_of"]]["v"]
            flip = {"A": "B", "B": "A", "=": "="}[r["v"]]
            agree.append(o == flip)
    res["retest_agreement"] = float(np.mean(agree)) if agree else None
    res["retest_n"] = len(agree)
    # 기술: 출처별 승률
    wins = defaultdict(lambda: [0.0, 0])
    for r in rows:
        if r["repeat"]:
            continue
        _, ca = cand_feat(r["sid"], r["A"]); _, cb = cand_feat(r["sid"], r["B"])
        fa, fb = FAM[ca[0]] + ("·고정" if ca[0].endswith("h") else ""), FAM[cb[0]] + ("·고정" if cb[0].endswith("h") else "")
        sa = {"A": 1.0, "B": 0.0, "=": 0.5}[r["v"]]
        wins[fa][0] += sa; wins[fa][1] += 1; wins[fb][0] += 1 - sa; wins[fb][1] += 1
    res["win_rate_by_source"] = {k: [round(v[0] / v[1], 3), v[1]] for k, v in wins.items()}
    ok = res["acc_model"] > res["acc_B0_lightloss"] and res["diff_model_minus_B0_CI95"][0] > 0
    res["prereg_verdict"] = "ML ② 의미 있음(모델 > 빛 손실 최소, 구간 > 0)" if ok else "ML ② 주장 안 함 — '빛 손실 최소' 규칙 유지(사전 등록 §4)"
    out = ROOT / "checks" / "naturalness"; out.mkdir(parents=True, exist_ok=True)
    (out / f"pairs_{rater}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
