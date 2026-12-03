"""분할 기여 검증 — 결과 표·판정 (사전 등록 §5 규칙 그대로).   python scripts/seg_ablation_report.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checks" / "seg_ablation"
ARMS, SEEDS = "ABC", (0, 1, 2)
NAME = {"A": "A 도형 덮기", "B": "B 도형+새기기", "C": "C 분할+새기기"}


def mcnemar(a, b):
    """a, b: 같은 항목의 '오경보' bool. 정확 검정(양측)."""
    x = int(np.sum(a & ~b)); y = int(np.sum(~a & b))
    p = binomtest(min(x, y), x + y, 0.5).pvalue if x + y else 1.0
    return x, y, float(p)


def main():
    R = {(a, s): json.loads((CK / f"run_{a}_{s}.json").read_text(encoding="utf-8")) for a in ARMS for s in SEEDS}
    L = ["# 분할(가림) 기여 검증 — 결과 (사전 등록 `docs/PREREG_SEG_ABLATION_2026-12-03.md`)", "",
         "> `scripts/seg_ablation_gen.py` · `seg_ablation_train.py` · 이 표 `seg_ablation_report.py`. RegNetY-400MF + 1/8 마스크 머리, 4 에폭, 시드 0·1·2. 값 = 시드 평균 (최소–최대).", ""]

    def ms(f):
        v = np.array(f); return f"{v.mean():.3f} ({v.min():.3f}–{v.max():.3f})"
    L += ["## 합성 시험 (시험 영상은 학습과 겹치지 않음) — 행 = 학습 방식, 열 = 시험 방식", ""]
    for met, ttl in [("auc", "AUC (양성 vs 근접 음성 + 깨끗한 음성)"), ("iou", "양성 마스크 IoU"), ("fpr@thr", "음성 오경보율 (자기 검증 민감도 95 % 문턱)"), ("sens@thr", "민감도 (같은 문턱)")]:
        L += [f"**{ttl}**", "", "| 학습 \\ 시험 | S-A | S-B | S-C |", "|---|---|---|---|"]
        for a in ARMS:
            L.append(f"| {NAME[a]} | " + " | ".join(ms([R[a, s][f"S-{t}"][met] for s in SEEDS]) for t in ARMS) + " |")
        L.append("")
    L += ["**가림 누출** (S-C 양성 중 사람·사물이 무늬를 가린 것: 가린 픽셀 중 '무늬'로 칠한 비율, 낮을수록 좋음)", "", "| 학습 | 누출 | 항목 수 |", "|---|---|---|"]
    for a in ARMS:
        L.append(f"| {NAME[a]} | {ms([R[a, s]['S-C']['leak'] for s in SEEDS])} | {R[a, 0]['S-C']['n_leak']} |")
    L.append("")
    # 실제
    L += ["## 실제 영상 (문턱 = 자기 방식 검증 민감도 95 %)", "", "| 학습 | 사람 라벨 안전 121 오경보 | 그중 질감 98 | South 안전 296 오경보 | 사람 라벨 위험 10 탐지 (기술만) |", "|---|---|---|---|---|"]
    for a in ARMS:
        c = lambda k: [R[a, s][k]["flag"] for s in SEEDS]
        L.append(f"| {NAME[a]} | {'/'.join(map(str, c('R-H 안전')))} | {'/'.join(map(str, c('R-H 질감')))} | {'/'.join(map(str, c('R-S 안전')))} | {'/'.join(map(str, c('R-H 위험')))} |")
    L += ["", "(값 = 시드 0/1/2)", ""]
    # 판정
    v = {}
    d_iou = [R["C", s]["S-C"]["iou"] - R["B", s]["S-C"]["iou"] for s in SEEDS]
    leak_ok = [R["C", s]["S-C"]["leak"] < R["B", s]["S-C"]["leak"] for s in SEEDS]
    v["H1"] = all(d >= 0.05 for d in d_iou) and all(leak_ok)
    d_auc = [R["B", s]["S-C"]["auc"] - R["A", s]["S-C"]["auc"] for s in SEEDS]
    v["H2"] = all(d >= 0.02 for d in d_auc)
    h3 = []
    for s in SEEDS:
        def fa(a):
            return np.array([o["flag"] for o in R[a, s]["real"] if o["truth"] == "안전"])
        h3.append(mcnemar(fa("C"), fa("A")))
    fa_rate = {a: np.mean([np.mean([o["flag"] for o in R[a, s]["real"] if o["truth"] == "안전"]) for s in SEEDS]) for a in ARMS}
    v["H3"] = fa_rate["C"] < fa_rate["A"] and all(p < 0.05 and x < y for x, y, p in h3)
    L += ["## 사전 등록 가설 판정 (§5)", "",
          f"- **H1 분할의 기여** (S-C 에서 IoU C − B ≥ 0.05 이고 누출 C < B, 세 시드 모두): IoU 차 {', '.join(f'{d:+.3f}' for d in d_iou)} · 누출 C<B {leak_ok} → **{'충족' if v['H1'] else '미충족 — 분할의 추가 기여를 보이지 못함'}**",
          f"- **H2 새기기의 기여** (S-C 에서 AUC B − A ≥ 0.02, 세 시드 모두): {', '.join(f'{d:+.3f}' for d in d_auc)} → **{'충족' if v['H2'] else '미충족'}**",
          f"- **H3 실제 오경보** (안전 417 개, C 가 A 보다 낮고 McNemar p < 0.05): 시드별 (C 만 오경보, A 만 오경보, p) = {h3} · 평균 오경보율 A {fa_rate['A']:.3f} / B {fa_rate['B']:.3f} / C {fa_rate['C']:.3f} → **{'충족' if v['H3'] else '미충족'}**", ""]
    (CK / "result.md").write_text("\n".join(L), encoding="utf-8")
    (CK / "verdict.json").write_text(json.dumps({"verdict": {k: bool(x) for k, x in v.items()}, "d_iou": d_iou, "d_auc": d_auc, "h3": h3, "fa_rate": {k: float(x) for k, x in fa_rate.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
