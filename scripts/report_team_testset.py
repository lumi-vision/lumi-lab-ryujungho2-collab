"""eval_team_testset.py 결과 → checks/team_testset/result.md (팀원 1.1 숫자와 같은 혼동행렬 형식).
    python scripts/report_team_testset.py [CSV]
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "checks" / "team_testset"
T11 = {"TN": 50363, "FP": 313, "FN": 471, "TP": 832}   # 팀원 보고(1.1, 시험 세트)


def cm(rs, k):
    c = {"TN": 0, "FP": 0, "FN": 0, "TP": 0}
    for r in rs:
        p = bool(r[k]); y = r["label"] == 1
        c[("T" if p == y else "F") + ("P" if p else "N")] += 1
    return c


def stats(c):
    P = c["TP"] + c["FN"]; N = c["TN"] + c["FP"]; n = P + N
    rec = c["TP"] / P if P else float("nan"); spec = c["TN"] / N if N else float("nan")
    prec = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": n, "pos": P, "acc": (c["TP"] + c["TN"]) / n if n else float("nan"), "TPR": rec, "TNR": spec, "prec": prec, "F1": f1,
            "bacc": (rec + spec) / 2}


def row(name, c):
    s = stats(c)
    return (f"| {name} | {c['TN']:,} | {c['FP']:,} ({1 - s['TNR']:.1%}) | {c['FN']:,} ({1 - s['TPR']:.1%}) | {c['TP']:,} ({s['TPR']:.1%}) "
            f"| {s['prec']:.3f} | {s['F1']:.3f} | {s['bacc']:.3f} |")


HDR = ["| 판정기 | TN | FP (안전 중 비율) | FN (위험 중 비율) | TP (재현율) | 정밀도 | F1 | 균형 정확도 |", "|---|---|---|---|---|---|---|---|"]


def block(title, rs, note=""):
    L = [f"### {title} — {len(rs):,} 장 (위험 {sum(r['label'] for r in rs):,})", ""]
    if note:
        L += [note, ""]
    L += HDR + [row("B2 (루미 1.0 정지 패턴, 프레임 단독)", cm(rs, "b2")), row("G (루미 1.2.x 패턴 판정, 프레임 단독)", cm(rs, "g")),
                row("B2 ∨ G (참고: 합집합)", cm([dict(r, u=r["b2"] or r["g"]) for r in rs], "u")),
                row("B2 ∧ G (참고: 교집합)", cm([dict(r, u=r["b2"] and r["g"]) for r in rs], "u"))]
    return L + [""]


def main():
    rs = [json.loads(l) for l in open(D / "frames.jsonl", encoding="utf-8")]
    err = [r for r in rs if "error" in r]; rs = [r for r in rs if "error" not in r]
    human = [r for r in rs if r["label_source"].startswith("human")]
    real = [r for r in rs if r["source"] != "ryu_synth"]
    L = ["# 팀원 시험 세트에서 정지 패턴 프레임 판정 비교 (2026-12-07)", "",
         "- 데이터: 팀원 `extracted_manifest_v2_1.csv` 의 `aug_type==orig` · `split==test` (ZIP `lumi_augmented_640x384_cache.zip` `frames/orig/`). 라벨 = `is_static_pattern`.",
         "- 판정기 코드: `deliver/lumi12` (루미 1.2.2 배포본) 그대로. 1.2.1·1.2.2 는 판정이 같고(블러는 보정 단계) 패턴 판정은 G 만 사용(`engine.py` `JP.SKIP_PATTERN`).",
         "- **프레임 한 장 단독 판정**: 시험 프레임은 영상당 약 20 장을 띄엄띄엄 뽑은 것(간격 중앙 7 프레임) → B2 의 정지 구간 필터·G 의 0.5 초 지속 조건은 적용 못 함. 둘 다 같은 조건.",
         "- 가장자리 검은 띠(레터박스)는 잘라내고 판정. 깜빡임·적색은 라벨·연속 프레임이 없어 이 세트로 평가 불가.",
         f"- 판정 {len(rs):,} 장, 오류 {len(err)} 장. 팀원 1.1 보고 합계 {sum(T11.values()):,} 장(시험 세트 52,079 와 100 장 차이 — 팀원 확인 필요).", "",
         "## 1. 전체 시험 세트", ""]
    L += HDR + [row("**팀원 1.1 (팀원 보고)**", T11)] + block("", rs)[4:]
    L += ["## 2. 나눠 본 결과", ""]
    L += block("사람 라벨만 (`label_source` 가 human_*)", human, "자동 합의 라벨(`agree_*`)의 출처가 확인되지 않아 따로 봄.")
    L += block("순수 실사만 (`ryu_synth` 제외)", real)
    L += block("ryu_synth 만", [r for r in rs if r["source"] == "ryu_synth"])
    by = defaultdict(list)
    for r in rs:
        by[r["source"]].append(r)
    L += ["## 3. 출처별 (100 장 이상)", "", "| 출처 | 장수 | 위험 | B2 TPR | B2 FPR | G TPR | G FPR |", "|---|---|---|---|---|---|---|"]
    for s, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        if len(v) < 100:
            continue
        a, b = stats(cm(v, "b2")), stats(cm(v, "g"))
        L.append(f"| {s} | {len(v):,} | {a['pos']:,} | {a['TPR']:.1%} | {1 - a['TNR']:.1%} | {b['TPR']:.1%} | {1 - b['TNR']:.1%} |")
    by = defaultdict(list)
    for r in rs:
        by[r["label_source"]].append(r)
    L += ["", "## 4. 라벨 출처별 판정기 '위험' 비율", "", "| label_source | 장수 | 라벨 | B2 위험 비율 | G 위험 비율 |", "|---|---|---|---|---|"]
    for s, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        L.append(f"| {s} | {len(v):,} | {v[0]['label']} | {sum(r['b2'] for r in v) / len(v):.1%} | {sum(r['g'] for r in v) / len(v):.1%} |")
    if len(sys.argv) > 1:                                                       # manifest 의 pattern_area 가 B2 값인지(라벨 출처 단서)
        man = {r["cache_rel_path"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")) if r["split"] == "test" and r["aug_type"] == "orig"}
        import numpy as np
        pa = np.array([float(man[r["path"]]["pattern_area"] or 0) for r in rs]); ba = np.array([r["b2_area"] for r in rs]); ga = np.array([r["g_area"] for r in rs])
        pp = np.array([float(man[r["path"]]["pattern_pairs"] or 0) for r in rs]); bp = np.array([r["b2_pairs"] for r in rs])
        L += ["", "## 5. 라벨 출처 단서 — manifest 의 `pattern_area`·`pattern_pairs` 와 우리가 잰 값의 상관", "",
              f"- pattern_area vs B2 면적: r = {np.corrcoef(pa, ba)[0, 1]:.3f} · vs G 면적: r = {np.corrcoef(pa, ga)[0, 1]:.3f}",
              f"- pattern_pairs vs B2 쌍: r = {np.corrcoef(pp, bp)[0, 1]:.3f}",
              "- 상관이 매우 높으면 manifest 값(과 자동 라벨)이 B2 계열 판정기에서 나왔을 가능성 → 자동 라벨 기준으로는 B2 가 유리."]
    (D / "result.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
