"""패턴 민감도 개선 — 4 조합 비교 (cpd 하한 1 vs 없음(BT.1702) × 가장자리 씨앗 '판단 불가' 끔/켬).

    python scripts/eval_pattern_configs.py

세트
  ① 정지 적합성 21(pattern_conformance.cases) · ② 움직임 적합성 16(pattern_motion_conformance.CASES, 채점분) — 규격 정답, 반드시 유지
  ③ 사람 라벨 131(4 명 중 3 명 일치, checks/labels) — ⚠️ 이 세트로 진단했으므로 독립 검증 아님(참고)
  ④ 일상 영상 오탐: South '안전'(사람 아닌 PSPal 라벨) 무작위 300 (시드 20261130) — 패턴 판정 비율
판정 = judge_pattern_motion 의 p1 ∨ p2 (긴 영상은 20 초 조각 합집합). 결과 checks/judge/pattern_configs.md · .json
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from lumi_judge.cpu_limit import limit_cpu  # noqa: E402
limit_cpu()
import lumi_judge.grid_pattern as GP  # noqa: E402
from lumi_judge.grid_motion import judge_pattern_motion  # noqa: E402
from lumi_judge.grid_flash import luminance_cd  # noqa: E402
from bench_run import decode, chunks  # noqa: E402
import pattern_conformance as PC  # noqa: E402
import pattern_motion_conformance as PM  # noqa: E402

CONFIGS = {"A_old": (1.0, False), "A_edge": (1.0, True), "C_noedge": (0.15, False), "C_edge": (0.15, True)}


def judge_clip(x, fps, lo):
    hit = False
    for a, b in chunks(len(x), fps):
        seg = x[a:b]
        G = GP.GridPatternJudge(seg.shape[1], seg.shape[2], cpd_lo=lo)
        g = judge_pattern_motion(seg, fps, G=G)
        hit |= bool(g["p1"] or g["p2"])
        torch.cuda.empty_cache()
        if hit:
            break
    return hit


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    key = json.loads((ROOT / "data/label_viewer/key.json").read_text(encoding="utf-8"))["key"]
    import glob
    raw = [json.load(open(f, encoding="utf-8")) for f in glob.glob(str(ROOT / "data/responses/pattern_labels/*.json"))]
    truth = {}
    for l in key:
        c = Counter(d["labels"].get(l, {}).get("overall") for d in raw); top, k = c.most_common(1)[0]
        if top in ("위험", "안전") and k >= 3:
            truth[l] = top
    idx = {r["id"]: r for r in json.loads((ROOT / "data/hazard_library/index.json").read_text(encoding="utf-8"))}
    s = ROOT / "data/real/south2021"
    lab = [r for r in csv.DictReader(open(s / "social-media-study.csv", encoding="utf-8", errors="ignore")) if r["dangerous"] != "dangerous"]
    files = {p.stem: p for p in (s / "social-media-study-gifs").iterdir()}
    safe = [files[r["label"]] for r in random.Random(20261130).sample(lab, 400) if r["label"] in files][:300]
    cache = {}
    def dec(p):
        if p not in cache:
            x, fps = decode(p)
            if len(x) < 2:
                return None, None
            cache[p] = (x, fps) if len(cache) < 60 else (x, fps)
        return cache[p]
    res = {}
    for name, (lo, edge) in CONFIGS.items():
        GP.EDGE_SEEDS_UNJUDGEABLE = edge
        r = {}
        G = GP.GridPatternJudge(PC.H, PC.W, cpd_lo=lo)
        ok = 0
        for cname, t, kw in PC.cases():
            L, ar = PC.stripes(**kw); t = PC.truth_of(kw, ar)
            lum = luminance_cd(torch.from_numpy(PC.to_u8(L)[None]).cuda())[0]
            ok += G.frame(lum)["is_pat"] == t
        r["static_conf"] = f"{ok}/{len(PC.cases())}"
        G = GP.GridPatternJudge(PM.H, PM.W, cpd_lo=lo)
        S = [c for c in PM.CASES if c[2]]; ok = 0
        for cname, t, sc, kw in S:
            x, _ = PM.clip(**kw); g = judge_pattern_motion(x, PM.FPS, G=G); ok += bool(g["p1"] or g["p2"]) == t
        r["motion_conf"] = f"{ok}/{len(S)}"
        tp = fn = tn = fp = 0
        for l, tv in truth.items():
            x, fps = decode(ROOT / "data/hazard_library" / idx[key[l]["id"]]["file"])
            h = judge_clip(x, fps, lo)
            tp += h and tv == "위험"; fn += (not h) and tv == "위험"; tn += (not h) and tv == "안전"; fp += h and tv == "안전"
        r["labels"] = {"TP": tp, "FN": fn, "TN": tn, "FP": fp, "sens": round(tp / max(1, tp + fn), 3), "spec": round(tn / max(1, tn + fp), 3),
                       "acc": round((tp + tn) / max(1, len(truth)), 3)}
        n = hits = 0
        for p in safe:
            try:
                x, fps = decode(p)
            except ValueError:                                                  # 프레임 2 장 미만 GIF 등 — 판정 대상 아님
                continue
            if len(x) < 2:
                continue
            n += 1; hits += judge_clip(x, fps, lo)
        r["safe_fp"] = f"{hits}/{n}"
        res[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    GP.EDGE_SEEDS_UNJUDGEABLE = True
    (ROOT / "checks/judge/pattern_configs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
