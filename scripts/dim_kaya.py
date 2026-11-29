"""감광 비교 2 단계 — Kaya 실제 위험 영상에서 v1 마스크 vs H(G2 + 장면 전환 구간만 v1) 마스크.

    python scripts/dim_kaya.py [--only kaya_1,kaya_9]

대상: Kaya 22 중 G 또는 v1 이 깜빡임 계열(휘도·적색·연장·교집합·장면 전환)을 낸 18 개.
안전 관문(구현 선택, 이유: v1 의 '정지 패턴' 은 사람 라벨로 판가름 전인 논쟁 영역이라 관문에서 제외):
  감광 결과에서 **G 라벨 없음** 그리고 **v1 깜빡임 계열 라벨 없음**. v1 패턴 라벨은 감광 후에도 따로 기록.
세기: 선형광 배율 사다리(약 → 강) 12 단계를 이분 탐색(단조 가정) — 가장 약한 통과값.
긴 영상: 마스크는 20 초 조각(겹침 없음)마다 만들고 이어 붙임 · 재판정은 bench_run.run_judge(20 초 조각, 5 초 겹침, 분류 모음과 같은 조건).
지표(정답 영역 없음): 통과 · s · 감광 면적 % · 빛 손실 % · 마스크 시간 흔들림 · 감광 후 v1 패턴 라벨.
출력: data/dimming_kaya/results.jsonl(재개 가능) · 정지 프레임 data/dimming_kaya/stills(로컬 전용 — Kaya 재배포 금지) → checks/dimming/stage2_kaya.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from lumi_judge.cpu_limit import limit_cpu  # noqa: E402
limit_cpu()
import cv2  # noqa: E402
from bench_run import decode, run_judge  # noqa: E402
import lumi_judge as J  # noqa: E402
from dim_compare import mask_g2, dim, lin, up, CFG_V1  # noqa: E402

LIB = ROOT / "data" / "hazard_library"
OUT = ROOT / "data" / "dimming_kaya"
LADDER = [0.85, 0.7, 0.6, 0.5, 0.42, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.06]
FLASHY = {"휘도 플래시", "적색 플래시", "휘도 연장", "적색 연장", "교집합", "빠른 장면 전환"}
PAT = {"정적 공간 패턴", "변화 공간 패턴"}
CHUNK_S = 20.0


def chunk_bounds(T, fps):
    n = int(round(CHUNK_S * fps))
    return [(a, min(T, a + n)) for a in range(0, T, n)]


def masks(x, fps):
    """조각마다 v1 마스크·장면 전환 프레임, G2 마스크(휘도·적색) → uint8 배열."""
    T, h, w = x.shape[:3]
    V = np.zeros((T, h, w), np.uint8); S = np.zeros(T, bool)
    GM = np.zeros((T, h, w), np.uint8); GR = np.zeros((T, h, w), np.uint8)
    for a, b in chunk_bounds(T, fps):
        seg = x[a:b]
        r = J.analyze_frames(list(seg), fps, device="cuda", mask_config=CFG_V1, collect_masks=True)
        if r.weight_masks_u8 is not None:
            for t in range(b - a):
                V[a + t] = (up(r.weight_masks_u8[t] / 255.0, h, w) * 255).round().astype(np.uint8)
        if "빠른 장면 전환" in r.frame_masks:
            S[a:b] = np.asarray(r.frame_masks["빠른 장면 전환"], bool)[: b - a]
        del r; torch.cuda.empty_cache()
        M, R, _ = mask_g2(seg, fps)
        GM[a:b] = (M * 255).round().astype(np.uint8); GR[a:b] = (R * 255).round().astype(np.uint8)
        del M, R; torch.cuda.empty_cache()
    return V, S, GM, GR


def judge_pair(y, fps):
    g, _, _ = run_judge("G", y, fps)
    v, _, _ = run_judge("v1", y, fps)
    return g, v


def passes(g, v):
    return not g and not (set(v) & FLASHY)


def dim_u8(x, M8, R8, s):
    return dim(x, M8.astype(np.float32) / 255.0, R8.astype(np.float32) / 255.0, s)


def search(x, fps, M8, R8):
    """가장 약한 통과 세기 — 이분 탐색. 반환 (s, y, g, v, tries)."""
    tries = []
    y = dim_u8(x, M8, R8, LADDER[-1]); g, v = judge_pair(y, fps); tries.append((LADDER[-1], g, v))
    if not passes(g, v):
        return None, None, g, v, tries
    lo, hi, best = 0, len(LADDER) - 1, (LADDER[-1], y, g, v)
    while lo < hi:
        mid = (lo + hi) // 2
        y = dim_u8(x, M8, R8, LADDER[mid]); g, v = judge_pair(y, fps); tries.append((LADDER[mid], g, v))
        if passes(g, v):
            best, hi = (LADDER[mid], y, g, v), mid
        else:
            lo = mid + 1
    return best[0], best[1], best[2], best[3], tries


def metrics(x, y, M8, R8):
    dimmed = np.abs(y.astype(np.int16) - x.astype(np.int16)).max(-1) > 2
    lx, ly = lin(x).mean(), lin(y).mean()
    m = np.maximum(M8, R8).astype(np.float32) / 255.0
    return {"dim_area_pct": round(100 * float(dimmed.mean()), 2), "light_loss_pct": round(100 * float(1 - ly / max(lx, 1e-9)), 2),
            "mask_jitter": round(float(np.abs(np.diff(m, axis=0)).mean()) * 100, 3)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--variants", default="v1,H")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    only = set(filter(None, a.only.split(",")))
    idx = [r for r in json.loads((LIB / "index.json").read_text(encoding="utf-8")) if r["origin"] == "Kaya 2025"]
    idx = [r for r in idx if (set(r["G"]) | set(r["v1"] or [])) & FLASHY and (not only or r["id"] in only)]
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    vs = a.variants.split(",")
    cache = OUT / ("results.jsonl" if vs == ["v1", "H"] else f"results_{'_'.join(vs)}.jsonl")
    done = {json.loads(l)["id"] for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()} if cache.exists() else set()
    with cache.open("a", encoding="utf-8") as f:
        for r in idx:
            if r["id"] in done:
                continue
            t0 = time.time()
            x, fps = decode(LIB / r["file"])
            V, S, GM, GR = masks(x, fps)
            H = np.maximum(GM, np.where(S[:, None, None], V, 0).astype(np.uint8))
            row = {"id": r["id"], "fps": round(fps, 2), "frames": len(x), "G_before": r["G"], "v1_before": r["v1"],
                   "scene_frames": int(S.sum())}
            panels = []
            tmax = int(np.argmax(np.maximum(V, H).reshape(len(x), -1).mean(1)))
            panels.append(("orig", x[tmax]))
            allv = {"v1": (V, np.zeros_like(V)), "H": (H, GR), "U": (np.maximum(V, H), GR)}   # U = v1 ∪ H (교차 관문용 합집합)
            if any(k.endswith("h") for k in vs):                                   # 시간 고정(±0.5 초 최대값) — 마스크 켜짐·꺼짐 순간이 새 깜빡임을 만드는 것 방지(diag_flicker_kaya_16)
                from diag_dim_flicker import hold
                Uu = np.maximum(V, H)
                allv["Hh"] = (hold(H, fps), hold(GR, fps) if GR.any() else GR)
                allv["Uh"] = (hold(Uu, fps), hold(GR, fps) if GR.any() else GR)
            for name, (M8, R8) in {k: allv[k] for k in vs}.items():
                if not (M8.any() or R8.any()):
                    row[name] = {"passed": False, "note": "마스크 없음"}; continue
                s, y, g, v, tries = search(x, fps, M8, R8)
                rec = {"passed": s is not None, "s": s, "mask_area_pct": round(100 * float((np.maximum(M8, R8) > 12).mean()), 2),
                       "tries": [[t, gg, vv] for t, gg, vv in tries], "G_after": g, "v1_after": v,
                       "v1_pattern_after": sorted(set(v) & PAT)}
                if s is not None:
                    rec.update(metrics(x, y, M8, R8)); panels.append((f"{name} s={s}", y[tmax]))
                row[name] = rec
                del y; torch.cuda.empty_cache()
            row["sec"] = round(time.time() - t0, 1)
            im = np.concatenate([cv2.putText(cv2.resize(fr, (384, 216)).copy(), t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (5, 183, 242), 2) for t, fr in panels], 1)
            cv2.imwrite(str(OUT / "stills" / f"{r['id']}{'' if vs == ['v1', 'H'] else '_' + '_'.join(vs)}.png"), im)
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            print(f"  {r['id']} {row['sec']}s " + " ".join(f"{k}={row[k].get('s')}/{row[k].get('dim_area_pct')}" for k in vs), flush=True)
            del x, V, GM, GR, H; torch.cuda.empty_cache()
    print("done")


if __name__ == "__main__":
    main()
