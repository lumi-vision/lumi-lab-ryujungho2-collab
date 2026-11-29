"""감광이 새 깜빡임을 만드는가 — kaya_16(U 마스크로 감광하면 v1 깜빡임이 생김) 진단.

    python scripts/diag_dim_flicker.py [--id kaya_16]

① 마스크 토글: 픽셀마다 |마스크(t) − 마스크(t−1)| > 0.5 인 횟수의 1 초 창 최대값 → 6 번 이상(= 3 회 깜빡임)인 픽셀 면적
② 감광 결과(s = 0.06)에 v1 을 돌려 '휘도 플래시' 프레임 · 그 순간 마스크가 바뀐 픽셀 면적 vs 원본에서 전이한 픽셀 면적
③ 반사실: 마스크를 시간으로 고정(±0.5 초 최대값 유지 = 토글 제거)해서 다시 감광 → G·v1 재판정
출력: checks/dimming/diag_flicker_<id>.md (숫자만, 영상·프레임 없음)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from dim_kaya import masks, decode, LIB, dim_u8, judge_pair, passes, FLASHY  # noqa: E402
import lumi_judge as J  # noqa: E402
from dim_compare import CFG_V1  # noqa: E402


def toggle_area(M8, fps):
    m = M8.astype(np.float32) / 255.0
    tg = np.abs(np.diff(m, axis=0)) > 0.5
    tg = np.concatenate([np.zeros_like(tg[:1]), tg]).astype(np.int16)
    w = max(1, int(round(fps)))
    cs = np.concatenate([np.zeros_like(tg[:1]), np.cumsum(tg, 0)])
    best = 0.0
    for t in range(0, max(1, len(m) - w + 1), max(1, w // 4)):
        best = max(best, float(((cs[min(len(m), t + w)] - cs[t]) >= 6).mean()))
    return best, float(tg.mean())


def hold(M8, fps, sec=0.5):
    """시간 고정: 각 프레임 마스크 = ±sec 안의 최대값(토글 제거)."""
    k = max(1, int(round(sec * fps)))
    T = len(M8); out = np.empty_like(M8)
    for t in range(T):
        out[t] = M8[max(0, t - k):min(T, t + k + 1)].max(0)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--id", default="kaya_16")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    x, fps = decode(next(LIB.glob(f"*/{a.id}.*")))
    V, S, GM, GR = masks(x, fps)
    H = np.maximum(GM, np.where(S[:, None, None], V, 0).astype(np.uint8))
    U = np.maximum(V, H)
    res = {"id": a.id, "fps": round(fps, 2), "frames": len(x)}
    for name, M8 in (("v1", V), ("H", H), ("U", U)):
        ta, tm = toggle_area(M8, fps)
        res[f"{name}_toggle6_area_pct"] = round(100 * ta, 2); res[f"{name}_toggle_rate"] = round(100 * tm, 3)
    s = 0.06
    for name, M8, R8 in (("U", U, GR), ("H", H, GR), ("v1", V, np.zeros_like(V))):
        y = dim_u8(x, M8, R8, s)
        r = J.analyze_frames(list(y), fps, device="cuda", mask_config=CFG_V1, collect_masks=False)
        fl = np.asarray(r.frame_masks.get("휘도 플래시", np.zeros(len(y), bool)), bool)[: len(y)]
        m = M8.astype(np.float32) / 255.0
        dm = np.r_[0, (np.abs(np.diff(m, axis=0)) > 0.3).reshape(len(m) - 1, -1).mean(1)]
        lx = J  # noqa
        res[f"{name}_s006_v1_labels"] = sorted(r.active_labels)
        res[f"{name}_s006_flash_frames"] = int(fl.sum())
        res[f"{name}_mask_change_area_at_flash_pct"] = round(100 * float(dm[fl].mean()), 2) if fl.any() else None
        res[f"{name}_mask_change_area_else_pct"] = round(100 * float(dm[~fl].mean()), 2)
        torch.cuda.empty_cache()
        Mh = hold(M8, fps); Rh = hold(R8, fps) if R8.any() else R8
        yh = dim_u8(x, Mh, Rh, s); g, v = judge_pair(yh, fps)
        res[f"{name}_held_s006"] = {"G": g, "v1": v, "passed": passes(g, v)}
        print(name, json.dumps({k: v for k, v in res.items() if k.startswith(name)}, ensure_ascii=False), flush=True)
    out = ROOT / "checks" / "dimming" / f"diag_flicker_{a.id}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
