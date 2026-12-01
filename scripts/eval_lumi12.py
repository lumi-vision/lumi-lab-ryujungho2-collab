"""루미 1.2 최종본 확인 — 플레이어 실행기 그대로(b2_video.py ... 1.2 verify)로 영상 세트를 돌려 부분 감광을 검사.

    python scripts/eval_lumi12.py --player <웹플레이어 사본 폴더>

세트: big1 합성 7 종(정답 = 생성 빛 층 layers.npz) + Kaya 실제 위험 18(정답 영역 없음).
지표(영상 재생 없음, 숫자·정지 프레임만)
  통과·감광률 · 프레임 수 일치 · 감광된 프레임 비율 · 감광 프레임에서 그림 영역 중 어두워진 비율(중앙)
  위험 구간 밖 감광: 감광된 프레임 중 판정 구간(±0.5 초) 밖 비율
  색 보존: 적색 구간 밖 감광 픽셀의 채널별 남은 빛 B/G/R(같으면 색 유지)
  합성만: 정밀 = 감광 픽셀 중 정답 위험 자리 · 재현 = 정답 위험 픽셀 중 감광된 비율(위험 프레임)
출력: data/lumi12_eval/<id>/(결과 영상·JSON) · data/lumi12_eval/stills/<id>.png(원본|결과|바뀐 곳) · checks/lumi12/eval.md·json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "lumi12_eval"
KINDS = {"lum_flash": "000", "red_flash": "000", "lum_ext": "000", "red_ext": "000", "scene": "000", "intersection": "000", "pattern": "003"}
FF = ROOT / ".venv/Lib/site-packages/static_ffmpeg/bin/win32"


def frames(p):
    with av.open(str(p)) as c:
        return [f.to_ndarray(format="bgr24") for f in c.decode(video=0)]


def lin(a):
    a = a.astype(np.float32) / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def items():
    for k, n in KINDS.items():
        yield f"big1_{k}", ROOT / f"data/benchmark/big1/val_{k}_hazard_{n}.mp4", ROOT / f"data/hazard7/big1/val/val_{k}_hazard_{n}.layers.npz"
    idx = json.loads((ROOT / "data/hazard_library/index.json").read_text(encoding="utf-8"))
    flashy = {"휘도 플래시", "적색 플래시", "휘도 연장", "적색 연장", "교집합", "빠른 장면 전환"}
    for r in idx:
        if r["origin"] == "Kaya 2025" and (set(r["G"]) | set(r["v1"] or [])) & flashy:
            yield r["id"], ROOT / "data/hazard_library" / r["file"], None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--player", required=True); ap.add_argument("--only", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    only = set(filter(None, a.only.split(",")))
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", LUMI12_DEBUG="1", PATH=str(FF) + os.pathsep + os.environ["PATH"])
    rows = []
    for cid, src, layers in items():
        if only and cid not in only:
            continue
        d = OUT / cid; d.mkdir(parents=True, exist_ok=True)
        res_p = d / "result.json"
        if not res_p.exists():
            t0 = time.time()
            p = subprocess.run([sys.executable, str(Path(a.player) / "colab/b2_video.py"), str(src), str(d / "result.mp4"), "1.2", "verify"],
                               capture_output=True, text=True, encoding="utf-8", env=env, cwd=a.player)
            try:
                out = json.loads(p.stdout)
            except ValueError:
                out = {"error": (p.stdout or "")[-300:] + (p.stderr or "")[-500:]}
            out["sec"] = round(time.time() - t0, 1)
            for ln in (p.stderr or "").splitlines():
                if ln.startswith("LUMI12_REG "):
                    out["regularize"] = json.loads(ln[len("LUMI12_REG "):])
            res_p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        out = json.loads(res_p.read_text(encoding="utf-8"))
        row = {"id": cid, "sec": out.get("sec"), "regularize": out.get("regularize"), "kind": out.get("kind"), "error": out.get("error"),
               "strengths": [v["reduction_percent"] for v in out.get("verified_strengths") or []],
               "segments": [(round(s["start"], 2), round(s["end"], 2), s["risk"]) for s in out.get("danger_segments") or []]}
        if out.get("kind") == "video":
            X = frames(src); Y = frames(d / "result.mp4")
            row["frames_src"], row["frames_out"] = len(X), len(Y)
            fps = len(X) / max(1e-6, float(av.open(str(src)).streams.video[0].duration * av.open(str(src)).streams.video[0].time_base)) if False else None
            with av.open(str(src)) as c:
                fps = float(c.streams.video[0].average_rate)
            n = min(len(X), len(Y))
            seg = np.zeros(n, bool); red = np.zeros(n, bool)
            for s0, s1, rk in row["segments"]:
                a0, a1 = max(0, int((s0 - .5) * fps)), min(n, int(np.ceil((s1 + .5) * fps)))
                seg[a0:a1] = True
                if "적색" in rk or "교집합" in rk:
                    red[max(0, int(s0 * fps)):min(n, int(np.ceil(s1 * fps)))] = True
            area, frac, cols = np.zeros(n), np.zeros(n), []
            G = None
            if layers is not None:
                L = np.load(layers)
                G = ((L["A"].astype(np.float32) < 0.98).any(-1) | (L["B"].astype(np.float32) > 0.02).any(-1))
                foot = G.any(0)
                tp = fp = gt_hit = gt_all = 0
            for t in range(n):
                x, y = X[t], Y[t]
                dm = (np.abs(x.astype(np.int16) - y.astype(np.int16)).max(-1) > 12)
                pic = x.max(-1) > 16
                area[t] = dm.mean(); frac[t] = dm[pic].mean() if pic.any() else 0
                if dm.mean() > 0.01 and not red[t]:
                    cols.append(lin(y[dm]).mean(0) / np.maximum(lin(x[dm]).mean(0), 1e-6))
                if G is not None and t < len(G):
                    h, w = dm.shape
                    g = cv2.resize(G[t].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    f = cv2.resize(foot.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    tp += (dm & f).sum(); fp += (dm & ~f).sum()
                    if g.any() and seg[t]:
                        gt_hit += (dm & g).sum(); gt_all += g.sum()
            dimmed = area > 0.01
            row.update(dimmed_frames_pct=round(100 * dimmed.mean(), 1),
                       picture_dimmed_median_pct=round(100 * float(np.median(frac[dimmed])), 1) if dimmed.any() else 0.0,
                       dimmed_outside_segments_pct=round(100 * float((dimmed & ~seg).sum() / max(1, dimmed.sum())), 1),
                       color_BGR=[round(float(v), 3) for v in np.median(np.array(cols), 0)] if cols else None)
            if G is not None:
                row.update(precision_pct=round(100 * tp / max(1, tp + fp), 1), recall_pct=round(100 * gt_hit / max(1, gt_all), 1))
            cand = np.flatnonzero(dimmed & (frac > 0.1) & (frac < 0.7))
            t = int(cand[len(cand) // 2]) if len(cand) else int(np.argmax(area))
            dd = (np.abs(X[t].astype(np.int16) - Y[t].astype(np.int16)).max(-1) > 12).astype(np.uint8) * 255
            im = np.concatenate([X[t], Y[t], cv2.cvtColor(dd, cv2.COLOR_GRAY2BGR)], 1)
            h = 240; im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
            cv2.putText(im, f"{cid} t={t / fps:.1f}s  {row['strengths'][:1]}%  picture {100 * frac[t]:.0f}%", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (5, 183, 242), 2)
            (OUT / "stills" / f"{cid}.png").write_bytes(cv2.imencode(".png", im)[1].tobytes())
            del X, Y
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False)[:400], flush=True)
    od = ROOT / "checks" / "lumi12"; od.mkdir(parents=True, exist_ok=True)
    (od / "eval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", len(rows))


if __name__ == "__main__":
    main()
