"""팀원 시험 세트에서 최신 웹플레이어의 루미 2.0(colab/lumi20 = 엔진 1.2.2)의 정지 패턴 판정을 프레임 단독으로 (2026-12-08).
2.0 의 패턴 판정 = G(GridPatternJudge, cpd 1–10, 정지 면적 기준 AREA_MIN) — engine.py 와 같은 생성 인자.
raw = 캐시 이미지 그대로(1.1 재현 시험과 같은 조건) · crop = 가장자리 단색 띠 제거.
    python scripts/eval_team_testset_v20.py ZIP CSV LUMI20_DIR      # LUMI20_DIR = .../웹플레이어/colab/lumi20
"""
from __future__ import annotations

import csv
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checks" / "team_testset"


def main(zp, cp, lumi20):
    sys.path.insert(0, str(Path(lumi20)))
    import engine as E
    from lumi_judge.grid_flash import luminance_cd
    from lumi_judge.grid_pattern import GridPatternJudge
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_team_testset import crop_bars
    cache = {}

    def judge(fr):
        h, w = fr.shape[:2]
        if w > 640:                                                             # 엔진의 분석 폭 ≤ 640
            fr = cv2.resize(fr, (640, max(2, int(round(h * 640 / w)))), interpolation=cv2.INTER_AREA); h, w = fr.shape[:2]
        if (h, w) not in cache:
            if len(cache) >= 12:                                                # 띠 제거로 크기가 제각각 → 판정기를 다 들고 있으면 GPU 메모리 부족(12-08 OOM)
                cache.clear(); torch.cuda.empty_cache()
            cache[(h, w)] = GridPatternJudge(h, w, cpd_lo=E.DETECTION_MIN_CYCLES_PER_DEGREE)
        b = cache[(h, w)].frame(luminance_cd(torch.from_numpy(np.ascontiguousarray(fr))[None].cuda())[0])
        return {"st": bool(b["is_pat"]), "area": float(b["area"])}

    rows = [r for r in csv.DictReader(open(cp, encoding="utf-8-sig")) if r["aug_type"] == "orig" and r["split"] == "test"]
    out = OUT / "frames_v20.jsonl"
    done = {json.loads(l)["path"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    z = zipfile.ZipFile(zp); f = open(out, "a", encoding="utf-8"); t0 = time.time(); n = 0
    with torch.inference_mode():
        for r in rows:
            p = r["cache_rel_path"]
            if p in done:
                continue
            im = cv2.imdecode(np.frombuffer(z.read(p), np.uint8), cv2.IMREAD_COLOR)
            rec = {"path": p, "label": int(r["label"])}
            try:
                rec["raw"] = judge(im); rec["crop"] = judge(crop_bars(im)[0])
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:300]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
            if n % 5000 == 0:
                f.flush(); el = time.time() - t0
                print(f"{len(done) + n}/{len(rows)}  {n / el:.1f} 장/초", flush=True)
    f.close(); print("끝", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:4])
