"""팀원 시험 세트에서 루미 1.1 엔진(웹플레이어 colab/lumi11/vdcoreps, 팀원 코드 그대로)을 프레임 단독으로 돌려
팀원 보고(TN 50,363 · FP 313 · FN 471 · TP 832)가 재현되는지 확인 (2026-12-08).
  설정 = lumi11_masks.load_engine 과 같음: ViewingConfig(profile="laptop", l_max 200), PSEConfig(),
         PartialMaskConfig(temporal_window_sec=0.16, temporal_fade_sec=0.20, pattern_contrast_criterion="itur")
  프레임마다 detector.reset() 후 inspect_frame_with_motion → is_static(라벨 = 정지 패턴)·is_dynamic·면적·쌍·cpd
  두 가지 입력: raw = 캐시 이미지 그대로(640×384, 회색 레터박스 포함) · crop = 가장자리 단색 띠 제거(eval_team_testset.crop_bars)
  지속 시간 필터(filter_static_pattern_runs)는 프레임 단독이라 적용 안 됨 — 팀원이 프레임 단위로 쟀다면 같은 조건.
    python scripts/eval_team_testset_v11.py ZIP CSV LUMI11_DIR [raw|crop] [cuda|cpu]   # LUMI11_DIR = .../웹플레이어/colab/lumi11
  crop 은 cuda 에서 1.1 STFT 의 scatter 인덱스 범위 오류(크기 640×365 등)가 나서 cpu 로 돌림(2026-12-08).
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
sys.path.insert(0, str(ROOT / "scripts"))
from eval_team_testset import crop_bars  # noqa: E402  (deliver/lumi12 를 sys.path 에 넣지만 vdcoreps 와 이름이 안 겹침)

OUT = ROOT / "checks" / "team_testset"


def main(zp, cp, lumi11, mode="raw", dev="cuda"):
    sys.path.insert(0, str(Path(lumi11)))
    from vdcoreps import PartialMaskConfig, PSEConfig, ViewingConfig
    from vdcoreps.photometry import PhotometricConverter
    from vdcoreps.spatial_mask import PartialStaticPatternDetector
    from vdcoreps.pipeline import _resize_for_analysis
    vc = ViewingConfig(profile="laptop", l_max_cd_m2=200.0); pse = PSEConfig()
    mc = PartialMaskConfig(temporal_window_sec=0.16, temporal_fade_sec=0.20, pattern_contrast_criterion="itur")
    cache = {}

    def judge(fr):
        fr = _resize_for_analysis(fr, vc.analysis_max_width)
        h, w = fr.shape[:2]
        if (h, w) not in cache:
            if len(cache) > 12:
                cache.clear()
            d = PartialStaticPatternDetector(geometry=vc.resolve_geometry(w, h), pse=pse, device=dev, mask_config=mc)
            d.set_fps(30.0)
            cache[(h, w)] = (d, PhotometricConverter(l_max_cd_m2=vc.l_max_cd_m2, pse=pse, device=dev))
        d, conv = cache[(h, w)]
        d.reset()
        st, dy, ar, pr, cpd, _, _ = d.inspect_frame_with_motion(conv.convert_bgr(fr)[1], close_scale=mc.pattern_close_scale)
        return {"st": bool(st), "dy": bool(dy), "area": float(ar), "pairs": int(pr), "cpd": float(cpd)}

    rows = [r for r in csv.DictReader(open(cp, encoding="utf-8-sig")) if r["aug_type"] == "orig" and r["split"] == "test"]
    out = OUT / f"frames_v11_{mode}.jsonl"
    done = {json.loads(l)["path"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    print("시험", len(rows), "완료", len(done), flush=True)
    z = zipfile.ZipFile(zp); f = open(out, "a", encoding="utf-8"); t0 = time.time(); n = 0
    with torch.inference_mode():
        for r in rows:
            p = r["cache_rel_path"]
            if p in done:
                continue
            im = cv2.imdecode(np.frombuffer(z.read(p), np.uint8), cv2.IMREAD_COLOR)
            rec = {"path": p, "label": int(r["label"])}
            try:
                rec[mode] = judge(im if mode == "raw" else crop_bars(im)[0])
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:300]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
            if n % 1000 == 0:
                f.flush(); el = time.time() - t0
                print(f"{len(done) + n}/{len(rows)}  {n / el:.1f} 장/초  남은 {(len(rows) - len(done) - n) / (n / el) / 60:.0f} 분", flush=True)
    f.close(); print("끝", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:6])
