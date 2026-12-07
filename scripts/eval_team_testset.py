"""팀원 시험 세트(v2.1 manifest, aug_type=orig, split=test, 52,079 장)에서 정지 패턴 프레임 판정 비교 (2026-12-07).
  B2 = 팀원 판정기(루미 1.0 의 정지 패턴: PartialStaticPatternDetector.inspect_frame)
  G  = 우리 격자 판정기(루미 1.2.1/1.2.2 의 패턴 판정 — 1.2 는 패턴을 G 만으로 판정, engine.py JP.SKIP_PATTERN)
  둘 다 프레임 한 장 단독(연속 프레임 없음 → G 의 0.5 초 지속 조건은 못 씀). 판정기 코드 = deliver/lumi12 (1.2.2 배포본) 그대로.
  레터박스(640×384)의 가장자리 검은 띠는 잘라내고 판정(원본 화면 기준 cpd 유지).
이미지는 ZIP 에서 바로 읽음(풀지 않음). 결과만 checks/team_testset/ — 이미지 저장·재배포 없음(South 포함).
    python scripts/eval_team_testset.py ZIP CSV            # 이어하기 지원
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
sys.path.insert(0, str(ROOT / "deliver" / "lumi12"))
import lumi_judge as J  # noqa: E402
from lumi_judge.config import PSEConfig, ViewingConfig  # noqa: E402
from lumi_judge.grid_flash import luminance_cd  # noqa: E402
from lumi_judge.grid_pattern import GridPatternJudge  # noqa: E402
from lumi_judge.photometry import PhotometricConverter  # noqa: E402
from lumi_judge.spatial_mask import PartialStaticPatternDetector  # noqa: E402

OUT = ROOT / "checks" / "team_testset"
VC = ViewingConfig(); PSE = PSEConfig()
_B2: dict = {}; _G: dict = {}


def crop_bars(im, rng=16):
    """가장자리의 한 가지 색 띠(캐시의 회색 128 레터박스 + 원본 영상 자체의 검은 띠)를 잘라냄.
    줄(행/열) 안 밝기 범위(최대-최소, JPEG 잡음 허용)가 rng 미만인 줄을 가장자리부터 걷어냄. 열 먼저(회색 기둥) → 행 → 한 번 더."""
    g = im.astype(np.int16).max(-1)
    y0, y1, x0, x1 = 0, g.shape[0], 0, g.shape[1]
    for _ in range(2):
        sub = g[y0:y1, x0:x1]; flat = (sub.max(0) - sub.min(0)) < rng
        while x1 - x0 > 32 and flat[0]:
            x0 += 1; flat = flat[1:]
        while x1 - x0 > 32 and flat[-1]:
            x1 -= 1; flat = flat[:-1]
        sub = g[y0:y1, x0:x1]; flat = (sub.max(1) - sub.min(1)) < rng
        while y1 - y0 > 32 and flat[0]:
            y0 += 1; flat = flat[1:]
        while y1 - y0 > 32 and flat[-1]:
            y1 -= 1; flat = flat[:-1]
    return im[y0:y1, x0:x1], (int(y0), int(im.shape[0] - y1), int(x0), int(im.shape[1] - x1))


def b2(fr):
    h0, w0 = fr.shape[:2]
    if w0 > VC.analysis_max_width:
        s = VC.analysis_max_width / w0
        fr = cv2.resize(fr, (VC.analysis_max_width, max(2, int(round(h0 * s)))), interpolation=cv2.INTER_AREA)
    h, w = fr.shape[:2]
    if (h, w) not in _B2:
        if len(_B2) > 12:
            _B2.clear(); torch.cuda.empty_cache()
        _B2[(h, w)] = (PartialStaticPatternDetector(geometry=VC.resolve_geometry(w, h), pse=PSE, device="cuda", mask_config=J.PartialMaskConfig()),
                       PhotometricConverter(l_max_cd_m2=200.0, pse=PSE, device="cuda"))
    det, conv = _B2[(h, w)]
    det.reset()
    isp, area, pairs, cpd = det.inspect_frame(conv.convert_bgr(fr)[1])
    return bool(isp), float(area), int(pairs), float(cpd)


def g(fr):
    h, w = fr.shape[:2]
    if (h, w) not in _G:
        if len(_G) > 12:
            _G.clear(); torch.cuda.empty_cache()
        _G[(h, w)] = GridPatternJudge(h, w, cpd_lo=1.0)
    b = _G[(h, w)].frame(luminance_cd(torch.from_numpy(np.ascontiguousarray(fr))[None].cuda())[0])
    return bool(b["is_pat"]), float(b["area"])


def main(zp, cp):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(cp, encoding="utf-8-sig")) if r["aug_type"] == "orig" and r["split"] == "test"]
    out = OUT / "frames.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["path"] for l in open(out, encoding="utf-8")}
    print("시험", len(rows), "완료", len(done), flush=True)
    z = zipfile.ZipFile(zp); f = open(out, "a", encoding="utf-8"); t0 = time.time(); n = 0
    with torch.inference_mode():
        for r in rows:
            p = r["cache_rel_path"]
            if p in done:
                continue
            im = cv2.imdecode(np.frombuffer(z.read(p), np.uint8), cv2.IMREAD_COLOR)
            fr, bars = crop_bars(im)
            rec = {"path": p, "label": int(r["label"]), "label_source": r["label_source"], "source": r["source_name"],
                   "video": r["canonical_group_id"], "bars": bars, "size": [fr.shape[1], fr.shape[0]]}
            try:
                rec["b2"], rec["b2_area"], rec["b2_pairs"], rec["b2_cpd"] = b2(fr)
                rec["g"], rec["g_area"] = g(fr)
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:300]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
            if n % 500 == 0:
                f.flush(); el = time.time() - t0
                print(f"{len(done) + n}/{len(rows)}  {n / el:.1f} 장/초  남은 {(len(rows) - len(done) - n) / (n / el) / 60:.0f} 분", flush=True)
    f.close(); print("끝", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2])
