"""라벨 세트 135 개에 v2(면적 수정)·v2+향상 판정 — 사전 등록(docs/PREREG_PATTERN_LABELS_2026-11-29.md) §4, 라벨과 무관하게 먼저 실행·커밋.

    python scripts/run_v2_labelset.py

조건: 분류 모음과 같음(bench_run.decode: 폭 ≤ 640, 20 초 조각·5 초 겹침).
  v2      = PartialMaskConfig(pattern_area_from_mask=True, pattern_area_radial=True)
  v2_enh  = v2 + enhanced_spatial_pattern=True
출력: data/label_viewer/v2_cache.jsonl (재개 가능) → checks/labels/v2_results.json (영상 id·라벨만)
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from lumi_judge.cpu_limit import limit_cpu  # noqa: E402
limit_cpu()
from bench_run import decode, chunks  # noqa: E402
import lumi_judge as J  # noqa: E402

LV = ROOT / "data" / "label_viewer"
CFG = {"v2": dataclasses.replace(J.PartialMaskConfig(), pattern_area_from_mask=True, pattern_area_radial=True),
       "v2_enh": dataclasses.replace(J.PartialMaskConfig(), pattern_area_from_mask=True, pattern_area_radial=True, enhanced_spatial_pattern=True)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    key = json.loads((LV / "key.json").read_text(encoding="utf-8"))["key"]
    idx = {r["id"]: r for r in json.loads((ROOT / "data/hazard_library/index.json").read_text(encoding="utf-8"))}
    cache = LV / "v2_cache.jsonl"
    done = {json.loads(l)["id"] for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()} if cache.exists() else set()
    with cache.open("a", encoding="utf-8") as f:
        for n, (lid, k) in enumerate(sorted(key.items()), 1):
            if k["id"] in done:
                continue
            x, fps = decode(ROOT / "data/hazard_library" / idx[k["id"]]["file"])
            row = {"id": k["id"], "lid": lid}
            for name, cfg in CFG.items():
                labels = set()
                try:
                    for a, b in chunks(len(x), fps):
                        r = J.analyze_frames(list(x[a:b]), fps, device="cuda", mask_config=cfg)
                        labels |= set(r.active_labels)
                        torch.cuda.empty_cache()
                    row[name] = sorted(labels)
                except Exception as e:  # noqa: BLE001
                    row[name] = None; row[name + "_error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            print(f"  {n}/{len(key)} {lid} v2={row['v2']} enh={row['v2_enh']}", flush=True)
            del x; torch.cuda.empty_cache()
    rows = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = ROOT / "checks" / "labels"; out.mkdir(parents=True, exist_ok=True)
    (out / "v2_results.json").write_text(json.dumps({r["id"]: {k: r.get(k) for k in ("v2", "v2_enh")} for r in rows},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", len(rows))


if __name__ == "__main__":
    main()
