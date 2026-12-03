"""E0 — 20만 장 합성에 쓴 자동 분할(Mask R-CNN v2, 점수 ≥ 0.6)이 사람 정답(DAVIS 2017 trainval)과 얼마나 맞나.
사전 등록 docs/PREREG_SEG_ABLATION_2026-12-03.md §4. 640×360 에서 비교(합성과 같은 크기).
DAVIS 정답은 '주된 물체'만 칠하므로 정밀도는 낮게 나올 수 있음(정답에 없는 사람·차도 Mask R-CNN 은 잡음) → 주 지표는 정답 재현율.
    python scripts/eval_maskrcnn_davis.py
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 360


def main():
    idx = json.loads((ROOT / "data/sources_new/frames/index.json").read_text(encoding="utf-8"))
    gt = [r for r in idx if r["ann"]]
    vids = sorted({r["video"] for r in gt})
    rnd = random.Random(20261203)
    pick = []
    for v in vids:                                                       # 영상마다 최대 8 프레임(고르게)
        fr = [r for r in gt if r["video"] == v]
        pick += [fr[i] for i in np.linspace(0, len(fr) - 1, min(8, len(fr))).astype(int)]
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).cuda().eval()
    rows = []
    for r in pick:
        img = cv2.resize(cv2.imread(r["path"]), (W, H), interpolation=cv2.INTER_AREA)
        from PIL import Image
        a = np.array(Image.open(r["ann"]))
        g = cv2.resize((a > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        with torch.no_grad():
            o = model([torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float().cuda() / 255])[0]
        p = np.zeros((H, W), bool)
        for q in (o["scores"] >= 0.6).nonzero().flatten().tolist()[:20]:
            p |= (o["masks"][q, 0] > 0.5).cpu().numpy()
        if g.sum() == 0:
            continue
        inter = (p & g).sum()
        rows.append({"video": r["video"], "gt_frac": float(g.mean()), "recall": inter / g.sum(),
                     "precision": inter / max(p.sum(), 1), "iou": inter / max((p | g).sum(), 1), "empty": bool(p.sum() == 0)})
    R = {k: np.array([x[k] for x in rows]) for k in ("recall", "precision", "iou")}
    emp = np.mean([x["empty"] for x in rows])
    pv = {}
    for x in rows:
        pv.setdefault(x["video"], []).append(x["iou"])
    vi = np.array([np.mean(v) for v in pv.values()])
    res = {"n_frames": len(rows), "n_videos": len(pv),
           "recall_median": float(np.median(R["recall"])), "recall_mean": float(R["recall"].mean()),
           "precision_median": float(np.median(R["precision"])), "iou_median": float(np.median(R["iou"])), "iou_mean": float(R["iou"].mean()),
           "frac_recall_ge_0.8": float((R["recall"] >= 0.8).mean()), "frac_empty_pred": float(emp),
           "video_iou_p10": float(np.percentile(vi, 10)), "worst_videos": sorted(pv, key=lambda v: np.mean(pv[v]))[:8]}
    out = ROOT / "checks/seg_ablation"; out.mkdir(parents=True, exist_ok=True)
    (out / "e0_maskrcnn_davis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
