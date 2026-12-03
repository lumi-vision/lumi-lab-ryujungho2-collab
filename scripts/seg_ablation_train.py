"""분할 기여 검증 — 학습·평가 (사전 등록 docs/PREREG_SEG_ABLATION_2026-12-03.md §3–4).
    python scripts/seg_ablation_train.py real            # 실제 평가 세트 준비(R-H, R-S) — 한 번
    python scripts/seg_ablation_train.py run A 0         # 팔 A, 시드 0 학습 + 모든 세트 평가
    python scripts/seg_ablation_train.py report          # 표 만들기
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
D = ROOT / "data" / "seg_ablation"
CK = ROOT / "checks" / "seg_ablation"
W, H = 640, 360
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ───────── 데이터 ─────────
def load_meta(arm, split):
    rows = []
    for p in sorted((D / arm / split).glob("meta_*.jsonl")):
        rows += [json.loads(l) for l in open(p, encoding="utf-8")]
    for r in rows:
        r["img"] = str(D / arm / split / "img" / f"{r['id']}.png"); r["mask"] = str(D / arm / split / "mask" / f"{r['id']}.png")
    return rows


def clean_rows(split, n, seed):
    """깨끗한 음성 — 같은 분할의 원본 프레임(팔과 무관하게 같은 목록)."""
    import seg_ablation_gen as G
    pool = G.splits()[split]
    pick = random.Random(seed + 99).sample(pool, n)
    return [{"id": f"clean_{i}", "y": 0, "near_neg": False, "clean": True, "img": r["path"], "mask": None, "seg": r["mask"], "video": r["video"]}
            for i, r in enumerate(pick)]


def set_rows(arm, split):
    m = load_meta(arm, split)
    n_near = sum(r["near_neg"] for r in m)
    return m + clean_rows(split, n_near, {"train": 0, "val": 1, "test": 2}[split])


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, aug=False):
        self.rows, self.aug = rows, aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = cv2.imread(r["img"])
        if x.shape[:2] != (H, W):
            x = cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)
        m = cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE) if r.get("mask") else np.zeros((H, W), np.uint8)
        if self.aug:
            if random.random() < 0.5:
                x, m = x[:, ::-1], m[:, ::-1]
            if random.random() < 0.5:
                x, m = x[::-1], m[::-1]
        x = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).permute(2, 0, 1).float() / 255
        m = torch.from_numpy(np.ascontiguousarray(m)).float()[None] / 255
        return x, m, torch.tensor(float(r["y"]))


# ───────── 모델 ─────────
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import regnet_y_400mf, RegNet_Y_400MF_Weights
        b = regnet_y_400mf(weights=RegNet_Y_400MF_Weights.IMAGENET1K_V2)
        self.stem, self.b1, self.b2, self.b3, self.b4 = b.stem, b.trunk_output.block1, b.trunk_output.block2, b.trunk_output.block3, b.trunk_output.block4
        self.l2, self.l3, self.l4 = nn.Conv2d(104, 64, 1), nn.Conv2d(208, 64, 1), nn.Conv2d(440, 64, 1)
        self.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 1, 1))

    def forward(self, x):
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        f2 = self.b2(self.b1(self.stem(x))); f3 = self.b3(f2); f4 = self.b4(f3)
        y = self.l4(f4)
        y = F.interpolate(y, size=f3.shape[-2:], mode="bilinear", align_corners=False) + self.l3(f3)
        y = F.interpolate(y, size=f2.shape[-2:], mode="bilinear", align_corners=False) + self.l2(f2)
        logit = self.head(y)                                           # 1/8 해상도 마스크 로짓
        img = F.avg_pool2d(logit, 3, 1, 1).flatten(1).max(1).values   # 영상 로짓 = 3×3 평균 후 최댓값
        return logit, img


# ───────── 학습 ─────────
def train(arm, seed, epochs=4):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rows = set_rows(arm, "train")
    dl = torch.utils.data.DataLoader(DS(rows, aug=True), batch_size=16, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    net = Net().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    log = []
    for ep in range(epochs):
        net.train(); tot = 0; n = 0
        for x, m, y in dl:
            x, m, y = x.cuda(non_blocking=True), m.cuda(non_blocking=True), y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit, img = net(x)
            mt = F.adaptive_avg_pool2d(m, logit.shape[-2:])
            lp = F.binary_cross_entropy_with_logits(logit.float(), mt, pos_weight=torch.tensor(2.0, device="cuda"))
            li = F.binary_cross_entropy_with_logits(img.float(), y)
            loss = lp + li
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        log.append({"epoch": ep + 1, "train_loss": tot / n}); print(arm, seed, log[-1], flush=True)
    return net, log


@torch.no_grad()
def predict(net, rows, bs=24):
    net.eval()
    dl = torch.utils.data.DataLoader(DS(rows), batch_size=bs, shuffle=False, num_workers=6)
    S, M = [], []
    for x, _, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit, img = net(x.cuda())
        S.append(torch.sigmoid(img.float()).cpu().numpy())
        M.append(torch.sigmoid(logit.float()).cpu().numpy()[:, 0])
    return np.concatenate(S), np.concatenate(M)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def mask_metrics(rows, probs):
    """양성: 마스크 IoU(문턱 0.5). C 방식 시험의 가림 누출 = 무늬 영역 주변(25 px)에서 무늬를 가린 사람·사물 픽셀 중 '무늬'로 칠한 비율."""
    ious, leaks = [], []
    for r, p in zip(rows, probs):
        if r["y"] != 1:
            continue
        g = cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE) > 127
        pf = cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
        ious.append((pf & g).sum() / max((pf | g).sum(), 1))
        if r.get("mode") in ("bg", "panel"):
            lab = cv2.imread(r["seg"], cv2.IMREAD_UNCHANGED)
            occ = (lab > 0) & ~g & (cv2.dilate(g.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0)
            if occ.sum() >= 200:
                leaks.append((pf & occ).sum() / occ.sum())
    return float(np.mean(ious)), (float(np.mean(leaks)) if leaks else None), len(leaks)


def real_rows():
    j = json.loads((D / "real" / "real.json").read_text(encoding="utf-8"))
    return j


def run(arm, seed):
    CK.mkdir(parents=True, exist_ok=True)
    net, log = train(arm, seed)
    res = {"arm": arm, "seed": seed, "log": log}
    # 문턱: 자기 방식 검증에서 민감도 95 %
    vr = set_rows(arm, "val"); vs, _ = predict(net, vr)
    vy = np.array([r["y"] for r in vr]); thr = float(np.quantile(vs[vy == 1], 0.05))
    res["thr"] = thr; res["val_auc"] = auc(vy, vs)
    for t in "ABC":
        tr = set_rows(t, "test"); s, pm = predict(net, tr)
        y = np.array([r["y"] for r in tr])
        iou, leak, nleak = mask_metrics(tr, pm)
        near = np.array([r.get("near_neg", False) for r in tr])
        res[f"S-{t}"] = {"auc": auc(y, s), "auc_vs_near": auc(y[(y == 1) | near], s[(y == 1) | near]), "sens@thr": float((s[y == 1] >= thr).mean()),
                         "fpr@thr": float((s[y == 0] >= thr).mean()), "iou": iou, "leak": leak, "n_leak": nleak}
        print(arm, seed, t, res[f"S-{t}"], flush=True)
    # 실제
    R = real_rows()
    items = [{"img": p, "y": 0} for it in R["items"] for p in it["imgs"]]
    s, _ = predict(net, items)
    k = 0; out = []
    for it in R["items"]:
        n = len(it["imgs"]); out.append({"set": it["set"], "id": it["id"], "truth": it["truth"], "texture": it.get("texture", False), "score": float(s[k:k + n].max()), "flag": bool(s[k:k + n].max() >= thr)}); k += n
    res["real"] = out
    for nm, f in [("R-H 안전", lambda o: o["set"] == "RH" and o["truth"] == "안전"), ("R-H 질감", lambda o: o["set"] == "RH" and o["truth"] == "안전" and o.get("texture")),
                  ("R-H 위험", lambda o: o["set"] == "RH" and o["truth"] == "위험"), ("R-S 안전", lambda o: o["set"] == "RS")]:
        sel = [o for o in out if f(o)]
        res[nm] = {"n": len(sel), "flag": int(sum(o["flag"] for o in sel))}
    print(arm, seed, {k_: res[k_] for k_ in ("R-H 안전", "R-H 위험", "R-S 안전")}, flush=True)
    (CK / f"run_{arm}_{seed}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    torch.save(net.state_dict(), D / f"net_{arm}_{seed}.pt")


def real():
    """R-H: 사람 라벨 131 (3/4 일치) 정지 프레임 9 장 · R-S: South '안전' 무작위 300 GIF(eval_pattern_configs 와 같은 표본) 3 프레임."""
    from bench_run import decode
    out = D / "real"; (out / "rs").mkdir(parents=True, exist_ok=True)
    key = json.loads((ROOT / "data/label_viewer/key.json").read_text(encoding="utf-8"))["key"]
    raw = [json.load(open(f, encoding="utf-8")) for f in (ROOT / "data/responses/pattern_labels").glob("*.json")]
    items = []
    tex = {l for l in key if Counter(d["labels"].get(l, {}).get("stripe") for d in raw)["아니오"] >= 3}   # analyze_pattern_labels 와 같은 정의
    for l in key:
        c = Counter(d["labels"].get(l, {}).get("overall") for d in raw); top, k = c.most_common(1)[0]
        if top in ("위험", "안전") and k >= 3:
            imgs = sorted(str(p) for p in (ROOT / "data/label_viewer/img").glob(f"{l}_*.jpg"))
            items.append({"set": "RH", "id": l, "truth": top, "imgs": imgs, "texture": l in tex})
    s = ROOT / "data/real/south2021"
    lab = [r for r in csv.DictReader(open(s / "social-media-study.csv", encoding="utf-8", errors="ignore")) if r["dangerous"] != "dangerous"]
    files = {p.stem: p for p in (s / "social-media-study-gifs").iterdir()}
    safe = [files[r["label"]] for r in random.Random(20261130).sample(lab, 400) if r["label"] in files][:300]
    for p in safe:
        try:
            x, fps = decode(p)
        except Exception:                                                # noqa: BLE001 — 프레임 2 장 미만 등
            x = None
        if x is None or len(x) == 0:
            continue
        imgs = []
        for j, t in enumerate(sorted({0, len(x) // 2, len(x) - 1})):
            q = out / "rs" / f"{p.stem}_{j}.png"
            cv2.imwrite(str(q), cv2.resize(x[t], (W, H), interpolation=cv2.INTER_AREA)); imgs.append(str(q))
        items.append({"set": "RS", "id": p.stem, "truth": "안전", "imgs": imgs})
    (out / "real.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    print("R-H", sum(i["set"] == "RH" for i in items), Counter(i["truth"] for i in items if i["set"] == "RH"), "질감", sum(i.get("texture", False) for i in items),
          "R-S", sum(i["set"] == "RS" for i in items))


@torch.no_grad()
def predict32(net, rows, bs=24):
    """재평가용: float32, 영상 점수 = 로짓(시그모이드 포화로 1.0 동점이 생기는 문제 회피, 12-04 변경 기록)."""
    net.eval()
    dl = torch.utils.data.DataLoader(DS(rows), batch_size=bs, shuffle=False, num_workers=6)
    S, M = [], []
    for x, _, _ in dl:
        logit, img = net(x.cuda())
        S.append(img.float().cpu().numpy()); M.append(torch.sigmoid(logit.float()).cpu().numpy()[:, 0])
    return np.concatenate(S), np.concatenate(M)


def reeval(arm, seed):
    global predict
    net = Net().cuda(); net.load_state_dict(torch.load(D / f"net_{arm}_{seed}.pt")); net.eval()
    old = json.loads((CK / f"run_{arm}_{seed}.json").read_text(encoding="utf-8"))
    predict = predict32
    res = {"arm": arm, "seed": seed, "log": old["log"], "scoring": "logit_fp32"}
    vr = set_rows(arm, "val"); vs, _ = predict(net, vr)
    vy = np.array([r["y"] for r in vr]); thr = float(np.quantile(vs[vy == 1], 0.05))
    res["thr"] = thr; res["val_auc"] = auc(vy, vs)
    for t in "ABC":
        tr = set_rows(t, "test"); s, pm = predict(net, tr)
        y = np.array([r["y"] for r in tr]); near = np.array([r.get("near_neg", False) for r in tr])
        iou, leak, nleak = mask_metrics(tr, pm)
        res[f"S-{t}"] = {"auc": auc(y, s), "auc_vs_near": auc(y[(y == 1) | near], s[(y == 1) | near]), "sens@thr": float((s[y == 1] >= thr).mean()),
                         "fpr@thr": float((s[y == 0] >= thr).mean()), "iou": iou, "leak": leak, "n_leak": nleak}
    R = real_rows()
    items = [{"img": p, "y": 0} for it in R["items"] for p in it["imgs"]]
    s, _ = predict(net, items)
    k = 0; out = []
    for it in R["items"]:
        n = len(it["imgs"]); sc = float(s[k:k + n].max())
        out.append({"set": it["set"], "id": it["id"], "truth": it["truth"], "texture": it.get("texture", False), "score": sc, "flag": bool(sc >= thr)}); k += n
    res["real"] = out
    for nm, f in [("R-H 안전", lambda o: o["set"] == "RH" and o["truth"] == "안전"), ("R-H 질감", lambda o: o["set"] == "RH" and o["truth"] == "안전" and o["texture"]),
                  ("R-H 위험", lambda o: o["set"] == "RH" and o["truth"] == "위험"), ("R-S 안전", lambda o: o["set"] == "RS")]:
        sel = [o for o in out if f(o)]
        res[nm] = {"n": len(sel), "flag": int(sum(o["flag"] for o in sel))}
    # 실제: 위험 10 vs 안전 417 의 점수 AUC (문턱 없는 비교, 기술만)
    yy = np.array([o["truth"] == "위험" for o in out]); ss = np.array([o["score"] for o in out])
    res["real_auc_desc"] = auc(yy, ss)
    (CK / f"run_{arm}_{seed}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(arm, seed, "thr", round(thr, 2), {t: round(res[f"S-{t}"]["iou"], 3) for t in "ABC"}, {t: res[f"S-{t}"]["leak"] for t in "C"},
          {k_: res[k_]["flag"] for k_ in ("R-H 안전", "R-H 위험", "R-S 안전")}, "실제AUC", round(res["real_auc_desc"], 3), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "real":
        real()
    elif cmd == "reeval":
        for a in "ABC":
            for sd in (0, 1, 2):
                reeval(a, sd)
    elif cmd == "run":
        run(sys.argv[2], int(sys.argv[3]))
