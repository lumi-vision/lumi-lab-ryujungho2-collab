"""정지 프레임 쌍 자연스러움 평가 뷰어 — ML ② 1 단계 (사전 등록: docs/PREREG_NATURALNESS_PAIRS_2026-11-30.md).

    python scripts/make_pair_viewer.py

후보: 감광 2 단계(Kaya 18, `data/dimming_kaya/results*.jsonl`)에서 관문을 통과한 v1 · H · U · Hh · Uh 와 그 세기 s,
      감광 1 단계(big1 합성 7, `checks/dimming/stage1.json`)에서 통과한 v1 · G2.
시점: 영상마다 한 프레임 — 후보 마스크 합집합의 평균이 가장 큰 프레임(감광이 가장 넓게 보이는 순간).
쌍: 같은 영상의 통과 후보끼리 모든 쌍. 픽셀이 같은(감광 결과 동일) 후보는 하나로 합침. 좌우 무작위(시드 20261130).
재검사: 쌍의 10 % 를 좌우 바꿔 뒤쪽에 한 번 더(라벨러 내 일치도).
블라인드: 마스크 이름·세기·지표를 숨김. 대응표 data/natural_pairs/key.json(뷰어가 읽지 않음).
출력: data/natural_pairs/index.html + img/ + key.json  (⚠️ Kaya 재배포 금지 — 로컬 전용, 깃·공개 금지. 재생 없음)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from dim_kaya import masks, decode, LIB, dim_u8  # noqa: E402
from diag_dim_flicker import hold  # noqa: E402
import dim_compare as DC  # noqa: E402

OUT = ROOT / "data" / "natural_pairs"
SEED = 20261130


def save(img, name):
    cv2.imwrite(str(OUT / "img" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return name


def kaya_sets():
    R = ROOT / "data" / "dimming_kaya"
    rows = {}
    for f in ("results.jsonl", "results_U.jsonl", "results_Hh_Uh.jsonl"):
        for l in (R / f).read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                rows.setdefault(d["id"], {}).update({k: v for k, v in d.items() if k in ("v1", "H", "U", "Hh", "Uh")})
    for cid, c in rows.items():
        ok = {k: v for k, v in c.items() if v.get("passed")}
        if len(ok) < 2:
            continue
        x, fps = decode(next(LIB.glob(f"*/{cid}.*")))
        V, S, GM, GR = masks(x, fps)
        H = np.maximum(GM, np.where(S[:, None, None], V, 0).astype(np.uint8)); Uu = np.maximum(V, H)
        allv = {"v1": (V, np.zeros_like(V)), "H": (H, GR), "U": (Uu, GR),
                "Hh": (hold(H, fps), hold(GR, fps) if GR.any() else GR), "Uh": (hold(Uu, fps), hold(GR, fps) if GR.any() else GR)}
        union = np.max([np.maximum(*allv[k]) for k in ok], axis=0)
        t = int(np.argmax(union.reshape(len(x), -1).mean(1)))
        imgs = {k: dim_u8(x[t:t + 1], allv[k][0][t:t + 1], allv[k][1][t:t + 1], v["s"])[0] for k, v in ok.items()}
        yield cid, x[t], t, fps, imgs, {k: {kk: v.get(kk) for kk in ("s", "dim_area_pct", "light_loss_pct", "mask_jitter")} for k, v in ok.items()}
        del x, V, GM, GR, H, Uu, allv; torch.cuda.empty_cache()


def synth_sets():
    st = {r["clip"]: r for r in json.loads((ROOT / "checks/dimming/stage1.json").read_text(encoding="utf-8"))}
    for k, n in DC.KINDS.items():
        r = st.get(k, {})
        ok = {j: r[j] for j in ("v1", "G2") if r.get(j, {}).get("passed")}
        if len(ok) < 2:
            continue
        x, fps = decode(ROOT / f"data/benchmark/big1/val_{k}_hazard_{n}.mp4")
        Mv, _ = DC.mask_v1(x, fps, DC.CFG_V1)
        Mg, Rg, _ = DC.mask_g2(x, fps)
        allv = {"v1": (Mv, np.zeros_like(Mv)), "G2": (Mg, Rg)}
        union = np.maximum(Mv, np.maximum(Mg, Rg))
        t = int(np.argmax(union.reshape(len(x), -1).mean(1)))
        imgs = {j: DC.dim(x[t:t + 1], allv[j][0][t:t + 1], allv[j][1][t:t + 1], v["s"])[0] for j, v in ok.items()}
        yield f"big1_{k}", x[t], t, fps, imgs, {j: {kk: v.get(kk) for kk in ("s", "dim_area_pct", "light_loss_pct", "mask_jitter", "gt_precision_pct")} for j, v in ok.items()}
        del x, Mv, Mg, Rg; torch.cuda.empty_cache()


HTML = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>LUMI 감광 자연스러움 쌍 평가</title>
<style>
:root{--gold:#F2B705;--char:#26262B;--cream:#FFF8E1;--muted:#6b6b75;--line:#e6dfc9}
*{box-sizing:border-box}body{margin:0;font-family:"Malgun Gothic",sans-serif;background:#fff;color:#1d1d22}
header{position:sticky;top:0;z-index:3;background:var(--char);color:#fff;padding:10px 18px;display:flex;gap:14px;align-items:center}
header b{color:var(--gold)}header input{width:110px;padding:4px 8px;border:0;border-radius:4px}header button{background:var(--gold);border:0;border-radius:4px;padding:6px 12px;font-weight:bold;cursor:pointer}
.bar{flex:1;height:6px;background:#444;border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--gold)}
main{max-width:1400px;margin:auto;padding:14px 18px}
.orig{display:flex;justify-content:center;margin-bottom:10px}.orig figure{width:46%;margin:0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
figure{margin:0;background:var(--cream);border-radius:8px;padding:8px;border:3px solid transparent;cursor:pointer}
figure.on{border-color:var(--char)}figure img{width:100%;display:block;border-radius:4px}
figcaption{font-weight:bold;text-align:center;padding:6px 0 2px}
.q{text-align:center;margin:14px 0 6px;font-weight:bold}.opts{display:flex;justify-content:center;gap:10px}
.opts button{border:1px solid #cfc7b0;background:#fff;border-radius:18px;padding:8px 18px;cursor:pointer;font-size:14px}
.opts button.on{background:var(--char);color:var(--gold);border-color:var(--char);font-weight:bold}
.nav{display:flex;justify-content:center;gap:10px;margin-top:12px}.nav button{padding:8px 22px;border:0;border-radius:6px;background:var(--char);color:#fff;font-weight:bold;cursor:pointer}
.keys{color:var(--muted);font-size:12px;text-align:center;margin-top:8px}
.zoom{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9}.zoom img{max-width:96vw;max-height:94vh}
</style></head><body>
<header><span>LUMI 감광 자연스러움 · <b id="pos"></b></span><div class="bar"><i id="prog"></i></div>
<label>평가자 <input id="who" placeholder="이름/이니셜"></label><button id="exp">JSON 내보내기</button></header>
<main><div class="orig"><figure id="fo"><figcaption>원본 (같은 순간)</figcaption><img id="io"></figure></div>
<div class="pair"><figure id="fa"><figcaption>A</figcaption><img id="ia"></figure><figure id="fb"><figcaption>B</figcaption><img id="ib"></figure></div>
<p class="q">어느 쪽이 <u>원본에 더 가깝고 자연스럽게</u> 보이나요? (위험을 줄이려고 어둡게 처리한 결과입니다 — 둘 다 안전 판정을 통과함)</p>
<div class="opts"><button data-v="A">A가 더 자연스러움</button><button data-v="=">비슷함</button><button data-v="B">B가 더 자연스러움</button></div>
<div class="nav"><button id="prev">← 이전</button><button id="next">다음 →</button></div>
<p class="keys">단축키: A 선택 = ← 또는 1 · 비슷함 = ↓ 또는 2 · B 선택 = → 또는 3 · 이전/다음 = [ / ] · 이미지 클릭 = 확대</p></main>
<div class="zoom" id="zm"><img id="zi"></div>
<script>
const P=__PAIRS__;let L={},who="",i=0;
try{L=JSON.parse(localStorage.getItem("lumi_np")||"{}");who=localStorage.getItem("lumi_np_who")||"";i=+localStorage.getItem("lumi_np_i")||0}catch(e){}
const $=id=>document.getElementById(id);$("who").value=who;$("who").oninput=e=>{who=e.target.value;save()};
function save(){try{localStorage.setItem("lumi_np",JSON.stringify(L));localStorage.setItem("lumi_np_who",who);localStorage.setItem("lumi_np_i",i)}catch(e){}}
function render(){const p=P[i],a=L[p.id];$("pos").textContent=`${p.id} (${i+1}/${P.length})`;
 $("prog").style.width=(100*Object.keys(L).length/P.length)+"%";$("io").src="img/"+p.o;$("ia").src="img/"+p.a;$("ib").src="img/"+p.b;
 $("fa").className=a&&a.v==="A"?"on":"";$("fb").className=a&&a.v==="B"?"on":"";
 document.querySelectorAll(".opts button").forEach(b=>b.className=a&&a.v===b.dataset.v?"on":"")}
function pick(v){L[P[i].id]={v,t:new Date().toISOString()};save();setTimeout(()=>go(1),180);render()}
function go(d){i=Math.max(0,Math.min(P.length-1,i+d));save();render()}
document.querySelectorAll(".opts button").forEach(b=>b.onclick=()=>pick(b.dataset.v));
$("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);
["io","ia","ib"].forEach(id=>$(id).onclick=e=>{e.stopPropagation();$("zi").src=$(id).src;$("zm").style.display="flex"});$("zm").onclick=()=>$("zm").style.display="none";
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;const k=e.key;
 if(k==="ArrowLeft"||k==="1")pick("A");else if(k==="ArrowDown"||k==="2")pick("=");else if(k==="ArrowRight"||k==="3")pick("B");
 else if(k==="[")go(-1);else if(k==="]")go(1);else if(k==="Escape")$("zm").style.display="none"});
$("exp").onclick=()=>{const out={rater:who,exported:new Date().toISOString(),n:P.length,answers:L};const b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});
 const u=URL.createObjectURL(b);const a=document.createElement("a");a.href=u;a.download=`lumi_natural_${who||"anon"}_${new Date().toISOString().slice(0,10)}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(u),2000)};
render();
</script></body></html>"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pairs, key, cands = [], {}, {}
    n = 0
    for gen in (synth_sets(), kaya_sets()):
        for cid, orig, t, fps, imgs, meta in gen:
            n += 1
            sid = f"S{n:02d}"
            o = save(orig, f"{sid}_o.jpg")
            uniq = {}
            for k, im in imgs.items():
                h = hashlib.md5(im.tobytes()).hexdigest()
                uniq.setdefault(h, []).append(k)
            groups = list(uniq.values())
            names = {}
            for gi, g in enumerate(groups):
                names[gi] = save(imgs[g[0]], f"{sid}_c{gi}.jpg")
            cands[sid] = {"clip": cid, "frame": t, "fps": round(fps, 2), "groups": [{"cands": g, "img": names[gi], "meta": {k: meta[k] for k in g}} for gi, g in enumerate(groups)]}
            for a, b in itertools.combinations(range(len(groups)), 2):
                if rng.random() < 0.5:
                    a, b = b, a
                pairs.append({"sid": sid, "o": o, "a": names[a], "b": names[b], "ga": a, "gb": b})
            print(f"  {sid} {cid} 후보 {len(imgs)} → 서로 다른 {len(groups)} · 쌍 {len(groups) * (len(groups) - 1) // 2}", flush=True)
    rng.shuffle(pairs)
    rep = [dict(p, a=p["b"], b=p["a"], ga=p["gb"], gb=p["ga"], repeat_of=None) for p in rng.sample(pairs, max(1, len(pairs) // 10))]
    allp = pairs + rep
    view = []
    for j, p in enumerate(allp, 1):
        pid = f"P{j:03d}"
        key[pid] = {"sid": p["sid"], "A": p["ga"], "B": p["gb"], "repeat": j > len(pairs)}
        view.append({"id": pid, "o": p["o"], "a": p["a"], "b": p["b"]})
    for j, p in enumerate(rep):                                                     # 재검사 짝: 원래 쌍 번호
        orig = next(q for q, pp in key.items() if not pp["repeat"] and pp["sid"] == p["sid"] and {pp["A"], pp["B"]} == {p["ga"], p["gb"]})
        key[f"P{len(pairs) + j + 1:03d}"]["repeat_of"] = orig
    (OUT / "index.html").write_text(HTML.replace("__PAIRS__", json.dumps(view, ensure_ascii=False)), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps({"seed": SEED, "pairs": key, "sets": cands}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", len(pairs), "쌍 +", len(rep), "재검사 →", OUT / "index.html")


if __name__ == "__main__":
    main()
