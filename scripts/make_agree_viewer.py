"""G × v1 2×2 비교 뷰어 — 칸별(둘 다 위험 / G 만 / v1 만 / 둘 다 안전)로 정지 프레임 띠를 모아 본다.

    python scripts/make_agree_viewer.py            # checks/judge/agree_2x2_items.json 기준
    → data/agree_view/<칸>/<세트>__<id>.jpg (폴더로도 봄) · data/agree_view/index.html (주르륵 보기)

띠 = 영상 전체에서 고르게 4 장 + (v1 이 낸 라벨 구간이 있으면) 그 구간 가운데 1 장. 각 장 높이 150 px.
'둘 다 안전' 은 무작위 120 개만(시드 0). 판정 숨기기(블라인드) 버튼, 칸·세트·라벨 필터, 사람 메모(로컬 저장·JSON 내보내기).
⚠️ 정지 프레임만 — 재생 없음. South·Kaya 재배포 금지 → 로컬 전용(data/ 는 git 제외).
"""
from __future__ import annotations

import html
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from bench_run import decode  # noqa: E402

OUT = ROOT / "data" / "agree_view"
CELLS = ["둘 다 위험", "G 만 위험", "v1 만 위험", "둘 다 안전"]
SAFE_SAMPLE = 120
SD = ROOT / "data/real/south2021/social-media-study-gifs"


def cell(it):
    a, b = bool(it["G"]), bool(it["v1"])
    return CELLS[0] if a and b else CELLS[1] if a else CELLS[2] if b else CELLS[3]


def path_of(it):
    if it["set"].startswith("South"):
        return next(SD.glob(it["id"] + ".*"))
    if it["id"] == "user_pattern1":
        return Path(r"C:\dev\lumi-vision\패턴영상1.mp4")
    n = it["id"].split("_")[1]
    return next((ROOT / "data/real/kaya2025/extracted").glob(n + ".*"))


def strip(it, v1rows):
    x, fps = decode(path_of(it))
    T = len(x)
    idx = [int(round(i)) for i in np.linspace(0, T - 1, 4)] if T > 1 else [0]
    tags = ["" for _ in idx]
    r = v1rows.get(it["id"])
    if r:
        for lab, ivs in (r.get("intervals_by_label") or {}).items():
            if ivs:
                a, b = ivs[0][:2]
                idx.append(min(T - 1, int((a + b) / 2))); tags.append("v1 " + lab); break
    ims = []
    for i in idx:
        f = x[i][..., ::-1]                                                   # BGR → RGB
        h = 150; w = int(round(f.shape[1] * h / f.shape[0]))
        ims.append(Image.fromarray(np.ascontiguousarray(f)).resize((w, h), Image.BILINEAR))
    W = sum(im.width for im in ims) + 4 * (len(ims) - 1)
    canvas = Image.new("RGB", (W, 150), (255, 255, 255)); xo = 0
    for im in ims:
        canvas.paste(im, (xo, 0)); xo += im.width + 4
    return canvas, [round(i / fps, 1) for i in idx], tags, round(fps, 1), T, f"{x.shape[2]}x{x.shape[1]}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    items = json.loads((ROOT / "checks/judge/agree_2x2_items.json").read_text(encoding="utf-8"))
    v1rows = {}
    for l in (ROOT / "data/judge/south_partial/rows.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l); v1rows[r["label"]] = r
    rng = random.Random(0)
    safe = [it for it in items if cell(it) == CELLS[3]]
    keep_safe = {it["id"] for it in rng.sample(safe, min(SAFE_SAMPLE, len(safe)))}
    sel = [it for it in items if cell(it) != CELLS[3] or it["id"] in keep_safe]
    cards = []
    meta_p = OUT / "meta.json"
    done = {m["id"]: m for m in json.loads(meta_p.read_text(encoding="utf-8"))} if meta_p.exists() else {}
    for k, it in enumerate(sel, 1):
        c = cell(it); sset = it["set"].replace(" ", "")
        rel = f"{c.replace(' ', '')}/{sset}__{it['id']}.jpg"
        p = OUT / rel
        if it["id"] in done and p.exists():
            m = done[it["id"]]; m.update({"cell": c, "file": rel, "G": it["G"], "v1": it["v1"]})
        else:
            try:
                im, ts, tags, fps, T, size = strip(it, v1rows)
            except Exception as e:  # noqa: BLE001
                print("skip", it["id"], e); continue
            p.parent.mkdir(parents=True, exist_ok=True); im.save(p, quality=82)
            m = {"id": it["id"], "set": it["set"], "cell": c, "file": rel, "G": it["G"], "v1": it["v1"], "src": it["src"],
                 "ts": ts, "tags": tags, "fps": fps, "frames": T, "size": size}
        cards.append(m)
        if k % 100 == 0:
            print(f"{k}/{len(sel)}", flush=True)
    meta_p.write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
    write_html(cards, len(safe))
    print("cards", len(cards), "→", OUT / "index.html")


def write_html(cards, n_safe):
    data = json.dumps(cards, ensure_ascii=False)
    page = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>G × v1 비교 뷰어</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--ink:#1f1f23;--muted:#6b6b73;--gold:#E0A100;--panel:#FFF8E1;--line:#e8dfc8}
body{margin:0;font-family:"Malgun Gothic",sans-serif;background:#fafaf7;color:var(--ink)}
header{position:sticky;top:0;background:#26262B;color:#fff;padding:10px 16px;z-index:5}
header h1{font-size:17px;margin:0 0 6px} .bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
button,select{font:inherit;font-size:13px;border:1px solid #555;background:#3a3a40;color:#fff;border-radius:6px;padding:4px 9px;cursor:pointer}
button.on{background:var(--gold);color:#111;border-color:var(--gold)} .cnt{font-size:12px;color:#ddd;margin-left:4px}
main{padding:12px 16px} .card{background:#fff;border:1px solid var(--line);border-radius:8px;margin:0 0 12px;padding:8px 10px}
.card img{max-width:100%;height:auto;display:block;border-radius:4px} .row{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;margin:4px 0}
.k{color:var(--muted)} .chip{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;margin-right:3px}
.G{background:#FFE7A0} .V{background:#e4e6ea} .S{background:#eef0e6} .cell{font-weight:bold}
.blind .lab{filter:blur(6px)} .hum button{background:#f3f1ea;color:#222;border-color:#ccc;font-size:12px}.hum button.on{background:var(--gold)}
.ts{font-size:11px;color:var(--muted)}
</style></head><body><header><h1>G(우리) × v1(팀원) 판정 비교 — 정지 프레임 (재생 없음)</h1>
<div class="bar" id="cells"></div><div class="bar" style="margin-top:6px"><select id="set"></select><select id="lab"></select>
<button id="blind">판정 숨기기</button><button id="exp">메모 내보내기(JSON)</button><span class="cnt" id="info"></span></div></header>
<main id="list"></main>
<script>
const D=__DATA__;const NSAFE=__NSAFE__;const CELLS=["둘 다 위험","G 만 위험","v1 만 위험","둘 다 안전"];
let cur=new Set(["G 만 위험","v1 만 위험"]);let memo={};try{memo=JSON.parse(localStorage.getItem("agree_memo")||"{}")}catch(e){}
const cb=document.getElementById("cells");
CELLS.forEach(c=>{const b=document.createElement("button");const n=D.filter(d=>d.cell==c).length;
 b.textContent=c+" ("+n+(c=="둘 다 안전"?" / 전체 "+NSAFE:"")+")";b.onclick=()=>{cur.has(c)?cur.delete(c):cur.add(c);b.classList.toggle("on");draw()};
 if(cur.has(c))b.classList.add("on");cb.appendChild(b)});
const sets=["전체",...new Set(D.map(d=>d.set))];const ss=document.getElementById("set");sets.forEach(s=>ss.add(new Option("세트: "+s,s)));
const labs=["전체",...new Set(D.flatMap(d=>[...d.G,...d.v1]))];const ls=document.getElementById("lab");labs.forEach(s=>ls.add(new Option("라벨: "+s,s)));
ss.onchange=ls.onchange=draw;
document.getElementById("blind").onclick=e=>{document.body.classList.toggle("blind");e.target.classList.toggle("on")};
document.getElementById("exp").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(memo,null,1)],{type:"application/json"}));a.download="agree_memo.json";a.click()};
const chips=(arr,c)=>arr.length?arr.map(x=>`<span class="chip ${c}">${x}</span>`).join(""):'<span class="k">없음</span>';
function draw(){const s=ss.value,l=ls.value;const L=D.filter(d=>cur.has(d.cell)&&(s=="전체"||d.set==s)&&(l=="전체"||d.G.includes(l)||d.v1.includes(l)));
 document.getElementById("info").textContent=L.length+"개 표시";
 document.getElementById("list").innerHTML=L.map(d=>`<div class="card"><div class="row"><span class="cell lab">${d.cell}</span><b>${d.id}</b><span class="k">${d.set} · ${d.size} · ${d.fps} fps · ${d.frames} 프레임</span></div>
 <img loading="lazy" src="${d.file}"><div class="ts">${d.ts.map((t,i)=>t+"s"+(d.tags[i]?" ("+d.tags[i]+")":"")).join(" · ")}</div>
 <div class="row lab"><span><span class="k">G</span> ${chips(d.G,"G")}</span><span><span class="k">v1</span> ${chips(d.v1,"V")}</span><span><span class="k">출처 라벨</span> ${chips(d.src||[],"S")}</span></div>
 <div class="row hum" data-id="${d.id}"><span class="k">사람 메모:</span>${["규칙적 줄무늬","깜빡임 보임","질감·풀","위험 아님","모르겠음"].map(o=>`<button class="${(memo[d.id]||[]).includes(o)?"on":""}" data-o="${o}">${o}</button>`).join("")}</div></div>`).join("");
 document.querySelectorAll(".hum button").forEach(b=>b.onclick=()=>{const id=b.parentNode.dataset.id,o=b.dataset.o;memo[id]=memo[id]||[];
  memo[id].includes(o)?memo[id]=memo[id].filter(x=>x!=o):memo[id].push(o);b.classList.toggle("on");try{localStorage.setItem("agree_memo",JSON.stringify(memo))}catch(e){}})}
draw();
</script></body></html>"""
    (OUT / "index.html").write_text(page.replace("__DATA__", data).replace("__NSAFE__", str(n_safe)), encoding="utf-8")


if __name__ == "__main__":
    main()
