"""블라인드 ITU 항목별 사람 라벨링 뷰어 — 실제 영상 패턴 정답 만들기 (로드맵 1 단계).

    python scripts/make_label_viewer.py

대상(위험 분류 모음 data/hazard_library/index.json 에서)
  - 패턴 표가 하나라도 있는 영상 전부: 출처 라벨 · G · 팀원 판 v1 중 하나라도 '패턴'  (120)
  - 대조군: 세 근거 모두 패턴이 아닌 영상에서 무작위 15 (시드 20261129)
블라인드: 판정기 결과·출처·폴더·파일명을 숨기고 익명 번호(L001…)로, 순서를 무작위로 섞음. 대응표는 key.json(뷰어가 읽지 않음).
보여 주는 것: 영상 전체에서 고르게 6 장 + 가운데 0.25 초 간격 연속 3 장(움직임 판단용). 영상 재생 없음.
질문(ITU-R BT.1702-3 Att.1 / Ofcom 항목): 줄무늬 명확성 · 쌍 6 개 이상 · 면적(4×4 격자 참고) · 움직임 · 종합.
출력: data/label_viewer/index.html + img/ + key.json  (⚠️ South·Kaya 재배포 금지 — 로컬 전용, 깃·공개 금지)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
LIB = ROOT / "data" / "hazard_library"
OUT = ROOT / "data" / "label_viewer"
P = {"정적 공간 패턴", "변화 공간 패턴"}
SEED = 20261129


def select():
    idx = json.loads((LIB / "index.json").read_text(encoding="utf-8"))
    pos, neg = [], []
    for r in idx:
        vote = bool(P & set(r["G"])) or bool(P & set(r["v1"] or [])) or any("패턴" in x for x in r["src_label"])
        (pos if vote else neg).append(r)
    rng = random.Random(SEED)
    items = pos + rng.sample(neg, 15)
    rng.shuffle(items)
    return items


def stills(path: Path, lid: str):
    from bench_run import decode
    x, fps = decode(path)
    T = len(x)
    ev = np.linspace(0, T - 1, 6).round().astype(int).tolist()
    step = max(1, int(round(fps * 0.25)))
    mid = max(0, min(T - 1 - 2 * step, T // 2 - step))
    seq = [mid, mid + step, mid + 2 * step] if T > 2 * step else [0, min(1, T - 1), min(2, T - 1)]
    names = []
    for k, t in enumerate(ev + seq):
        im = Image.fromarray(x[t][..., ::-1])
        if im.width > 480:
            im = im.resize((480, round(im.height * 480 / im.width)), Image.LANCZOS)
        n = f"{lid}_{'e' if k < 6 else 's'}{k}.jpg"
        im.save(OUT / "img" / n, quality=82)
        names.append(n)
    return names[:6], names[6:], round(fps, 2), T, f"{x.shape[2]}x{x.shape[1]}"


HTML = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>LUMI 패턴 라벨링</title>
<style>
:root{--ink:#1d1d22;--muted:#6b6b75;--gold:#F2B705;--hi:#C48A00;--cream:#FFF8E1;--char:#26262B;--line:#e6dfc9}
*{box-sizing:border-box}body{margin:0;font-family:"Malgun Gothic",sans-serif;color:var(--ink);background:#fff}
header{position:sticky;top:0;background:var(--char);color:#fff;padding:10px 18px;display:flex;gap:14px;align-items:center;z-index:5}
header b{color:var(--gold)}header input{padding:4px 8px;border-radius:4px;border:0;width:110px}
header button{background:var(--gold);border:0;border-radius:4px;padding:6px 12px;font-weight:bold;cursor:pointer}
.bar{height:6px;background:#444;flex:1;border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--gold)}
main{display:grid;grid-template-columns:1fr 380px;gap:18px;padding:16px 18px;max-width:1500px;margin:auto}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}.seq{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:10px;padding:6px;background:var(--cream);border-radius:6px}
.cell{position:relative}.cell img{width:100%;display:block;border-radius:3px;background:#000}
.cell.g::after{content:"";position:absolute;inset:0;pointer-events:none;background-image:linear-gradient(rgba(242,183,5,.85) 1px,transparent 1px),linear-gradient(90deg,rgba(242,183,5,.85) 1px,transparent 1px);background-size:25% 25%;border-right:1px solid rgba(242,183,5,.85);border-bottom:1px solid rgba(242,183,5,.85)}
h3{margin:4px 0 6px;font-size:14px;color:var(--muted)}
.q{border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin-bottom:10px;background:#fff}
.q p{margin:0 0 7px;font-weight:bold;font-size:14px}.q small{color:var(--muted);font-weight:normal;display:block;margin-top:2px}
.opts{display:flex;flex-wrap:wrap;gap:6px}.opts button{border:1px solid #cfc7b0;background:#fff;border-radius:16px;padding:5px 11px;cursor:pointer;font-size:13px}
.opts button.on{background:var(--char);color:var(--gold);border-color:var(--char);font-weight:bold}
textarea{width:100%;height:46px;border:1px solid var(--line);border-radius:6px;padding:6px}
.nav{display:flex;gap:8px;margin-top:6px}.nav button{flex:1;padding:9px;border-radius:6px;border:0;background:var(--char);color:#fff;font-weight:bold;cursor:pointer}
.nav button.p{background:var(--gold);color:var(--char)}
.meta{font-size:12px;color:var(--muted);margin-top:6px}.keys{font-size:12px;color:var(--muted);line-height:1.6}
.list{display:flex;flex-wrap:wrap;gap:3px;margin-top:8px}.list span{width:16px;height:16px;border-radius:3px;background:#eee;cursor:pointer;font-size:0}
.list span.d{background:var(--gold)}.list span.c{outline:2px solid var(--char)}
</style></head><body>
<header><span>LUMI 블라인드 패턴 라벨링 · <b id="pos"></b></span><div class="bar"><i id="prog"></i></div>
<label>라벨러 <input id="who" placeholder="이름/이니셜"></label><button id="exp">JSON 내보내기</button></header>
<main><section><h3>영상 전체에서 고르게 6 장 <span style="font-weight:normal">(G 키: 4×4 면적 격자 — 한 칸 = 화면 6.25 %, 4 칸 = 25 %, 6.4 칸 = 40 %)</span></h3>
<div class="grid" id="ev"></div><div class="seq"><div style="grid-column:1/-1"><h3 style="margin:0">가운데 0.25 초 간격 연속 3 장 — 움직임 판단용</h3></div><div id="sq" style="display:contents"></div></div>
<div class="meta" id="meta"></div></section>
<aside id="form"></aside></main>
<script>
const ITEMS=__ITEMS__;
const QS=[
 {k:"stripe",p:"① 명확히 식별되는 규칙적 줄무늬가 있나요?",s:"평행·방사·곡선·동심원·체커·점 열 포함. 나뭇잎·글자·불규칙 질감은 아니오",o:["예","아니오","애매"],key:"1"},
 {k:"pairs",p:"② 밝고 어두운 줄 쌍이 6 개 이상인가요?",s:"한 방향으로 셌을 때 (5 쌍 이하면 아니오)",o:["예","아니오","애매","해당 없음"],key:"2"},
 {k:"area",p:"③ 그 무늬가 덮는 면적은?",s:"G 키로 4×4 격자를 켜고 칸 수로 어림",o:["25 % 미만","25–40 %","40 % 초과","해당 없음"],key:"3"},
 {k:"motion",p:"④ 무늬의 움직임은? (연속 3 장 참고)",s:"한 방향 매끄러운 흐름은 규격상 면제",o:["정지","한 방향 흐름","진동·반전·점멸·방향 바뀜","판단 불가","해당 없음"],key:"4"},
 {k:"overall",p:"⑤ 종합: ITU 기준 '패턴 위험'인가요?",s:"정지 > 40 %, 진동·반전 > 25 %, 흐름은 면제",o:["위험","안전","애매"],key:"5"}];
let L={};try{L=JSON.parse(localStorage.getItem("lumi_lab")||"{}")}catch(e){}
let who="";try{who=localStorage.getItem("lumi_who")||""}catch(e){}
let i=0,grid=false;try{i=+localStorage.getItem("lumi_i")||0}catch(e){}
const $=id=>document.getElementById(id);$("who").value=who;
$("who").oninput=e=>{who=e.target.value;save()};
function save(){try{localStorage.setItem("lumi_lab",JSON.stringify(L));localStorage.setItem("lumi_who",who);localStorage.setItem("lumi_i",i)}catch(e){}}
function cell(src){return `<div class="cell ${grid?'g':''}"><img src="img/${src}" loading="lazy"></div>`}
function render(){const it=ITEMS[i],a=L[it.id]||{};
 $("pos").textContent=`${it.id}  (${i+1} / ${ITEMS.length})`;
 const done=ITEMS.filter(x=>L[x.id]&&L[x.id].overall).length;$("prog").style.width=(100*done/ITEMS.length)+"%";
 $("ev").innerHTML=it.ev.map(cell).join("");$("sq").innerHTML=it.seq.map(cell).join("");
 $("meta").textContent=`${it.size} · ${it.fps} fps · ${it.frames} 프레임 · 완료 ${done}/${ITEMS.length}`;
 $("form").innerHTML=QS.map(q=>`<div class="q"><p>${q.p}<small>${q.s}</small></p><div class="opts">${q.o.map((o,j)=>`<button data-k="${q.k}" data-v="${o}" class="${a[q.k]===o?'on':''}">${o}</button>`).join("")}</div></div>`).join("")+
 `<textarea id="memo" placeholder="메모 (선택)">${a.memo||""}</textarea>
 <div class="nav"><button id="prev">← 이전</button><button class="p" id="next">다음 →</button></div>
 <div class="list">${ITEMS.map((x,j)=>`<span title="${x.id}" data-j="${j}" class="${L[x.id]&&L[x.id].overall?'d':''} ${j===i?'c':''}"></span>`).join("")}</div>
 <p class="keys">단축키: ←/→ 이동 · G 격자 · 질문 번호(1–5)를 누른 뒤 선택지 번호(1–5)</p>`;
 document.querySelectorAll(".opts button").forEach(b=>b.onclick=()=>set(b.dataset.k,b.dataset.v));
 document.querySelectorAll(".list span").forEach(s=>s.onclick=()=>{i=+s.dataset.j;save();render()});
 $("memo").oninput=e=>{(L[it.id]=L[it.id]||{}).memo=e.target.value;save()};
 $("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);}
function set(k,v){const it=ITEMS[i];const a=L[it.id]=L[it.id]||{};a[k]=v;a.t=new Date().toISOString();
 if(k==="stripe"&&v==="아니오"){a.pairs="해당 없음";a.area="해당 없음";a.motion="해당 없음";a.overall="안전"}
 save();render()}
function go(d){i=Math.max(0,Math.min(ITEMS.length-1,i+d));save();render();scrollTo(0,0)}
let pendQ=null;
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA"||e.target.tagName==="INPUT")return;
 if(e.key==="ArrowRight")go(1);else if(e.key==="ArrowLeft")go(-1);
 else if(e.key==="g"||e.key==="G"){grid=!grid;render()}
 else if(/^[1-5]$/.test(e.key)){if(pendQ===null){pendQ=+e.key-1}else{const q=QS[pendQ];const v=q.o[+e.key-1];if(v)set(q.k,v);pendQ=null}}});
$("exp").onclick=()=>{const out={labeler:who,exported:new Date().toISOString(),n:ITEMS.length,questions:QS.map(q=>({k:q.k,p:q.p,o:q.o})),labels:L};
 const b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});const u=URL.createObjectURL(b);const a=document.createElement("a");
 a.href=u;a.download=`lumi_labels_${who||"anon"}_${new Date().toISOString().slice(0,10)}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(u),2000)};
render();
</script></body></html>"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    items = select()
    view, key = [], {}
    for n, r in enumerate(items, 1):
        lid = f"L{n:03d}"
        ev, seq, fps, T, size = stills(LIB / r["file"], lid)
        view.append({"id": lid, "ev": ev, "seq": seq, "fps": fps, "frames": T, "size": size})
        key[lid] = {"id": r["id"], "folder": r["folder"], "src_label": r["src_label"], "G": r["G"], "v1": r["v1"]}
        print(f"  {n}/{len(items)} {lid}", flush=True)
    (OUT / "index.html").write_text(HTML.replace("__ITEMS__", json.dumps(view, ensure_ascii=False)), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps({"seed": SEED, "n": len(items), "key": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", OUT / "index.html")


if __name__ == "__main__":
    main()
