"""G(우리) × v1(팀원) 판정 2×2 비교 — 둘 다 위험 / G 만 / v1 만 / 둘 다 안전.

    python scripts/agree_2x2.py --run       # South 2,000 전체에 G 전체 판정(F1·F2·F3·P1·P2) — 이어서 실행 가능
    python scripts/agree_2x2.py             # 표·그림만

데이터
  v1  : data/judge/south_partial/rows.jsonl (South 전체, Partial B2 최신) · Kaya/사용자 = data/hazard_library/index.json
  G   : data/judge/south_G_full.jsonl (이 스크립트가 만듦; South 위험 163 은 분류 모음 캐시 재사용) · Kaya/사용자 = 분류 모음
  출처 라벨: South = PhotosensitivityPal(자동 검출기) · Kaya = Kaya 도구(PEAT 대용 추정)
조건: 분석 폭 ≤ 640, 20 초 조각(bench_run.run_judge 와 같음). ⚠️ 재생 없음.
출력: checks/judge/agree_2x2.md · checks/judge/agree_2x2.png
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT_J = ROOT / "data/judge/south_G_full.jsonl"
SD = ROOT / "data/real/south2021"
GROUP = {"휘도 플래시": "깜빡임", "교집합": "깜빡임", "휘도 연장": "깜빡임", "적색 플래시": "적색", "적색 연장": "적색",
         "정적 공간 패턴": "패턴", "변화 공간 패턴": "패턴", "빠른 장면 전환": "장면 전환"}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()] if Path(p).exists() else []


def run():
    from bench_run import decode, run_judge
    done = {r["id"] for r in jl(OUT_J)}
    lib = {r["id"]: r for r in jl(ROOT / "data/hazard_library/judge_cache.jsonl")}
    files = sorted((SD / "social-media-study-gifs").iterdir())
    with OUT_J.open("a", encoding="utf-8") as f:
        for i, p in enumerate(files, 1):
            if p.stem in done:
                continue
            if f"south_{p.stem}" in lib:
                row = {"id": p.stem, "G": lib[f"south_{p.stem}"]["G"]["labels"], "src": "library"}
            else:
                try:
                    x, fps = decode(p)
                    labels, _, _ = run_judge("G", x, fps)
                    row = {"id": p.stem, "G": labels}
                except Exception as e:  # noqa: BLE001
                    row = {"id": p.stem, "G": None, "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(files)}", flush=True)


def groups(labels):
    return {GROUP.get(l, l) for l in labels or []}


def report():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    csvr = {r["label"]: r for r in csv.DictReader(open(SD / "social-media-study.csv", encoding="utf-8", errors="ignore"))}
    v1 = {r["label"]: r for r in jl(ROOT / "data/judge/south_partial/rows.jsonl")}
    G = {r["id"]: r for r in jl(OUT_J)}
    items = []
    for k, g in G.items():
        if g.get("G") is None or k not in v1 or "error" in v1[k]:
            continue
        c = csvr.get(k, {})
        src = [n for n, key in (("깜빡임", "flash"), ("적색", "red"), ("패턴", "pattern")) if c.get(key) == key]
        items.append({"id": k, "set": "South " + ("위험" if c.get("dangerous") == "dangerous" else "안전"), "G": g["G"], "v1": v1[k]["labels"], "src": src})
    for r in json.loads((ROOT / "data/hazard_library/index.json").read_text(encoding="utf-8")):
        if r["origin"] != "South 2021":
            items.append({"id": r["id"], "set": r["origin"], "G": r["G"], "v1": r["v1"] or [], "src": r["src_label"]})
    cells = ["둘 다 위험", "G 만 위험", "v1 만 위험", "둘 다 안전"]

    def cell(a, b):
        return cells[0] if a and b else cells[1] if a else cells[2] if b else cells[3]
    L = ["# G(우리) × v1(팀원) 판정 2×2 (scripts/agree_2x2.py)", "",
         f"> 항목 {len(items)} · 출처 라벨 South = PhotosensitivityPal(자동 검출기, 사람 아님) · Kaya = Kaya 도구 · 조건 폭 ≤ 640 · 재생 없음", ""]
    sets = ["South 안전", "South 위험", "Kaya 2025", "사용자 제공"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    for kind_i, kind in enumerate(["아무 위험", "깜빡임", "적색", "패턴"]):
        L += [f"## {kind}", "", "| 세트 | " + " | ".join(cells) + " | n |", "|---|---|---|---|---|---|"]
        mat = collections.Counter()
        for s in sets:
            sub = [it for it in items if it["set"] == s]
            if not sub:
                continue
            cnt = collections.Counter()
            for it in sub:
                a = bool(it["G"]) if kind == "아무 위험" else kind in groups(it["G"])
                b = bool(it["v1"]) if kind == "아무 위험" else kind in groups(it["v1"])
                cnt[cell(a, b)] += 1; mat[(s, cell(a, b))] += 1
            L.append(f"| {s} | " + " | ".join(str(cnt[c]) for c in cells) + f" | {len(sub)} |")
        L.append("")
        ax = axes[kind_i]
        import numpy as np
        bottoms = np.zeros(len(sets))
        cols = {"둘 다 위험": "#26262B", "G 만 위험": "#E0A100", "v1 만 위험": "#9AA0AA", "둘 다 안전": "#EEE8D8"}
        for c in cells:
            v = np.array([mat[(s, c)] for s in sets], float)
            tot = np.array([max(1, sum(mat[(s, cc)] for cc in cells)) for s in sets], float)
            ax.barh(sets, v / tot * 100, left=bottoms, color=cols[c], label=c, edgecolor="white", linewidth=1.5)
            for yi, (vv, pct, bb) in enumerate(zip(v, v / tot * 100, bottoms)):
                if pct >= 7:
                    ax.text(bb + pct / 2, yi, f"{int(vv)}", ha="center", va="center", fontsize=10, color="white" if c in ("둘 다 위험",) else "#222")
            bottoms += v / tot * 100
        ax.set_title(kind, fontsize=13); ax.set_xlim(0, 100); ax.invert_yaxis()
        if kind_i:
            ax.set_yticklabels([])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.tight_layout(); fig.savefig(ROOT / "checks/judge/agree_2x2.png", dpi=150); plt.close(fig)
    # 칸별 출처 라벨 · 라벨 구성 (아무 위험 기준)
    L += ["## 칸별 구성 (아무 위험 기준)", ""]
    for c in cells[:3]:
        sub = [it for it in items if cell(bool(it["G"]), bool(it["v1"])) == c]
        L += [f"### {c} — {len(sub)} 개", "",
              "- 세트: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(it["set"] for it in sub).most_common()),
              "- G 라벨: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(l for it in sub for l in groups(it["G"])).most_common()),
              "- v1 라벨: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(l for it in sub for l in groups(it["v1"])).most_common()),
              "- 출처 라벨(PSPal/Kaya): " + ", ".join(f"{k} {v}" for k, v in collections.Counter(l for it in sub for l in (it["src"] or ["없음"])).most_common()), ""]
    (ROOT / "checks/judge/agree_2x2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (ROOT / "checks/judge/agree_2x2_items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run() if "--run" in sys.argv else report()
