"""G 가 놓친 Kaya 4 개(kaya_2·8·10·15) 깜빡임 진단 — 칸별 전이 횟수 · 면적 · 밝기 변화 그래프.

    python scripts/kaya_miss_flash.py

무엇을 보나
  1) G(F1, 규격 그대로) 판정: 1 초 최대 깜빡임, 화면 전이 순간의 방향별 면적
  2) 면적 문턱 민감도: AREA_LIMIT 25 % → 15 · 10 · 5 % 로 낮추면 위험이 되는가 (원인 분리용 — 규격 변경 아님)
  3) 칸별 1 초 최대 전이 횟수(칸 안 픽셀 평균): '국소적으로는 깜빡이는가'
  4) 프레임 평균 휘도 · 직전 프레임 대비 |ΔL| ≥ 20 cd/m² 픽셀 비율
  5) kaya_15 는 적색(F2)도
Kaya 도구 구간(out/<n>/correction_info.txt 'Original flashes')을 회색으로 칠함.
출력: checks/kaya_miss/<id>.png · checks/kaya_miss/summary.md (정지 프레임은 공개 저장소에 넣지 않음 — data/kaya_miss/ 로컬)
⚠️ 재생 없음.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from bench_run import decode  # noqa: E402
import lumi_judge.grid_flash as GF  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
IDS = ["2", "8", "10", "15"]
OUT = ROOT / "checks" / "kaya_miss"; LOC = ROOT / "data" / "kaya_miss"
C_UP, C_DN, C_G = "#2a6fdb", "#e07b00", "#444444"


def kaya_intervals(n):
    t = (ROOT / f"data/real/kaya2025/extracted/out/{n}/correction_info.txt").read_text(encoding="utf-8", errors="ignore")
    return [(k, int(a), int(b)) for k, a, b in re.findall(r"\('(general|red|both)', (\d+), (\d+)\)", t.split("Corrected flashes")[0])]


@torch.no_grad()
def analyse(n):
    p = next((ROOT / "data/real/kaya2025/extracted").glob(f"{n}.*"))
    x, fps = decode(p)
    T = len(x)
    xt = torch.from_numpy(np.ascontiguousarray(x)).cuda()
    lum = GF.luminance_cd(xt)
    signed = GF.pixel_transitions(lum)
    c = GF.concurrency_frames(fps); w = GF.window_frames(fps)
    res = {"id": f"kaya_{n}", "fps": round(fps, 2), "frames": T, "size": f"{x.shape[2]}x{x.shape[1]}"}
    sens = {}
    for lim in (0.25, 0.15, 0.10, 0.05):
        GF.AREA_LIMIT = lim
        e, a_up, a_dn = GF.screen_transitions(signed, c)
        cnt = GF.window_counts(e, fps)
        sens[lim] = {"e": e, "cnt": cnt, "max_flashes": float(cnt.max()) / 2 if len(cnt) else 0.0}
    GF.AREA_LIMIT = 0.25
    a_up, a_dn = GF.screen_transitions(signed, c)[1:]
    # 칸별 1 초 최대 전이(칸 안 픽셀 평균)
    gr, gc = GF.grid_shape(x.shape[1], x.shape[2], 32)
    frac = torch.nn.functional.adaptive_avg_pool2d((signed != 0).float()[:, None], (gr, gc))[:, 0]      # [T,gr,gc]
    cs = torch.cat([torch.zeros_like(frac[:1]), torch.cumsum(frac, 0)])
    idx = torch.arange(T, device=frac.device)
    win = cs[torch.clamp(idx + w, max=T)] - cs[idx]                                                    # [T,gr,gc]
    cell_max = win.max(0).values.cpu().numpy()
    # 픽셀 단위: 1 초 창 전이 7 회 이상인 픽셀 비율의 최대(국소 깜빡임 면적)
    sp = (signed != 0).to(torch.int16)
    pc = torch.cat([torch.zeros_like(sp[:1]), torch.cumsum(sp, 0)])
    best_local = 0.0; best_t = 0
    for t in range(0, max(1, T - w + 1), max(1, w // 4)):
        f = float(((pc[min(T, t + w)] - pc[t]) >= 7).float().mean())
        if f > best_local:
            best_local, best_t = f, t
    mean_l = lum.flatten(1).mean(1).cpu().numpy()
    d = (lum[1:] - lum[:-1]).abs()
    big = torch.cat([torch.zeros(1, device=lum.device), (d >= 20).flatten(1).float().mean(1)]).cpu().numpy()
    dark_ok = torch.cat([torch.zeros(1, device=lum.device),
                         ((d >= 20) & (torch.minimum(lum[1:], lum[:-1]) < 160)).flatten(1).float().mean(1)]).cpu().numpy()
    res.update({"G_max_flashes": sens[0.25]["max_flashes"], "sens": {f"{int(k*100)}%": v["max_flashes"] for k, v in sens.items()},
                "peak_area_up_pct": round(100 * float(a_up.max()), 1), "peak_area_dn_pct": round(100 * float(a_dn.max()), 1),
                "local7_area_pct": round(100 * best_local, 1), "local7_t_s": round(best_t / fps, 2),
                "cell_max_per_s": round(float(cell_max.max()), 1),
                "big_dL_peak_pct": round(100 * float(big.max()), 1), "big_dL_dark_peak_pct": round(100 * float(dark_ok.max()), 1),
                "mean_lum_range": [round(float(mean_l.min()), 1), round(float(mean_l.max()), 1)]})
    if n == "15":
        r = GF.judge_red(x, fps)
        res["red_max_flashes"] = r["max_flashes"]; res["red_peak_area_pct"] = r["evidence"]["peak_area_pct"] if "evidence" in r and "peak_area_pct" in r["evidence"] else round(100 * float(np.maximum(r["area_up"], r["area_down"]).max()), 1)
        res["red_max_duv"] = r.get("evidence", {}).get("max_delta_uv", r.get("max_delta_uv"))
    # 로컬 정지 프레임(국소 깜빡임 최대 시점)
    LOC.mkdir(parents=True, exist_ok=True)
    plt.imsave(LOC / f"kaya_{n}_still_{best_t}.png", x[best_t][..., ::-1])
    del xt, lum, signed, sp, pc, frac, cs, win; torch.cuda.empty_cache()
    return res, sens, a_up, a_dn, cell_max, mean_l, big, dark_ok, fps


def plot(n, res, sens, a_up, a_dn, cell_max, mean_l, big, dark_ok, fps):
    T = len(a_up); t = np.arange(T) / fps
    iv = kaya_intervals(n)
    fig = plt.figure(figsize=(15, 9.5)); gsp = fig.add_gridspec(3, 3, width_ratios=[2.2, 2.2, 1.6])
    shade = lambda ax: [ax.axvspan(a / fps, (b + 1) / fps, color="#bbbbbb", alpha=.35, lw=0) for _, a, b in iv]
    ax = fig.add_subplot(gsp[0, :2]); shade(ax)
    ax.plot(t, 100 * a_up, color=C_UP, lw=1.4, label="밝아지는 전이 면적")
    ax.plot(t, 100 * a_dn, color=C_DN, lw=1.4, label="어두워지는 전이 면적")
    for lim, ls in ((25, "-"), (10, ":")):
        ax.axhline(lim, color=C_G, ls=ls, lw=1); ax.text(t[-1], lim, f" {lim}%", va="center", fontsize=9)
    ev = sens[0.25]["e"]; ax.plot(t[ev != 0], np.full((ev != 0).sum(), 98), "v", color=C_G, ms=6, label="G 화면 전이(25%)")
    ax.set_ylim(0, 100); ax.set_ylabel("화면 대비 면적 (%)"); ax.legend(loc="upper left", fontsize=9, ncol=3, frameon=False)
    ax.set_title(f"kaya_{n} — 픽셀 전이(20 cd/m²·어두운 쪽 <160) 방향별 면적 · 회색 = Kaya 도구 구간", fontsize=11, loc="left")
    ax = fig.add_subplot(gsp[1, :2]); shade(ax)
    for lim, col, ls in ((0.25, C_G, "-"), (0.15, "#7a4fc9", "--"), (0.10, "#1a9e77", "-."), (0.05, "#c2185b", ":")):
        ax.plot(t, sens[lim]["cnt"], color=col, ls=ls, lw=1.5, label=f"면적 문턱 {int(lim*100)}% (최대 {sens[lim]['max_flashes']:.1f} 회/초)")
    ax.axhline(7, color="#d62728", lw=1); ax.text(t[-1], 7, " 위험(7 전이)", va="center", fontsize=9, color="#d62728")
    ax.set_ylabel("1 초 창 화면 전이 수"); ax.legend(loc="upper left", fontsize=9, ncol=2, frameon=False)
    ax = fig.add_subplot(gsp[2, :2]); shade(ax)
    ax.plot(t, 100 * big, color=C_UP, lw=1.2, label="직전 프레임 대비 |ΔL| ≥ 20 cd/m² 픽셀 (%)")
    ax.plot(t, 100 * dark_ok, color=C_DN, lw=1.2, label="그중 어두운 쪽 < 160 cd/m² (%)")
    ax.set_ylabel("픽셀 비율 (%)"); ax.set_xlabel("시간 (초)")
    ax2 = ax.twinx(); ax2.plot(t, mean_l, color=C_G, lw=.8, alpha=.6); ax2.set_ylabel("평균 휘도 cd/m² (회색 선)", color=C_G)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax = fig.add_subplot(gsp[:2, 2])
    im = ax.imshow(cell_max, cmap="magma", vmin=0, vmax=max(8, float(cell_max.max())))
    gr, gc = cell_max.shape
    for r in range(gr):
        for q in range(gc):
            if cell_max[r, q] >= 7:
                ax.add_patch(plt.Rectangle((q - .5, r - .5), 1, 1, fill=False, ec="#2ecc71", lw=1))
    ax.set_title("칸별 1 초 최대 전이 수\n(칸 안 픽셀 평균, 초록 = 7 이상)", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=.046, shrink=.8)
    ax = fig.add_subplot(gsp[2, 2]); ax.axis("off")
    s = res
    lines = [f"G 판정(규격): 1초 최대 {s['G_max_flashes']:.1f} 회 → {'위험' if s['G_max_flashes'] > 3 else '안전'}",
             "면적 문턱별 최대 깜빡임/초: " + " · ".join(f"{k} {v:.1f}" for k, v in s["sens"].items()),
             f"전이 면적 최대: 밝아짐 {s['peak_area_up_pct']}% · 어두워짐 {s['peak_area_dn_pct']}%",
             f"1초 7전이 이상 픽셀 최대 면적: {s['local7_area_pct']}% ({s['local7_t_s']}초~)",
             f"칸 최대 1초 전이: {s['cell_max_per_s']}",
             f"|ΔL|≥20 픽셀 최대 {s['big_dL_peak_pct']}% (어두운쪽<160: {s['big_dL_dark_peak_pct']}%)",
             f"평균 휘도 범위 {s['mean_lum_range'][0]}–{s['mean_lum_range'][1]} cd/m²",
             f"{s['fps']} fps · {s['frames']} 프레임 · {s['size']}"]
    if "red_max_flashes" in s:
        lines.append(f"적색 F2: 최대 {s['red_max_flashes']:.1f} 회/초 · 면적 {s['red_peak_area_pct']}% · Δu′v′ {s['red_max_duv']}")
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=9)
    fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"kaya_{n}.png", dpi=110); plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for n in IDS:
        out = analyse(n)
        plot(n, *out)
        r = out[0]; r["kaya_intervals"] = kaya_intervals(n); rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    (OUT / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
