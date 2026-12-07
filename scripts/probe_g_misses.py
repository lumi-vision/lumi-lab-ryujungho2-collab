"""G 가 놓친 위험 라벨 프레임 몇 장을 단계별로 열어 봄(씨앗 경로·쌍 수·규칙성) — 그림은 로컬 scratch 전용(재배포 금지 자료 포함 가능).
    python scripts/probe_g_misses.py ZIP OUTDIR
"""
import json, sys, zipfile, collections
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
_argv = sys.argv; sys.argv = sys.argv[:1]                     # make_before_after 가 import 때 argv[1] 을 출력 폴더로 씀
import south_v1_vs_g as SV  # noqa: E402  (src/lumi_judge = deliver/lumi12 와 grid_pattern·gpu_kernel 동일)
from eval_team_testset import crop_bars  # noqa: E402
sys.argv = _argv
from lumi_judge import grid_pattern as GP  # noqa: E402
from lumi_judge.grid_flash import luminance_cd  # noqa: E402
from lumi_judge.config import PSEConfig  # noqa: E402


def main(zp, outd):
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(outd); out.mkdir(parents=True, exist_ok=True)
    D = ROOT / "checks/team_testset"
    v11 = {json.loads(l)["path"]: json.loads(l)["raw"] for l in open(D / "frames_v11_raw.jsonl", encoding="utf-8")}
    rs = [json.loads(l) for l in open(D / "diag_g.jsonl", encoding="utf-8")]
    miss = [r for r in rs if r["label"] == 1 and not r["g"] and v11[r["path"]]["st"]]
    miss.sort(key=lambda r: -v11[r["path"]]["area"])
    seen = set(); pick = []
    for r in miss:
        vid = r["path"].split("_f")[0][:24]
        if vid in seen:
            continue
        seen.add(vid); pick.append(r)
        if len(pick) == 12:
            break
    z = zipfile.ZipFile(zp); pse = GP._sdr(PSEConfig()); stats = collections.Counter()
    for k, r in enumerate(pick):
        im, _ = crop_bars(cv2.imdecode(np.frombuffer(z.read(r["path"]), np.uint8), cv2.IMREAD_COLOR))
        h, w = im.shape[:2]; G = GP.GridPatternJudge(h, w, cpd_lo=1.0)
        lum = luminance_cd(torch.from_numpy(np.ascontiguousarray(im))[None].cuda())[0]
        g = SV.g_decompose(G, lum)
        # 씨앗별 쌍 수·규칙성 (가장 큰 영역)
        print(k, r["ls"], r["path"][-40:], "1.1면적", round(v11[r["path"]]["area"], 2), "G:", g["why"], "max_raw", round(g["max_raw"], 2),
              [{kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in q.items()} for q in g["regions_tested"]][:3])
        stats[g["why"]] += 1
        b = im.copy(); rows, cols = g["_shape"]; ch, cw = h / rows, w / cols
        for rr, cc in g["_on"]:
            cv2.rectangle(b, (int(cc * cw), int(rr * ch)), (int((cc + 1) * cw), int((rr + 1) * ch)), (122, 210, 255), 1)
        for pts, good in g["_paths"]:
            if pts:
                p = np.array(pts)[:, ::-1].astype(np.int32)
                cv2.polylines(b, [p], False, (90, 158, 27) if good else (43, 57, 192), 2)
        cv2.putText(b, f"{k} {g['why']} raw {g['max_raw']:.2f}", (4, 16), 0, 0.5, (0, 255, 255), 1)
        cv2.imencode(".jpg", np.hstack([im, b]))[1].tofile(str(out / f"{k:02d}.jpg"))
    print(dict(stats))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
