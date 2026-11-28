"""제출용 코드 묶음 — 판정기는 버전별, 생성기·학습 모델·검증·뷰어는 목적별로 모은다.

    python scripts/build_submission.py <출력 폴더>

영상·데이터·체크포인트는 넣지 않는다(재배포 금지 자료 포함). 팀원 원본(J1)은 git 기준점 커밋 810a3d7 에서 그대로 꺼낸다.
각 폴더에 README(목적 · 버전 · 무엇을 바꿨나 · 결과 기록 위치)를 쓰고, 맨 위 README 에 전체 색인을 쓴다.
"""
from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, SC = ROOT / "src", ROOT / "scripts"

PLAN = [
 ("01_판정기_버전별/J0_규칙판정기_measure", "11-08~11-13", "우리 첫 판정기 — 휘도·적색 깜빡임 D1~D4, 줄무늬 빠른 판정",
  "ITU-R BT.1702-3 문구를 설계 결정 D1~D4 로 코드화. pse-test-media(Trace Center)로 외부 검증, 코드 리뷰로 버그 6건 수정(LESSONS A14).",
  "checks/rules/, docs/RULES_SPEC.md, docs/CRITERIA.md",
  [SRC / "lumi_synth/measure.py", SRC / "lumi_synth/stripe_freq.py", SC / "validate_rules_pse.py", SC / "validate_red_pse.py", SC / "validate_extended_iris.py", SC / "validate_jv24.py"]),
 ("01_판정기_버전별/J1_팀원판_v1_원본", "11-23 (원본 495460d)", "팀원 Partial B2 판정기 — 7라벨, 패턴은 고정 직선 108개",
  "수정 없는 원본(git 기준점 810a3d7 에서 추출). 비교 기준선.",
  "docs/JUDGE_V2.md §1, checks/judge/south_partial_2026-11-24.md", "GIT:810a3d7:src/lumi_judge"),
 ("01_판정기_버전별/J2_v2_면적수정", "11-24", "v1 + 면적 정의 수정(설정 두 줄)",
  "config.py 의 pattern_area_from_mask=True, pattern_area_radial=True. 면적 = 실제 줄무늬 마스크. 오탐 41 → 2(checks/judge/pattern_diag.md). 코드는 J3 폴더의 lumi_judge 와 같은 파일(설정만 다름).",
  "checks/judge/pattern_diag.md, checks/judge/pattern_trace.md", [SRC / "lumi_judge/config.py", SRC / "lumi_judge/spatial_mask.py"]),
 ("01_판정기_버전별/J3_G_격자판정기", "11-24~11-27", "G — 픽셀에서 재고 격자로 설명. F1 휘도·F2 적색·F3 연장·P1 정지 패턴·P2 변화 패턴",
  "FFT 후보 → 격자 → 줄무늬 법선 경로 쌍 세기(팀원과 같은 커널) + 규칙성. P2 = 칸별 위상 속도로 흐름 면제. 품질·시각도 적응(quality.py, 기본 꺼짐).",
  "docs/GRID_JUDGE_DESIGN.md, docs/JUDGE_V2.md 변경 기록, checks/judge/pattern_conformance.md, pattern_motion_conformance.md, checks/library/, checks/judge/agree_2x2.md",
  [SRC / f"lumi_judge/{n}" for n in ("grid_flash.py", "grid_pattern.py", "grid_motion.py", "grid_judge.py", "grid_render.py", "quality.py", "gpu_kernel.py", "gpu_profiles.py", "cpu_limit.py", "__init__.py", "SOURCE.md")]),
 ("02_생성기_목적별/S0_오라클_규칙합성", "11-08~11-09", "규칙으로 위험 빛 합성(오라클) — GAN 학습 바탕·규칙 생성기 검증",
  "선형 빛 더하기 X = Y + M·Δ. 마스크·시간 파형을 레시피로. GDR 의 val_rule(학습에 없던 생성기) 정답.",
  "docs/ORACLE.md, checks/oracle/", [SRC / "lumi_synth/oracle.py", SRC / "lumi_synth/dynamic.py", SRC / "lumi_synth/lumi_geometry_motion.py", SC / "make_oracle_dataset.py"]),
 ("02_생성기_목적별/S1_GAN_조건부생성기", "11-05~11-16", "판정 규칙을 목표로 위험 빛을 만드는 조건부 GAN(휘도·적색·줄무늬)",
  "E1(Barbu 방식) 붕괴 → E2 판정 목표 → v0/v1 → 768×432 시드·λ_div. 체크포인트 목록은 docs/MODELS.md.",
  "docs/GAN.md, docs/RESEARCH_NARRATIVE.md, checks/gan/", [SRC / "lumi_synth/gan.py", SRC / "lumi_synth/generate.py", SC / "train_gan.py", SC / "run_gan_sweep.py", SC / "eval_gan.py", SC / "make_gan_dataset.py", SC / "make_gdr_dataset.py", SC / "gdr_common.py"]),
 ("02_생성기_목적별/S2_hazard7_팀원기준합성", "11-19", "팀원 판정표 7종을 규칙 합성 + 아핀 층 정답(A, B) — CorrNet 학습 데이터 big1",
  "바탕 South 안전·BBB·합성 그래픽, test = Sintel. 라벨 = 재디코드 후 팀원 판정기.",
  "docs/CORRNET_TECH_REPORT.md §1, checks/hazard7/", [SRC / "lumi_synth/hazard7.py", SC / "make_hazard7_dataset.py", SC / "export_hazard7.py"]),
 ("02_생성기_목적별/S3_규격시험_생성", "11-24~11-25", "ITU 원문 조건으로 정답이 정해진 시험 영상 — 정지 패턴 21 · 움직이는 패턴 16 · 시퀀스",
  "판정기와 독립된 정답(원문 조건으로 생성).", "checks/judge/pattern_conformance.md, pattern_motion_conformance.md",
  [SC / "pattern_conformance.py", SC / "pattern_motion_conformance.py", SC / "make_seq_figs.py"]),
 ("03_학습모델/M1_RoiNet_Corrector", "11-14~11-16", "G 데이터로 위험 튜브 탐지(RoiNet)·튜브 안 보정(Corrector) — 학습 가능성 검증",
  "합격선 결과 전 고정. v5 에서 규칙 생성기 일반화 처음 합격.", "docs/GDR_VERIFY.md, checks/gdr/",
  [SRC / "lumi_synth/roi.py", SC / "train_roi.py", SC / "eval_roi.py", SC / "train_corrector.py", SC / "eval_corrector.py", SC / "eval_pipeline.py"]),
 ("03_학습모델/M2_HazNet", "11-17~11-18", "합성으로 배운 분류기가 실제 위험 영상에 통하는가",
  "실제 test AUC 0.767.", "checks/hazcls/a.md, b.md", [SRC / "lumi_synth/hazcls.py", SC / "train_hazcls.py", SC / "hazcls_cache.py", SC / "prepare_real_split.py"]),
 ("03_학습모델/M3_CorrNet_실패", "11-19~11-23", "위험을 덧씌운 층으로 보고 원본 복원 — 실제 영상에서 실패, 폐기",
  "사전 등록 A1~A8 중 A5 만 합격. 실패 원인·결정은 POSTMORTEM.", "docs/CORRNET_TECH_REPORT.md, docs/CORRECTION_POSTMORTEM_2026-11-23.md, checks/correction/",
  [SRC / "lumi_synth/corrnet.py", SC / "train_correction.py", SC / "eval_correction.py", SC / "eval_kaya.py", SC / "eval_safe_input.py", SC / "make_correction_figures.py"]),
 ("03_학습모델/M4_로지스틱회귀", "11-24", "교수님 제안 검증 — temporal FFT·격자·규칙 margin + 학습 가중치(PSPal 라벨 재현)",
  "사전 등록 d804320. flash AUC 0.780 → 0.967.", "docs/PREREG_FFT_RULES_ML_2026-11-24.md, checks/fft_rules_ml.md, checks/pspal_reimpl.md",
  [SC / "fft_rules_ml.py", SC / "report_lr.py", SC / "pspal_reimpl.py", SC / "probe_detection.py", SC / "make_lr_cases.py"]),
 ("03_학습모델/M5_팀원_새모델_빈칸", "작성 예정", "팀원이 시도 중인 판별 모델(RegNet 등) — 코드·결과 받으면 채움", "(빈칸)", "(빈칸)", []),
 ("04_검증_벤치마크", "11-26~11-27", "판정기 비교·회귀 시험·강건성·실제 위험 영상 분류",
  "벤치마크 42항목, 위험 분류 모음 186, G×v1 2×2, Kaya 놓침 진단, 강건성·씨앗·cpd 실험.",
  "checks/bench/, checks/library/, checks/judge/, checks/kaya_miss/",
  [SC / n for n in ("bench_build.py", "bench_run.py", "library_build.py", "agree_2x2.py", "kaya_miss_flash.py", "robustness_sweep.py", "flash_robustness.py", "seeds_sweep.py", "cpd_sweep.py", "south_v1_vs_g.py", "p2_heldout.py", "judge_south_partial.py", "judge_v2_pattern_diag.py", "judge_v2_pattern_trace.py", "grid_judge_parity.py", "eval_real_hazards.py")]),
 ("05_뷰어_그림", "11-25~11-27", "사람이 보고 비교하는 정지 프레임 뷰어 · 발표 그림",
  "재생 없음(정지 프레임만).", "data/agree_view (로컬 전용)",
  [SC / n for n in ("make_agree_viewer.py", "make_south_v1g_viewer.py", "make_cpd_viewer.py", "make_before_after.py", "make_logic_figs.py", "make_seq_figs.py")]),
]
DOCS = ["MODEL_TRAINING_FACTSHEET.md", "JUDGE_V2.md", "GRID_JUDGE_DESIGN.md", "LESSONS.md", "ML_ROLE.md", "PREREG_FFT_RULES_ML_2026-11-24.md",
        "CORRNET_TECH_REPORT.md", "CORRECTION_POSTMORTEM_2026-11-23.md", "GAN.md", "GDR_VERIFY.md", "RESEARCH_NARRATIVE.md", "MODELS.md", "STANDARDS.md", "PATTERN_LITERATURE.md"]


def git_extract(commit, path, dst):
    data = subprocess.run(["git", "archive", "--format=tar", commit, path], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():
            if m.isfile() and "__pycache__" not in m.name:
                out = dst / Path(m.name).name
                out.write_bytes(t.extractfile(m).read())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1]); code = out / "code"
    if code.exists():
        shutil.rmtree(code)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rows = []
    for folder, when, purpose, what, results, files in PLAN:
        d = code / folder; d.mkdir(parents=True, exist_ok=True)
        names = []
        if isinstance(files, str):
            _, c, p = files.split(":"); git_extract(c, p, d); names = sorted(x.name for x in d.iterdir())
        else:
            for f in files:
                if f.exists():
                    shutil.copy2(f, d / f.name); names.append(f.name)
                else:
                    print("없음:", f)
        (d / "README.md").write_text(
            f"# {folder.split('/')[-1]}\n\n- 시기: {when}\n- 목적: {purpose}\n- 무엇을·어떻게: {what}\n- 결과 기록(원 저장소 경로): {results}\n"
            f"- 파일: {', '.join(names) if names else '(빈칸 — 팀원 코드 받으면 채움)'}\n", encoding="utf-8")
        rows.append((folder, when, purpose, len(names)))
    dd = out / "docs"; dd.mkdir(exist_ok=True)
    for n in DOCS:
        if (ROOT / "docs" / n).exists():
            shutil.copy2(ROOT / "docs" / n, dd / n)
    L = ["# LUMI 제출 코드 묶음", "", f"> 원 저장소 lumi-lab-ryujungho2-collab 커밋 `{commit}` 기준. 영상·데이터·체크포인트는 넣지 않음(South·Kaya 재배포 금지, 위험 자극).",
         "> 판정기는 **버전별**(J0 → J3), 생성기·학습 모델은 **목적별**. 폴더마다 README 에 목적·변경·결과 기록 위치.", "",
         "| 폴더 | 시기 | 목적 | 파일 수 |", "|---|---|---|---|"] + [f"| `{f}` | {w} | {p} | {n} |" for f, w, p, n in rows]
    L += ["", "## 판정기 계보", "", "J0 우리 규칙 판정기(깜빡임) → J1 팀원 Partial B2 원본(7라벨) → J2 면적 정의만 수정(오탐 41→2) → J3 격자 판정기 G(패턴 경로 확인·규칙성·P2 흐름 면제·근거 문장)", "",
          "## 실행 환경", "", "- Python 3.14.7 · PyTorch 2.15.0+cu132 · NumPy 2.5.4 · PyAV 19.0.2(NVDEC 디코드) · CuPy 14.2.0(선택, G 쌍 세기 커널) · matplotlib · RTX 5080 16 GB에서 실행", "- G 판정: `from lumi_judge.grid_judge import judge_video` (J3 폴더 + 원 저장소 src 구조 필요)",
          "", "## 문서", "", "`docs/` — 사실표(모든 학습 수치 출처), 판정기 변경 기록, 실패 기록(LESSONS), 사전 등록, 기술 보고서."]
    (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
