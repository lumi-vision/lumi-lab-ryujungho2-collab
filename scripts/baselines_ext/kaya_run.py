"""Kaya et al. 2025 (samfatu/pse-detection-correction, BSD-3) 탐지 + 보정을 코드 그대로 실행하는 얇은 실행기.
원본 main.py → comparation_engine.analyse_video 는 결과 비교 영상 붙이기에 moviepy 를 쓰는데, 탐지·보정과 무관하므로
CustomVideo.analyse_video() + CorrectionEngine.apply_correction() 만 같은 순서로 부른다(나머지 원본 코드 수정 없음).
    python kaya_run.py <입력> <출력.mp4>
"""
import os
import sys
from pathlib import Path

K = Path(__file__).resolve().parent / "kaya_pse"
sys.path.insert(0, str(K))
os.chdir(K)                                                   # 원본 코드가 상대 경로를 씀
from custom_video import CustomVideo  # noqa: E402
from correction_engine import CorrectionEngine  # noqa: E402


def main(src, dst):
    v = CustomVideo(str(src))
    v.analyse_video()
    CorrectionEngine(video=v, output_path=str(dst)).apply_correction()
    print("KAYA_FLASHES", [(f[0], int(f[1]), int(f[2])) for f in v.flashes])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
