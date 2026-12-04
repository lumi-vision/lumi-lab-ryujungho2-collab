"""Apple Video Flashing Reduction — MATLAB 참조 구현(apple/VideoFlashingReduction, MIT)의 줄 단위 파이썬 이식.
원본: VideoProcesser.m · RiskComputePass0/1/2.m · GammaKernelFunction.m · AlgorithmParameters/UFMKernels03.mat
대응: 각 함수 머리말에 원본 파일·줄을 적음. 원본과 다른 점(의도적):
  (1) 적응 밝기 a 가 0 이면 대비 계산이 0 나누기 → NaN 이 이후 모든 프레임으로 퍼짐. a 에 1e-6 하한을 둠(검은 화면으로 시작하는 영상 대비).
  (2) 출력 인코딩: MATLAB VideoWriter MPEG-4 Quality 100 대신 libx264 crf 18(비교 실험의 다른 방법과 같게).
사용:
  risk = run(src)                      # 위험 점수만 (프레임별 0–100) — 독립 판정기
  risk = run(src, dst)                 # 감광 영상까지 쓰기
"""
import math
from pathlib import Path

import av
import numpy as np
import scipy.io as sio

P = Path(__file__).resolve().parent / "apple_vfr" / "VideoFlashingReduction_MATLAB" / "AlgorithmParameters"
_K = sio.loadmat(str(P / "UFMKernels03.mat"))["UFMKernels"]          # (3 크기, 5 밝기, 7 fps) — VideoProcesser.m 12행


def gamma_kernel(fps, shape=2.0, scale=0.15):
    """GammaKernelFunction.m — 누적합/fps 가 0.99 를 넘을 때까지."""
    div = [1, 1, 2, 6, 24, 120, 720, 5040][int(shape) - 1]
    t, out = 0.0, []
    while sum(out) / fps <= 0.99:
        t += 1.0 / fps
        out.append(math.exp(-(t / scale)) * scale ** -shape * t ** (-1 + shape) / div)
    return np.array(out)


class VFR:
    """VideoProcesser.m 36–96행의 매개변수·버퍼."""

    def __init__(self, fps, luma_scaler=200.0, area=621.0):
        self.fps = int(round(fps))
        self.luma = luma_scaler
        self.std_sizes = [6, 20, 45]; self.std_nits = np.array([0.2, 1, 10, 150, 500]); std_fr = [24, 25, 30, 50, 60, 90, 120]
        gain, self.ep_exp, cA = 1.0, 2, 0.263
        self.muadapt = 1 - math.exp(-1 / (1.0 * self.fps)); self.mumit = 1 - math.exp(-1 / (2.0 * self.fps))
        fr_i = int(np.argmin([abs(f - self.fps) for f in std_fr]))
        eq = math.sqrt(area * 1.6); sz_i = int(np.argmin([abs(s - eq) for s in self.std_sizes]))
        self.kernels = [np.asarray(_K[sz_i, j, fr_i], float).ravel() for j in range(_K.shape[1])]   # UFMKernels(sz,:,fr)
        self.cbuf = [np.zeros_like(k) for k in self.kernels]
        self.epk = gamma_kernel(self.fps)
        self.ebuf = np.zeros((len(self.kernels), len(self.epk))); self.ebuf2 = np.zeros_like(self.ebuf)
        self.resp_adjust = ((eq / self.std_sizes[sz_i]) ** (2 * cA)) * (gain / self.fps ** (1 / self.ep_exp))
        self.adapt = None; self.mit = None

    def mitigate(self, rgb_lin):
        """RiskComputePass0.m 30–44행 — 앞 프레임에서 정한 세기·적응 밝기로 화면 전체를 대비·밝기 함께 줄임."""
        if not self.mit:
            return rgb_lin
        ar = self.adapt / self.luma; c = lf = 1 - self.mit
        return np.clip(lf * c * (rgb_lin - ar) + lf * ar, 0, 1)

    def step(self, apl):
        """RiskComputePass1.m + RiskComputePass2.m — 프레임 평균 밝기(APL, 0–1) → 위험 점수(0–100), 다음 프레임 감광 세기 갱신."""
        L = max(apl * self.luma, 0.0)                                          # Pass1 18–19행
        self.adapt = L if self.adapt is None else self.muadapt * L + (1 - self.muadapt) * self.adapt
        a = max(self.adapt, 1e-6)                                              # (다른 점 1)
        contrast = (L - a) / a
        resp, resp_n = [], []
        for c, k in enumerate(self.kernels):                                   # Pass1 28–37행
            self.cbuf[c] = np.r_[self.cbuf[c][1:], contrast]
            resp.append(float(np.sum(self.cbuf[c] * k[::-1])))
            r2 = float(np.sum(self.cbuf[c] * k))
            resp_n.append(r2 / math.sqrt(float(np.sum(self.cbuf[c] ** 2)) * float(np.sum(k ** 2)) + 1e-7))
        ep, ep2 = [], []
        for i in range(len(resp)):                                             # Pass2 22–31행
            self.ebuf[i] = np.r_[self.ebuf[i][1:], resp[i] ** self.ep_exp]
            self.ebuf2[i] = np.r_[self.ebuf2[i][1:], resp_n[i] ** self.ep_exp]
            ep.append(float(np.sum(self.ebuf[i] * self.epk[::-1])) ** (1 / self.ep_exp))
            ep2.append(float(np.sum(self.ebuf2[i] * self.epk[::-1])) ** (1 / self.ep_exp))
        ln = math.log10(a); ls = np.log10(self.std_nits)                        # Pass2 35–54행 (로그 밝기 선형 보간)
        if ln < ls[0]:
            E = ep[0]
        elif ln >= ls[-1]:
            E = ep[-1]
        else:
            j = int(np.searchsorted(ls, ln, side="right")) - 1
            E = ep[j] + (ln - ls[j]) * (ep[j + 1] - ep[j]) / (ls[j + 1] - ls[j])
        E *= self.resp_adjust; E2 = ep2[4]                                     # 55–56행
        vfml = 100 * (1 - math.exp(-((-33 + E) / 200) ** 3)) if E > 33 else 0.0   # 60–66행
        risk = vfml if E2 > 1.8 else 0.0                                       # 73–76행
        m = max(0.0, min(1.0, math.log10(risk) * 0.5)) if risk > 0 else 0.0    # 80–86행
        if self.mit is not None and m < self.mit:                              # 88–93행
            m = m * self.mumit + self.mit * (1 - self.mumit)
            if m < 0.01:
                m = 0.0
        self.mit = m
        return risk, m


def run(src, dst=None, luma_scaler=200.0, area=621.0):
    risks, mits = [], []
    with av.open(str(src)) as c:
        st = c.streams.video[0]; fps = float(st.average_rate)
        vfr = VFR(fps, luma_scaler, area)
        out = None
        if dst:
            out = av.open(str(dst), "w"); so = out.add_stream("libx264", rate=st.average_rate)
            so.width, so.height, so.pix_fmt = st.codec_context.width, st.codec_context.height, "yuv420p"; so.options = {"crf": "18"}
        for f in c.decode(video=0):
            rgb = f.to_ndarray(format="rgb24").astype(np.float64)
            lin = (rgb / 255.0) ** 2.2                                         # Pass0 21행
            apl = float(np.mean(0.299 * lin[..., 0] + 0.587 * lin[..., 1] + 0.114 * lin[..., 2]))
            if out is not None:
                o = np.round((vfr.mitigate(lin) ** (1 / 2.2)) * 255).astype(np.uint8)   # Pass0 47행 (uint8 반올림)
                for p in so.encode(av.VideoFrame.from_ndarray(o, format="rgb24")):
                    out.mux(p)
            r, m = vfr.step(apl); risks.append(r); mits.append(m)
        if out is not None:
            for p in so.encode():
                out.mux(p)
            out.close()
    return np.array(risks), np.array(mits)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    r, m = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"프레임 {len(r)} · 위험>0 {int((r > 0).sum())} · 최대 위험 {r.max():.1f} · 최대 감광 세기 {m.max():.2f}")
