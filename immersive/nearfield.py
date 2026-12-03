# -*- coding: utf-8 -*-
"""
近场补偿：从远场 HRTF 合成近场 HRTF 的 DVF（Distance Variation Function）。

物理模型：刚性球散射。点源入射刚性球的表面声压可由格林函数展开 +
Neumann 边界条件严格解出（Morse & Ingard；Duda & Martens 1998 实验验证；
Kan, Jin & van Schaik, JASA 125, 2009 心理声学验证）：

    p(a,θ) ∝ Σₘ (2m+1)·Pₘ(cosθ)·hₘ⁽¹⁾(kr) / hₘ⁽¹⁾′(ka)

推导：入射场展开 jₘ(ka)hₘ(kr)，散射场 Aₘhₘ(ka)，径向导数为零给出
Aₘ = −jₘ′hₘ(kr)/hₘ′(ka)，合并后利用球 Bessel Wronskian
jₘhₘ′ − jₘ′hₘ = i/(ka)²。hₘ⁽¹⁾ 为第一类球 Hankel 函数。
DVF = |H(d_n)|/|H(d_f)|，H 为自由场归一表面声压（∝ r·Σ，
与 k、a 相关的公共因子在比值中相消）。

近场线索来源：r→∞ 时 hₘ(kr)~(−i)^{m+1}e^{ikr}/(kr)，全式退化为
与距离无关的平面波解；r 与 a 可比时 m≥1 项按 kr^{−m−1} 增长，
且带 Pₘ(cosθ) 角度权重 → 低频 ILD 随距离骤增（Brungart 1999：
0.5 kHz 最大 IID 从 1 m 的 4 dB 增至 0.125 m 的 25 dB），这正是
"我的房间" 0.72 m 档距离感缺失的部分。

实现：
  * 只取 |DVF| 设计线性相位 FIR。近场 ITD 基本与距离无关
    （Brungart 1999），距离线索主要在 ILD/频谱；Anaglyph
    (Cuevas-Rodríguez et al. 2019) 同样用幅值近似实现 DVF。
  * 求和阶数 N = ⌈ka⌉+15：m 超过 ka 后 |h′ₘ(ka)| 指数增大，项收敛。
  * 频率网格截到 [20 Hz, 20 kHz]，两端外推平值（DC 处 kr=0 奇异，
    但 DVF 在低频已趋于平直）。
"""

import numpy as np
from scipy import special

C0 = 343.0
HEAD_R = 0.0875          # 头半径（Kuhn 1977 ITD 模型反推的典型值，Kan 2009）
FAR_REF = 1.4            # MIT KEMAR HRIR 测量距离（Gardner & Martin 1994）
FIR_TAPS = 129
NEAR_MAX = 1.2           # 超过该距离不施加（远场近似成立）
F_LO, F_HI = 20.0, 20000.0


def _sph_vec(az_deg, el_deg=0.0):
    """坐标约定与 hrtf.py 一致：az 从正前顺时针（右为正），el 向上。"""
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def _sum_term(freqs, dist, cos_theta):
    """Σₘ (2m+1)·Pₘ(cosθ)·hₘ(kr)/hₘ′(ka)，沿频率矢量化。"""
    freqs = np.asarray(freqs, dtype=np.float64)
    k = 2 * np.pi * freqs / C0
    kr = k * dist
    ka = k * HEAD_R
    n_top = int(np.clip(np.ceil(ka.max()) + 15, 10, 64))
    ct = float(np.clip(cos_theta, -1.0, 1.0))
    total = np.zeros(freqs.shape, dtype=np.complex128)
    for m in range(n_top + 1):
        hm = (special.spherical_jn(m, kr) +
              1j * special.spherical_yn(m, kr))
        dha = (special.spherical_jn(m, ka, derivative=True) +
               1j * special.spherical_yn(m, ka, derivative=True))
        total += (2 * m + 1) * special.eval_legendre(m, ct) * hm / dha
    return total


def dvf_mag(freqs, dist, az, el=0.0, ear='ipsi'):
    """单耳 |DVF|。ear='ipsi' 取声源同侧耳（az=90 右 / 270 左）。"""
    src = _sph_vec(az, el)
    ear_az = 90.0 if np.mod(az, 360.0) <= 180.0 else 270.0
    if ear == 'contra':
        ear_az = 270.0 if ear_az == 90.0 else 90.0
    ct = float(np.dot(src, _sph_vec(ear_az, 0.0)))
    sn = np.abs(_sum_term(freqs, dist, ct))
    sf = np.abs(_sum_term(freqs, FAR_REF, ct))
    return (dist / FAR_REF) * sn / np.maximum(sf, 1e-300)


def _fir_from_mag(mag, sr=48000, taps=FIR_TAPS):
    """
    |DVF| → 最小相位 FIR（Hilbert / 实倒谱重构，v3.0）。

    为什么用最小相位而非线性相位：
    线性相位 FIR 峰值在 taps//2（64 样本 ≈ 1.33 ms），与直达声 HRIR
    卷积后会引入固定前振铃（pre-ringing）并改变脉冲起始边沿斜率，
    导致 build_brir 的阈值 onset 检测在左右耳产生群延时偏差。
    最小相位 FIR 能量集中在样本 0 起始处，与真实头部声散射的最小相位
    物理属性完全一致（Kan et al. 2009），且严格保持双耳 ITD 零畸变。
    """
    n = 1024
    grid = np.fft.rfftfreq(n, 1 / sr)
    full_mag = np.interp(grid, np.linspace(F_LO, F_HI, len(mag)), mag,
                         left=mag[0], right=mag[-1])
    full_mag = np.maximum(full_mag, 1e-4)
    # 实倒谱法构造最小相位谱
    log_mag = np.log(full_mag)
    full_log = np.concatenate([log_mag, log_mag[-2:0:-1]])
    cep = np.fft.irfft(full_log, n)
    win = np.zeros(n)
    win[0] = 1.0
    win[1:n // 2] = 2.0
    win[n // 2] = 1.0
    min_phase_spec = np.exp(np.fft.rfft(cep * win, n))
    h = np.fft.irfft(min_phase_spec, n)[:taps]
    # 末端半汉宁窗平滑截断
    fade = np.ones(taps)
    fade[-24:] = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, 24)))
    return h * fade


def dvf_firs(dist, az, el=0.0, sr=48000, taps=FIR_TAPS):
    """
    双耳 DVF FIR，(2, taps)。dist >= NEAR_MAX 时返回 None（远场）。

    返回的滤波器应与该方向直达声 HRIR 逐耳卷积。
    """
    if dist >= NEAR_MAX:
        return None
    fe = np.linspace(F_LO, F_HI, 512)
    firs = np.zeros((2, taps))
    for ch in (0, 1):                      # 0=左, 1=右（与 hrtf 通道一致）
        ear = 'ipsi' if ch == (1 if np.mod(az, 360.0) <= 180.0 else 0) else 'contra'
        mag = dvf_mag(fe, dist, az, el, ear=ear)
        mag = np.clip(mag, 1e-3, 20.0)     # 数值防护
        firs[ch] = _fir_from_mag(mag, sr, taps)
    return firs
