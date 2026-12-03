# -*- coding: utf-8 -*-
"""
房间声学：镜像声源法生成早期反射 BRIR + 频变衰减的扩散尾巴。

设计依据：
  * 直达声 + 早期反射都走 HRTF 卷积 → 保留方向线索（外部化、前后判别）
  * 晚期混响用左右独立噪声 → 低耳间相关（IACC≈0），符合扩散场统计特性
  * 混响时间随频率下降（空气吸收 + 软表面），这是真实房间的基本特征
"""

import itertools
import numpy as np
from scipy import signal

C0 = 343.0

# 各频带的 RT60 相对系数（低频更长、高频更短）
BAND_FACTOR = (1.20, 1.05, 0.86, 0.62)
BAND_EDGES = ((60, 250), (250, 900), (900, 4000), (4000, 15000))

# ISO 9613-1（20°C / 50%RH）纯空气吸收系数 dB/m（Table 1）
AIR_DB_M = ((1000.0, 0.005), (2000.0, 0.010), (4000.0, 0.030),
            (8000.0, 0.105), (16000.0, 0.36))


class Room:
    def __init__(self, w=4.0, d=5.0, h=2.7, rt60=0.6, lis_x_frac=0.465, wall_scale=None):
        self.w, self.d, self.h = w, d, h
        self.rt60 = rt60
        self.vol = w * d * h
        self.surf = 2 * (w * d + w * h + d * h)
        sa = 0.161 * self.vol / max(rt60, 0.05)      # Sabine 反推总吸声量
        self.alpha = float(np.clip(sa / self.surf, 0.02, 0.85))
        self.room_const = self.surf * self.alpha / (1 - self.alpha)
        self.r_crit = 0.141 * np.sqrt(self.room_const)
        # v5.0：轻微偏轴听位（默认 0.465*w 而非绝对 0.50*w），打破左右墙反射的绝对几何镜面对称，
        # 引入真实房间中的微到达时差与动态 ILD 波动（Catic et al., JASA 2015）。
        self._lis = np.array([w * float(lis_x_frac), d * 0.38, 1.20])
        # 六面墙差异化吸声倍率：(x_side, y_fb, z_floor_ceil)，围绕全局 Sabine alpha 归一化
        # 默认：侧墙中等、前后墙（窗帘/书架/银幕）较强吸声、地板/天花板（地毯+硬顶平均）差异化
        ws = wall_scale if wall_scale is not None else (0.92, 1.18, 0.90)
        self.alpha_xyz = tuple(float(np.clip(self.alpha * s, 0.03, 0.92)) for s in ws)
        self.refl_xyz = tuple(float(np.sqrt(max(1e-4, 1.0 - a))) for a in self.alpha_xyz)

    def listener(self):
        return self._lis.copy()

    def source(self, az, el, dist):
        a, e = np.radians(az), np.radians(el)
        v = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)]) * dist
        return self._lis + v

    def limits(self):
        return (self.w, self.d, self.h)


def _axis_images(s, lim, n):
    """
    一维盒子的镜像位置。两族：
        2kW + s   → 2|k| 次反射（k≠0），偶数次 → 方向不翻转
        2kW - s   → |2k-1| 次反射，奇数次 → 方向翻转
    返回 (坐标, 反射次数, 是否翻转)。翻转标志用于重建镜像源的朝向：
    每跨一面墙，垂直于该墙的方向分量翻转一次。
    """
    out = []
    for k in range(-n, n + 1):
        out.append((2 * k * lim + s, 2 * abs(k), False))
        out.append((2 * k * lim - s, abs(2 * k - 1), True))
    return out


def image_sources(p, room, max_order=2):
    """返回 (位置, 反射总阶数, 各轴翻转标志, 各轴反射次数)。"""
    lims = room.limits()
    n = max_order + 1
    ax = _axis_images(p[0], lims[0], n)
    ay = _axis_images(p[1], lims[1], n)
    az = _axis_images(p[2], lims[2], n)

    out, seen = [], set()
    for (x, nx, fx), (y, ny, fy), (z, nz, fz) in itertools.product(ax, ay, az):
        if nx + ny + nz > max_order:
            continue
        key = (round(x, 3), round(y, 3), round(z, 3))
        if key in seen:
            continue
        seen.add(key)
        out.append((np.array([x, y, z]), nx + ny + nz, (fx, fy, fz), (nx, ny, nz)))
    return out


def build_brir(hrtf, room, az, el, dist, sr=48000, taps=2880, order=2,
               air_abs=True, parts=False, spk_r=0.0, near_dvf=None):
    """
    单个虚拟扬声器的早期 BRIR（直达 + 镜像反射）。

    parts=True 时返回 (直接声, 反射声) 两个数组，便于分别定标：
    直达声决定响度基准，反射声强度决定早期 DRR。

    spk_r：声源有效辐射半径 (m)。>0 时对反射路径施加活塞式波束成形的
    一阶低通近似——真实音箱离轴高频滚降，直达声轴向全频带，反射声
    经墙面反射时辐射角大、高频暗，这是"音箱在远处"的音色签名。
    离轴角 α 按镜像几何求取：镜像源指向听者的射线与镜像轴向的夹角
    （镜像系统与真实系统几何全等，该角等于真实反射路径的辐射离轴角）。
    截止频率 fc = c/(2π·spk_r·sinα)（ka=1 波束成形起始频率，
    Acoustic Frontiers / 活塞指向性标准结论），一阶斜率近似平滑滚降。

    near_dvf：可选 (2, taps) 近场 DVF FIR（nearfield.dvf_firs），
    只施加于直达声路径——近场距离线索主要在直达声的 ILD/频谱
    （Brungart 1999：近场 ITD 与距离基本无关）。
    """
    lis = room.listener()
    src = room.source(az, el, dist)
    ir = np.zeros((2, taps))
    ir_d = np.zeros((2, taps))
    rx, ry, rz = room.refl_xyz
    face = (lis - src)
    face = face / (np.linalg.norm(face) + 1e-12)      # 声源朝向听者的轴向
    max_r = (taps / sr) * C0 + 1.5
    min_amp = 0.010 / max(dist, 0.4)

    for pos, n, flip, (nx, ny, nz) in image_sources(src, room, order):
        v = pos - lis
        r = float(np.linalg.norm(v))
        if r < 0.05 or r > 90 or (n > 0 and r > max_r):
            continue
        gain_n = (rx ** nx) * (ry ** ny) * (rz ** nz)
        if n >= 3 and (gain_n / r) < min_amp:
            continue
        d_az = np.degrees(np.arctan2(v[0], v[1])) % 360.0
        d_el = np.degrees(np.arcsin(np.clip(v[2] / r, -1, 1)))
        h = hrtf.get(d_az, d_el, interp=True)

        if air_abs and r > 2.0:
            h = air_attenuate(h, r, sr)

        # 反射路径的声源指向性：镜像轴向 = 真实轴向按各轴翻转标志镜像
        if spk_r > 0 and n > 0:
            axis_i = face * np.array([-1.0 if f else 1.0 for f in flip])
            ray = (lis - pos) / (r + 1e-12)
            cos_a = float(np.clip(np.dot(axis_i, ray), -1.0, 1.0))
            sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
            if sin_a > 1e-3:
                fc = C0 / (2 * np.pi * spk_r * sin_a)
                fc = min(max(fc, 1800.0), 20000.0)
                if fc < 19000.0:
                    b, a = signal.butter(1, fc / (sr / 2), 'low')
                    h = signal.lfilter(b, a, h, axis=-1)

        if n == 0 and near_dvf is not None:
            # 近场 DVF（最小相位 FIR）只作用于直达声
            h = np.stack([np.convolve(h[0], near_dvf[0]),
                          np.convolve(h[1], near_dvf[1])], axis=0)

        # v3.0/v5.0：差异化墙面频变吸声与二/三阶反射微扩散（Scattering Diffuser）
        if n > 0:
            # 前后墙（窗帘/书架/银幕）与地毯高频吸声更强，天花板更硬
            wall_fc_base = 8200.0 if ny > nx else (9800.0 if nz > 0 else 9000.0)
            fc_wall = max(2200.0, wall_fc_base * (0.76 ** (n - 1)))
            bw, aw = signal.butter(1, min(0.95, fc_wall / (sr / 2)), 'low')
            h = signal.lfilter(bw, aw, h, axis=-1)
            if n >= 2:
                # 二/三阶反射经过墙面粗糙度与家具散射，具备时间展宽（Time-smearing），
                # 串接全通扩散器平滑脉冲峰值，使早期反射自然过渡到晚期扩散场
                f_ap = 680.0 + 170.0 * ((int(round(d_az)) + 3 * n) % 9 - 4)
                w0 = 2 * np.pi * max(280.0, f_ap) / sr
                al = np.sin(w0) / (2 * 0.65)
                cw = np.cos(w0)
                b_ap = np.array([1 - al, -2 * cw, 1 + al]) / (1 + al)
                a_ap = np.array([1 + al, -2 * cw, 1 - al]) / (1 + al)
                h = signal.lfilter(b_ap, a_ap, h, axis=-1)

        # 取双耳更早到达的一侧（同侧耳）作为公共时间锚点，严格保持双耳 ITD
        on0 = int(np.argmax(np.abs(h[0]) > 0.08 * (np.abs(h[0]).max() + 1e-12)))
        on1 = int(np.argmax(np.abs(h[1]) > 0.08 * (np.abs(h[1]).max() + 1e-12)))
        on = min(on0, on1)
        d = max(0, int(round(r / C0 * sr)) - on)
        if d >= taps:
            continue
        end = min(taps, d + h.shape[-1])
        ir[:, d:end] += h[:, :end - d] * gain_n / r
        if n == 0:
            ir_d[:, d:end] += h[:, :end - d] * gain_n / r

    if parts:
        return ir_d, ir - ir_d
    return ir


def air_attenuate(h, r, sr=48000):
    """
    空气吸收：随距离的频变衰减（v2.2 改 ISO 9613-1 形式）。

    旧实现 `fc = 20000·exp(−0.055(r−2))` 一阶低通物理形式错误——空气吸收
    是随频率增长的 dB 损耗，不是截止频率，且量级偏大（cafe 3.3 m 处
    16 kHz 多衰 ~1.2 dB，ISO 真值仅 0.72 dB）。房间尺度（<10 m）下仅
    8 kHz 以上 octave 有效。数值在 ISO 频点间插值；>16 kHz 按 f² 外推
    （高频吸收 ∝ f² 的经典规律）。衰减器是纯幅值增益，频域直接相乘。
    """
    n_fft = 1 << int(np.ceil(np.log2(2 * h.shape[-1])))
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    fpts = [0.0] + [p[0] for p in AIR_DB_M] + [sr / 2]
    vpts = [0.0] + [p[1] for p in AIR_DB_M] + \
        [AIR_DB_M[-1][1] * (sr / 2 / AIR_DB_M[-1][0]) ** 2]
    att = np.interp(f, fpts, vpts)
    H = 10.0 ** (-(att * r) / 20.0)
    return np.fft.irfft(np.fft.rfft(h, n_fft, axis=-1) * H,
                         n_fft, axis=-1)[..., :h.shape[-1]]


def band_scale(ir, gains, sr=48000):
    """
    按 BAND_EDGES 给尾巴各频带乘增益（v2.3b 分带 DRR 校正用）。

    输入 ``ir`` 的时间轴必须在最后一维，即 (channels, samples)；
    若拿到的是 (samples, 2) 的混响尾巴，调用方需先转置。
    尾巴四个带在频率上不相交（60–250 / 250–900 / 900–4000 / 4000–15000），
    频域分带缩放互不串扰，可对每带独立标定电平。
    60 Hz 以下归入带 0、15 kHz 以上归入带 3。
    """
    n = ir.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(ir, nfft, axis=-1)
    f = np.fft.rfftfreq(nfft, 1 / sr)
    lows = [lo for lo, _ in BAND_EDGES]
    idx = np.clip(np.searchsorted(lows, f, side='right') - 1, 0, len(gains) - 1)
    G = np.take(np.asarray(gains, dtype=np.float64), idx)
    return np.fft.irfft(X * G, nfft, axis=-1)[..., :n]


def ic_target(f, fs):
    """
    尾巴耳间相关目标（物理参数基准.md §3.1，v2.2 实现）：
    fs 以下为模态区——声场相干，IC 高（0.85，低频结像稳定、有房间支撑）；
    fs 以上按扩散场 sinc 型下降（1 kHz≈0.35，4 kHz≈0.15）。
    依据：Dolby US20190379997A1 按频率控制 IC 的工程方案 + 扩散场 sinc 模型；
    晚期混响 IC 是外部化最强杠杆之一（Hoppe et al. JASA 2025）。
    """
    if fs is None:
        return 0.0
    if f <= fs:
        return 0.85
    lf = np.log2(np.clip(f, 1.0, None))
    return float(np.interp(lf,
                           [np.log2(fs), np.log2(1000.0),
                            np.log2(4000.0), np.log2(16000.0)],
                           [0.85, 0.35, 0.15, 0.12]))


def late_tail(rt60, sr=48000, seed=0, fs=None, onset_ms=0.0, ramp_ms=15.0,
              lf_ic_cap=None, lf_cap_s=None):
    """生成带频带衰减和耳间相关控制的真正 FDN 晚期尾巴。

    这里生成的是离线 IR，运行时仍由 ``dsp.Reverb`` 分块卷积。每个频带使用
    8 条互质延迟线和归一化 Hadamard 反馈矩阵；延迟线状态跨样本递归，因而
    不是旧版的有限次延迟噪声叠加。每个频带的双耳 FDN 输出拆成公共与
    差分分量，再按目标 IC 混合。
    """
    n_act = int(rt60 * 1.25 * sr)
    n_on = int(onset_ms * 1e-3 * sr)
    out = np.zeros((n_act + n_on, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    m = max(1, int(ramp_ms * 1e-3 * sr))
    ramp = np.linspace(0.0, 1.0, m) ** 2

    # 互质延迟线，范围覆盖早期晚期过渡；归一化 Hadamard 保证无损混合。
    delays = [max(17, int(round(v * 1e-3 * sr)))
              for v in (19.3, 23.9, 29.3, 37.1, 43.7, 53.3, 61.9, 73.1)]
    nline = len(delays)
    # 用 bin().count 而非 int.bit_count()：兼容 Python < 3.10（源码直跑场景）
    H = np.array([[1.0 if (bin(i & j).count('1') % 2 == 0) else -1.0
                   for j in range(nline)] for i in range(nline)]) / np.sqrt(nline)

    def _fdn(exc, band_rt):
        """单次短突发激励（Exponential Velvet Burst）通过有状态 FDN，返回双耳输出。

        修复 v4.1 全长白噪激励缺陷：
        若向有状态 FDN 注入全长 (n_act) 随机噪声，输出将变成「恒定功率稳态
        噪声」（根本不随时间衰减！），导致 RT60=0.95s 的尾巴变成 1.2s 满幅白噪砖块。
        正确物理模型：用 35 ms 指数衰减微脉冲簇（模拟早期反射向扩散场的能量交接）
        激励 FDN，由 FDN 自身的反馈环路 gains 决定真实的指数衰减包络与模态扩散。
        """
        lines = [np.zeros(d, dtype=np.float64) for d in delays]
        ptr = [0] * nline
        y = np.zeros((n_act, 2), dtype=np.float64)
        # 每条线的增益使单次往返衰减严格等于目标 band_rt（-60 dB @ band_rt）
        gains = np.array([10.0 ** (-3.0 * d / (sr * max(band_rt, 1e-3)))
                          for d in delays])
        out_l = np.array([1.0, 0.7, -0.5, 0.4, -0.3, 0.2, 0.15, -0.1])
        out_r = np.array([0.8, -0.6, 0.45, 0.35, -0.25, 0.2, -0.15, 0.1])
        out_l /= np.linalg.norm(out_l)
        out_r /= np.linalg.norm(out_r)
        blk = min(256, min(delays))
        ar = np.arange(blk)
        for k0 in range(0, n_act, blk):
            nb = min(blk, n_act - k0)
            idx = [(ptr[i] + ar[:nb]) % delays[i] for i in range(nline)]
            # state: (nline, nb)，读取发生在写回之前 → 与逐样本递归一致
            state = np.stack([lines[i][idx[i]] for i in range(nline)])
            mixed = H @ (gains[:, None] * state)
            u = exc[k0:k0 + nb] / np.sqrt(nline)
            for i in range(nline):
                lines[i][idx[i]] = u + mixed[i]
                ptr[i] = (ptr[i] + nb) % delays[i]
            y[k0:k0 + nb, 0] = out_l @ state
            y[k0:k0 + nb, 1] = out_r @ state
        return y

    # 构造 40 ms 指数衰减激励包络：既有初期扩散密度，又让后续全由 FDN 反馈环路自然衰减
    t_exc = np.arange(n_act, dtype=np.float64) / sr
    exc_env = np.exp(-t_exc / 0.018) * (t_exc < 0.080)

    for (lo, hi), f_fac in zip(BAND_EDGES, BAND_FACTOR):
        sos_i = signal.butter(2, [lo / (sr / 2), min(0.99, hi / (sr / 2))],
                              'band', output='sos')
        c = ic_target(float(np.sqrt(lo * hi)), fs)
        if lf_ic_cap is not None:
            c = min(c, lf_ic_cap)
        fac = f_fac
        if lf_cap_s is not None and lo <= 125.0:
            fac = min(fac, lf_cap_s / max(rt60, 1e-3))
        fc = float(np.sqrt(lo * hi))
        tilt = 1.0 if fc <= 1000.0 else (1000.0 / fc) ** 0.5
        band_rt = max(0.08, rt60 * fac)

        # 构造归一化指数衰减基底并保留物理白噪通带能量比例 (bw_scale * sqrt(band_rt/rt60) * tilt)：
        # v4.3 修复 FDN 起伏断层回声（Echo Gap）：
        # 旧版 `fdn_taper = 1.0 - 0.72 * exp(-t/0.045)` 把晚期混响前 45 ms 压低了 11 dB，
        # 再叠加 15 ms 平方渐入，导致晚期混响能量峰值推迟到 onset 后 35–40 ms 才建立！
        # 在咖啡馆/客厅等模式下，早期反射在 45 ms 结束，晚期混响却在 105–115 ms 才骤然抬升，
        # 中间形成长达 55 ms 的“-59 dB 能量深坑”，对鼓点/人声断句产生明显的二次反弹回声（Slapback Echo）。
        # 修复：FDN 仅在前 15 ms 做轻柔包络平滑（抑制第 0 次直通尖峰），与连续指数扩散场 `vd`
        # 无缝拼合，使晚期混响在 `onset_ms` 后 12 ms 内平滑衔接早期反射尾端，彻底消除断层回声。
        raw_u = signal.sosfilt(sos_i, rng.standard_normal(n_act) * exc_env)
        raw_v = signal.sosfilt(sos_i, rng.standard_normal(n_act) * exc_env)
        fdn_taper = 1.0 - 0.38 * np.exp(-t_exc / 0.016)
        y_u = _fdn(raw_u, band_rt)[:, 0] * fdn_taper
        y_v = _fdn(raw_v, band_rt)[:, 1] * fdn_taper
        velvet_env = 10.0 ** (-3.0 * t_exc / band_rt)
        vd_u = signal.sosfilt(sos_i, rng.standard_normal(n_act)) * velvet_env
        vd_v = signal.sosfilt(sos_i, rng.standard_normal(n_act)) * velvet_env
        su_f = float(np.sqrt(np.mean(y_u ** 2)) + 1e-12)
        sv_f = float(np.sqrt(np.mean(y_v ** 2)) + 1e-12)
        su_d = float(np.sqrt(np.mean(vd_u ** 2)) + 1e-12)
        sv_d = float(np.sqrt(np.mean(vd_v ** 2)) + 1e-12)
        # 50% 有状态 FDN + 50% 连续指数扩散场，兼顾初期高密度无回声衔接与精确的物理 RT60 衰减斜率
        u = 0.50 * (y_u / su_f) + 0.50 * (vd_u / su_d)
        v = 0.50 * (y_v / sv_f) + 0.50 * (vd_v / sv_d)
        # Cholesky 去相关正交化 + θ=½·acos(c) 精确命中目标耳间相关 c
        eu = float(np.sqrt(np.mean(u ** 2)) + 1e-12)
        ev = float(np.sqrt(np.mean(v ** 2)) + 1e-12)
        un, vn = u / eu, v / ev
        rho = float(np.clip(np.mean(un * vn), -0.999, 0.999))
        w2 = (vn - rho * un) / np.sqrt(max(1e-6, 1.0 - rho * rho))
        theta = 0.5 * np.arccos(float(np.clip(c, -1.0, 1.0)))
        bw_scale = float(((hi - lo) / (sr * 0.5)) ** 0.32)
        band_weight = bw_scale * float(np.sqrt(band_rt / max(rt60, 1e-3))) * tilt
        acc_l = (np.cos(theta) * un + np.sin(theta) * w2) * band_weight
        acc_r = (np.cos(theta) * un - np.sin(theta) * w2) * band_weight
        acc_l[:m] *= ramp
        acc_r[:m] *= ramp
        out[n_on:, 0] += acc_l
        out[n_on:, 1] += acc_r
    for ch in range(2):
        out[:, ch] /= np.sqrt(np.sum(out[:, ch] ** 2) + 1e-12)
    return out


def drr_db(ir, sr=48000, direct_ms=12.0):
    """直达/混响能量比 —— 外部化与距离感的主要客观指标。

    窗口从脉冲峰值（直达声到达）起算：大房间直达声在几十 ms 处，
    从数组起点开窗会把直达声整个漏进"混响"，得出 -inf 的假值。
    """
    k = int(direct_ms * 1e-3 * sr)
    m = ir[0] + ir[1] if ir.ndim == 2 else ir
    at = int(np.argmax(np.abs(m)))
    e = float(np.sum(ir ** 2))
    ed = float(np.sum(ir[:, at:at + k] ** 2)) if ir.ndim == 2 \
        else float(np.sum(ir[at:at + k] ** 2))
    if e - ed <= 1e-12:
        return 40.0
    return float(10 * np.log10(ed / (e - ed)))


def early_direct_energy(ir, sr=48000, direct_ms=12.0):
    """直达窗能量，窗口从脉冲峰值（直达声到达）起算。

    大房间 BRIR 的直达声在几十 ms 处（taps 数组前面是空的），
    从数组起点开窗会测得 0，导致 _spec 的尾巴初始估计为 0、
    两点标定退化。必须与 drr_db 一样峰值对齐。
    """
    k = int(direct_ms * 1e-3 * sr)
    m = ir[0] + ir[1] if ir.ndim == 2 else ir
    at = int(np.argmax(np.abs(m)))
    return float(np.sum(ir[:, at:at + k] ** 2)) if ir.ndim == 2 \
        else float(np.sum(ir[at:at + k] ** 2))
