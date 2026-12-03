# -*- coding: utf-8 -*-
"""
HRTF 数据库（MIT KEMAR，双耳，扩散场均衡后内嵌）。

坐标约定：方位角 az 从正前方起、顺时针（向右为正），
0° 前 / 90° 右 / 180° 后 / 270° 左；仰角 el 向上为正。

v3.0 重构：时延对齐频谱插值（Time-Aligned Spectral Interpolation）。
直接对不同方向的时域 HRIR 做线性加权会因为各方向到达时间（TOA/ITD）
不同而在高频产生严重的梳状滤波（Comb Filtering），破坏 6–12 kHz 的
耳廓谱（Pinna Notch）外部化线索。
重构方案：
  1. 预提取每个格点各耳的亚样本起始到达延时（TOA）并将脉冲对齐到零延时；
  2. 插值时分别对「对齐后的幅度谱/波形」与「双耳到达延时」做双线性插值；
  3. 用频域线性相位旋转（Fractional Delay）恢复精确的亚样本双耳时延。
"""

import os
import numpy as np

_DEF = os.path.join(os.path.dirname(__file__), 'hrtf_data', 'kemar.npz')


def _find_toa(ir, thr=0.12):
    """提取单耳 HRIR 的亚样本到达时刻（样本数）。"""
    env = np.abs(ir)
    pk = float(env.max())
    if pk < 1e-9:
        return 0.0
    level = thr * pk
    idx = int(np.argmax(env >= level))
    if idx > 0:
        y0, y1 = float(env[idx - 1]), float(env[idx])
        if y1 > y0:
            return (idx - 1) + (level - y0) / (y1 - y0)
    return float(idx)


def _frac_shift(x, delay_samples, nfft=None):
    """频域亚样本精确移位（delay_samples > 0 为向右推迟）。"""
    n = x.shape[-1]
    if nfft is None:
        nfft = 1 << int(np.ceil(np.log2(n * 2)))
    X = np.fft.rfft(x, nfft, axis=-1)
    k = np.arange(X.shape[-1], dtype=np.float64)
    phase = np.exp(-2j * np.pi * k * (delay_samples / nfft))
    return np.fft.irfft(X * phase, nfft, axis=-1)[..., :n]


class HRTF:
    def __init__(self, path=None, sr=48000):
        z = np.load(path or _DEF)
        raw = z['hrir'].astype(np.float64) * float(z['scale'])   # (nel, naz, 2, taps)
        self.els = z['els'].astype(np.float64)
        self.azs = z['azs'].astype(np.float64)
        self.sr = int(z['sr'])
        assert self.sr == sr, f'HRTF 采样率 {self.sr} 与引擎 {sr} 不一致'
        self.taps = raw.shape[-1]
        # v5.0 单耳廓纯镜像对称化（Single-Pinna DB-61 Mirror Symmetrization）：
        # 原始 MIT KEMAR 数据集中左耳为 DB-60（小耳廓），右耳为 DB-61（大耳廓）。
        # v4.3 将 DB-60 与 DB-61 直接平均，导致两只几何尺寸不同耳廓的 7–11 kHz Pinna Notch
        # 中心频率错位叠加被糊平（Hassager et al., JASA 2016 证明这会严重削弱外部化与前后定位）。
        # 改为仅取更贴近成年人耳平均尺寸的 DB-61（右耳通道 raw[:,:,1,:]）做严格左右镜像对称：
        # 既保证 0.00 dB 左右灵敏度对称，又完整保留尖锐未模糊的耳廓谱陷波。
        naz = len(self.azs)
        sym = np.zeros_like(raw)
        for ai in range(naz):
            mi = (naz - ai) % naz
            sym[:, ai, 1, :] = raw[:, ai, 1, :]
            sym[:, ai, 0, :] = raw[:, mi, 1, :]
        self.h = sym
        self._cache = {}
        self._toa = np.zeros(self.h.shape[:3], dtype=np.float64)
        for ei in range(len(self.els)):
            for ai in range(len(self.azs)):
                for ch in (0, 1):
                    self._toa[ei, ai, ch] = _find_toa(self.h[ei, ai, ch])

    # ---------------- 查询
    def _nearest(self, az, el):
        a = np.mod(az, 360.0)
        ae = np.concatenate([self.azs, self.azs[:1] + 360.0])
        ai = int(np.searchsorted(ae, a, side='right') - 1)
        ai = min(ai, len(self.azs) - 1)
        ei = int(np.argmin(np.abs(self.els - np.clip(el, self.els[0], self.els[-1]))))
        return ei, ai

    def get(self, az, el=0.0, interp=True):
        """返回 (2, taps) 的双耳脉冲响应。

        v4.3 最小相位幅度谱 + 亚样本纯时延双线性插值（Minimum-Phase + Fractional-Delay）：
        解决 v3.0–v4.2 在时域直接对不同方向对齐波形做加权求和（`aligned = w00*ir00 + ...`）
        导致的严重相位抵消：由于耳廓陷波（Pinna Notch，7–11 kHz）中心频率随方位角与仰角移动，
        相邻格点在陷波附近的相位跳变达 π，时域波形加权会产生高达 −15 dB 的人工假陷波或把真实
        前向耳廓谱抹平，进而诱发前后翻转（正前声源掉到脑后/侧后方）。
        新方案：
          1) 对 4 个相邻格点的幅度谱 |H(f)| 做双线性插值（严格无相位抵消，完整保留前向 Pinna 谱）；
          2) 由实倒谱（Real Cepstrum）重构零延时最小相位脉冲；
          3) 再施加双线性插值得到的亚样本双耳到达时延（TOA/ITD）。
        """
        key = (round(float(az), 1), round(float(el), 1), bool(interp))
        if key in self._cache:
            return self._cache[key]

        if not interp:
            ei, ai = self._nearest(az, el)
            out = self.h[ei, ai].astype(np.float32).copy()
        else:
            a = np.mod(az, 360.0)
            ae = np.concatenate([self.azs, self.azs[:1] + 360.0])
            i = int(np.searchsorted(ae, a, side='right') - 1)
            i = min(i, len(self.azs) - 1)
            wa = float((a - ae[i]) / (ae[i + 1] - ae[i]))
            i0, i1 = i % len(self.azs), (i + 1) % len(self.azs)

            e = float(np.clip(el, self.els[0], self.els[-1]))
            j = int(np.searchsorted(self.els, e, side='right') - 1)
            j = min(j, len(self.els) - 2)
            we = float((e - self.els[j]) / (self.els[j + 1] - self.els[j]))

            w00 = (1.0 - wa) * (1.0 - we)
            w01 = wa * (1.0 - we)
            w10 = (1.0 - wa) * we
            w11 = wa * we

            # 若恰巧落在原测量格点上，直接返回原测量脉冲（避免倒谱重构微误差）
            if (wa < 1e-4 or wa > 1.0 - 1e-4) and (we < 1e-4 or we > 1.0 - 1e-4):
                gi = i0 if wa < 0.5 else i1
                gj = j if we < 0.5 else j + 1
                out = self.h[gj, gi].astype(np.float32).copy()
            else:
                nfft = 1024
                m00 = np.abs(np.fft.rfft(self.h[j, i0], nfft, axis=-1))
                m01 = np.abs(np.fft.rfft(self.h[j, i1], nfft, axis=-1))
                m10 = np.abs(np.fft.rfft(self.h[j + 1, i0], nfft, axis=-1))
                m11 = np.abs(np.fft.rfft(self.h[j + 1, i1], nfft, axis=-1))
                mag = np.maximum(w00 * m00 + w01 * m01 + w10 * m10 + w11 * m11, 1e-7)

                # 实倒谱构造最小相位谱
                log_mag = np.log(mag)
                full_log = np.concatenate([log_mag, log_mag[:, -2:0:-1]], axis=-1)
                cep = np.fft.irfft(full_log, nfft, axis=-1)
                win = np.zeros(nfft, dtype=np.float64)
                win[0] = 1.0
                win[1:nfft // 2] = 2.0
                win[nfft // 2] = 1.0
                min_spec = np.exp(np.fft.rfft(cep * win, nfft, axis=-1))

                # 叠加双线性插值得到的双耳 TOA 线性相位
                toa = (self._toa[j, i0] * w00 +
                       self._toa[j, i1] * w01 +
                       self._toa[j + 1, i0] * w10 +
                       self._toa[j + 1, i1] * w11)
                k = np.arange(min_spec.shape[-1], dtype=np.float64)
                phase = np.exp(-2j * np.pi * toa[:, None] * k[None, :] / nfft)
                ir_full = np.fft.irfft(min_spec * phase, nfft, axis=-1)[:, :self.taps]
                fade = np.ones(self.taps, dtype=np.float64)
                fade[-48:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, 48)))
                out = (ir_full * fade).astype(np.float32)

        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = out
        return out

    def energy(self, az, el=0.0):
        """双耳总能量（用于方向相关的响度补偿）。"""
        h = self.get(az, el)
        return float(np.sum(h.astype(np.float64) ** 2))


_inst = None


def load():
    global _inst
    if _inst is None:
        _inst = HRTF()
    return _inst
