#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 MIT KEMAR 双耳 HRIR 转成程序内置的紧凑 npz。

数据来源：Gardner & Martin, "HRTF Measurements of a KEMAR Dummy-Head
Microphone", MIT Media Lab, 1994. 44.1 kHz / 512 taps / 710 个方向 /
0..355° 方位（5° 步进）× -40..90° 仰角（10° 步进）。
版权声明：可自由使用，需引用作者。

处理步骤：
  1. 读到 float64，重采样到 48 kHz（160/147，polyphase）
  2. 计算扩散场平均功率谱，做正则化反向滤波（扩散场均衡），
     去掉扬声器 + 人工头的公共染色，只保留方向性线索
  3. 按 0° 方向总能量归一化
  4. 存为 int16 + 全局缩放因子（体积约为 float32 的 1/4）

用法： python tools/prep_hrtf.py <KEMAR full 解压目录> <输出 npz>
"""

import os
import sys
import numpy as np
from scipy.io import wavfile
from scipy import signal

SR_IN, SR_OUT = 44100, 48000
TAPS_OUT = 576          # 48 kHz 下 12 ms，覆盖 HRIR 全部有效长度

AZ = list(range(0, 360, 5))            # 72
EL = [-40, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90]   # 14


def load_elev(root, el, ear):
    """
    读一个仰角下该耳的全部 IR，返回 (方位角数组, IR 矩阵)。
    不同仰角的方位角步进不同（0° 用 5°，40-60° 用 6.4°，70° 用 15°，
    90° 只有一个点），所以后面统一插值到 5° 网格。
    """
    d = os.path.join(root, f'elev{el}')
    azs, irs = [], []
    for fn in sorted(os.listdir(d)):
        if not fn.startswith(ear) or not fn.endswith('a.wav'):
            continue
        az = int(fn.split('e')[1][:3])
        sr, x = wavfile.read(os.path.join(d, fn))
        assert sr == SR_IN, f'{fn} 采样率 {sr} 非预期'
        azs.append(az)
        irs.append(x.astype(np.float64))
    order = np.argsort(azs)
    return np.array(azs)[order], np.array(irs)[order]


def build(root):
    """统一到 AZ 网格：按方位角做周期线性插值。"""
    h = np.zeros((len(EL), len(AZ), 2, 512))
    for ei, el in enumerate(EL):
        for ci, ear in enumerate('LR'):
            azs, irs = load_elev(root, el, ear)
            if len(azs) == 1:                      # 天顶
                h[ei, :, ci] = irs[0]
                continue
            xp = np.concatenate([azs, azs[:1] + 360])
            fp = np.concatenate([irs, irs[:1]])
            for ai, az in enumerate(AZ):
                w = az if az >= azs[0] else az + 360
                j = np.searchsorted(xp, w, side='right') - 1
                j = min(j, len(xp) - 2)
                t = (w - xp[j]) / (xp[j + 1] - xp[j])
                h[ei, ai, ci] = fp[j] * (1 - t) + fp[j + 1] * t
    return h


def resample(h, n_out):
    out = np.zeros((h.shape[0], h.shape[1], 2, n_out))
    for ei in range(h.shape[0]):
        for ai in range(h.shape[1]):
            for ci in range(2):
                y = signal.resample_poly(h[ei, ai, ci], 160, 147,
                                         window=('kaiser', 8.0))
                out[ei, ai, ci, :min(n_out, len(y))] = y[:n_out]
    return out


def diffuse_eq(h, sr=SR_OUT, limit_db=9.0):
    """
    扩散场均衡：所有方向的平均功率谱反映「扬声器 + 头 + 耳」的公共染色，
    把它除掉，只留下方向相关部分。正则化避免深谷被过度放大。
    """
    n = h.shape[-1]
    nfft = 1024
    H = np.fft.rfft(h, nfft, axis=-1)                 # (el, az, 2, bins)
    p = np.mean(np.abs(H) ** 2, axis=(0, 1, 2))       # 平均功率谱
    mag = np.sqrt(p) + 1e-12

    # 轻微平滑，避免窄带毛刺
    mag = signal.savgol_filter(mag, 33, 2, mode='interp')

    target = mag / mag.mean()
    inv = 1.0 / np.maximum(target, 10 ** (-limit_db / 20))
    inv = np.minimum(inv, 10 ** (limit_db / 20))
    inv = signal.savgol_filter(inv, 33, 2, mode='interp')

    Hf = np.fft.rfft(h, nfft, axis=-1) * inv
    hq = np.fft.irfft(Hf, nfft, axis=-1)[..., :n]
    # 截断到原长度并做淡出，避免循环卷积尾巴
    fade = np.ones(n)
    fade[-64:] = np.linspace(1, 0, 64)
    return hq * fade


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    root, dst = sys.argv[1], sys.argv[2]

    print('读取 KEMAR ...')
    h = build(root)
    print('  形状', h.shape)

    print('重采样 44.1k -> 48k ...')
    h = resample(h, TAPS_OUT)

    print('扩散场均衡 ...')
    h = diffuse_eq(h)

    # 0° 方向总能量归一化（直达声 0 dB 基准）
    ref = np.sqrt(np.mean(np.sum(h[EL.index(0), 0] ** 2, axis=0)))
    h /= ref * 2.2

    peak = np.abs(h).max()
    scale = 32000.0 / peak
    q = np.round(h * scale).astype(np.int16)

    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    np.savez_compressed(dst, hrir=q, scale=np.float32(1.0 / scale),
                        els=np.array(EL, dtype=np.int16),
                        azs=np.array(AZ, dtype=np.int16),
                        sr=np.int32(SR_OUT))

    print(f'写入 {dst}  {os.path.getsize(dst)/1024:.0f} KB')
    print(f'  taps={TAPS_OUT} 方向={len(EL)*len(AZ)} 峰值={peak:.4f}')


if __name__ == '__main__':
    main()
