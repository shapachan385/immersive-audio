#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""客观评测：实时率、DRR、频谱质心、耳间相关、双耳线索。"""

import sys
import time
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from immersive import engine, room as roommod, dsp
from immersive import nearfield as nf
from immersive.hrtf import load as load_hrtf

SR = 48000
BLOCK = 1024


def make_input(sec=6.0):
    rng = np.random.default_rng(2)
    t = np.arange(int(SR * sec)) / SR
    # 居中的人声样信号 + 去相关的环境声，模拟电影混音
    v = 0.20 * np.sin(2 * np.pi * 210 * t) * (1 + 0.4 * np.sin(2 * np.pi * 1.7 * t))
    amb = 0.06 * rng.standard_normal(len(t))
    L = v + amb + 0.02 * rng.standard_normal(len(t))
    R = v + amb * 0.7 + 0.02 * rng.standard_normal(len(t))
    x = np.column_stack([L, R])
    return x / np.max(np.abs(x)) * 0.8


def spectrum_centroid(y):
    m = (y[:, 0] + y[:, 1]) / 2
    S = np.abs(np.fft.rfft(m * np.hanning(len(m))))
    f = np.fft.rfftfreq(len(m), 1 / SR)
    return float(np.sum(f * S) / (np.sum(S) + 1e-12))


def iacc(y):
    a, b = y[:, 0] - y[:, 0].mean(), y[:, 1] - y[:, 1].mean()
    return float(np.corrcoef(a, b)[0, 1])


def run(mode, x, block=BLOCK):
    e = engine.Engine(mode)
    n = len(x) // block
    out = np.zeros((n * block, 2))
    t0 = time.perf_counter()
    for i in range(n):
        out[i * block:(i + 1) * block] = e.process(x[i * block:(i + 1) * block])
    dt = time.perf_counter() - t0
    return out, (n * block / SR) / dt


def main():
    x = make_input()
    print(f"\n{'模式':<12}{'实时率':>8}{'峰值':>7}{'输出dB':>8}"
          f"{'质心Hz':>9}{'耳间相关':>9}")
    print('-' * 55)
    res = {}
    for m in engine.ORDER:
        y, rt = run(m, x)
        res[m] = y
        rms_i = np.sqrt(np.mean(x ** 2))
        rms_o = np.sqrt(np.mean(y ** 2))
        lvl = 20 * np.log10(rms_o / rms_i + 1e-12)
        print(f"{engine.MODES[m]['label']:<12}{rt:>7.1f}x{np.abs(y).max():>7.2f}"
              f"{lvl:>+8.1f}{spectrum_centroid(y):>9.0f}{iacc(y):>9.2f}")
    print('-' * 55)

    # ---- BRIR 客观特性
    print('\n各虚拟扬声器 BRIR 特性（直达/混响比 = 外部化与距离感的主要指标）')
    print(f"{'模式':<12}{'通道':<8}{'方向':>10}{'DRR dB':>9}{'ITD ms':>9}{'ILD dB':>8}")
    print('-' * 60)
    hrtf = load_hrtf()
    for m in ['myroom', 'living', 'cafe', 'cinema', 'spatial']:
        rm = engine.ROOMS[m]
        r = roommod.Room(rm['w'], rm['d'], rm['h'], rm['rt60'])
        for i, (az, el, dist) in enumerate(engine.LAYOUTS[m][:3]):
            dvf = (nf.dvf_firs(dist, az, el)
                   if engine.MODES[m]['kind'] == 'bgm' else None)
            ir = roommod.build_brir(hrtf, r, az, el, dist,
                                    taps=rm.get('taps', engine.EARLY_TAPS),
                                    spk_r=rm.get('spk_r', 0.0), near_dvf=dvf)
            def onset(x):
                x = x / (np.abs(x).max() + 1e-12)
                return int(np.argmax(np.abs(x) > 0.1))
            itd = (onset(ir[0]) - onset(ir[1])) / SR * 1000
            ild = 20 * np.log10(np.sqrt(np.mean(ir[0] ** 2)) /
                                np.sqrt(np.mean(ir[1] ** 2)) + 1e-12)
            print(f"{engine.MODES[m]['label']:<12}{'#' + str(i):<8}"
                  f"{str((az, el)):>10}{roommod.drr_db(ir):>9.1f}{itd:>9.2f}{ild:>+8.1f}")
    print('-' * 60)

    # ---- 系统级混响时序检查（v2.2 新增口径）
    # 物理约束：晚期混响由直达声激发，必须晚于最早的直达到达。
    # 口径：尾巴单独渲染（滤波器置零）测起点，与全布局最早直达声程比较。
    # 注意不能用"全局峰"当直达——多音箱布局下侧/顶通道直达合法地
    # 先于最响通道到达。合格线：尾巴起点 ≥ 最早直达（超前 ≤0）。
    print('\n混响时序（尾巴单独渲染实测）：晚期声场不得先于直达声到达')
    print(f"{'模式':<12}{'最早直达ms':>10}{'尾巴起点ms':>10}{'尾巴提前ms':>10}")
    print('-' * 44)
    for m in engine.ORDER[1:]:
        spec = engine._spec(m)
        spec['filters'] = np.zeros_like(spec['filters'])
        imp = np.zeros((engine.SR * 2, 2))
        imp[engine.INP] = 0.5
        y = engine._run_voice(spec, imp)
        mm = np.abs(y).max(axis=1)
        above = np.where(mm > 0.01 * mm.max())[0]
        tail_on = (int(above[0]) - engine.INP) / engine.SR * 1000
        earliest = min(d for _, _, d in engine.LAYOUTS[m]) / 343.0 * 1000
        print(f"{engine.MODES[m]['label']:<12}{earliest:>10.1f}{tail_on:>10.1f}"
              f"{earliest - tail_on:>10.1f}")
    print('-' * 44)

    # ---- 混响衰减
    print('\n混响衰减（-40 dB，从峰值起算）')
    for m in ['myroom', 'living', 'cafe', 'cinema', 'spatial']:
        rm = engine.ROOMS[m]
        tail = roommod.late_tail(rm['rt60'], SR, seed=7)
        env = np.sqrt(np.convolve((tail[:, 0]) ** 2, np.ones(240) / 240, 'same'))
        pk = env.max()
        idx = np.where(env > pk * 0.01)[0]
        print(f"  {engine.MODES[m]['label']:<10} RT60 设定 {rm['rt60']:.2f}s  "
              f"实测 -40dB {idx[-1]/SR*1000:5.0f} ms")


if __name__ == '__main__':
    main()
