#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
命令行版：抓系统声音 → 沉浸声处理 → 送到耳机。

    python cli.py --list                 列出设备
    python cli.py                        自动选设备并启动
    python cli.py --mode cafe            指定模式启动
    python cli.py --in "CABLE" --out "耳机"
    python cli.py --bench                离线基准（不用声卡）
    python cli.py --seconds 5            自检 5 秒后退出

运行中按键：1 标准 / 2 我的房间 / 3 客厅 / 4 咖啡馆 / 5 影院 / 6 空间音效 / q 退出
"""

import argparse
import sys
import time

from immersive import audio, engine as eng


def bench(kernel='measured'):
    import numpy as np
    print(f"\n离线基准（内核={kernel}，合成信号，不用声卡）\n" + "-" * 58)
    t = np.arange(eng.SR * 6) / eng.SR
    rng = np.random.default_rng(0)
    x = np.column_stack([0.25 * np.sin(2 * np.pi * 220 * t) + 0.08 * rng.standard_normal(len(t)),
                         0.25 * np.sin(2 * np.pi * 277 * t) + 0.08 * rng.standard_normal(len(t))])
    for m in eng.ORDER:
        e = eng.Engine(m, kernel=kernel)
        n = len(x) // eng.BLOCK
        y = np.zeros((n * eng.BLOCK, 2))
        t0 = time.perf_counter()
        for i in range(n):
            y[i * eng.BLOCK:(i + 1) * eng.BLOCK] = e.process(x[i * eng.BLOCK:(i + 1) * eng.BLOCK])
        dt = time.perf_counter() - t0
        rt = (n * eng.BLOCK / eng.SR) / dt
        print(f"  {eng.MODES[m]['label']:<10} 实时率 {rt:6.1f}x   峰值 {np.abs(y).max():.2f}")
    print("-" * 58 + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--in', dest='inp')
    ap.add_argument('--out', dest='out')
    ap.add_argument('--mode', default='cafe', choices=list(eng.MODES))
    ap.add_argument('--kernel', default='measured', choices=['measured', 'synthetic'])
    ap.add_argument('--hp', default='flat')
    ap.add_argument('--seconds', type=float, default=0)
    args = ap.parse_args()

    if args.bench:
        bench(args.kernel)
        return 0

    if not audio.available():
        print('缺少依赖：pip install numpy scipy soundcard')
        return 1

    if args.list:
        outs, ins = audio.devices()
        print('\n输出设备：')
        for i, d in enumerate(outs):
            print(f'  [{i}] {d.name}')
        print('\n捕获设备（loopback）：')
        for i, d in enumerate(ins):
            print(f'  [{i}] {d.name}')
        print()
        return 0

    e = eng.Engine(args.mode, kernel=args.kernel)
    e.set_hp_profile(args.hp)
    st = audio.Stream(e)
    st.resolve(args.inp, args.out)
    print('\n' + '=' * 60)
    print(f'  捕获 : {st.in_name}')
    print(f'  输出 : {st.out_name}')
    print(f'  虚拟 : {st.cable_name or "(未找到虚拟声卡)"}')
    print(f'  模式 : {eng.MODES[args.mode]["label"]}')
    print('=' * 60)
    if st.warn:
        print(f'  ! {st.warn}')
    print('\n按键：1 标准  2 我的房间  3 客厅  4 咖啡馆  5 影院  '
          '6 空间音效  q 退出\n')

    st.start()
    keys = {'1': 'standard', '2': 'myroom', '3': 'living',
            '4': 'cafe', '5': 'cinema', '6': 'spatial'}
    try:
        import msvcrt
    except ImportError:
        msvcrt = None

    t0 = time.time()
    try:
        while st.running:
            if args.seconds and time.time() - t0 > args.seconds:
                print(f'自检完成：{args.seconds:.0f} 秒无异常（DSP {st.rt:.1f}x）')
                break
            time.sleep(0.05)
            if msvcrt:
                while msvcrt.kbhit():
                    ch = msvcrt.getwch().lower()
                    if ch == 'q':
                        raise KeyboardInterrupt
                    if ch in keys:
                        e.set_mode(keys[ch])
                        print(f'\r  模式：{eng.MODES[keys[ch]]["label"]}        ',
                              flush=True, end='')
            if st.error:
                print(f'\n出错：{st.error}')
                break
    except KeyboardInterrupt:
        pass
    finally:
        st.stop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
