# -*- coding: utf-8 -*-
"""
全链路自检（不需要人听）：
  测试音 → 虚拟声卡 → 本程序抓回环 → 引擎 → 耳机
再从「耳机」的回环把最终播出来的声音抓回来核对。

用法：python tools/e2e_check.py [模式]
"""

import os
import sys
import threading
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import soundcard as sc                                  # noqa: E402
from immersive import audio, route                      # noqa: E402
from immersive import engine as eng                     # noqa: E402
from immersive.dsp import SR, BLOCK                     # noqa: E402


def rms_db(x):
    v = float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64))) + 1e-20))
    return 20 * np.log10(max(v, 1e-9))


def tone(sec):
    t = np.arange(int(SR * sec)) / SR
    env = 0.7 + 0.25 * np.sin(2 * np.pi * 1.5 * t)
    s = (0.5 * np.sin(2 * np.pi * 1000 * t) + 0.14 * np.sin(2 * np.pi * 4000 * t)) * env
    return np.stack([s, s * 0.85], 1).astype(np.float32)


def capture(dev, sec, sink):
    try:
        with dev.recorder(samplerate=SR, channels=2) as rec:
            buf = []
            for _ in range(int(sec * SR / BLOCK)):
                buf.append(rec.record(numframes=BLOCK))
        sink['x'] = np.concatenate(buf, 0)
    except Exception as e:
        sink['err'] = f'{type(e).__name__}: {e}'


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'cafe'
    st = audio.Stream(eng.Engine(mode))
    print('--- 解析设备 ---')
    if not st.resolve():
        print('!!', st.error)
        return 1
    print('  输出 :', st.out_name)
    print('  输入 :', st.in_name)
    print('  虚拟 :', st.cable_name)
    print('  提示 :', st.warn or '无')

    if not st.cable_name:
        return 2

    prev_id, prev_name = route.default_endpoint()
    print('--- 原默认 :', prev_name)

    # 耳机回环：用来验收最终播出的声音
    hp = next((d for d in sc.all_microphones(include_loopback=True)
               if d.name == st.out_name and getattr(d, 'isloopback', False)), None)
    if hp is None:
        print('  (输出设备没有回环，跳过验收)')

    sink = {}
    cth = None
    if hp is not None:
        cth = threading.Thread(target=capture, args=(hp, 5.0, sink), daemon=True)
        cth.start()
        time.sleep(0.3)

    # 往虚拟声卡灌测试音（模拟其他程序在放歌）
    cable_spk = next((d for d in sc.all_speakers() if d.name == st.cable_name), None)
    print('--- 往虚拟声卡送测试音 :', cable_spk.name if cable_spk else '缺失')

    ok = st.start()
    print('--- start() ->', ok, '| 默认已切:', route.default_endpoint()[1])

    def feed():
        try:
            with cable_spk.player(samplerate=SR, channels=2) as p:
                p.play(tone(3.2))
        except Exception as e:
            print('  送音失败:', e)
    ft = threading.Thread(target=feed, daemon=True)
    ft.start()

    for i in range(8):
        time.sleep(0.45)
        print(f'  t+{(i+1)*0.45:.1f}s 运行={st.running} 电平={st.level:.3f} '
              f'实时率×{st.rt:.0f} 错误={st.error or "-"}')
        if st.error:
            break

    st.stop()
    print('--- stop() -> 默认还原为:', route.default_endpoint()[1])

    if cth:
        cth.join(timeout=6)
    x = sink.get('x')
    if x is not None and len(x):
        print(f'--- 耳机回环（最终播出的声音）rms {rms_db(x):+.1f} dB  '
              f'峰值 {np.max(np.abs(x)):.3f}')
        seg = x[SR // 2:SR // 2 + 16384, 0]
        if len(seg) == 16384 and np.max(np.abs(seg)) > 1e-4:
            sp = np.abs(np.fft.rfft(seg * np.hanning(16384)))
            f = np.fft.rfftfreq(16384, 1 / SR)
            b = (f > 300) & (f < 8000)
            print(f'    主峰 {f[b][np.argmax(sp[b])]:.0f} Hz   '
                  f'耳间相关 {np.corrcoef(x[:,0],x[:,1])[0,1]:+.2f}')
    elif sink.get('err'):
        print('--- 回环抓取失败:', sink['err'])

    if prev_id:
        route.set_default(prev_id)
    return 0


if __name__ == '__main__':
    sys.exit(main())
