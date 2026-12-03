# -*- coding: utf-8 -*-
"""音乐厅 / 影院重建的物理参数推导与几何验证。

公式与出处见 docs/物理参数基准.md：
  RT60   Sabine:            RT60 = 0.161·V/A
  临界距离:                 Dc = 0.057·sqrt(Q·V/RT60)      (Pierce 1981)
  直达/混响比:              DRR = 20·log10(Dc/r)
  Schroeder 频率:           fs = 2000·sqrt(RT60/V)
几何验证：一阶镜像反射路径必须落在早期窗口（taps）内，否则被丢弃。
"""
import numpy as np

C0 = 343.0

# 频带吸声系数（125-4k，Pierce 1981 / Hall Table 15.1）
MATS = {
    'gypsum':  [0.29, 0.10, 0.05, 0.04, 0.07, 0.09],
    'glass':   [0.35, 0.25, 0.18, 0.12, 0.07, 0.04],
    'woodflr': [0.15, 0.11, 0.10, 0.07, 0.06, 0.07],
    'carpet':  [0.02, 0.06, 0.14, 0.37, 0.60, 0.65],
    'curtain': [0.14, 0.35, 0.55, 0.72, 0.70, 0.65],
    'upholst': [0.19, 0.37, 0.56, 0.67, 0.61, 0.59],
    'concrete':[0.01, 0.01, 0.02, 0.02, 0.02, 0.05],
    'audseat': [0.49, 0.66, 0.80, 0.88, 0.82, 0.70],   # 软椅观众席
    'screenw': [0.40, 0.50, 0.60, 0.65, 0.70, 0.70],   # 银幕墙+吸声板
}

CAND = {
    # 音乐厅：鞋盒式，木侧墙 + 部分软座，RT60 目标 1.8 s（满场）
    'hall': dict(w=20.0, d=28.0, h=12.0, rt60=1.80, Q=2.0, dist=11.0,
                 mix=dict(gypsum=0.45, woodflr=0.20, curtain=0.10,
                          audseat=0.20, upholst=0.05)),
    # 影院：强吸声（软椅满场+银幕墙），RT60 目标 0.45 s（对白清晰度物理来源）
    'cinema': dict(w=15.0, d=20.0, h=8.0, rt60=0.45, Q=12.0, dist=12.0,
                   mix=dict(gypsum=0.30, screenw=0.25, audseat=0.25,
                            carpet=0.15, curtain=0.05)),
}

BANDS = [125, 250, 500, 1000, 2000, 4000]

print(f"{'房间':<8}{'V m3':>7}{'RT60(f)':<26}{'Q':>5}{'Dc m':>7}{'r m':>6}"
      f"{'DRR dB':>9}{'fs Hz':>8}")
geo = {}
for name, R in CAND.items():
    w, d, h = R['w'], R['d'], R['h']
    V = w * d * h
    S = 2 * (w * d + w * h + d * h)
    alpha = np.zeros(6)
    for m, frac in R['mix'].items():
        alpha += frac * np.array(MATS[m])
    A = S * alpha
    rt_f = 0.161 * V / A
    rt_mid = float(rt_f[2])
    Dc = 0.057 * np.sqrt(R['Q'] * V / rt_mid)
    drr = 20 * np.log10(Dc / R['dist'])
    fs = 2000 * np.sqrt(rt_mid / V)
    rts = ' '.join(f'{x:.2f}' for x in rt_f)
    print(f"{name:<8}{V:>7.0f}{rts:<26}{R['Q']:>5.0f}{Dc:>7.1f}{R['dist']:>6.1f}"
          f"{drr:>+8.1f} {fs:>8.0f}")
    geo[name] = dict(V=V, rt_mid=rt_mid, Dc=Dc, drr=drr, fs=fs)

# ---- 几何验证：镜像一阶反射路径长度（决定 taps 是否需要加长）
print('\n一阶反射路径（含直达），taps 窗口 60/80/120ms 对应路径上限：')
for taps_ms in (60, 80, 120):
    print(f'  {taps_ms} ms -> {taps_ms/1000*C0:.1f} m 路径上限')

for name, R in CAND.items():
    w, d, h = R['w'], R['d'], R['h']
    lx, ly, lz = w * 0.5, d * 0.38, 1.20
    # 屏幕声道/舞台中心声源：正前 dist，el≈+3°（银幕中心/舞台高于耳平面少许）
    az, el, dist = 0.0, 3.0, R['dist']
    a, e = np.radians(az), np.radians(el)
    src = np.array([lx + dist * np.cos(e) * np.sin(a),
                    ly + dist * np.cos(e) * np.cos(a),
                    lz + dist * np.sin(e)])
    print(f'\n{name}: 听者 ({lx:.1f},{ly:.1f},{lz:.1f}) 声源 ({src[0]:.1f},'
          f'{src[1]:.1f},{src[2]:.1f})  界内: '
          f'{0<src[0]<w and 0<src[1]<d and 0<src[2]<h}')
    direct = float(np.linalg.norm(src - np.array([lx, ly, lz])))
    print(f'  直达 {direct:.1f} m = {direct/C0*1000:.0f} ms')
    # 三个代表性一阶镜像：侧墙/顶棚/后墙
    for tag, mirror in (('侧墙x', np.array([-src[0], src[1], src[2]])),
                        ('顶棚z', np.array([src[0], src[1], 2 * h - src[2]])),
                        ('后墙y', np.array([src[0], 2 * d - src[1], src[2]]))):
        p = float(np.linalg.norm(mirror - np.array([lx, ly, lz])))
        print(f'  {tag} 一阶反射路径 {p:.1f} m = {p/C0*1000:.0f} ms'
              f'  (相对直达 {p-direct:.1f} m)')

# ---- 与旧 cinema 对比（v2.0 的问题值）
print('\n旧 cinema（11×16×7, RT60 1.45, drr -2.5）物理复核：')
V = 11 * 16 * 7
Dc = 0.057 * np.sqrt(2 * V / 1.45)
print(f'  V={V} m3, Q=2 -> Dc={Dc:.1f} m, r=3.4 m -> '
      f'物理 DRR={20*np.log10(Dc/3.4):+.1f} dB（目标却是 -2.5，偏湿 '
      f'{20*np.log10(Dc/3.4)+2.5:.1f} dB）')
