#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v5.5：下载并打包 4 种实测耳廓头模（Neumann KU100 / KEMAR 大耳 / KEMAR 标准耳 / B&K 4128）
的全部 5 模式实测 BRIR（含真正 E+30° 天花板仰角咖啡馆）与 30 秒选耳向导包 `ear_test.npz`。

数据来源：ShanonPearce/ASH-Listening-Set（CC BY-NC-SA 4.0，Diffusion-Field 均衡）。
"""

import concurrent.futures
import io
import os
import time
import urllib.request
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR_OUT = 48000
BASE = 'https://raw.githubusercontent.com/ShanonPearce/ASH-Listening-Set/main/BRIRs'
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'immersive', 'brir_data')

HEADS = {
    'ku100':    dict(code='C1', label='Neumann KU100 (中性通透 · 默认)'),
    'kemar_lg': dict(code='C2', label='KEMAR 大耳廓 (纵深强 · 偏暖)'),
    'kemar_sm': dict(code='C3', label='KEMAR 标准耳 (高频清晰 · 偏亮)'),
    'bk4128':   dict(code='C4', label='B&K HATS 4128 (自然耳道耦合)'),
}

_WAV_CACHE = {}


def fetch_wav(room_id, fname):
    key = (room_id, fname)
    if key in _WAV_CACHE:
        return _WAV_CACHE[key]
    url = f'{BASE}/{room_id}/{fname}'
    last_err = None
    for attempt in range(4):
        try:
            raw = urllib.request.urlopen(url, timeout=25).read()
            sr, x = wavfile.read(io.BytesIO(raw))
            if np.issubdtype(x.dtype, np.integer):
                x = x.astype(np.float64) / float(np.iinfo(x.dtype).max)
            else:
                x = x.astype(np.float64)
            if x.ndim == 1:
                x = np.column_stack([x, x])
            x = x[:, :2]
            if sr != SR_OUT:
                g = int(np.gcd(SR_OUT, sr))
                up, down = SR_OUT // g, sr // g
                y0 = signal.resample_poly(x[:, 0], up, down, window=('kaiser', 8.0))
                y1 = signal.resample_poly(x[:, 1], up, down, window=('kaiser', 8.0))
                x = np.column_stack([y0, y1])
            arr = x.T
            _WAV_CACHE[key] = arr
            return arr
        except Exception as e:
            last_err = e
            time.sleep(0.7 * (attempt + 1))
    raise RuntimeError(f'Failed to fetch {url}: {last_err}')


def build_plan(head_id):
    c = HEADS[head_id]['code']
    hname = HEADS[head_id]['label'].split(' ')[0]
    myroom_ch = (
        [('R02', 'BRIR_R02_C1_E0_A-30.wav', -30, 0, 2.8),
         ('R02', 'BRIR_R02_C1_E0_A30.wav',   30, 0, 2.8),
         ('R02', 'BRIR_R02_C1_E0_A-120.wav', -120, 0, 2.8),
         ('R02', 'BRIR_R02_C1_E0_A120.wav',   120, 0, 2.8)]
        if head_id == 'ku100' else
        [('R32', f'BRIR_R32_{c}_E0_A-30.wav', -30, 0, 2.5),
         ('R32', f'BRIR_R32_{c}_E0_A30.wav',   30, 0, 2.5),
         ('R32', f'BRIR_R32_{c}_E0_A-120.wav', -120, 0, 2.5),
         ('R32', f'BRIR_R32_{c}_E0_A120.wav',   120, 0, 2.5)]
    )
    cinema_ch = (
        [('R11', 'BRIR_R11_C1_E0_A0.wav',      0,  0, 6.94),
         ('R11', 'BRIR_R11_C1_E0_A-30.wav',  -30,  0, 6.94),
         ('R11', 'BRIR_R11_C1_E0_A30.wav',    30,  0, 6.94),
         ('R11', 'BRIR_R11_C1_E0_A-90.wav',  -90,  0, 6.94),
         ('R11', 'BRIR_R11_C1_E0_A90.wav',    90,  0, 6.94),
         ('R11', 'BRIR_R11_C1_E0_A-135.wav', -135, 0, 6.94),
         ('R11', 'BRIR_R11_C1_E0_A135.wav',   135, 0, 6.94),
         ('R35', 'BRIR_R35_C1_E30_A-45.wav',  -45, 30, 4.0),
         ('R35', 'BRIR_R35_C1_E30_A45.wav',    45, 30, 4.0)]
        if head_id == 'ku100' else
        [('R35', f'BRIR_R35_{c}_E0_A0.wav',      0,  0, 4.0),
         ('R35', f'BRIR_R35_{c}_E0_A-30.wav',  -30,  0, 4.0),
         ('R35', f'BRIR_R35_{c}_E0_A30.wav',    30,  0, 4.0),
         ('R35', f'BRIR_R35_{c}_E0_A-90.wav',  -90,  0, 4.0),
         ('R35', f'BRIR_R35_{c}_E0_A90.wav',    90,  0, 4.0),
         ('R35', f'BRIR_R35_{c}_E0_A-135.wav', -135, 0, 4.0),
         ('R35', f'BRIR_R35_{c}_E0_A135.wav',   135, 0, 4.0),
         ('R35', f'BRIR_R35_{c}_E30_A-45.wav',  -45, 30, 4.0),
         ('R35', f'BRIR_R35_{c}_E30_A45.wav',    45, 30, 4.0)]
    )
    return {
        'myroom': dict(
            title=f'近场控制室 ({hname})',
            source=f'ASH-Listening-Set ({"R02 WDR Control Room 1" if head_id=="ku100" else "R32 Listening Room"} · {HEADS[head_id]["label"]}, CC BY-NC-SA 4.0)',
            w=6.85 if head_id == 'ku100' else 5.6,
            d=5.48 if head_id == 'ku100' else 6.8,
            h=2.47 if head_id == 'ku100' else 2.8,
            rt60=0.24 if head_id == 'ku100' else 0.35,
            max_ms=360.0,
            channels=myroom_ch,
        ),
        'living': dict(
            title=f'真实客厅/听音室 ({hname})',
            source=f'ASH-Listening-Set R32 {c} (ASH Listening Room · {HEADS[head_id]["label"]}, CC BY-NC-SA 4.0)',
            w=5.6, d=6.8, h=2.8, rt60=0.35, max_ms=480.0,
            channels=[
                ('R32', f'BRIR_R32_{c}_E0_A-45.wav',  -45, 0, 2.5),
                ('R32', f'BRIR_R32_{c}_E0_A45.wav',    45, 0, 2.5),
                ('R32', f'BRIR_R32_{c}_E0_A-135.wav', -135, 0, 2.5),
                ('R32', f'BRIR_R32_{c}_E0_A135.wav',   135, 0, 2.5),
            ],
        ),
        'cafe': dict(
            title=f'咖啡馆吊顶漫射 E+30° ({hname})',
            source=f'ASH-Listening-Set R35 {c} E+30° Ceiling (Studio C · {HEADS[head_id]["label"]}, CC BY-NC-SA 4.0)',
            w=9.2, d=12.0, h=4.4, rt60=0.44, max_ms=560.0,
            # 真正 +30° 天花板吊顶高仰角非对称立体声 + 高空侧后漫射
            channels=[
                ('R35', f'BRIR_R35_{c}_E30_A-45.wav',  -45, 30, 4.0),
                ('R35', f'BRIR_R35_{c}_E30_A60.wav',    60, 30, 4.0),
                ('R35', f'BRIR_R35_{c}_E30_A-135.wav', -135, 30, 4.0),
                ('R35', f'BRIR_R35_{c}_E30_A135.wav',   135, 30, 4.0),
            ],
        ),
        'cinema': dict(
            title=f'影院混音棚 7.1.2 ({hname})',
            source=f'ASH-Listening-Set ({"R11 WDR 17m Studio + R35 E+30°" if head_id=="ku100" else "R35 Studio C 7.1.2"} · {HEADS[head_id]["label"]}, CC BY-NC-SA 4.0)',
            w=11.07 if head_id == 'ku100' else 9.2,
            d=17.33 if head_id == 'ku100' else 12.0,
            h=6.20 if head_id == 'ku100' else 4.4,
            rt60=0.39 if head_id == 'ku100' else 0.44,
            max_ms=520.0,
            channels=cinema_ch,
        ),
        'spatial': dict(
            title=f'360° 全息棚 7.1.2 ({hname})',
            source=f'ASH-Listening-Set R35 {c} (Studio C 7.1.2 · {HEADS[head_id]["label"]}, CC BY-NC-SA 4.0)',
            w=9.2, d=12.0, h=4.4, rt60=0.44, max_ms=520.0,
            channels=[
                ('R35', f'BRIR_R35_{c}_E0_A0.wav',      0,  0, 4.0),
                ('R35', f'BRIR_R35_{c}_E0_A-45.wav',  -45,  0, 4.0),
                ('R35', f'BRIR_R35_{c}_E0_A45.wav',    45,  0, 4.0),
                ('R35', f'BRIR_R35_{c}_E0_A-90.wav',  -90,  0, 4.0),
                ('R35', f'BRIR_R35_{c}_E0_A90.wav',    90,  0, 4.0),
                ('R35', f'BRIR_R35_{c}_E0_A-135.wav', -135, 0, 4.0),
                ('R35', f'BRIR_R35_{c}_E0_A135.wav',   135, 0, 4.0),
                ('R35', f'BRIR_R35_{c}_E30_A-45.wav',  -45, 30, 4.0),
                ('R35', f'BRIR_R35_{c}_E30_A45.wav',    45, 30, 4.0),
            ],
        ),
    }


def pack_room(head_id, mode, cfg):
    irs = []
    meta_spk = []
    for room_id, fname, az, el, dist in cfg['channels']:
        h = fetch_wav(room_id, fname)
        irs.append(h)
        meta_spk.append((az, el, dist))

    onsets = []
    for h in irs:
        env = np.max(np.abs(h), axis=0)
        pk = float(env.max())
        onsets.append(int(np.argmax(env > 0.05 * pk)) if pk > 1e-12 else 0)
    room_ids = [c[0] for c in cfg['channels']]
    if len(set(room_ids)) == 1:
        trim0 = max(0, min(onsets) - 24)
        irs = [h[:, trim0:] for h in irs]
    else:
        irs = [h[:, max(0, on - 32):] for h, on in zip(irs, onsets)]

    max_n = int(round(cfg['max_ms'] * 1e-3 * SR_OUT))
    n_out = min(max(h.shape[-1] for h in irs), max_n)
    n_out = max(1024, int(np.ceil(n_out / 1024)) * 1024)
    fade_n = min(1024, n_out // 8)
    fade = np.ones(n_out, dtype=np.float64)
    fade[-fade_n:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n)))

    arr = np.zeros((len(irs), 2, n_out), dtype=np.float64)
    scales = np.zeros(len(irs), dtype=np.float32)
    q = np.zeros((len(irs), 2, n_out), dtype=np.int16)

    for i, h in enumerate(irs):
        L = min(h.shape[-1], n_out)
        seg = np.zeros((2, n_out), dtype=np.float64)
        seg[:, :L] = h[:, :L]
        seg *= fade[None, :]
        seg /= float(np.sqrt(np.sum(seg ** 2)) + 1e-12)
        arr[i] = seg
        pk = float(np.max(np.abs(seg)) + 1e-12)
        sc = pk / 32000.0
        scales[i] = np.float32(sc)
        q[i] = np.clip(np.round(seg / sc), -32767, 32767).astype(np.int16)

    h0 = arr[0]
    m0 = np.abs(h0[0]) + np.abs(h0[1])
    pk_i = int(np.argmax(m0))
    ed = float(np.sum(h0[:, max(0, pk_i - 48):pk_i + int(0.012 * SR_OUT)] ** 2))
    et = float(np.sum(h0 ** 2))
    drr = 10.0 * np.log10(ed / max(et - ed, 1e-12))

    dst = os.path.join(OUT_DIR, f'{head_id}_{mode}.npz')
    np.savez_compressed(
        dst,
        brir=q,
        scales=scales,
        sr=np.int32(SR_OUT),
        speakers=np.array(meta_spk, dtype=np.float32),
        dims=np.array([cfg['w'], cfg['d'], cfg['h'], cfg['rt60'], drr], dtype=np.float32),
        title=np.array(cfg['title']),
        source=np.array(cfg['source']),
    )
    return os.path.getsize(dst) / 1024.0, drr


def pack_ear_test():
    """打包 4 种耳廓头模的 6 方位（前/右前/右/后/左/左前）短 BRIR，供 30 秒选耳向导即时生成试听。"""
    angles = [0, 45, 90, 180, -90, -45]
    n_out = 8192  # ~170 ms，覆盖全部直达 + 早期定位线索
    fade = np.ones(n_out, dtype=np.float64)
    fade[-512:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, 512)))
    head_keys = list(HEADS.keys())
    q = np.zeros((len(head_keys), len(angles), 2, n_out), dtype=np.int16)
    scales = np.zeros((len(head_keys), len(angles)), dtype=np.float32)

    for hi, hk in enumerate(head_keys):
        c = HEADS[hk]['code']
        for ai, az in enumerate(angles):
            h = fetch_wav('R35', f'BRIR_R35_{c}_E0_A{az}.wav')
            env = np.max(np.abs(h), axis=0)
            on = int(np.argmax(env > 0.05 * env.max()))
            h = h[:, max(0, on - 24):]
            seg = np.zeros((2, n_out), dtype=np.float64)
            L = min(h.shape[-1], n_out)
            seg[:, :L] = h[:, :L]
            seg *= fade[None, :]
            seg /= float(np.sqrt(np.sum(seg ** 2)) + 1e-12)
            pk = float(np.max(np.abs(seg)) + 1e-12)
            sc = pk / 32000.0
            scales[hi, ai] = np.float32(sc)
            q[hi, ai] = np.clip(np.round(seg / sc), -32767, 32767).astype(np.int16)

    dst = os.path.join(OUT_DIR, 'ear_test.npz')
    np.savez_compressed(
        dst,
        brir=q,
        scales=scales,
        sr=np.int32(SR_OUT),
        heads=np.array(head_keys),
        angles=np.array(angles, dtype=np.int16),
    )
    print(f'[ear_test] -> {dst} ({os.path.getsize(dst)/1024:.0f} KB)')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # 收集所有需要的唯一 WAV，多线程并发下载
    need = set()
    plans = {h: build_plan(h) for h in HEADS}
    for h, pl in plans.items():
        for cfg in pl.values():
            for r, fn, *_ in cfg['channels']:
                need.add((r, fn))
        c = HEADS[h]['code']
        for az in (0, 45, 90, 180, -90, -45):
            need.add(('R35', f'BRIR_R35_{c}_E0_A{az}.wav'))

    print(f'并发下载 {len(need)} 个实测 WAV ...', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_wav, r, fn) for r, fn in sorted(need)]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    print('下载完成，开始打包 4 头模 × 5 模式 ...', flush=True)

    # 清理旧版未带前缀的单头模文件
    for old in ('myroom.npz', 'living.npz', 'cafe.npz', 'cinema.npz', 'spatial.npz'):
        p = os.path.join(OUT_DIR, old)
        if os.path.isfile(p):
            os.remove(p)

    tot_kb = 0.0
    for h, pl in plans.items():
        for m, cfg in pl.items():
            kb, drr = pack_room(h, m, cfg)
            tot_kb += kb
            print(f'  {h:8s} / {m:8s} : {kb:5.0f} KB  DRR={drr:+.1f} dB  ({cfg["title"]})', flush=True)
    pack_ear_test()
    print(f'\n全部完成！20 套 BRIR 总计 {tot_kb/1024:.2f} MB', flush=True)


if __name__ == '__main__':
    main()
