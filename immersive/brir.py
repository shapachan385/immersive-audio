# -*- coding: utf-8 -*-
"""
实测双耳房间冲激响应（Measured BRIR）加载与外部导入管理器。

支持两类实测 BRIR 资产：
  1. 随包内置的真实测得 KU100 BRIR（`immersive/brir_data/*.npz`，源自 ASH-Listening-Set,
     WDR Broadcast Studios / ASH Studio C 等真实声学空间，CC BY-NC-SA 4.0）；
  2. 用户自定义导入的外部实测 WAV（兼容 **HeSuVi 14ch 7.1 WAV**、**Impulcifer 14ch WAV**、
     **True-Stereo 4ch WAV** 及常规 2ch 房间冲激响应）。
"""

import io
import json
import os
import re
import sys
import tempfile
import numpy as np
from scipy import signal
from scipy.io import wavfile

from . import dsp, hpeq

SR = dsp.SR
MAX_CUSTOM_MS = 850.0

HEAD_MODELS = [
    dict(id='ku100',    label='Neumann KU100 (中性通透 · 默认)', short='KU100 中性'),
    dict(id='kemar_lg', label='KEMAR 大耳廓 (正前纵深强)',       short='KEMAR 大耳'),
    dict(id='kemar_sm', label='KEMAR 标准耳 (高频明晰)',         short='KEMAR 标准'),
    dict(id='bk4128',   label='B&K HATS 4128 (温润自然耦合)',   short='B&K 4128'),
]
VALID_HEADS = {h['id'] for h in HEAD_MODELS}


def list_heads():
    return list(HEAD_MODELS)


def resolve_head(head_id):
    return head_id if head_id in VALID_HEADS else 'ku100'


def _builtin_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, 'brir_data')
    if os.path.isdir(cand):
        return cand
    base = getattr(sys, '_MEIPASS', None)
    if base:
        cand2 = os.path.join(base, 'immersive', 'brir_data')
        if os.path.isdir(cand2):
            return cand2
    return cand


def _custom_dir():
    base = os.environ.get('LOCALAPPDATA') or tempfile.gettempdir()
    return os.path.join(base, 'ImmersiveAudio', 'custom_brirs')


def _meta_path():
    return os.path.join(_custom_dir(), 'index.json')


def _load_meta():
    try:
        with open(_meta_path(), encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_meta(d):
    p = _meta_path()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def has_builtin(mode, head='ku100'):
    h = resolve_head(head)
    d = _builtin_dir()
    return (os.path.isfile(os.path.join(d, f'{h}_{mode}.npz')) or
            os.path.isfile(os.path.join(d, f'ku100_{mode}.npz')) or
            os.path.isfile(os.path.join(d, f'{mode}.npz')))


def load_builtin(mode, head='ku100'):
    """读取内置实测 BRIR（支持 4 种耳廓头模，返回 dict: filters (N,2,T), speakers, dims, title, source）。"""
    h = resolve_head(head)
    d = _builtin_dir()
    path = None
    for cand in (f'{h}_{mode}.npz', f'ku100_{mode}.npz', f'{mode}.npz'):
        p = os.path.join(d, cand)
        if os.path.isfile(p):
            path = p
            break
    if path is None:
        return None
    z = np.load(path, allow_pickle=False)
    q = z['brir'].astype(np.float64)
    scales = z['scales'].astype(np.float64)
    filters = q * scales[:, None, None]
    sr = int(z['sr'])
    assert sr == SR, f'BRIR 采样率 {sr} 与引擎 {SR} 不一致'
    spks = [(float(a), float(e), float(d)) for a, e, d in z['speakers']]
    dims = [float(v) for v in z['dims']]
    return dict(
        filters=filters,
        speakers=spks,
        w=dims[0], d=dims[1], h=dims[2], rt60=dims[3], drr=dims[4],
        title=str(z['title']),
        source=str(z['source']),
        head=h,
    )


def render_ear_test(head_id='ku100', hp_profile='flat', hp_strength=0.80):
    """
    为 30 秒交互式选耳向导生成 5.2 秒双耳试听 WAV：
      * 0.0–1.4 s：正前方 0° 三连清晰语谱脉冲（检验是否出脑、钉在屏幕正前）；
      * 1.4–2.8 s：正后方 180° 三连脉冲（检验前后是否清晰分明、无前后翻转）；
      * 2.8–5.2 s：水平 360° 绕头（0° → +45° → +90° → 180° → -90° → -45° → 0°）。
    全程叠加用户当前的耳机 AutoEQ 补偿，确保在所戴耳机上直接盲听选出最匹配耳廓。
    """
    p = os.path.join(_builtin_dir(), 'ear_test.npz')
    if not os.path.isfile(p):
        return None
    z = np.load(p, allow_pickle=False)
    heads = [str(x) for x in z['heads']]
    angles = [int(x) for x in z['angles']]
    h = resolve_head(head_id)
    hi = heads.index(h) if h in heads else 0
    irs = z['brir'][hi].astype(np.float64) * z['scales'][hi][:, None, None]

    # 构造富含 400 Hz–12 kHz 耳廓谱线索的短脉冲测试音（粉噪爆发 + 类人声共振峰包络，0.28s）
    rng = np.random.default_rng(2026)
    n_tok = int(0.26 * SR)
    t = np.arange(n_tok) / SR
    noise = rng.standard_normal(n_tok)
    W = np.fft.rfft(noise)
    f = np.fft.rfftfreq(n_tok, 1.0 / SR)
    W[1:] /= np.sqrt(f[1:])
    W *= (f >= 220.0) & (f <= 14000.0)
    tok_n = np.fft.irfft(W, n_tok)
    tok_n /= float(np.sqrt(np.mean(tok_n ** 2)) + 1e-12)
    # 混合一点类语音谐波（220/440/660 Hz），让正前方人声定位感更直观
    voice = (0.55 * np.sin(2 * np.pi * 210 * t) +
             0.30 * np.sin(2 * np.pi * 420 * t) +
             0.15 * np.sin(2 * np.pi * 630 * t))
    env = np.sin(np.pi * t / (n_tok / SR)) ** 0.7
    # 前半段 0° / 180° 用语谱+噪声混合，后半段 360° 绕头用偏亮粉噪脉冲
    tok_fb = (0.45 * voice + 0.55 * tok_n) * env * 0.35
    tok_rot = (0.25 * voice + 0.75 * tok_n) * env * 0.35

    total_n = int(5.4 * SR)
    out = np.zeros((total_n, 2), dtype=np.float64)

    def place(sec, az, sig):
        ai = angles.index(az)
        ir = irs[ai]
        y0 = signal.fftconvolve(sig, ir[0])
        y1 = signal.fftconvolve(sig, ir[1])
        st = int(round(sec * SR))
        ed = min(total_n, st + len(y0))
        if ed > st:
            out[st:ed, 0] += y0[:ed - st]
            out[st:ed, 1] += y1[:ed - st]

    # 1) 正前 0° × 3
    for s in (0.10, 0.52, 0.94):
        place(s, 0, tok_fb)
    # 2) 正后 180° × 3
    for s in (1.58, 2.00, 2.42):
        place(s, 180, tok_fb)
    # 3) 水平 360° 顺时针绕头
    for s, az in ((3.05, 0), (3.38, 45), (3.71, 90), (4.04, 180),
                  (4.37, -90), (4.70, -45), (5.03, 0)):
        place(s, az, tok_rot)

    # 叠加当前耳机 AutoEQ 补偿
    stages, norm = hpeq.build_eq_chain(hp_profile, strength=hp_strength, sr=SR)
    if stages:
        for st in stages:
            out = st(out)
        out *= norm

    pk = float(np.max(np.abs(out)) + 1e-12)
    if pk > 0.85:
        out *= 0.85 / pk
    buf = io.BytesIO()
    wavfile.write(buf, SR, (np.clip(out, -1.0, 1.0) * 32767).astype(np.int16))
    return buf.getvalue()


def list_custom():
    meta = _load_meta()
    out = []
    for k, v in meta.items():
        if os.path.isfile(os.path.join(_custom_dir(), f'{k}.npz')):
            out.append(dict(
                id=k,
                name=v.get('name', k),
                fmt=v.get('fmt', 'WAV'),
                n_spk=int(v.get('n_spk', 2)),
                ms=int(v.get('ms', 0)),
            ))
    return out


def _decode_wav_channels(x, sr):
    """
    将任意支持的实测 BRIR WAV 转为标准 (N_spk, 2, T) @ 48 kHz 浮点数组及布局说明。

    支持格式：
      * 14 ch：HeSuVi / Impulcifer 7.1 标准顺序
        [0:L-l, 1:L-r, 2:SL-l, 3:SL-r, 4:BL-l, 5:BL-r, 6:C-l,
         7:R-r, 8:R-l, 9:SR-r, 10:SR-l, 11:BR-r, 12:BR-l, 13:C-r]
        → 映射为本引擎 7 声道顺序 [C, L, R, Ls, Rs, Lrs, Rrs]
      * 18 ch：7.1.2 扩展顺序（9 扬声器 × 2 耳，按 [ch_l, ch_r] 成对排列）
      * 4 ch ：True-Stereo BRIR [L-l, L-r, R-l, R-r] → 2 声道 [L, R]
      * 2 ch ：立体声单房 IR → 2 声道对称 [L, R]
    """
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / float(np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float64)
    if x.ndim == 1:
        x = np.column_stack([x, x])

    # 重采样到 48 kHz
    if sr != SR:
        g = int(np.gcd(SR, sr))
        up, down = SR // g, sr // g
        cols = [signal.resample_poly(x[:, i], up, down, window=('kaiser', 8.0))
                for i in range(x.shape[1])]
        x = np.column_stack(cols)

    nch = x.shape[1]
    if nch == 14:
        # HeSuVi 14ch -> [C, L, R, Ls, Rs, Lrs, Rrs]
        # 注意右侧声道在 HeSuVi 中是先右耳再左耳 (R-r=7, R-l=8 等)
        pairs = [
            (6, 13),   # C   (C-l, C-r)
            (0, 1),    # L   (L-l, L-r)
            (8, 7),    # R   (R-l, R-r)
            (2, 3),    # Ls  (SL-l, SL-r)
            (10, 9),   # Rs  (SR-l, SR-r)
            (4, 5),    # Lrs (BL-l, BL-r)
            (12, 11),  # Rrs (BR-l, BR-r)
        ]
        spks = [(0, 0, 3.0), (-30, 0, 3.0), (30, 0, 3.0),
                (-90, 0, 3.0), (90, 0, 3.0), (-135, 0, 3.0), (135, 0, 3.0)]
        fmt = 'HeSuVi 7.1 (14ch)'
    elif nch == 18:
        pairs = [(2 * i, 2 * i + 1) for i in range(9)]
        spks = [(0, 0, 3.0), (-30, 0, 3.0), (30, 0, 3.0),
                (-90, 0, 3.0), (90, 0, 3.0), (-135, 0, 3.0), (135, 0, 3.0),
                (-45, 30, 3.0), (45, 30, 3.0)]
        fmt = '7.1.2 (18ch)'
    elif nch == 4:
        pairs = [(0, 1), (2, 3)]
        spks = [(-30, 0, 2.5), (30, 0, 2.5)]
        fmt = 'True-Stereo (4ch)'
    elif nch == 2:
        pairs = [(0, 1), (1, 0)]
        spks = [(-30, 0, 2.5), (30, 0, 2.5)]
        fmt = 'Stereo BRIR (2ch)'
    else:
        raise ValueError(f'暂不支持 {nch} 声道 WAV（支持 HeSuVi 14ch / 7.1.2 18ch / True-Stereo 4ch / 2ch）')

    irs = [np.stack([x[:, li], x[:, ri]], axis=0) for li, ri in pairs]

    # 统一裁掉开头静音（保留 24 样本前置余量与全部相对延时）
    onsets = []
    for h in irs:
        env = np.max(np.abs(h), axis=0)
        pk = float(env.max())
        onsets.append(int(np.argmax(env > 0.05 * pk)) if pk > 1e-12 else 0)
    trim0 = max(0, min(onsets) - 24)
    irs = [h[:, trim0:] for h in irs]

    max_n = int(round(MAX_CUSTOM_MS * 1e-3 * SR))
    n_out = min(max(h.shape[-1] for h in irs), max_n)
    n_out = max(1024, int(np.ceil(n_out / 1024)) * 1024)
    fade_n = min(1024, n_out // 8)
    fade = np.ones(n_out, dtype=np.float64)
    fade[-fade_n:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n)))

    out = np.zeros((len(irs), 2, n_out), dtype=np.float64)
    for i, h in enumerate(irs):
        L = min(h.shape[-1], n_out)
        seg = np.zeros((2, n_out), dtype=np.float64)
        seg[:, :L] = h[:, :L]
        seg *= fade[None, :]
        seg /= float(np.sqrt(np.sum(seg ** 2)) + 1e-12)
        out[i] = seg
    return out, spks, fmt


def import_wav_bytes(name, raw_bytes):
    """导入外部实测 BRIR WAV 字节流并保存为紧凑 npz，返回 (ok, id_or_err, info)。"""
    try:
        sr, x = wavfile.read(io.BytesIO(raw_bytes))
        arr, spks, fmt = _decode_wav_channels(x, sr)
    except Exception as e:
        return False, f'解析 WAV 失败：{e}', {}

    clean = (name or '').strip()
    if clean.lower().endswith('.wav'):
        clean = clean[:-4]
    clean = clean or '自定义实测房间'
    slug = re.sub(r'[^a-zA-Z0-9]+', '_', clean.lower()).strip('_')
    cid = f'cbrir_{slug}' if slug else f'cbrir_{abs(hash(clean)) % 100000}'

    scales = np.zeros(len(arr), dtype=np.float32)
    q = np.zeros(arr.shape, dtype=np.int16)
    for i in range(len(arr)):
        pk = float(np.max(np.abs(arr[i])) + 1e-12)
        sc = pk / 32000.0
        scales[i] = np.float32(sc)
        q[i] = np.clip(np.round(arr[i] / sc), -32767, 32767).astype(np.int16)

    d = _custom_dir()
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(
        os.path.join(d, f'{cid}.npz'),
        brir=q,
        scales=scales,
        sr=np.int32(SR),
        speakers=np.array(spks, dtype=np.float32),
        title=np.array(clean),
        fmt=np.array(fmt),
    )
    meta = _load_meta()
    ms = int(round(arr.shape[-1] / SR * 1000.0))
    info = dict(id=cid, name=clean, fmt=fmt, n_spk=len(arr), ms=ms)
    meta[cid] = info
    _save_meta(meta)
    return True, cid, info


def delete_custom(cid):
    meta = _load_meta()
    ok = False
    if cid in meta:
        del meta[cid]
        _save_meta(meta)
        ok = True
    p = os.path.join(_custom_dir(), f'{cid}.npz')
    if os.path.isfile(p):
        try:
            os.remove(p)
            ok = True
        except Exception:
            pass
    return ok


def load_custom(cid, kind='upmix'):
    """加载用户导入的自定义实测 BRIR，并按模式支路（bgm / upmix）适配通道数。"""
    p = os.path.join(_custom_dir(), f'{cid}.npz')
    if not os.path.isfile(p):
        return None
    z = np.load(p, allow_pickle=False)
    arr = z['brir'].astype(np.float64) * z['scales'].astype(np.float64)[:, None, None]
    spks = [(float(a), float(e), float(d)) for a, e, d in z['speakers']]
    title = str(z['title'])
    fmt = str(z['fmt'])
    n = len(arr)

    if kind == 'bgm':
        # BGM 需要 2 声道 [L, R] 或 4 声道 [L, R, Ls, Rs]
        if n == 7 or n == 9:
            # 7ch/9ch 顺序为 [C, L, R, Ls, Rs, ...]，取出 [L, R, Ls, Rs]
            idx = [1, 2, 3, 4]
            arr = arr[idx]
            spks = [spks[i] for i in idx]
        elif n >= 2:
            arr = arr[:2]
            spks = spks[:2]
    else:
        # upmix 需要 7ch [C, L, R, Ls, Rs, Lrs, Rrs] 或 9ch；若导入的是 2ch True-Stereo，
        # 自动用 [0.5*(L+R), L, R, L, R, L, R] 构造完整 7ch 实测房间卷积，保持兼容不报错
        if n == 2:
            c_ir = 0.5 * (arr[0] + arr[1])
            c_ir /= float(np.sqrt(np.sum(c_ir ** 2)) + 1e-12)
            arr = np.stack([c_ir, arr[0], arr[1], arr[0], arr[1], arr[0], arr[1]], axis=0)
            spks = [(0, 0, 2.5), (-30, 0, 2.5), (30, 0, 2.5),
                    (-90, 0, 2.5), (90, 0, 2.5), (-135, 0, 2.5), (135, 0, 2.5)]

    h0 = arr[0]
    m0 = np.abs(h0[0]) + np.abs(h0[1])
    pk_i = int(np.argmax(m0))
    ed = float(np.sum(h0[:, max(0, pk_i - 48):pk_i + int(0.012 * SR)] ** 2))
    et = float(np.sum(h0 ** 2))
    drr = 10.0 * np.log10(ed / max(et - ed, 1e-12))

    return dict(
        filters=arr,
        speakers=spks,
        w=6.0, d=7.0, h=3.0,
        rt60=round(arr.shape[-1] / SR, 2),
        drr=round(drr, 1),
        title=f'{title} ({fmt})',
        source=f'用户导入实测 BRIR · {fmt}',
    )
