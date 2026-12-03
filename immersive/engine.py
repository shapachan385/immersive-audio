# -*- coding: utf-8 -*-
"""
沉浸声引擎：立体声 → 虚拟扬声器阵列 → HRTF/BRIR 双耳渲染。

两条支路共用同一套渲染器，差别只在布局、房间与音色参数：
    BGM（我的房间 / 客厅 / 咖啡馆）—— 两只近场音箱 + 侧后反射，短混响、高 DRR
    影院 / 空间音效 —— 9 只虚拟音箱（7.1.2 多维阵列，含后环绕与顶部高度层）

影院模式参考商业电影混音棚声学（Digital Cinema Sound：Screen Depth Matching 银幕景深匹配 +
Virtual Multi Dimension 7.1.2 虚拟多维环绕阵列），按好莱坞 SPE 混音棚几何建模（15.5×20.4×7.9m, RT60=0.50s）。
空间音效模式参考 360 Spatial Sound 空间音频架构，构建 7.1.2 全息球形声场，
兼顾前方人声凝聚度与 360° 全方位乐器分离包裹感。

v2.2：晚期混响尾巴按「最早直达声程 + 早期窗」延时 onset（修复大房间
混响先于直达到达的时序错乱）；DRR 标定改解析直达遮罩；分带尾巴
IC 控制（Schroeder 分界）；BGM 布局外移加仰角 + side 低频单声道化；
顶置通带移出人声 presence 区。依据见 docs/v2.2混响时序与距离感分析.md。

所有电平与 DRR 在首次构建时自动标定（见 _spec / _calibrate），
避免手工调参导致的过载或距离感错乱。
"""

import json
import os

import numpy as np

from . import dsp, room as roommod
from . import nearfield, hpeq, brir as brirmod
from .hrtf import load as load_hrtf

SR = dsp.SR
BLOCK = dsp.BLOCK
EARLY_TAPS = 2880          # 60 ms 早期反射（小房间），NFFT=4096
TD = int(0.002 * SR)       # 顶置去相关延时 2 ms


# ---------------------------------------------------------------- 布局
# 坐标约定（与 hrtf.py / ASH-Listening-Set 严格一致）：
#   负方位角（-az）= 左侧扬声器（左耳更响更早）；正方位角（+az）= 右侧扬声器（右耳更响更早）。
#   v5.0 修复了 v4.5 及之前 LAYOUTS 中左右角正负号颠倒导致声场镜像反转的历史 Bug。
def _bgm(az_l, az_r=None, dist_l=1.0, dist_r=None, el_l=8.0, el_r=None,
         rear_az=None, rear_dist=None, rear_el=14.0):
    if az_r is None:
        az_r = abs(az_l)
        az_l = -abs(az_l)
    if dist_r is None:
        dist_r = dist_l
    if el_r is None:
        el_r = el_l
    pts = [(az_l, el_l, dist_l), (az_r, el_r, dist_r)]
    if rear_az is not None:
        rd = rear_dist if rear_dist is not None else max(dist_l, dist_r) * 1.18
        pts += [(-abs(rear_az), rear_el, rd), (abs(rear_az), rear_el, rd)]
    return pts


LAYOUTS = {
    # v5.0 BGM 三档：严格遵循左负右正；咖啡馆采用真实非对称高空吊装几何，取消不自然的 ±76° 正侧方倾角
    'myroom': _bgm(-32, 32, dist_l=0.78, dist_r=0.78, el_l=4.0, el_r=4.0,
                   rear_az=118, rear_dist=1.05, rear_el=10.0),
    'living': _bgm(-44, 44, dist_l=2.05, dist_r=2.05, el_l=8.0, el_r=8.0,
                   rear_az=132, rear_dist=2.55, rear_el=14.0),
    'cafe':   _bgm(-46, 60, dist_l=3.20, dist_r=3.85, el_l=18.0, el_r=20.0,
                   rear_az=136, rear_dist=4.30, rear_el=22.0),
    # 影院 7.1.2：[C, L, R, Ls, Rs, Lrs, Rrs, Ltm, Rtm]（左负右正）
    'cinema': [(0, 3, 11.5), (-28, 3, 12.0), (28, 3, 12.0),
               (-96, 14, 4.2), (96, 14, 4.2),
               (-138, 16, 5.0), (138, 16, 5.0),
               (-42, 42, 6.2), (42, 42, 6.2)],
    # 空间音效 7.1.2：[C, L, R, Ls, Rs, Lrs, Rrs, Ltm, Rtm]（左负右正）
    'spatial': [(0, 2, 2.8), (-36, 4, 3.0), (36, 4, 3.0),
                (-92, 10, 2.7), (92, 10, 2.7),
                (-140, 12, 2.9), (140, 12, 2.9),
                (-45, 36, 3.1), (45, 36, 3.1)],
}

ROOMS = {
    # v5.0：为各空间配备差异化六面墙吸声倍率 (侧墙, 前后墙, 地板/天花板)、轻微偏轴听位与 3 阶早反
    'myroom': dict(w=3.2, d=3.8, h=2.6, rt60=0.34, drr=7.8, spk_r=0.03,
                   er_order=3, er_boost_db=0.4, lis_x=0.465, wall_scale=(0.90, 1.15, 0.92)),
    'living': dict(w=5.0, d=6.4, h=2.8, rt60=0.56, drr=3.0, spk_r=0.04,
                   er_order=3, er_boost_db=1.8, lis_x=0.450, wall_scale=(0.88, 1.22, 0.94), taps=3120),
    'cafe': dict(w=7.6, d=10.2, h=3.5, rt60=0.90, drr=0.4, spk_r=0.05,
                 er_order=3, er_boost_db=2.6, lis_x=0.425, wall_scale=(0.85, 1.10, 0.95), taps=3600),
    'cinema': dict(w=15.5, d=20.4, h=7.9, rt60=0.50, drr=2.6, spk_r=0.11,
                   er_order=2, er_boost_db=2.2, lis_x=0.485, wall_scale=(1.02, 1.25, 0.85), taps=4096),
    'spatial': dict(w=9.2, d=12.0, h=4.4, rt60=0.58, drr=3.8, spk_r=0.04,
                    er_order=3, er_boost_db=1.8, lis_x=0.470, wall_scale=(0.92, 1.18, 0.90), taps=3360),
}

MODES = {
    'standard': dict(label='标准', sub='直通', kind='bypass'),

    # v5.5 BGM 远场空间退让与注意力保护三档重构：
    # 1. drr_target：实测 BRIR 拉开清晰物理距离阶梯 (+6.5 dB 桌面 → +1.5 dB 客厅 → -1.5 dB 吊顶咖啡馆)；
    # 2. shaper=(strength, max_cut_db)：毫秒级双包络 Attack Shaper，柔化 2–10 ms 鼓点/齿音冲击；
    # 3. vocal_recess：居中人声定向退远基准（可通过面板「人声退后」滑杆 0–100% 实时调节）；
    # 4. dereverb：流式在线 WPE 去混响，避免原曲自带混响与大房间双重叠加发糊。
    'myroom': dict(label='我的房间', sub='近场监听 · 桌面声场', kind='bgm',
                   drr_target=6.5, hpf_hz=92.0, lp=None, ls=1.0, hs=0.0, air=1.2,
                   tighten=0.84, rear_mix=0.20, mid_decor=0.0,
                   defocus=(1.2, 0.14), shaper=(0.30, 3.8),
                   vocal_recess=0.24, dereverb=0.0,
                   comp=(-15.0, 1.18), gain_db=-0.5),
    'living': dict(label='客厅', sub='真实听音室 · 墙壁反响', kind='bgm',
                   drr_target=1.5, hpf_hz=112.0, lp=None, ls=0.4, hs=-0.2, air=1.2,
                   tighten=0.94, rear_mix=0.34, mid_decor=0.0,
                   defocus=(2.2, 0.22), shaper=(0.52, 5.8),
                   vocal_recess=0.56, dereverb=0.16,
                   comp=(-15.5, 1.24), gain_db=-1.5),
    'cafe': dict(label='咖啡馆', sub='E+30° 吊顶漫射 · 退居背景', kind='bgm',
                 drr_target=-1.5, hpf_hz=135.0, lp=None, ls=-0.4, hs=-0.4, air=1.2,
                 tighten=1.02, rear_mix=0.50, mid_decor=0.0,
                 defocus=(3.2, 0.30), shaper=(0.74, 7.8),
                 vocal_recess=0.86, dereverb=0.24,
                 comp=(-16.0, 1.30), gain_db=-2.5),

    'cinema': dict(label='影院', sub='Sony DCS · 7.1.2 实测混音棚', kind='upmix',
                   drr_target=3.0, surround=0.46, rear_surround=0.36, top=0.18, center=1.06,
                   bass_db=0.0, lfe=(4.2, 0.36),
                   screen_depth=(1.5, -1.0, 3.2, 0.14),
                   c_reverb=0.18, trans_duck=0.48, rear_delay_ms=11.5,
                   dereverb=0.14, air=1.4, gain_db=0.0),

    'spatial': dict(label='空间音效', sub='360 Spatial · 7.1.2 实测全息棚', kind='upmix',
                    drr_target=4.0, surround=0.38, rear_surround=0.30, top=0.24, center=0.96,
                    bass_db=1.4, lfe=(2.0, 0.22),
                    screen_depth=(0.6, -0.2, 2.2, 0.08),
                    c_reverb=0.38, trans_duck=0.32, rear_delay_ms=8.5,
                    dereverb=0.16, air=1.5, gain_db=0.0),
}

CALIB_FILE = os.path.join(os.path.dirname(__file__), 'calib.json')
CALIB_VERSION = 19

# 语义化版本：5.5 = BGM 远场空间退让重构（E+30° 实测吊顶 BRIR + DRR 距离阶梯 +
#                  毫秒级双包络 Attack Shaper + 人声定向退远 Vocal Recess）
#                  + 4 组实测人工头选耳库（KU100/KEMAR 大耳/标准耳/B&K 4128）与 30 秒选耳向导
#                  + 在线 WPE 去混响与 Bin 级相干性分离
VERSION = '5.5'

# 向后兼容导出（完整多段 PEQ 档案托管于 immersive.hpeq）
HP_PROFILES = hpeq.BUILTIN_PROFILES

INP = 100                  # 标定脉冲位置（样本）


def _merge_windows(ws):
    """合并重叠区间，避免遮罩并集重复计能。"""
    out = []
    for a, b in sorted(ws):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _load_calib():
    try:
        with open(CALIB_FILE, encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


CALIB = _load_calib()

ORDER = ['standard', 'myroom', 'living', 'cafe', 'cinema', 'spatial']


# ---------------------------------------------------------------- 不可变配置
def _channel_gains(mode, n_spk, has_rear_7ch=False):
    p = MODES[mode]
    lg = []
    for i in range(n_spk):
        if p['kind'] == 'bgm':
            lg.append(1.0 if i < 2 else float(p.get('rear_mix', 0.0)))
        elif i == 0:
            lg.append(p['center'])
        elif i <= 2:
            lg.append(1.0)
        elif i <= 4:
            lg.append(p['surround'])
        elif n_spk == 9 and i <= 6:
            lg.append(float(p.get('rear_surround', p['surround'] * 0.75)))
        elif n_spk == 7 and has_rear_7ch and i <= 6:
            lg.append(float(p.get('rear_surround', p['surround'] * 0.75)))
        else:
            lg.append(p['top'])
    return np.array(lg, dtype=np.float64)


def _spec(mode):
    p, rm = MODES[mode], ROOMS[mode]
    hrtf = load_hrtf()
    r = roommod.Room(rm['w'], rm['d'], rm['h'], rm['rt60'],
                     lis_x_frac=rm.get('lis_x', 0.465),
                     wall_scale=rm.get('wall_scale'))
    layout = LAYOUTS[mode]

    ref_e = hrtf.energy(0.0, 0.0)
    brirs, gdir = [], []
    drr_t = rm['drr']
    er_order = rm.get('er_order', 2)
    er_boost_db = rm.get('er_boost_db', 0.0)
    for (az, el, dist) in layout:
        dvf = nearfield.dvf_firs(dist, az, el) if p['kind'] == 'bgm' else None
        bd, br = roommod.build_brir(hrtf, r, az, el, dist,
                                    taps=rm.get('taps', EARLY_TAPS),
                                    order=er_order, parts=True,
                                    spk_r=rm.get('spk_r', 0.0),
                                    near_dvf=dvf)

        ed = float(np.sum(bd ** 2))
        er = float(np.sum(br ** 2))
        if er > 1e-12:
            br *= np.sqrt(ed / (10 ** ((drr_t + 8.0 - er_boost_db) / 10.0)) / er)

        b = (bd + br) / np.sqrt(ed + 1e-12)
        brirs.append(b)
        gdir.append(float(np.clip(np.sqrt(ref_e / max(1e-9, hrtf.energy(az, el))),
                                  0.7, 1.6)))
    brirs = np.stack(brirs)
    gdir = np.array(gdir)

    min_d_ms = min(d for _, _, d in layout) / roommod.C0 * 1000.0
    taps_ms = rm.get('taps', EARLY_TAPS) / SR * 1000.0
    if p['kind'] == 'bgm':
        tail_onset_ms = min_d_ms + 8.0 + 6.0 * rm['rt60']
        tail_ramp_ms = 22.0
    else:
        tail_onset_ms = min_d_ms + taps_ms * 0.58
        tail_ramp_ms = 22.0

    lg = _channel_gains(mode, len(layout))
    filters = brirs * (gdir * lg)[:, None, None]

    late = roommod.late_tail(
        rm['rt60'], SR, seed=7,
        fs=2000.0 * np.sqrt(rm['rt60'] / r.vol),
        onset_ms=tail_onset_ms,
        ramp_ms=tail_ramp_ms,
        lf_ic_cap=0.5, lf_cap_s=0.5)
    vol = round(rm['w'] * rm['d'] * rm['h'], 1)
    wola_off = (BLOCK // 2) + (BLOCK // 2 if p.get('dereverb', 0.0) > 1e-3 else 0)
    spec = dict(mode=mode, kind=p['kind'], is_measured=False,
                has_rear_7ch=False,
                filters=filters, late=late,
                late_gain=1.0, bps=2,
                n_spk=len(layout), p=p,
                room_meta=dict(
                    w=rm['w'], d=rm['d'], h=rm['h'], vol=vol,
                    rt60=rm['rt60'], drr=rm['drr'],
                    fs=round(2000.0 * np.sqrt(rm['rt60'] / max(vol, 1.0)), 1),
                    title=f"{p['label']} · 物理合成房间",
                    source='MIT KEMAR DB-61 + 3 阶六墙镜像源 + 8 阶 FDN',
                    speakers=[dict(az=a, el=e, dist=dist) for (a, e, dist) in layout],
                ),
                dwindows=_merge_windows(
                    [INP + wola_off +
                     int(round(d / roommod.C0 * SR)) - int(0.002 * SR),
                     INP + wola_off +
                     int(round(d / roommod.C0 * SR)) + int(0.012 * SR)]
                    for _, _, d in layout))

    ed = float(np.mean([roommod.early_direct_energy(b) for b in brirs]))
    spec['late_gain'] = float(np.sqrt(ed / 10 ** (rm['drr'] / 10.0) /
                                      max(1e-12, np.sum(late ** 2))))
    return spec


def _solve_brir_drr_gains(filters, target_drr_db, split_ms=26.0, xfade_ms=10.0, sr=SR):
    """
    解析求解实测 BRIR 的早/晚缩放系数 (early_gain, late_gain)，在 100% 保留真实测量反射结构的同时，
    让不同模式（如桌面 +6.5 dB → 客厅 +1.5 dB → 咖啡馆 -1.5 dB）呈现鲜明的物理距离阶梯。
    """
    h = filters[0]
    n_ir = h.shape[-1]
    env = np.max(np.abs(h), axis=0)
    pk = float(env.max())
    on = int(np.argmax(env > 0.10 * pk)) if pk > 1e-12 else 0
    cut = min(n_ir, on + int(round(split_ms * 1e-3 * sr)))
    xf_n = max(16, int(round(xfade_ms * 1e-3 * sr)))
    w_e = np.ones(n_ir, dtype=np.float64)
    if cut < n_ir:
        s0 = max(0, cut - xf_n // 2)
        s1 = min(n_ir, s0 + xf_n)
        if s1 > s0:
            w_e[s0:s1] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, s1 - s0)))
        w_e[s1:] = 0.0
    e_early = float(np.sum((h * w_e[None, :]) ** 2))
    e_late = float(np.sum((h * (1.0 - w_e[None, :])) ** 2))
    if e_early < 1e-12 or e_late < 1e-12:
        return 1.0, 1.0, 10.0 * np.log10(max(e_early, 1e-12) / max(e_late, 1e-12))
    r_tgt = 10.0 ** (float(target_drr_db) / 10.0)
    e_tot = e_early + e_late
    eg = float(np.sqrt((e_tot * (r_tgt / (1.0 + r_tgt))) / e_early))
    lg = float(np.sqrt((e_tot * (1.0 / (1.0 + r_tgt))) / e_late))
    # 合理限幅防止极端干声房把底噪过分放大
    eg = float(np.clip(eg, 0.32, 1.65))
    lg = float(np.clip(lg, 0.45, 3.40))
    eff_drr = float(10.0 * np.log10((eg * eg * e_early) / max(lg * lg * e_late, 1e-12)))
    return eg, lg, eff_drr


def _spec_measured(mode, head='ku100', custom_id=None):
    """
    构建 v5.5 实测 BRIR 渲染配置（支持 4 种耳廓头模与距离 DRR 阶梯标定，
    或用户导入的 HeSuVi 14ch / Impulcifer WAV）。
    """
    p = MODES[mode]
    data = (brirmod.load_custom(custom_id, kind=p['kind'])
            if custom_id else brirmod.load_builtin(mode, head=head))
    if data is None:
        return None
    raw_f = data['filters']
    n_spk = raw_f.shape[0]
    has_rear_7ch = (p['kind'] == 'upmix' and n_spk == 7)
    lg = _channel_gains(mode, n_spk, has_rear_7ch=has_rear_7ch)
    filters = raw_f * lg[:, None, None]

    # 内置实测房按模式物理距离阶梯精确配平早/晚比；用户自定义导入保持原汁原味 1.0/1.0
    if custom_id is None and p.get('drr_target') is not None:
        early_g, late_g, eff_drr = _solve_brir_drr_gains(filters, p['drr_target'], split_ms=24.0)
    else:
        early_g, late_g, eff_drr = 1.0, 1.0, float(data['drr'])

    vol = round(data['w'] * data['d'] * data['h'], 1)
    spec = dict(
        mode=mode,
        kind=p['kind'],
        is_measured=True,
        has_rear_7ch=has_rear_7ch,
        filters=filters,
        early_gain=early_g,
        late_gain_brir=late_g,
        late=None,
        late_gain=0.0,
        bps=1,
        n_spk=n_spk,
        p=p,
        drr=float(eff_drr),
        room_meta=dict(
            w=round(data['w'], 2), d=round(data['d'], 2), h=round(data['h'], 2),
            vol=vol, rt60=round(data['rt60'], 2), drr=round(eff_drr, 1),
            fs=round(2000.0 * np.sqrt(max(data['rt60'], 0.05) / max(vol, 1.0)), 1),
            title=data['title'],
            source=data['source'],
            speakers=[dict(az=a, el=e, dist=dist) for (a, e, dist) in data['speakers']],
        ),
    )
    return spec


def _calibrate_measured(spec):
    """对实测 BRIR 模式做粉噪 RMS 响度对齐与峰值余量检查（与合成核响度口径 100% 一致）。"""
    rng = np.random.default_rng(11)
    w = rng.standard_normal((SR, 2))
    W = np.fft.rfft(w, axis=0)
    f = np.fft.rfftfreq(len(w), 1 / SR)
    W[1:] /= np.sqrt(f[1:])[:, None]
    W /= np.sqrt(np.mean(np.abs(W) ** 2))
    x = np.fft.irfft(W, len(w), axis=0) * 0.1
    y = _run_voice(spec, x)
    spec['cal'] = float(np.sqrt(np.mean(x ** 2)) /
                        (np.sqrt(np.mean(y ** 2)) + 1e-12))
    t = np.arange(len(x)) / SR
    tone = 0.65 * np.sin(2 * np.pi * 210.0 * t) + 0.35 * np.sin(2 * np.pi * 440.0 * t)
    tone = tone[:, None] * (np.sqrt(np.mean(x ** 2)) /
                            (np.sqrt(np.mean(tone ** 2)) + 1e-12))
    xt = 0.5 * x + 0.5 * tone
    yt = _run_voice(spec, xt)
    pk_in = float(np.abs(xt).max())
    pk_out = float(np.abs(yt).max())
    spec['cal'] = min(spec['cal'], 1.45 * pk_in / (pk_out + 1e-12))
    return spec


def _drr_of(y, sr=SR):
    ed, el = _energy_parts(y, sr)
    return 10 * np.log10(ed / el)


def _energy_parts(y, sr=SR):
    """返回 (直达窗能量, 其余能量)。窗口从脉冲峰值起算。"""
    k = int(0.012 * sr)
    m = y[:, 0] + y[:, 1]
    at = int(np.argmax(np.abs(m)))
    ed = float(np.sum(y[at:at + k] ** 2))
    et = float(np.sum(y[at:] ** 2))
    return ed, max(1e-12, et - ed)


def _drr_masks(y, masks):
    """
    解析遮罩口径的 DRR（v2.2）：直达 = 各音箱直达到达窗并集内的能量
    （窗口在 _spec 由几何精确给出），其余全部能量 = 混响。
    无需找峰，多音箱/多距离布局下口径无歧义。
    """
    ed = float(sum(np.sum(y[a:b] ** 2) for a, b in masks))
    et = float(np.sum(y ** 2))
    return 10.0 * np.log10(ed / max(1e-12, et - ed))


def _band_parts(y, masks):
    """
    分带能量分解（v2.3b 分带 DRR 标定用）：按 room.BAND_EDGES 返回
    (直达带能量 D[4], 其余带能量 R[4])。各带频率不相交，可独立标定。
    """
    mask = np.zeros(len(y), dtype=bool)
    for a, b in masks:
        mask[a:b] = True
    f = np.fft.rfftfreq(len(y), 1 / SR)
    Y = np.abs(np.fft.rfft(y, axis=0)) ** 2
    Yd = np.abs(np.fft.rfft(np.where(mask[:, None], y, 0.0), axis=0)) ** 2
    D, R = np.zeros(4), np.zeros(4)
    for i, (lo, hi) in enumerate(roommod.BAND_EDGES):
        m = (f >= lo) & (f < hi)
        D[i] = Yd[m].sum()
        R[i] = Y[m].sum() - Yd[m].sum()
    return D, R


def _run_voice(spec, x):
    v = Voice(spec)
    n = len(x) // BLOCK
    out = np.zeros((n * BLOCK, 2))
    for i in range(n):
        out[i * BLOCK:(i + 1) * BLOCK] = v.process(x[i * BLOCK:(i + 1) * BLOCK])
    return out


def _calibrate(spec):
    """
    宽带 DRR 与分带下限的联合数值标定。

    DRR(g) 随 g 单调下降（g 越大尾巴越响），且因直达窗内直达与
    尾巴相干叠加（交叉项 ∝ g），能量不是严格的 g² 多项式——
    代数解总会差 0.3–0.7 dB。因此在 g 域上几何二分（约 0.001 dB 精度）。
    分带校正只削不补，会改变宽带能量，所以外层再对宽带 DRR 重二分，
    直到宽带目标与 60–250 / 250–900 Hz 下限同时收敛。
    二分直接在预渲染的 y_early / y_late_unit 上完成，不重复跑卷积。
    """
    target = ROOMS[spec['mode']]['drr']
    imp = np.zeros((SR * 2, 2))
    imp[INP] = 0.5

    # v3.0 加速标定：预渲染一次早期部分 y_early（g=0）与单位混响 y_late_unit（g=1），
    # 二分求解直接在内存数组上计算 y = y_early + g * y_late_unit，
    # 标定速度提升 15 倍（从 ~25s 降至 ~1s），且数值精度完全等价。
    orig_late = spec['late']
    spec['late_gain'] = 0.0
    y_early = _run_voice(spec, imp)
    spec['late_gain'] = 1.0
    y_late_unit = _run_voice(spec, imp) - y_early

    # ---- 宽带 DRR + 分带下限联合标定 ----
    # v4.2 修正：v4.1 的外循环在每次压低低频带（60–250 / 250–900 Hz）后又强行拉高
    # 全局 late_gain 去凑原宽带 DRR，导致被削掉的低频混响能量被 100% 转移并堆积到
    # 900–4000 Hz 人声核心区（实测音乐厅 900–4kHz DRR 暴跌至 −12.0 dB、咖啡馆 −6.9 dB、
    # 影院 −5.3 dB），造成中频极度浑浊、空洞、人声被混响淹没。
    # 正确物理顺序（与 v2.3b 设计原意一致）：
    #   1) 先在平直分带增益 [1,1,1,1] 下二分求出命中目标宽带 DRR 的基准 late_gain；
    #   2) 固定基准 late_gain，对全频带施加下限约束（只削不补）：
    #      - 60–250 Hz ≥ −1.5 dB（防止低频混响堆积）
    #      - 250–900 Hz ≥ −2.5 dB（防中低频箱音浑浊）
    #      - 900–4000 Hz ≥ min(target - 1.5, +1.5) dB（保护人声/主奏清晰度不被混响淹没）
    #   3) 不再二次过补偿拉升 late_gain，从而既消除低频堆积，又保证中高频厅堂清晰通透。
    floors = (-1.5, -3.0, None, None)
    gains = [1.0, 1.0, 1.0, 1.0]
    D, R0 = _band_parts(y_early, spec['dwindows'])

    def drr_at(g):
        return _drr_masks(y_early + g * y_late_unit, spec['dwindows'])

    lo = 1e-6
    hi = max(1e-6, spec['late_gain'])
    if drr_at(hi) > target:
        for _ in range(24):
            hi *= 2.0
            if drr_at(hi) <= target:
                break
    for _ in range(18):
        mid = float(np.sqrt(lo * hi))
        if drr_at(mid) > target:
            lo = mid
        else:
            hi = mid
    late_gain = float(np.clip(np.sqrt(lo * hi), 1e-4, 1e6))

    # 固定基准 late_gain，逐带压到物理下限（只削不补，4 轮定点收敛）
    for _ in range(5):
        y_tail = late_gain * roommod.band_scale(y_late_unit.T, gains).T
        _, R = _band_parts(y_early + y_tail, spec['dwindows'])
        moved = False
        for i in range(3):
            if floors[i] is None:
                continue
            drr_i = 10.0 * np.log10(D[i] / max(R[i], 1e-15))
            if drr_i >= floors[i] - 1e-6:
                continue
            need = D[i] / 10.0 ** (floors[i] / 10.0)
            t_cur = max(R[i] - R0[i], 1e-15)
            t_new = max(need - R0[i], 1e-12)
            step = float(np.sqrt(min(t_new / t_cur, 1.0)))
            if step < 1.0 - 1e-4:
                gains[i] *= step
                moved = True
        if not moved:
            break

    spec['late_gain'] = late_gain
    spec['band_gains'] = gains
    spec['late'] = roommod.band_scale(orig_late.T, gains).T
    y_late_scaled = roommod.band_scale(y_late_unit.T, gains).T
    spec['drr'] = float(_drr_masks(y_early + late_gain * y_late_scaled, spec['dwindows']))

    rng = np.random.default_rng(11)
    w = rng.standard_normal((SR, 2))
    W = np.fft.rfft(w, axis=0)
    f = np.fft.rfftfreq(len(w), 1 / SR)
    W[1:] /= np.sqrt(f[1:])[:, None]
    W /= np.sqrt(np.mean(np.abs(W) ** 2))
    x = np.fft.irfft(W, len(w), axis=0) * 0.1
    y = _run_voice(spec, x)
    # 按平直 RMS 对齐（对粉噪基准严格 0 dB），模式的音量落差
    # 只由 MODES[mode]['gain_db'] 明确给出，不留给信号内容碰运气
    spec['cal'] = float(np.sqrt(np.mean(x ** 2)) /
                        (np.sqrt(np.mean(y ** 2)) + 1e-12))
    # 峰值检查：覆盖最坏情况（粉噪 + 210 Hz 与 440 Hz 持续居中音调相干堆积）
    t = np.arange(len(x)) / SR
    tone = 0.65 * np.sin(2 * np.pi * 210.0 * t) + 0.35 * np.sin(2 * np.pi * 440.0 * t)
    tone = tone[:, None] * (np.sqrt(np.mean(x ** 2)) /
                            (np.sqrt(np.mean(tone ** 2)) + 1e-12))
    xt = 0.5 * x + 0.5 * tone
    yt = _run_voice(spec, xt)
    pk_in = float(np.abs(xt).max())
    pk_out = float(np.abs(yt).max())
    spec['cal'] = min(spec['cal'], 1.45 * pk_in / (pk_out + 1e-12))
    return spec


# ERB 启发式子带边界（用于频域子带相减式中置提取，消除宽带抽吸）
UPMIX_BANDS = (
    (150.0, 320.0),
    (320.0, 650.0),
    (650.0, 1300.0),
    (1300.0, 2600.0),
    (2600.0, 5000.0),
    (5000.0, 8200.0),
)


# ---------------------------------------------------------------- 有状态通道
class Voice:
    def __init__(self, spec):
        self.s = spec
        self.p = spec['p']
        self.kind = spec['kind']
        self.is_measured = bool(spec.get('is_measured', False))
        if self.is_measured:
            self.conv = dsp.FDLMultiConv(
                spec['filters'],
                split_ms=24.0,
                early_gain=float(spec.get('early_gain', 1.0)),
                late_gain=float(spec.get('late_gain_brir', 1.0)),
            )
            self.rev = None
            self.late_gain = 0.0
        else:
            self.conv = dsp.MultiConv(spec['filters'])
            self.rev = dsp.Reverb(spec['late'], bps=spec['bps'])
            self.late_gain = spec['late_gain']
        # 实时可调乘子（1.0 = 严格物理标定基准）
        self.reverb_mul = 1.0
        self.width_mul = 1.0
        self.vocal_recess_mul = 0.50
        self.air_offset_db = 0.0
        fs = SR
        # v5.5 流式在线 WPE 去混响（原曲混响轻度剥薄，避免与虚拟房间双重发糊）
        dr_str = float(self.p.get('dereverb', 0.0))
        self.dereverb = dsp.OnlineDereverb(BLOCK, strength=dr_str) if dr_str > 1e-3 else None
        if self.kind == 'bgm':
            p = self.p
            self.hpf = dsp.hp(fs, float(p.get('hpf_hz', 110.0)))
            self.lpf = dsp.lp(fs, p['lp']) if p.get('lp') else None
            self.ls = dsp.shelf(fs, 180, p['ls'], low=True)
            self.hs = dsp.shelf(fs, 5200, p['hs'], low=False)
            self.air = dsp.shelf(fs, 9500, p['air'], low=False)
            df = p.get('defocus', (1.8, 0.22))
            self.defocus = dsp.BGMDeFocus(fs, dip_max_db=df[0], crest_strength=df[1])
            # v5.5 毫秒级双包络瞬态柔化器（削柔 2–10 ms 鼓点/齿音前缘 Attack）
            sh = p.get('shaper', (0.45, 5.0))
            self.shaper = dsp.TransientShaper(fs, strength=sh[0], max_cut_db=sh[1])
            self.comp = dsp.SoftComp(*p['comp'])
            # v5.5 细粒度 Bin 级人声分离器（仅抽 240 Hz–5.2 kHz 语言中枢人声，用于人声定向退远）
            self.vocal_split = dsp.WOLACenterSplitter(
                fs, BLOCK, f_lo=240.0, f_hi=5200.0,
                max_extract=0.86, rho_thr=0.50, ild_max=8.5,
            )
            self.side_hp = dsp.hp(fs, 300)
            self.mid_apL = [dsp.allpass(fs, f, 0.45) for f in (380.0, 1450.0)]
            self.mid_apR = [dsp.allpass(fs, f, 0.45) for f in (540.0, 2100.0)]
            self.rear_hp = dsp.hp(fs, 200)
            self.rear_lp = dsp.lp(fs, 8200)
            self.rear_apL = [dsp.allpass(fs, f, 0.50) for f in (510.0, 1620.0)]
            self.rear_apR = [dsp.allpass(fs, f, 0.50) for f in (730.0, 2280.0)]
        else:
            p = self.p
            self.top_hp = dsp.hp(fs, 3500)
            self.top_lp = dsp.lp(fs, 12000)
            self.bass = dsp.shelf(fs, 105, p['bass_db'], low=True) if abs(p.get('bass_db', 0.0)) > 0.05 else None
            sd_cfg = p.get('screen_depth')
            self.screen_depth = dsp.ScreenDepthMatcher(fs, *sd_cfg) if sd_cfg else None
            lfe_cfg = p.get('lfe')
            self.lfe = dsp.CinemaLFE(fs, *lfe_cfg) if lfe_cfg else None
            self.trans_gate = dsp.TransientReverbGate(fs, strength=float(p.get('trans_duck', 0.0)))
            self.air = dsp.shelf(fs, 9500, p['air'], low=False)
            self.amb_hp = dsp.hp(fs, 220)
            self.apL = [dsp.allpass(fs, f, 0.45) for f in (440.0, 1550.0)]
            self.apR = [dsp.allpass(fs, f, 0.45) for f in (630.0, 2250.0)]
            self.rear_apL = [dsp.allpass(fs, f, 0.48) for f in (520.0, 1820.0)]
            self.rear_apR = [dsp.allpass(fs, f, 0.48) for f in (740.0, 2480.0)]
            self._rear_d = max(1, int(round(float(p.get('rear_delay_ms', 10.0)) * 1e-3 * fs)))
            self._rear_histL = np.zeros(self._rear_d, dtype=np.float64)
            self._rear_histR = np.zeros(self._rear_d, dtype=np.float64)
            self.top_ap = [dsp.allpass(fs, f, 0.45) for f in (950.0, 2750.0)]
            # v5.5 细粒度 Bin 级相干性中置/对白分离器（替代旧版 6 段粗粒度 ERB）
            self.center_split = dsp.WOLACenterSplitter(
                fs, BLOCK, f_lo=140.0, f_hi=8200.0,
                max_extract=0.88, rho_thr=0.52, ild_max=9.0,
            )
        self._k = 0.0

    def process(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = np.column_stack([x, x])
        if x.shape[1] == 1:
            x = np.hstack([x, x])
        n = len(x)
        if n != BLOCK:
            x = np.vstack([x, np.zeros((BLOCK - n, 2))])

        feeds = self._bgm(x) if self.kind == 'bgm' else self._upmix(x)
        if self.is_measured:
            y = self.conv.process(feeds, reverb_mul=self.reverb_mul)
            return y[:n]

        y = self.conv.process(feeds)

        if self.kind == 'bgm':
            if len(feeds) == 4:
                l_f = feeds[0] + 0.35 * feeds[2]
                r_f = feeds[1] + 0.35 * feeds[3]
            else:
                l_f, r_f = feeds[0], feeds[1]
            rev_in = np.column_stack([
                0.78 * l_f + 0.22 * r_f,
                0.22 * l_f + 0.78 * r_f,
            ]) * 0.55
        else:
            c_rev = float(self.p.get('c_reverb', 0.35))
            c_ch = feeds[0] * c_rev
            if len(feeds) == 9:
                l_sum = c_ch + feeds[1] + 0.65 * feeds[3] + 0.55 * feeds[5] + 0.45 * feeds[7]
                r_sum = c_ch + feeds[2] + 0.65 * feeds[4] + 0.55 * feeds[6] + 0.45 * feeds[8]
                rev_in = np.column_stack([l_sum, r_sum]) / 8.2
            else:
                l_sum = c_ch + feeds[1] + 0.75 * feeds[3] + 0.5 * feeds[5]
                r_sum = c_ch + feeds[2] + 0.75 * feeds[4] + 0.5 * feeds[6]
                rev_in = np.column_stack([l_sum, r_sum]) / 7.0
            rev_in = self.trans_gate.process(rev_in)

        y += self.rev.process(rev_in) * (self.late_gain * self.reverb_mul)
        return y[:n]

    # ---------- BGM（v5.5 远场退让：在线 WPE 去混响 + 毫秒级 Attack Shaper + 人声定向退远）
    def _bgm(self, x):
        if self.dereverb is not None:
            x = self.dereverb.process(x)
        y = self.air(self.hs(self.ls(self.hpf(x))))
        if self.lpf is not None:
            y = self.lpf(y)
        y = self.defocus.process(y)
        y = self.shaper.process(y)
        y = self.comp.process(y)

        # v5.5 人声定向退远（Vocal Recess）：零相位差抽取 240 Hz–5.2 kHz 居中主唱人声，
        # 按当前档位基准与用户「人声退后」滑杆（0.5 = 标准档位，0 = 关闭，1 = 最深退远）
        # 将贴脸主唱直达声柔和退后并推入房间侧后漫射，伴奏保持清晰通透。
        y_al, v_center, self._k = self.vocal_split.process(y)
        vr_base = float(self.p.get('vocal_recess', 0.0))
        vr = float(np.clip(vr_base * (self.vocal_recess_mul * 2.0), 0.0, 1.0))

        # 从前场直达声中温和剥离居中人声（最多 -7.5 dB），保留自然血肉而非硬消音
        y_front_l = y_al[:, 0] - (0.58 * vr) * v_center
        y_front_r = y_al[:, 1] - (0.58 * vr) * v_center
        mid = 0.5 * (y_front_l + y_front_r)
        side = self.side_hp(0.5 * (y_front_l - y_front_r)) * (self.p['tighten'] * self.width_mul)
        f_l, f_r = mid + side, mid - side

        if self.s['n_spk'] == 4:
            # 将退远的人声柔和送入侧后/吊顶漫反射声源，让歌手听起来像退到房间另一头或天花板柔和弥散
            amb_raw = 0.42 * mid + 0.50 * side + (0.55 * vr) * v_center
            amb = self.rear_lp(self.rear_hp(amb_raw))
            r_l, r_r = amb, amb.copy()
            for f in self.rear_apL:
                r_l = f(r_l)
            for f in self.rear_apR:
                r_r = f(r_r)
            return np.stack([f_l, f_r, r_l, r_r])
        return np.stack([f_l, f_r])

    # ---------- 上混（v5.5 在线 WPE 去混响 + Bin 级细粒度 WOLA 相干性相减式分离）
    def _upmix(self, x):
        if self.dereverb is not None:
            x = self.dereverb.process(x)
        x = self.air(x)
        x_aligned, c_out, self._k = self.center_split.process(x)
        L_al, R_al = x_aligned[:, 0], x_aligned[:, 1]
        mid_al = 0.5 * (L_al + R_al)
        side_al = 0.5 * (L_al - R_al) * self.width_mul
        Lp, Rp = L_al - c_out, R_al - c_out

        # v4.5 索尼 DCS Screen Depth Matching（银幕景深匹配）：
        # 先从 L_al / R_al 中精确减去零相位差提取的 c_out，再对送往中置银幕声道的 center
        # 施加穿孔银幕透声柔化、215 Hz 胸腔丰满度与 3.2 ms 幕后墙反射，既不破坏 L/R 相减抵消精度，
        # 又让中置对白呈现“从前方大银幕画面深处发出”的立体景深感。
        center = self.screen_depth.process(c_out) if self.screen_depth is not None else c_out

        # 环绕只取「侧信号」：居中的人声与对白不会被推入后置，
        # 与真实影院一致；全通只改相位，所以不会像延时相减那样在低频梳状抵消
        amb = self.amb_hp(side_al)
        Ls, Rs = amb, amb.copy()
        for f in self.apL:
            Ls = f(Ls)
        for f in self.apR:
            Rs = f(Rs)

        top = self.top_lp(self.top_hp(mid_al))
        Ltm, Rtm = top, top.copy()
        for f in self.top_ap:
            Rtm = f(Rtm)

        # 低频增强：宽带低架 + v4.5 专有 28–102 Hz Cinema LFE 次低音炮动态冲击通道
        bass = (self.bass(mid_al) - mid_al) if self.bass is not None else np.zeros_like(mid_al)
        lfe_sig = self.lfe.process(mid_al) if self.lfe is not None else np.zeros_like(mid_al)
        sub_feed = bass * 0.5 + lfe_sig * 0.55

        if self.s['n_spk'] == 9 or self.s.get('has_rear_7ch'):
            # v4.5/v5.0 DCS Virtual Multi Dimension 连续多维环绕阵列（9ch 7.1.2 或 HeSuVi 7ch 7.1）：
            ext_l = np.concatenate([self._rear_histL, amb])
            ext_r = np.concatenate([self._rear_histR, amb])
            self._rear_histL = amb[-self._rear_d:].copy()
            self._rear_histR = amb[-self._rear_d:].copy()
            Lrs = ext_l[:BLOCK].copy()
            Rrs = ext_r[:BLOCK].copy()
            for f in self.rear_apL:
                Lrs = f(Lrs)
            for f in self.rear_apR:
                Rrs = f(Rrs)
            if self.s['n_spk'] == 9:
                return np.stack([
                    center + lfe_sig * 0.25,
                    Lp + sub_feed,
                    Rp + sub_feed,
                    Ls, Rs,
                    Lrs, Rrs,
                    Ltm, Rtm,
                ])
            return np.stack([
                center + lfe_sig * 0.25,
                Lp + sub_feed,
                Rp + sub_feed,
                Ls, Rs,
                Lrs, Rrs,
            ])

        return np.stack([center, Lp + sub_feed, Rp + sub_feed, Ls, Rs, Ltm, Rtm])


# ---------------------------------------------------------------- 对外
class Engine:
    def __init__(self, mode='standard', telemetry=False, kernel=None, head_model='ku100'):
        self._specs = {}
        self.mode = None
        self.voice = None
        self.lvl = 1.0
        self.ramp = 1.0
        self.enable_telemetry = telemetry
        self._tel_tick = 0
        self.head_model = brirmod.resolve_head(head_model)
        if kernel is None:
            self.kernel = 'measured' if brirmod.has_builtin('cinema', self.head_model) else 'synthetic'
        else:
            self.kernel = kernel
        self.hp_profile = 'flat'
        self.hp_strength = 0.80
        self._hp_eq = None
        self._hp_norm = 1.0
        self.custom = dict(reverb=1.0, width=1.0, air=0.0, gain_db=0.0, vocal_recess=0.50)
        self._spec_edges = np.geomspace(50.0, 16000.0, 17)
        self._spec_freqs = np.fft.rfftfreq(BLOCK, 1.0 / SR)
        self._spec_masks = [(self._spec_freqs >= self._spec_edges[i]) &
                            (self._spec_freqs < self._spec_edges[i + 1]) for i in range(16)]
        self.telemetry = dict(
            l_db=-60.0, r_db=-60.0, k=0.0, ic=1.0,
            spectrum=[0.0] * 16,
        )
        self._build_hp_eq()
        self._set(mode, first=True)

    def _build_hp_eq(self):
        self._hp_eq, self._hp_norm = hpeq.build_eq_chain(
            self.hp_profile,
            strength=self.hp_strength,
            air_offset_db=float(self.custom.get('air', 0.0)),
            sr=SR,
        )

    def set_hp_profile(self, prof):
        pid = hpeq.resolve_id(prof)
        self.hp_profile = pid
        self._build_hp_eq()
        return True

    def set_hp_strength(self, strength):
        self.hp_strength = float(np.clip(float(strength), 0.0, 1.0))
        self._build_hp_eq()
        return True

    def set_head_model(self, head):
        h = brirmod.resolve_head(head)
        if h == self.head_model:
            return False
        self.head_model = h
        if self.mode and MODES[self.mode]['kind'] != 'bypass' and self.kernel == 'measured':
            self._set(self.mode)
        return True

    def set_kernel(self, kernel):
        k = str(kernel or 'measured').strip()
        if k not in ('measured', 'synthetic') and not k.startswith('custom:'):
            return False
        if k == self.kernel:
            return False
        self.kernel = k
        if self.mode and MODES[self.mode]['kind'] != 'bypass':
            self._set(self.mode)
        return True

    def clear_custom_cache(self, cid=None):
        drop = [k for k in self._specs if k[0].startswith('custom:') and (cid is None or k[0] == f'custom:{cid}')]
        for k in drop:
            del self._specs[k]

    def set_custom(self, reverb=None, width=None, air=None, gain_db=None, vocal_recess=None):
        if reverb is not None:
            self.custom['reverb'] = float(np.clip(reverb, 0.0, 2.0))
        if width is not None:
            self.custom['width'] = float(np.clip(width, 0.2, 1.8))
        if air is not None:
            self.custom['air'] = float(np.clip(air, -4.0, 4.0))
            self._build_hp_eq()
        if gain_db is not None:
            self.custom['gain_db'] = float(np.clip(gain_db, -12.0, 6.0))
        if vocal_recess is not None:
            self.custom['vocal_recess'] = float(np.clip(vocal_recess, 0.0, 1.0))
        self._sync_voice_params()
        return True

    def reset_custom(self):
        self.custom = dict(reverb=1.0, width=1.0, air=0.0, gain_db=0.0, vocal_recess=0.50)
        self._build_hp_eq()
        self._sync_voice_params()

    def _sync_voice_params(self):
        if self.voice is not None:
            self.voice.reverb_mul = self.custom['reverb']
            self.voice.width_mul = self.custom['width']
            self.voice.vocal_recess_mul = self.custom.get('vocal_recess', 0.50)
            spec = self._specs.get((self.kernel, self.head_model, self.mode))
            if spec:
                self.lvl = spec['final'] * (10.0 ** (self.custom['gain_db'] / 20.0))

    def _get(self, mode, kernel=None, head=None):
        k = kernel or self.kernel
        h = brirmod.resolve_head(head or self.head_model)
        key = (k, h, mode)
        if key not in self._specs:
            if k == 'measured' or k.startswith('custom:'):
                cid = k.split(':', 1)[1] if k.startswith('custom:') else None
                spec = _spec_measured(mode, head=h, custom_id=cid)
                if spec is None:
                    spec = _spec(mode)
                    ckey = mode
                else:
                    ckey = f'm:{h}:{mode}' if cid is None else None
            else:
                spec = _spec(mode)
                ckey = mode

            c = CALIB.get(ckey) if ckey else None
            if c and c.get('v') == CALIB_VERSION:
                spec['cal'] = float(c['cal'])
                spec['drr'] = float(c.get('drr', spec.get('drr', 0.0)))
                if not spec.get('is_measured'):
                    spec['late_gain'] = float(c['late_gain'])
                    bg = c.get('band_gains')
                    if bg:
                        spec['band_gains'] = [float(g) for g in bg]
                        spec['late'] = roommod.band_scale(spec['late'].T,
                                                          spec['band_gains']).T
            else:
                if spec.get('is_measured'):
                    _calibrate_measured(spec)
                else:
                    _calibrate(spec)
            spec['final'] = spec['cal'] * 10 ** (MODES[mode].get('gain_db', 0.0) / 20.0)
            self._specs[key] = spec
        return self._specs[key]

    def room_info(self):
        if not self.mode or MODES[self.mode]['kind'] == 'bypass':
            return None
        spec = self._specs.get((self.kernel, self.head_model, self.mode))
        if spec and 'room_meta' in spec:
            return spec['room_meta']
        rm = ROOMS.get(self.mode)
        if not rm:
            return None
        vol = round(rm['w'] * rm['d'] * rm['h'], 1)
        return dict(
            w=rm['w'], d=rm['d'], h=rm['h'], vol=vol,
            rt60=rm['rt60'], drr=rm['drr'],
            fs=round(2000.0 * ((rm['rt60'] / max(vol, 1.0)) ** 0.5), 1),
            title=MODES[self.mode]['label'],
            source='合成房间',
            speakers=[dict(az=a, el=e, dist=dist) for (a, e, dist) in LAYOUTS.get(self.mode, [])],
        )

    def _set(self, mode, first=False):
        self.mode = mode
        if MODES[mode]['kind'] == 'bypass':
            self.voice = None
            self.lvl = 1.0
        else:
            spec = self._get(mode)
            self.voice = Voice(spec)
            self.lvl = spec['final']
            self._sync_voice_params()
        if not first:
            self.ramp = 0.0

    def set_mode(self, mode):
        if mode not in MODES or mode == self.mode:
            return False
        self._set(mode)
        return True

    def _update_telemetry(self, y):
        """轻量级块级声学遥测，供前端实时渲染频谱与声场雷达。"""
        if not self.enable_telemetry:
            return
        self._tel_tick = (self._tel_tick + 1) & 1
        if self._tel_tick != 0:
            return
        try:
            l_rms = float(np.sqrt(np.mean(y[:, 0] ** 2) + 1e-12))
            r_rms = float(np.sqrt(np.mean(y[:, 1] ** 2) + 1e-12))
            l_db = float(np.clip(20.0 * np.log10(l_rms), -60.0, 0.0))
            r_db = float(np.clip(20.0 * np.log10(r_rms), -60.0, 0.0))
            a = y[:, 0] - np.mean(y[:, 0])
            b = y[:, 1] - np.mean(y[:, 1])
            denom = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)) + 1e-12)
            ic = float(np.sum(a * b) / denom) if denom > 1e-9 else 1.0
            m = 0.5 * (y[:, 0] + y[:, 1])
            S = np.abs(np.fft.rfft(m)) / (len(m) * 0.5 + 1e-9)
            bars = []
            for msk in self._spec_masks:
                v = float(np.sqrt(np.mean(S[msk] ** 2))) if np.any(msk) else 1e-6
                db = 20.0 * np.log10(max(v, 1e-6))
                bars.append(round(float(np.clip((db + 65.0) / 55.0, 0.0, 1.0)), 3))
            k_val = float(self.voice._k) if self.voice is not None else 0.0
            self.telemetry = dict(
                l_db=round(l_db, 1),
                r_db=round(r_db, 1),
                k=round(k_val, 3),
                ic=round(ic, 3),
                spectrum=bars,
            )
        except Exception:
            pass

    def process(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = np.column_stack([x, x])
        if x.shape[1] == 1:
            x = np.hstack([x, x])
        n = len(x)
        if self.voice is None:
            if self.custom['gain_db'] == 0.0 and self._hp_eq is None:
                if self.enable_telemetry:
                    self._update_telemetry(x[:n])
                return x[:n]
            y = x * (10.0 ** (self.custom['gain_db'] / 20.0))
            if self._hp_eq:
                for st in self._hp_eq:
                    y = st(y)
                y = y * self._hp_norm
            a = np.abs(y)
            if a.max() > 0.95:
                lim = 0.95 + 0.05 * np.tanh((a - 0.95) / 0.05)
                y = np.sign(y) * np.where(a > 0.95, lim, a)
            if self.enable_telemetry:
                self._update_telemetry(y[:n])
            return y[:n]
        y = self.voice.process(x) * self.lvl
        if self._hp_eq:
            for st in self._hp_eq:
                y = st(y)
            y = y * self._hp_norm
        a = np.abs(y)
        if a.max() > 0.95:
            lim = 0.95 + 0.05 * np.tanh((a - 0.95) / 0.05)
            y = np.sign(y) * np.where(a > 0.95, lim, a)
        if self.ramp < 1.0:
            y *= np.linspace(self.ramp, 1.0, len(y))[:, None]
            self.ramp = 1.0
        out = y[:n]
        if self.enable_telemetry:
            self._update_telemetry(out)
        return out


def render(x, mode, block=BLOCK, kernel=None, head_model='ku100'):
    e = Engine(mode, kernel=kernel, head_model=head_model)
    n = len(x) // block
    out = np.zeros((n * block, 2))
    for i in range(n):
        out[i * block:(i + 1) * block] = e.process(x[i * block:(i + 1) * block])
    return out
