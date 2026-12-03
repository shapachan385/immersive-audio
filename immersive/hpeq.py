# -*- coding: utf-8 -*-
"""
通用高精度耳机频响补偿引擎（HpTF / AutoEQ PEQ）。

设计目标：
  1. 空间渲染引擎保持严格“扩散场（Diffuse-Field）中性”，耳机补偿作为完全独立的插件层；
  2. 内置主流耳机 10 段实测 AutoEQ 参量均衡（含 Sony WH-CH720N ANC 开/关、1000XM4/XM5、
     LinkBuds、MDR-MV1/7506、AirPods Pro 2/Max、HD600/650、DT770、Bose QC、Harman IEM 等）；
  3. 完整支持导入任意 AutoEQ / Equalizer APO `ParametricEQ.txt`（覆盖 5,000+ 款耳机）；
  4. 自动按 100 Hz – 8 kHz 粉噪加权感知响度归一化，避免切换耳机档位时出现 6–8 dB 音量骤降；
  5. 支持 0–100% 补偿强度调节（应对个体耳罩佩戴耦合误差，Best et al. 2020）与按输出设备名自动匹配。
"""

import json
import os
import re
import tempfile
import numpy as np
from scipy import signal

from . import dsp

SR = dsp.SR

# (type, fc_hz, gain_db, q) —— type in ('PK', 'LSC', 'HSC')
# 数据来源：jaakkopasanen/AutoEq（B&K 5128 / oratory1990 / DHRME 官方实测结果）
BUILTIN_PROFILES = {
    'flat': dict(
        label='通用直通 (Flat)',
        short='通用直通',
        brand='通用',
        match=[],
        filters=[],
    ),
    'wh720n': dict(
        label='Sony WH-CH720N (ANC 开 · 实测)',
        short='WH-CH720N',
        brand='Sony',
        match=['WH-CH720', 'CH720'],
        # AutoEq Rtings B&K 5128 实测：压平 152Hz 箱音隆起、补足 1.3k/4.4kHz 凹陷与 10kHz 空气滚降
        filters=[
            ('LSC', 105.0, -1.4, 0.70),
            ('PK', 152.0, -5.9, 1.16),
            ('PK', 1296.0, 6.6, 1.16),
            ('PK', 4381.0, 8.8, 1.34),
            ('PK', 8912.0, -5.6, 0.18),
            ('HSC', 10000.0, 10.5, 0.70),
            ('PK', 419.0, 3.1, 2.95),
            ('PK', 10000.0, -5.1, 1.66),
            ('PK', 299.0, -1.5, 1.98),
            ('PK', 504.0, 0.2, 2.46),
        ],
    ),
    'wh720n_anc_off': dict(
        label='Sony WH-CH720N (ANC 关 / 有线)',
        short='CH720N 无降噪',
        brand='Sony',
        match=[],
        # RTINGS 实测关 ANC 时 100–250 Hz 额外膨胀约 2 dB
        filters=[
            ('LSC', 105.0, -2.4, 0.70),
            ('PK', 148.0, -7.6, 1.05),
            ('PK', 1296.0, 6.6, 1.16),
            ('PK', 4381.0, 8.8, 1.34),
            ('PK', 8912.0, -5.6, 0.18),
            ('HSC', 10000.0, 10.5, 0.70),
            ('PK', 419.0, 3.1, 2.95),
            ('PK', 10000.0, -5.1, 1.66),
            ('PK', 299.0, -2.0, 1.90),
        ],
    ),
    'xm5': dict(
        label='Sony WH-1000XM5 (oratory1990)',
        short='WH-1000XM5',
        brand='Sony',
        match=['WH-1000XM5', '1000XM5', 'XM5'],
        filters=[
            ('LSC', 105.0, -3.2, 0.70),
            ('PK', 2448.0, 6.9, 2.46),
            ('PK', 173.0, -5.6, 0.96),
            ('PK', 3028.0, -5.4, 2.03),
            ('PK', 1327.0, 3.3, 0.58),
            ('HSC', 10000.0, 4.9, 0.70),
            ('PK', 6110.0, -2.3, 5.81),
            ('PK', 875.0, -1.2, 4.07),
            ('PK', 1197.0, 1.0, 3.28),
            ('PK', 63.0, 0.4, 2.13),
        ],
    ),
    'xm4': dict(
        label='Sony WH-1000XM4 (oratory1990)',
        short='WH-1000XM4',
        brand='Sony',
        match=['WH-1000XM4', '1000XM4', 'XM4'],
        filters=[
            ('LSC', 105.0, -4.2, 0.70),
            ('PK', 143.0, -5.2, 1.10),
            ('PK', 2289.0, 6.1, 1.57),
            ('PK', 56.0, 1.2, 1.19),
            ('PK', 5144.0, -3.2, 6.00),
            ('HSC', 10000.0, -1.0, 0.70),
            ('PK', 407.0, 1.7, 3.14),
            ('PK', 6715.0, 3.0, 5.99),
            ('PK', 1007.0, 1.0, 3.41),
            ('PK', 576.0, -1.2, 3.55),
        ],
    ),
    'wfxm5': dict(
        label='Sony WF-1000XM5 (入耳)',
        short='WF-1000XM5',
        brand='Sony',
        match=['WF-1000XM5'],
        filters=[
            ('LSC', 105.0, 5.4, 0.70),
            ('PK', 68.0, -4.8, 0.27),
            ('PK', 1377.0, 2.6, 0.31),
            ('PK', 1806.0, -3.5, 1.16),
            ('PK', 6875.0, 1.8, 3.49),
            ('HSC', 10000.0, 2.3, 0.70),
            ('PK', 3757.0, 0.3, 2.56),
            ('PK', 5057.0, -0.7, 5.70),
            ('PK', 449.0, 0.3, 4.15),
            ('PK', 677.0, -0.2, 2.75),
        ],
    ),
    'linkbuds_s': dict(
        label='Sony LinkBuds S (B&K 5128)',
        short='LinkBuds S',
        brand='Sony',
        match=['LINKBUDS S'],
        filters=[
            ('LSC', 105.0, -1.2, 0.70),
            ('PK', 8757.0, 6.6, 1.67),
            ('PK', 168.0, -2.7, 0.53),
            ('PK', 1342.0, -2.3, 1.13),
            ('PK', 483.0, 3.5, 1.56),
            ('HSC', 10000.0, 6.8, 0.70),
            ('PK', 3416.0, 2.2, 2.67),
            ('PK', 9388.0, -2.0, 0.49),
            ('PK', 2188.0, -1.3, 3.31),
            ('PK', 2953.0, 0.9, 2.15),
        ],
    ),
    'linkbuds_fit': dict(
        label='Sony LinkBuds Fit',
        short='LinkBuds Fit',
        brand='Sony',
        match=['LINKBUDS FIT', 'LINKBUDS'],
        filters=[
            ('LSC', 105.0, 1.1, 0.70),
            ('PK', 4083.0, 2.6, 1.56),
            ('PK', 610.0, -1.8, 1.06),
            ('PK', 136.0, -1.3, 1.53),
            ('PK', 349.0, 1.8, 2.38),
            ('HSC', 10000.0, 2.1, 0.70),
            ('PK', 1742.0, 1.4, 4.79),
            ('PK', 1265.0, -1.0, 3.74),
            ('PK', 5705.0, -1.4, 6.00),
            ('PK', 29.0, -0.5, 3.50),
        ],
    ),
    'mdr_mv1': dict(
        label='Sony MDR-MV1 (360VME 监听)',
        short='MDR-MV1',
        brand='Sony',
        match=['MDR-MV1', 'MV1'],
        filters=[
            ('LSC', 105.0, 9.7, 0.70),
            ('PK', 46.0, -9.2, 0.37),
            ('PK', 1722.0, 2.8, 0.95),
            ('PK', 4643.0, 9.2, 1.99),
            ('PK', 5779.0, -9.2, 1.50),
            ('HSC', 10000.0, -2.2, 0.70),
            ('PK', 705.0, 0.8, 2.45),
            ('PK', 242.0, -0.7, 2.04),
            ('PK', 128.0, 0.5, 2.09),
            ('PK', 2955.0, -0.9, 4.58),
        ],
    ),
    'mdr_7506': dict(
        label='Sony MDR-7506 (封闭监听)',
        short='MDR-7506',
        brand='Sony',
        match=['MDR-7506', '7506'],
        filters=[
            ('LSC', 105.0, 10.3, 0.70),
            ('PK', 5435.0, -3.8, 0.90),
            ('PK', 847.0, 1.9, 0.70),
            ('PK', 230.0, 3.7, 2.08),
            ('PK', 48.0, -9.5, 0.52),
            ('HSC', 10000.0, 3.8, 0.70),
            ('PK', 7530.0, -1.4, 3.26),
            ('PK', 2916.0, -1.9, 5.57),
            ('PK', 3748.0, 2.6, 5.91),
            ('PK', 4456.0, -1.6, 6.00),
        ],
    ),
    'airpods_pro2': dict(
        label='Apple AirPods Pro 2 (B&K 5128)',
        short='AirPods Pro 2',
        brand='Apple',
        match=['AIRPODS PRO'],
        filters=[
            ('LSC', 105.0, -1.5, 0.70),
            ('PK', 377.0, -2.5, 0.74),
            ('PK', 3442.0, 3.0, 0.67),
            ('PK', 6303.0, -3.4, 4.47),
            ('PK', 1339.0, 0.5, 2.65),
            ('HSC', 10000.0, 3.1, 0.70),
            ('PK', 82.0, 1.0, 1.92),
            ('PK', 170.0, -0.6, 1.86),
            ('PK', 8133.0, -1.1, 2.86),
            ('PK', 311.0, 0.4, 3.57),
        ],
    ),
    'airpods_max': dict(
        label='Apple AirPods Max (oratory1990)',
        short='AirPods Max',
        brand='Apple',
        match=['AIRPODS MAX'],
        filters=[
            ('LSC', 105.0, -3.0, 0.70),
            ('PK', 7273.0, 3.6, 2.41),
            ('PK', 218.0, -2.9, 1.41),
            ('PK', 1031.0, -3.2, 0.99),
            ('PK', 3185.0, 3.1, 0.56),
            ('HSC', 10000.0, -5.5, 0.70),
            ('PK', 9508.0, 2.7, 2.20),
            ('PK', 66.0, 0.6, 1.65),
            ('PK', 4045.0, 2.1, 5.82),
            ('PK', 4834.0, -1.8, 6.00),
        ],
    ),
    'hd600': dict(
        label='Sennheiser HD 600 (开放监听)',
        short='HD 600',
        brand='Sennheiser',
        match=['HD 600', 'HD600'],
        filters=[
            ('LSC', 105.0, 6.5, 0.70),
            ('PK', 125.0, -2.7, 0.55),
            ('PK', 8445.0, 3.3, 1.61),
            ('PK', 522.0, 0.7, 1.02),
            ('PK', 1298.0, -1.2, 2.14),
            ('HSC', 10000.0, -3.1, 0.70),
            ('PK', 3158.0, -1.8, 3.67),
            ('PK', 2166.0, 0.9, 3.32),
            ('PK', 6639.0, 2.2, 5.82),
            ('PK', 5433.0, -1.2, 5.70),
        ],
    ),
    'hd650': dict(
        label='Sennheiser HD 650 / 6XX',
        short='HD 650',
        brand='Sennheiser',
        match=['HD 650', 'HD650', 'HD 6XX'],
        filters=[
            ('LSC', 105.0, 6.4, 0.70),
            ('PK', 8800.0, 5.1, 1.42),
            ('PK', 118.0, -3.1, 0.50),
            ('PK', 37.0, 0.7, 3.96),
            ('PK', 3169.0, -1.7, 3.89),
            ('HSC', 10000.0, -2.1, 0.70),
            ('PK', 1227.0, -1.2, 2.53),
            ('PK', 2055.0, 1.2, 3.23),
            ('PK', 587.0, 0.4, 1.19),
            ('PK', 5332.0, -1.1, 5.75),
        ],
    ),
    'dt770': dict(
        label='Beyerdynamic DT 770 Pro',
        short='DT 770 Pro',
        brand='Beyerdynamic',
        match=['DT 770', 'DT770'],
        filters=[
            ('LSC', 105.0, -3.0, 0.70),
            ('PK', 6430.0, -4.2, 0.97),
            ('PK', 3684.0, 6.8, 2.88),
            ('PK', 213.0, 3.5, 2.46),
            ('PK', 139.0, -3.9, 4.92),
            ('HSC', 10000.0, -5.4, 0.70),
            ('PK', 93.0, 3.5, 3.00),
            ('PK', 9561.0, 2.3, 1.86),
            ('PK', 45.0, -1.3, 1.74),
            ('PK', 119.0, -2.1, 5.83),
        ],
    ),
    'bose_qcu': dict(
        label='Bose QuietComfort Ultra',
        short='Bose QC Ultra',
        brand='Bose',
        match=['QUIETCOMFORT ULTRA', 'QC ULTRA'],
        filters=[
            ('LSC', 105.0, -3.0, 0.70),
            ('PK', 5032.0, 2.8, 3.69),
            ('PK', 156.0, 1.5, 1.61),
            ('PK', 94.0, -2.4, 2.32),
            ('PK', 2373.0, -2.8, 5.58),
            ('HSC', 10000.0, 2.7, 0.70),
            ('PK', 1633.0, 2.6, 3.51),
            ('PK', 491.0, -1.1, 2.50),
            ('PK', 2194.0, -1.0, 3.76),
            ('PK', 36.0, -0.5, 2.83),
        ],
    ),
    'bose_qc45': dict(
        label='Bose QuietComfort 45',
        short='Bose QC45',
        brand='Bose',
        match=['QUIETCOMFORT 45', 'QC45'],
        filters=[
            ('LSC', 105.0, -1.4, 0.70),
            ('PK', 161.0, -2.2, 1.15),
            ('PK', 5490.0, -7.7, 2.06),
            ('PK', 4242.0, 3.5, 0.24),
            ('PK', 2328.0, -5.2, 2.15),
            ('HSC', 10000.0, -7.0, 0.70),
            ('PK', 8352.0, 2.9, 1.93),
            ('PK', 390.0, 0.5, 2.32),
            ('PK', 6508.0, -1.0, 5.04),
            ('PK', 70.0, -0.1, 1.97),
        ],
    ),
    'iem': dict(
        label='入耳式通用 (Moondrop / Harman IEM)',
        short='通用入耳',
        brand='通用',
        match=['BLESSING', 'MOONDROP'],
        filters=[
            ('LSC', 105.0, 3.3, 0.70),
            ('PK', 1788.0, -3.0, 0.66),
            ('PK', 820.0, 2.2, 1.20),
            ('PK', 183.0, -1.4, 0.98),
            ('PK', 4409.0, 2.4, 0.47),
            ('HSC', 10000.0, -4.5, 0.70),
            ('PK', 4129.0, 0.9, 3.28),
            ('PK', 2785.0, -0.8, 3.98),
            ('PK', 1939.0, 0.5, 3.63),
            ('PK', 1358.0, -0.4, 4.13),
        ],
    ),
}

# 旧版 ID 兼容别名
ALIASES = {
    'airpods': 'airpods_pro2',
}


def _custom_path():
    base = os.environ.get('LOCALAPPDATA') or tempfile.gettempdir()
    return os.path.join(base, 'ImmersiveAudio', 'custom_hp.json')


def load_custom():
    try:
        with open(_custom_path(), encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_custom(data):
    p = _custom_path()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def all_profiles():
    out = dict(BUILTIN_PROFILES)
    for k, v in load_custom().items():
        out[k] = v
    return out


def list_profiles():
    profs = all_profiles()
    return [
        dict(
            id=k,
            label=v['label'],
            short=v.get('short', v['label']),
            brand=v.get('brand', '自定义'),
            custom=bool(v.get('custom', False)),
            n_bands=len(v.get('filters', [])),
        )
        for k, v in profs.items()
    ]


def resolve_id(pid):
    pid = ALIASES.get(pid, pid)
    profs = all_profiles()
    return pid if pid in profs else 'flat'


def match_device(dev_name):
    """按输出设备名自动匹配内置/自定义耳机档案，无匹配返回 None。"""
    u = (dev_name or '').upper()
    if not u:
        return None
    profs = all_profiles()
    # 先匹配关键词更长更具体的型号
    cands = []
    for k, v in profs.items():
        for kw in v.get('match', []):
            if kw and kw.upper() in u:
                cands.append((len(kw), k))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]


_FILTER_RE = re.compile(
    r'Filter\s*\d*\s*:\s*(ON|OFF)\s+(PK|PEQ|LSC|LS|HSC|HS)\s+'
    r'Fc\s+([0-9.]+)\s*Hz\s+Gain\s+([+-]?[0-9.]+)\s*dB'
    r'(?:\s+Q\s+([0-9.]+))?',
    re.IGNORECASE,
)


def parse_autoeq(text):
    """解析标准 AutoEQ / Equalizer APO ParametricEQ.txt 文本。"""
    filters = []
    for line in (text or '').splitlines():
        m = _FILTER_RE.search(line)
        if not m:
            continue
        state, ftype, fc, gain, q = m.groups()
        if state.upper() != 'ON':
            continue
        ft = ftype.upper()
        if ft == 'PEQ':
            ft = 'PK'
        elif ft == 'LS':
            ft = 'LSC'
        elif ft == 'HS':
            ft = 'HSC'
        fc_v = float(np.clip(float(fc), 18.0, 20000.0))
        g_v = float(np.clip(float(gain), -18.0, 18.0))
        q_v = float(np.clip(float(q) if q else 0.707, 0.12, 12.0))
        if abs(g_v) >= 0.05:
            filters.append((ft, fc_v, g_v, q_v))
    return filters


def import_autoeq(name, text, match_kw=''):
    """导入自定义 AutoEQ 文本并持久化，返回 (ok, id_or_err, count)。"""
    filters = parse_autoeq(text)
    if not filters:
        return False, '未解析到有效的 AutoEQ 滤波行（需含 Filter N: ON PK/LSC/HSC Fc ... Gain ... Q ...）', 0
    clean = (name or '').strip() or '自定义耳机'
    slug = re.sub(r'[^a-zA-Z0-9]+', '_', clean.lower()).strip('_')
    pid = f'custom_{slug}' if slug else f'custom_{abs(hash(clean)) % 100000}'
    data = load_custom()
    kws = [k.strip() for k in (match_kw or '').split(',') if k.strip()]
    data[pid] = dict(
        label=f'{clean} (AutoEQ 导入)',
        short=clean[:14],
        brand='自定义',
        custom=True,
        match=kws,
        filters=filters,
    )
    save_custom(data)
    return True, pid, len(filters)


def delete_custom(pid):
    data = load_custom()
    if pid in data:
        del data[pid]
        save_custom(data)
        return True
    return False


def build_eq_chain(profile_id, strength=0.80, air_offset_db=0.0, sr=SR, df_tilt_db=-1.5):
    """
    构建级联双二阶耳机补偿链与感知响度归一增益。

    参数说明：
      * strength (0.0–1.0)：缩放各段 EQ 增益（默认 0.80 避开耳垫个体耦合误差引起的尖峰刺耳）；
      * df_tilt_db：将 Harman 2018 低频抬升轻微回调（默认 -1.5 dB @ 105 Hz 低架），
        防止叠加真实房间 BRIR 后低频双重过厚；flat 档不施加此回调；
      * 返回 (stages_list, norm_gain_linear)；无滤波时返回 (None, 1.0)。
    """
    pid = resolve_id(profile_id)
    prof = all_profiles()[pid]
    s = float(np.clip(strength, 0.0, 1.2))
    stages = []

    if pid != 'flat' and s > 1e-3:
        for ft, fc, gain_db, q in prof.get('filters', []):
            g = float(gain_db) * s
            if abs(g) < 0.05:
                continue
            if ft == 'PK':
                stages.append(dsp.peak(sr, fc, g, q=q))
            elif ft == 'LSC':
                stages.append(dsp.shelf_q(sr, fc, g, low=True, q=q))
            elif ft == 'HSC':
                stages.append(dsp.shelf_q(sr, fc, g, low=False, q=q))
        # 对 Harman 目标做温和的空间房间低频去重复补偿（让 WH-CH720N 等重低音耳机更通透）
        if abs(df_tilt_db * s) >= 0.05:
            stages.append(dsp.shelf_q(sr, 110.0, df_tilt_db * s, low=True, q=0.707))

    if abs(air_offset_db) >= 0.05:
        stages.append(dsp.shelf(sr, 9500.0, float(air_offset_db), low=False))

    if not stages:
        return None, 1.0

    # 计算 100 Hz – 8 kHz 粉噪加权 RMS 响应并做感知响度归一，保持切换耳机档位时音量稳定
    w = np.geomspace(100.0, 8000.0, 256) * (2.0 * np.pi / sr)
    H = np.ones_like(w, dtype=np.complex128)
    for st in stages:
        _, h_i = signal.freqz(st.b, st.a, worN=w)
        H *= h_i
    # 粉噪谱密度 ∝ 1/f，在对数频率轴上等权即精确对应粉噪功率加权
    rms_gain = float(np.sqrt(np.mean(np.abs(H) ** 2)))
    # 同时限制最大峰值增益不超过 +7.5 dB，避免极端削波
    pk_gain = float(np.max(np.abs(H)))
    norm = 1.0 / max(rms_gain, 1e-4)
    if pk_gain * norm > 2.4:
        norm = 2.4 / pk_gain
    return stages, float(np.clip(norm, 0.25, 2.0))
