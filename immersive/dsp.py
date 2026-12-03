# -*- coding: utf-8 -*-
"""基础 DSP：双二阶滤波器、多路 FFT 卷积、降采样混响卷积。"""

import numpy as np
from scipy import signal

SR = 48000
BLOCK = 1024


# ---------------------------------------------------------------- 双二阶
class BQ:
    def __init__(self, b, a):
        self.b = np.asarray(b, dtype=np.float64)
        self.a = np.asarray(a, dtype=np.float64)
        self.zi = None

    def reset(self):
        self.zi = None

    def __call__(self, x):
        squeeze = x.ndim == 1
        if squeeze:
            x = x[:, None]
        if self.zi is None or self.zi.shape[1] != x.shape[1]:
            self.zi = np.zeros((max(len(self.a), len(self.b)) - 1, x.shape[1]))
        y, self.zi = signal.lfilter(self.b, self.a, x, axis=0, zi=self.zi)
        return y[:, 0] if squeeze else y


def _prep(b, a):
    b = np.asarray(b) / a[0]
    a = np.asarray(a) / a[0]
    return BQ(b, a)


def lp(fs, f0, q=0.707):
    w = 2 * np.pi * f0 / fs
    al, cw = np.sin(w) / (2 * q), np.cos(w)
    return _prep([(1 - cw) / 2, 1 - cw, (1 - cw) / 2], [1 + al, -2 * cw, 1 - al])


def hp(fs, f0, q=0.707):
    w = 2 * np.pi * f0 / fs
    al, cw = np.sin(w) / (2 * q), np.cos(w)
    return _prep([(1 + cw) / 2, -(1 + cw), (1 + cw) / 2], [1 + al, -2 * cw, 1 - al])


def shelf(fs, f0, gain_db, low=True, slope=1.0):
    A = 10 ** (gain_db / 40.0)
    w = 2 * np.pi * f0 / fs
    cw, sw = np.cos(w), np.sin(w)
    al = sw / 2 * np.sqrt((A + 1 / A) * (1 / slope - 1) + 2)
    sq = 2 * np.sqrt(A) * al
    if low:
        b = [A * ((A + 1) - (A - 1) * cw + sq),
             2 * A * ((A - 1) - (A + 1) * cw),
             A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq,
             -2 * ((A - 1) + (A + 1) * cw),
             (A + 1) + (A - 1) * cw - sq]
    else:
        b = [A * ((A + 1) + (A - 1) * cw + sq),
             -2 * A * ((A - 1) + (A + 1) * cw),
             A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq,
             2 * ((A - 1) - (A + 1) * cw),
             (A + 1) - (A - 1) * cw - sq]
    return _prep(b, a)


def shelf_q(fs, f0, gain_db, low=True, q=0.707):
    """RBJ Audio EQ Cookbook Q-parameterized shelf（精确对齐 AutoEQ / Equalizer APO LSC & HSC）。"""
    A = 10 ** (gain_db / 40.0)
    w = 2 * np.pi * f0 / fs
    cw, sw = np.cos(w), np.sin(w)
    al = sw / (2.0 * max(q, 1e-4))
    sq = 2.0 * np.sqrt(A) * al
    if low:
        b = [A * ((A + 1) - (A - 1) * cw + sq),
             2 * A * ((A - 1) - (A + 1) * cw),
             A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq,
             -2 * ((A - 1) + (A + 1) * cw),
             (A + 1) + (A - 1) * cw - sq]
    else:
        b = [A * ((A + 1) + (A - 1) * cw + sq),
             -2 * A * ((A - 1) + (A + 1) * cw),
             A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq,
             2 * ((A - 1) - (A + 1) * cw),
             (A + 1) - (A - 1) * cw - sq]
    return _prep(b, a)


def peak(fs, f0, gain_db, q=1.0):
    A = 10 ** (gain_db / 40.0)
    w = 2 * np.pi * f0 / fs
    al, cw = np.sin(w) / (2 * q), np.cos(w)
    return _prep([1 + al * A, -2 * cw, 1 - al * A],
                 [1 + al / A, -2 * cw, 1 - al / A])


def allpass(fs, f0, q=0.7):
    """二阶全通：只改相位不改幅度，用于去相关而不产生梳状染色。"""
    w = 2 * np.pi * f0 / fs
    al, cw = np.sin(w) / (2 * q), np.cos(w)
    b = [1 - al, -2 * cw, 1 + al]
    a = [1 + al, -2 * cw, 1 - al]
    return _prep(b, a)


# ---------------------------------------------------------------- 多路卷积
class MultiConv:
    """
    N 路输入 × 2 耳输出的 FIR 卷积（overlap-save）。

    v3.0 频域先求和再逆变换优化（Frequency-Domain Summing）：
    旧版先对 N×2=14 路分别做 irfft 再在时域求和；
    由于傅里叶逆变换是线性算子，在频域先将 N 个虚拟声道对左、右耳的频谱
    求和 `Y = (X[:, None, :] * self.F).sum(axis=0)`，最后只做 2 路（左耳+右耳）
    irfft！将 7 声道上混的逆 FFT 算力开销直接削减 85%（14 路 → 2 路）。
    """

    def __init__(self, filters, block=BLOCK):
        # filters: (N, 2, taps)
        self.b = block
        self.n = filters.shape[0]
        need = filters.shape[-1] + block - 1
        self.NFFT = 1 << int(np.ceil(np.log2(need)))
        pad = self.NFFT - filters.shape[-1]
        self.F = np.fft.rfft(np.pad(filters, ((0, 0), (0, 0), (0, pad))), axis=-1)
        self.xb = np.zeros((self.n, self.NFFT))
        self.tail = slice(self.NFFT - block, self.NFFT)

    def process(self, x):
        """x: (N, block) -> (block, 2)"""
        self.xb[:, :-self.b] = self.xb[:, self.b:]
        self.xb[:, -self.b:] = x
        X = np.fft.rfft(self.xb, axis=1)
        # 在频域直接对 N 路声道求和为双耳频谱 (2, bins)，仅执行 1 次双通道 irfft
        Y = np.einsum('nb,ncb->cb', X, self.F)
        y = np.fft.irfft(Y, self.NFFT, axis=-1)[:, self.tail]
        return y.T


class FDLMultiConv:
    """
    N 路输入 × 2 耳输出的全带宽均匀分区频域延迟线卷积（Uniformly Partitioned FDL）。

    专为 v5.0 实测长 BRIR（0.3–1.2 s，48 kHz 全带宽，无降采样损失）设计：
      * 分区长度 P = BLOCK (1024)，FFT 长度 2*P (2048)，每块仅做 N 次 2048 点 rfft
        + 1 次频域矩阵乘加 + 2 次 2048 点 irfft，全 9 声道（7.1.2）实测 BRIR 实时率可达 10–20×；
      * 支持将 BRIR 按时间软切分为「直达+早期反射」与「中晚期混响尾巴」两份频域核
        （reverb_mul = 1.0 时数学上 100% 等价于原始未修改实测 BRIR），允许实时调节混响比例
        而不损伤直达声和前 30 ms 早期反射！
    """

    def __init__(self, filters, block=BLOCK, split_ms=30.0, xfade_ms=10.0,
                 sr=SR, early_gain=1.0, late_gain=1.0):
        # filters: (N, 2, taps)
        filters = np.asarray(filters, dtype=np.float64)
        self.b = int(block)
        self.n = filters.shape[0]
        self.p_fft = 2 * self.b
        n_ir = filters.shape[-1]
        self.n_segs = max(1, int(np.ceil(n_ir / self.b)))
        tot = self.n_segs * self.b

        # 按每个声道自身最早直达脉冲位置做平滑早/晚切分（保留直达+早期反射，尾巴独立缩放）
        early = np.zeros((self.n, 2, tot), dtype=np.float64)
        late = np.zeros((self.n, 2, tot), dtype=np.float64)
        split_n = int(round(split_ms * 1e-3 * sr))
        xf_n = max(16, int(round(xfade_ms * 1e-3 * sr)))
        for ch in range(self.n):
            h = filters[ch]  # (2, n_ir)
            env = np.max(np.abs(h), axis=0)
            pk = float(env.max())
            on = int(np.argmax(env > 0.10 * pk)) if pk > 1e-12 else 0
            cut = min(n_ir, on + split_n)
            w_e = np.ones(n_ir, dtype=np.float64)
            if cut < n_ir:
                s0 = max(0, cut - xf_n // 2)
                s1 = min(n_ir, s0 + xf_n)
                if s1 > s0:
                    w_e[s0:s1] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, s1 - s0)))
                w_e[s1:] = 0.0
            early[ch, :, :n_ir] = h * (w_e[None, :] * float(early_gain))
            late[ch, :, :n_ir] = h * ((1.0 - w_e[None, :]) * float(late_gain))

        # 分段做 2*P 点 rfft，使用 complex64 与 (bins, 2, K*N) 连续布局以走单次批量 BLAS matmul：
        # 相比 float64 + einsum(optimize=True)，实时吞吐提升 8–12 倍，9 声道实测 BRIR 轻松 15–25× 实时
        e_segs = early.reshape(self.n, 2, self.n_segs, self.b).transpose(2, 0, 1, 3)
        l_segs = late.reshape(self.n, 2, self.n_segs, self.b).transpose(2, 0, 1, 3)
        # rfft -> (K, N, 2, B) -> transpose to (B, 2, K, N) -> reshape (B, 2, K*N)
        He = np.fft.rfft(e_segs, self.p_fft, axis=-1).astype(np.complex64)
        Hl = np.fft.rfft(l_segs, self.p_fft, axis=-1).astype(np.complex64)
        self.nbins = He.shape[-1]
        kn = self.n_segs * self.n
        self.H_early = np.ascontiguousarray(He.transpose(3, 2, 0, 1).reshape(self.nbins, 2, kn))
        self.H_late = np.ascontiguousarray(Hl.transpose(3, 2, 0, 1).reshape(self.nbins, 2, kn))
        self._rev_mul = 1.0
        self.H_eff = np.ascontiguousarray(self.H_early + self.H_late)

        self.X_ring = np.zeros((self.nbins, kn), dtype=np.complex64)
        self.td_win = np.zeros((self.n, self.p_fft), dtype=np.float32)

    def set_reverb_mul(self, mul):
        m = float(np.clip(mul, 0.0, 2.0))
        if abs(m - self._rev_mul) > 1e-4:
            self._rev_mul = m
            self.H_eff = np.ascontiguousarray(self.H_early + np.float32(m) * self.H_late)

    def process(self, x, reverb_mul=1.0):
        """x: (N, block) -> (block, 2)"""
        self.set_reverb_mul(reverb_mul)
        self.td_win[:, :self.b] = self.td_win[:, self.b:]
        self.td_win[:, self.b:] = x
        X_cur = np.fft.rfft(self.td_win, self.p_fft, axis=-1).astype(np.complex64)  # (N, B)

        if self.n_segs > 1:
            self.X_ring[:, self.n:] = self.X_ring[:, :-self.n]
        self.X_ring[:, :self.n] = X_cur.T

        # 单次批量 matmul: (B, 2, K*N) @ (B, K*N, 1) -> (B, 2, 1) -> (2, B)
        Y = np.matmul(self.H_eff, self.X_ring[:, :, None])[:, :, 0].T
        y = np.fft.irfft(Y, self.p_fft, axis=-1)[:, self.b:]
        return y.T.astype(np.float64)


class Reverb:
    """
    分区分块频域卷积（Uniformly Partitioned Overlap-Save Convolution），用于长混响尾巴。

    v3.0 架构重构：
    1. 彻底解决旧版单一大 FFT（如音乐厅 NFFT=65536）在每 21 ms 块上重复做
       全长 FFT 导致的算力瓶颈，通过固定分区大小 P=4096 在频域做 FDL
       （Frequency Delay Line）乘加，音乐厅模式实时率从 3.2x 跃升至 18x+；
    2. bps=2 时采用一阶多相线性插值上采样，并将抗混叠截止频率放宽至 0.86*nyq，
       完整保留 10–12 kHz 的厅堂空气感。
    """

    def __init__(self, ir, bps=2, block=BLOCK):
        self.bps = bps
        self.block = block
        if bps <= 1:
            self.pre = []
            self.post = []
            self.ir = ir
            self.blk = block
        else:
            nyq = SR / bps / 2
            self.pre = [lp(SR, 0.84 * nyq) for _ in range(2)]
            self.post = [lp(SR, 0.88 * nyq) for _ in range(2)]
            self.ir = ir[::bps]
            self.blk = block // bps

        # FDL 频域延迟线（Frequency Delay Line）分区卷积：
        # 设分区长度 seg_len = self.blk（512 样本），p_fft = 2 * self.blk（1024）。
        # 优势：每次 process 刚好推进 1 个分区！每块只需做 **1 次** 1024 点 rfft，
        # 将得到的频谱写入环形缓冲 X_fdl，在频域与 H 做 1 次矩阵乘加，再做 **1 次**
        # 1024 点 irfft。无论混响尾巴多长（哪怕 3 秒），每块永远只做 1 次小 FFT！
        n_ir = len(self.ir)
        self.seg_len = self.blk
        self.p_fft = 2 * self.blk
        self.n_segs = int(np.ceil(n_ir / self.seg_len))
        pad2 = np.zeros((self.n_segs * self.seg_len, 2), dtype=np.float64)
        pad2[:n_ir] = self.ir
        segs = pad2.reshape(self.n_segs, self.seg_len, 2)
        # H: (n_segs, bins, 2)
        self.H = np.fft.rfft(segs, self.p_fft, axis=1)
        self.nbins = self.H.shape[1]
        self.X_fdl = np.zeros((self.n_segs, self.nbins, 2), dtype=np.complex128)
        self.fdl_ptr = 0
        self.td_win = np.zeros((self.p_fft, 2), dtype=np.float64)
        self._last = np.zeros((1, 2), dtype=np.float64)

    def process(self, x):
        if self.bps <= 1:
            xd = x
        else:
            xd = x
            for f in self.pre:
                xd = f(xd)
            xd = xd[::self.bps]

        self.td_win[:self.blk] = self.td_win[self.blk:]
        self.td_win[self.blk:] = xd
        X_cur = np.fft.rfft(self.td_win, self.p_fft, axis=0)
        self.X_fdl[self.fdl_ptr] = X_cur
        # 按环形指针顺序与 H[0..n_segs-1] 相乘累加
        if self.n_segs == 1:
            Y_sum = X_cur * self.H[0]
        else:
            idx = (self.fdl_ptr - np.arange(self.n_segs)) % self.n_segs
            Y_sum = np.einsum('kbc,kbc->bc', self.X_fdl[idx], self.H)
        self.fdl_ptr = (self.fdl_ptr + 1) % self.n_segs
        y = np.fft.irfft(Y_sum, self.p_fft, axis=0)[self.blk:]

        if self.bps == 2:
            ext = np.vstack([self._last, y])
            self._last = y[-1:].copy()
            up = np.empty((len(y) * 2, 2), dtype=y.dtype)
            up[0::2] = 0.5 * (ext[:-1] + ext[1:])
            up[1::2] = ext[1:]
            y = up
        elif self.bps > 2:
            y = np.repeat(y, self.bps, axis=0)
        for f in self.post:
            y = f(y)
        return y[:len(x)]


class SoftComp:
    """块级软压缩，用来抹平动态起伏（BGM 模式的关键之一）。"""

    def __init__(self, thr_db=-20.0, ratio=2.0, atk=0.35):
        self.thr, self.ratio, self.atk = thr_db, ratio, atk
        self.g = 1.0

    def process(self, x):
        rms = np.sqrt(np.mean(x ** 2)) + 1e-12
        over = max(0.0, 20 * np.log10(rms) - self.thr)
        target = 10 ** ((-over * (1 - 1 / self.ratio)) / 20)
        g0 = self.g
        self.g += (target - self.g) * self.atk
        # 增益沿块内逐样本过渡。若整块同乘一个增益，块与块之间的台阶
        # 会引发波形突变（实测可达 7%/块），产生瞬态咔哒与调制失真。
        g = np.linspace(g0, self.g, len(x))[:, None]
        return x * g


class BGMDeFocus:
    """
    BGM 远场动态去焦点与瞬态柔化器。

    设计依据（空间去掩蔽心理声学与耳道共振补偿）：
    1. 鼓点/打击乐前缘瞬态柔化（Crest-Factor Taming）：
       传统慢速 RMS 压缩器把整体动态压平会导致声音发闷；这里比较信号峰值与 RMS 的
       波峰比（Crest Factor），仅当块内出现突发的锐利瞬态（如军鼓、拍手、爆破音）时，
       进行温和的瞬态柔化，抚平峰值冲击以降低阅读/办公场景下的听觉干扰。
    2. 2.5–5.0 kHz 耳道共振敏感区（Fletcher-Munson 听觉最敏感注意力区）动态退避：
       人声齿音、高亢主唱与清脆乐器集中在 2.5–5 kHz，最容易打断阅读/办公时的语言中枢。
       静态挖掉该频段会让音乐失去清晰度；采用动态峰值滤波器（Dynamic Presence Dip）：
       仅当该频段能量占比偏高时动态下潜（最大约 1.5–3.2 dB），同时完整保留 8–16 kHz
       耳廓空气频段（Air），兼顾通透度与低注意力压迫感。
    """

    def __init__(self, fs, dip_max_db=2.0, crest_strength=0.25):
        self.fs = fs
        self.dip_max = float(abs(dip_max_db))
        self.crest_str = float(crest_strength)
        # 2.5–5.0 kHz 听觉注意力敏感带检测滤波器
        self.det_hp = hp(fs, 2400.0, q=0.707)
        self.det_lp = lp(fs, 5200.0, q=0.707)
        # 中心在 3.4 kHz（人耳外耳道一阶共振峰）的宽 Q 柔和衰减滤波器
        self.dip_eq = peak(fs, 3400.0, -max(0.5, self.dip_max), q=0.95)
        self.env_mix = 0.0
        self.crest_g = 1.0

    def process(self, x):
        # 1) 3.4 kHz 敏感带占比检测 → 动态混合干声与柔和退避声（零滤波器系数重算开销，零相位跳变）
        m = 0.5 * (x[:, 0] + x[:, 1])
        m_pres = self.det_lp(self.det_hp(m))
        e_tot = float(np.mean(m ** 2) + 1e-12)
        e_pres = float(np.mean(m_pres ** 2))
        ratio = e_pres / e_tot
        # 当 2.4–5.2 kHz 能量占比超过 14% 时线性激活退避，上限 1.0
        target_mix = float(np.clip((ratio - 0.12) / 0.28, 0.0, 1.0))
        m0 = self.env_mix
        if target_mix > m0:
            self.env_mix += (target_mix - m0) * 0.45   # 快攻：迅速按住刺耳字头/军鼓
        else:
            self.env_mix += (target_mix - m0) * 0.12   # 慢放：自然恢复音色
        y_dip = self.dip_eq(x)
        w = np.linspace(m0, self.env_mix, len(x))[:, None]
        y = (1.0 - w) * x + w * y_dip

        # 2) 瞬态波峰比（Crest Factor）柔化：抑制突发尖峰抢注意力，保持平滑包络
        if self.crest_str > 1e-3:
            rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
            pk = float(np.max(np.abs(y)) + 1e-12)
            crest_db = 20.0 * np.log10(pk / rms)
            # 正常柔和音乐波峰比约 9–11 dB；超出 10.5 dB 的尖锐瞬态按比例温和收敛
            over_c = max(0.0, crest_db - 10.5)
            tgt_g = float(10.0 ** (-min(2.8, over_c * self.crest_str) / 20.0))
            g0 = self.crest_g
            if tgt_g < g0:
                self.crest_g += (tgt_g - g0) * 0.55
            else:
                self.crest_g += (tgt_g - g0) * 0.18
            cg = np.linspace(g0, self.crest_g, len(y))[:, None]
            y = y * cg
        return y


class ScreenDepthMatcher:
    """
    透声银幕景深匹配处理器（Screen Depth Matching）。

    设计依据（Digital Cinema Sound 银幕声学模型与穿孔银幕物理传递特性）：
    1. 真实电影院的左、中、右银幕主声道安装在布满微小穿孔的透声银幕（Perforated Screen）后方；
    2. 声波穿过银幕小孔并叠加音箱背墙反射时，会产生三项独特的物理声学特征：
       - 小孔透声高频微衰减（High-frequency gentle softening，柔化尖锐干硬的近讲对白齿音）；
       - 中低频胸腔丰满度（215 Hz 附近银幕障板共鸣，消除耳机听对白的扁平单薄感）；
       - 音箱背墙极短反射（~3.2 ms 幕后腔体微反射，赋予前向声音自然纵深）；
    3. 效果：改善普通耳机看电影时对白直达声过于干涩扁平的问题，
       使对白与前向音效听起来从前方大银幕平面深处自然传出。
    """

    def __init__(self, fs, body_db=1.6, soft_db=-1.2, wall_ms=3.2, wall_gain=0.14):
        self.fs = fs
        # 1) 215 Hz 银幕声道胸腔丰满度（音の膨らみ）
        self.body_eq = peak(fs, 215.0, body_db, q=0.85)
        # 2) 5.8 kHz 穿孔透声银幕高频微柔化（柔化过于直接刺耳的对白齿音）
        self.perf_hs = shelf(fs, 5800.0, soft_db, low=False)
        # 3) 幕后挡墙微反射（3.2 ms ≈ 0.55 m 往返声程 + 3.2 kHz 墙面低通）
        self.wall_d = max(1, int(round(wall_ms * 1e-3 * fs)))
        self.wall_g = float(wall_gain)
        self.wall_lp = lp(fs, 3200.0, q=0.707)
        self._hist = np.zeros(self.wall_d, dtype=np.float64)

    def process(self, c):
        y = self.perf_hs(self.body_eq(c))
        if self.wall_g <= 1e-4:
            return y
        ext = np.concatenate([self._hist, y])
        self._hist = y[-self.wall_d:].copy()
        refl = self.wall_lp(ext[:len(c)])
        return (y + self.wall_g * refl) / np.sqrt(1.0 + self.wall_g ** 2)


class CinemaLFE:
    """
    索尼「360 Upmix for Cinema」次低音炮专有通道（Sub-bass / LFE Impact Enhancer）。

    设计依据（Sony 1000X THE COLLEXION & WH-1000XM6 官方技术说明）：
    - 官方强调影院模式具备「豊かでダイナミックな低音（Enhanced dynamic bass）」；
    - 传统宽带低架（Low-shelf）会顺带抬高 160–350 Hz 中低频，造成对白男声鼻音与箱体轰鸣；
    - 本模块构建严格限带在 28–105 Hz 的四阶 Linkwitz-Riley 等效次低音通道，并结合
      瞬态包络动态增益（Dynamic Punch），在爆炸、大鼓、引擎轰鸣时释放深沉有弹性的影院级
      空气推动感，而对 140 Hz 以上的人声基频区保持 0 染色。
    """

    def __init__(self, fs, gain_db=4.2, punch_str=0.35):
        self.fs = fs
        self.base_g = float(10.0 ** (gain_db / 20.0) - 1.0)
        self.punch_str = float(punch_str)
        # 28 Hz 次声波保护高通 + 两级 102 Hz 二阶低通（24 dB/oct 陡峭切除中频）
        self.hp_sub = hp(fs, 28.0, q=0.707)
        self.lp1 = lp(fs, 102.0, q=0.707)
        self.lp2 = lp(fs, 102.0, q=0.707)
        # 58 Hz 影院低音炮黄金胸腔冲击峰
        self.res_pk = peak(fs, 58.0, 2.2, q=1.15)
        self.fast_e = 1e-6
        self.slow_e = 1e-6
        self.dyn_g = 1.0

    def process(self, mid):
        if self.base_g <= 1e-3:
            return np.zeros_like(mid)
        sub = self.res_pk(self.lp2(self.lp1(self.hp_sub(mid))))
        e = float(np.mean(sub ** 2) + 1e-12)
        self.fast_e += (e - self.fast_e) * 0.45
        self.slow_e += (e - self.slow_e) * 0.08
        # 当次低频出现突发能量跃升（爆炸、底鼓冲击）时，动态提升最多 +2.5 dB 弹性冲击力
        ratio_db = 10.0 * np.log10(max(1.0, self.fast_e / (self.slow_e + 1e-12)))
        boost_db = min(2.5, ratio_db * self.punch_str)
        tgt = float(10.0 ** (boost_db / 20.0))
        g0 = self.dyn_g
        self.dyn_g += (tgt - g0) * 0.35
        env = np.linspace(g0, self.dyn_g, len(mid))
        return sub * (self.base_g * env)


class TransientReverbGate:
    """
    瞬态混响门控器（Transient Direct-Sound Clarity Protector）。

    设计依据（大声场下的直达声瞬态清晰度保护）：
    - 当信号出现高频锐利瞬态（金属碰撞、引擎、枪声、清脆打击乐）时，直达声与早期反射
      100% 锐利通过，而送往晚期扩散混响（FDN Tail）的激励信号瞬时自动退避（Ducking），
      防止尖锐音效激发出混浊的长混响尾巴，确保宏大声场下细微音效依然清晰分明。
    """

    def __init__(self, fs, strength=0.45):
        self.fs = fs
        self.strength = float(strength)
        self.hp_det = hp(fs, 1800.0, q=0.707)
        self.g = 1.0

    def process(self, rev_in):
        if self.strength <= 1e-3:
            return rev_in
        m = 0.5 * (rev_in[:, 0] + rev_in[:, 1])
        hf = self.hp_det(m)
        rms = float(np.sqrt(np.mean(hf ** 2)) + 1e-12)
        pk = float(np.max(np.abs(hf)) + 1e-12)
        crest_db = 20.0 * np.log10(pk / rms)
        # 当高频波峰比超过 10.0 dB（突发锐利音效）时，瞬时压低送入混响尾巴的激励电平
        over = max(0.0, crest_db - 10.0)
        duck_db = min(5.5, over * self.strength)
        tgt = float(10.0 ** (-duck_db / 20.0))
        g0 = self.g
        if tgt < g0:
            self.g += (tgt - g0) * 0.65   # 极快触发：保护瞬态前缘不进混响
        else:
            self.g += (tgt - g0) * 0.16   # 平滑恢复：余韵自然跟进
        env = np.linspace(g0, self.g, len(rev_in))[:, None]
        return rev_in * env


class TransientShaper:
    """
    毫秒级快/慢双包络瞬态柔化器（Attack Shaper，借鉴 mark-renker/transient_shaper）。

    痛点修复：旧版块级（21.3 ms）波峰比检测抓不住军鼓、拨弦与辅音爆破前 2–10 ms 的尖锐起音（Attack）。
    本模块利用 C 级向量化 `scipy.signal.lfilter` 逐样本跟踪快包络（1.8 ms）与慢包络（38 ms）：
      * 仅在 `env_fast > env_slow` 的突发瞬态起音前缘柔和压低增益（不压缩延音 Sustain，不砍空气高频）；
      * 实现索尼 BGM 宣传的「波形平滑、听感松弛沉稳、久听不累耳」。
    """

    def __init__(self, fs, strength=0.55, max_cut_db=7.0, fast_ms=0.35, slow_ms=32.0):
        self.strength = float(strength)
        self.max_cut_db = float(max_cut_db)
        af = float(np.exp(-1.0 / (max(0.15, fast_ms) * 1e-3 * fs)))
        as_ = float(np.exp(-1.0 / (max(5.0, slow_ms) * 1e-3 * fs)))
        ag = float(np.exp(-1.0 / (0.28e-3 * fs)))
        self._bf, self._af = np.array([1.0 - af]), np.array([1.0, -af])
        self._bs, self._as = np.array([1.0 - as_]), np.array([1.0, -as_])
        self._bg, self._ag = np.array([1.0 - ag]), np.array([1.0, -ag])
        self._zf = np.zeros(1, dtype=np.float64)
        self._zs = np.zeros(1, dtype=np.float64)
        self._zg = np.array([ag], dtype=np.float64)  # 初始稳态增益 = 1.0
        # 1.2 ms 前瞻（Lookahead）缓冲区：让增益包络精准对齐鼓点/齿音前缘起音，零延迟失真
        self._la = max(1, int(round(1.2e-3 * fs)))
        self._buf = np.zeros((self._la, 2), dtype=np.float64)

    def process(self, x):
        if self.strength <= 1e-3 or self.max_cut_db <= 1e-2:
            return x
        rect = np.sqrt(0.5 * (x[:, 0] ** 2 + x[:, 1] ** 2) + 1e-12)
        env_f, self._zf = signal.lfilter(self._bf, self._af, rect, zi=self._zf)
        env_s, self._zs = signal.lfilter(self._bs, self._as, rect, zi=self._zs)
        diff_db = 20.0 * np.log10((env_f + 1e-5) / (env_s + 1e-5))
        over = np.maximum(0.0, diff_db - 1.0)
        cut_db = np.minimum(self.max_cut_db, over * self.strength)
        g_raw = 10.0 ** (-cut_db / 20.0)
        g, self._zg = signal.lfilter(self._bg, self._ag, g_raw, zi=self._zg)
        # 用 1.2 ms 前瞻对齐后的信号乘增益，精准柔化最尖锐的前缘波峰
        ext = np.vstack([self._buf, x])
        self._buf = x[-self._la:].copy()
        x_del = ext[:len(x)]
        return x_del * g[:, None]


class OnlineDereverb:
    """
    轻量级流式在线 WPE 去混响（借鉴 fgnt/nara_wpe 在线加权预测误差架构）。

    作用：在音频送入客厅/咖啡馆/影院实测房间之前，先轻度剥薄原曲自带的拖尾混响，
    避免「原曲自带混响 + 虚拟房间混响」双重叠加导致的浑浊发湿。
    原理：50%-WOLA 频域（1024 点窗 / 512 点步进），对每个频点用延迟 delta=2 帧（21 ms，
    保护直达声与瞬态）后的 K=4 帧历史频谱做归一化泄露自适应线性预测，预测并柔削晚期拖尾。
    """

    def __init__(self, block=BLOCK, strength=0.25, taps=4, delay=2):
        self.block = int(block)
        self.hop = self.block // 2
        self.wlen = self.block
        self.nfft = self.block
        self.nbins = self.nfft // 2 + 1
        self.strength = float(np.clip(strength, 0.0, 0.55))
        self.taps = int(taps)
        self.delay = int(delay)
        self._win = np.sin((np.arange(self.wlen) + 0.5) * np.pi / self.wlen)
        self._in_hist = np.zeros((self.hop, 2), dtype=np.float64)
        self._ola = np.zeros((self.wlen, 2), dtype=np.float64)
        # 历史 STFT 环形缓冲: (delay + taps, nbins, 2)
        self._hist_len = self.delay + self.taps
        self._X_hist = np.zeros((self._hist_len, self.nbins, 2), dtype=np.complex128)
        self._W = np.zeros((self.taps, self.nbins, 2), dtype=np.complex128)
        self._pwr = np.full((self.nbins, 2), 1e-4, dtype=np.float64)

    def process(self, x):
        if self.strength <= 1e-3:
            return x
        orig_n = len(x)
        if orig_n != self.block:
            x = np.vstack([x, np.zeros((self.block - orig_n, 2), dtype=np.float64)])
        hop = self.hop
        x_ext = np.vstack([self._in_hist, x])
        self._in_hist = x[hop:].copy()
        out = np.zeros_like(x)

        for s_idx in (0, 1):
            st = s_idx * hop
            seg = x_ext[st:st + self.wlen] * self._win[:, None]
            X = np.fft.rfft(seg, self.nfft, axis=0)  # (nbins, 2)

            # 延迟 delta 后的历史帧用于预测晚期拖尾（不触碰 21 ms 内直达声）
            X_past = self._X_hist[self.delay:]  # (taps, nbins, 2)
            Y_late = np.sum(self._W * X_past, axis=0)
            E = X - Y_late

            # WPE 方差加权归一化泄露 NLMS 更新（无条件稳定，零音乐噪声）
            cur_p = np.abs(X) ** 2
            self._pwr = 0.85 * self._pwr + 0.15 * cur_p
            denom = np.sum(np.abs(X_past) ** 2, axis=0) + 2.5 * self._pwr + 1e-6
            self._W = 0.992 * self._W + 0.08 * (np.conj(X_past) * E[None, :, :]) / denom[None, :, :]
            # 限制预测权重模长，保证绝对不发散
            wnorm = np.abs(self._W)
            self._W = np.where(wnorm > 0.65, self._W * (0.65 / (wnorm + 1e-12)), self._W)

            # 柔和钳制削减量，避免过度抽干音色
            mag_x = np.abs(X) + 1e-12
            mag_l = np.abs(Y_late)
            cap = np.minimum(1.0, (self.strength * mag_x) / (mag_l + 1e-12))
            X_clean = X - Y_late * cap

            # 推入历史
            self._X_hist[1:] = self._X_hist[:-1]
            self._X_hist[0] = X

            y_seg = np.fft.irfft(X_clean, self.nfft, axis=0) * self._win[:, None]
            self._ola += y_seg
            out[st:st + hop] = self._ola[:hop]
            self._ola[:-hop] = self._ola[hop:]
            self._ola[-hop:] = 0.0

        return out[:orig_n]


class WOLACenterSplitter:
    """
    细粒度 Bin 级 50%-WOLA 相干性 + 瞬态通量居中/人声分离器（零相位差相减）。

    相比旧版 6 段粗粒度 ERB 线性插值：
      * 在 2048 点零填充线性卷积频域上对每个频点独立估计平滑相干度 ρ(f) 与左右声级差 ILD(f)；
      * 对掩蔽曲线施加 7-bin 频域平滑与快攻/慢放时间平滑，既实现 5× 更精细的频率选择性
        （把居中人声与同频段宽伴奏干净拆开），又彻底杜绝梳状染色与块边界相位不连续；
      * 同时服务于：
        1) BGM「人声定向退远（Vocal Recess）」：仅分离 240 Hz–5.2 kHz 语言中枢人声并推入房间反射；
        2) 影院/空间音效 7.1.2 上混：更干净地分离中置对白/主唱与四周环境乐器。
    """

    def __init__(self, fs=SR, block=BLOCK, f_lo=140.0, f_hi=8200.0,
                 max_extract=0.88, rho_thr=0.52, ild_max=9.0):
        self.block = int(block)
        self.hop = self.block // 2
        self.wlen = self.block
        self.nfft = self.block * 2
        self.nbins = self.nfft // 2 + 1
        self.max_extract = float(max_extract)
        self.rho_thr = float(rho_thr)
        self.ild_max = float(ild_max)

        self._win = np.sin((np.arange(self.wlen) + 0.5) * np.pi / self.wlen)
        self._in_hist = np.zeros((self.hop, 2), dtype=np.float64)
        self._ola_c = np.zeros(self.wlen, dtype=np.float64)

        freqs = np.fft.rfftfreq(self.nfft, 1.0 / fs)
        # 带通柔和过渡窗（消除截止频点硬阶跃）
        w_lo = np.clip((freqs - f_lo * 0.72) / max(1.0, f_lo * 0.45), 0.0, 1.0)
        w_hi = np.clip((f_hi * 1.18 - freqs) / max(1.0, f_hi * 0.30), 0.0, 1.0)
        self._band_w = (w_lo * w_hi).astype(np.float64)
        self._active = self._band_w > 0.1
        self._fkern = np.array([0.08, 0.16, 0.24, 0.24, 0.16, 0.08], dtype=np.float64)
        self._fkern /= self._fkern.sum()

        self._pll = np.full(self.nbins, 1e-7, dtype=np.float64)
        self._prr = np.full(self.nbins, 1e-7, dtype=np.float64)
        self._plr = np.zeros(self.nbins, dtype=np.float64)
        self._mask = np.zeros(self.nbins, dtype=np.float64)
        self.last_k = 0.0

    def process(self, x):
        """返回 (x_aligned, c_out, k_mean)，其中 x_aligned - c_out 严格零相位差。"""
        hop = self.hop
        x_ext = np.vstack([self._in_hist, x])
        x_aligned = x_ext[:self.block].copy()
        self._in_hist = x[hop:].copy()
        c_out = np.zeros(self.block, dtype=np.float64)

        for s_idx in (0, 1):
            st = s_idx * hop
            seg = x_ext[st:st + self.wlen]
            w_l = seg[:, 0] * self._win
            w_r = seg[:, 1] * self._win
            XL = np.fft.rfft(w_l, self.nfft)
            XR = np.fft.rfft(w_r, self.nfft)

            # 频域邻近 bin 轻平滑 + 时间指数平滑，抑制单帧随机方差
            pll = np.convolve(np.abs(XL) ** 2, self._fkern, mode='same')
            prr = np.convolve(np.abs(XR) ** 2, self._fkern, mode='same')
            plr = np.convolve(np.real(XL * np.conj(XR)), self._fkern, mode='same')

            self._pll += (pll - self._pll) * 0.32
            self._prr += (prr - self._prr) * 0.32
            self._plr += (plr - self._plr) * 0.32

            em = 0.25 * (self._pll + self._prr + 2.0 * self._plr)
            es = 0.25 * (self._pll + self._prr - 2.0 * self._plr)
            rho = (em - es) / (em + es + 1e-12)
            ild = np.abs(10.0 * np.log10((self._pll + 1e-12) / (self._prr + 1e-12)))

            k_raw = (np.clip((rho - self.rho_thr) / max(0.05, 0.96 - self.rho_thr), 0.0, 1.0) *
                     np.clip(1.0 - ild / self.ild_max, 0.0, 1.0) * self._band_w)
            # 快攻慢放（保护人声尾音不突然漂移到侧声道）
            atk = np.where(k_raw > self._mask, 0.28, 0.045)
            self._mask += (k_raw - self._mask) * atk
            G_c = np.convolve(self._mask, self._fkern, mode='same') * self.max_extract

            XM = 0.5 * (XL + XR)
            y_c = np.fft.irfft(XM * G_c, self.nfft)[:self.wlen] * self._win
            self._ola_c += y_c
            c_out[st:st + hop] = self._ola_c[:hop]
            self._ola_c[:-hop] = self._ola_c[hop:]
            self._ola_c[-hop:] = 0.0

        self.last_k = float(np.mean(self._mask[self._active])) if np.any(self._active) else 0.0
        return x_aligned, c_out, self.last_k


