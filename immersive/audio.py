# -*- coding: utf-8 -*-
"""
系统音频捕获与播放。

链路：系统默认输出 → 虚拟声卡 → 本程序抓回环 → 引擎 → 耳机
启动时把默认输出切到虚拟声卡，停止/退出时切回原设备，
所以关掉程序后系统声音照常从原设备出。
"""

import json
import os
import queue
import tempfile
import threading
import time

import numpy as np

from . import engine as eng

try:
    import warnings
    import soundcard as sc
    warnings.filterwarnings('ignore', module='soundcard')
except Exception:                                    # 缺少依赖时降级为无声
    sc = None

SR = eng.SR
BLOCK = eng.BLOCK
QLEN = 8                    # 采集/输出各级队列深度（约 170 ms 抖动余量，
                            # drop-oldest 保证不会无限积压）
PLAY_BUF = SR // 25         # 播放端设备缓冲 40 ms
VIRTUAL = ('CABLE', 'VOICEMEETER', 'VIRTUAL', 'VB-AUDIO')
# 虚拟声卡端点名的优先顺序：带 CABLE IN / 16 CH 的通常才是能出声的那条
CABLE_PREF = ('CABLE IN 16', 'CABLE INPUT', 'CABLE IN', '16 CH', 'CABLE')


def available():
    return sc is not None


def is_virtual(name):
    u = (name or '').upper()
    return any(k in u for k in VIRTUAL)


# ---------------------------------------------------------------- 设备枚举
_dev_cache = {'t': 0.0, 'v': ([], [])}
_dev_lock = threading.Lock()


def devices(refresh=False):
    """(全部播放端点, 全部回环捕获端点)。缓存 2 秒，避免面板轮询时反复枚举。"""
    if sc is None:
        return [], []
    with _dev_lock:
        if not refresh and time.time() - _dev_cache['t'] < 2.0:
            return _dev_cache['v']
        try:
            outs = list(sc.all_speakers())
            ins = list(sc.all_microphones(include_loopback=True))
        except Exception:
            return _dev_cache['v']
        _dev_cache.update(t=time.time(), v=(outs, ins))
        return outs, ins


def _loopbacks():
    _, ins = devices()
    return [d for d in ins if getattr(d, 'isloopback', False)]


def _cable_inputs():
    """虚拟声卡那头能抓到声音的捕获设备，按可用性排序。"""
    _, ins = devices()
    out = []
    for d in ins:
        if not is_virtual(d.name):
            continue
        u = d.name.upper()
        # 16 声道播放端点的回环会串进 -39 dB 的反相内容（声场发糊、
        # 听感像持续杂音），无论排序还是手动选择都不允许它作为输入
        if 'CABLE IN 16' in u or '16 CH' in u:
            continue
        # 回环优先（名字与播放端点一致，最稳），其次驱动自带的 CABLE OUTPUT
        score = 0 if ('CABLE OUTPUT' in u or 'CABLE OUT' in u) else 2
        score += 0 if getattr(d, 'isloopback', False) else 1
        out.append((score, d))
    out.sort(key=lambda t: t[0])
    return [d for _, d in out]


def input_choices(cable_name=None, current=None):
    """面板里可选的输入：只列 2 声道直通端点，杜绝选到 16 声道回环。"""
    out = [d.name for d in _cable_inputs()]
    if current and current not in out:
        out.insert(0, current)
    return out


def probe(spk):
    try:
        with spk.player(samplerate=SR, channels=2) as p:
            p.play(np.zeros((480, 2), dtype=np.float32))
        return True
    except Exception:
        return False


def base_name(n):
    """去掉驱动后缀的主名：'耳机 (WH-CH720N)' -> '耳机'。注册表和 soundcard 命名不一致时用。"""
    n = (n or '').strip()
    i = n.rfind(' (')
    return (n[:i] if i > 0 else n).strip().upper()


def cable_render(prefer=None):
    """
    能出声的虚拟播放端点 -> (路由 ID, 名称, Speaker)。
    soundcard 的设备对象自带端点 ID，直接拿来用，不用猜名字。
    """
    if sc is None:
        return None, None, None
    cands = []
    for d in devices()[0]:
        if not is_virtual(d.name):
            continue
        did = getattr(d, 'id', None)
        if did:
            cands.append((d, did))

    def rank(item):
        n = item[0].name.upper()
        for k, key in enumerate(CABLE_PREF):
            if key in n:
                return k
        return len(CABLE_PREF)

    cands.sort(key=rank)
    if prefer:                                    # 上次用成功过的那条先试
        cands.sort(key=lambda t: 0 if t[0].name == prefer else 1)
    for d, did in cands:
        if probe(d):
            return did, d.name, d
    return None, None, None


def id_of(name):
    """端点名 -> 端点 ID（soundcard 自带，精确）。"""
    if not name:
        return None
    for d in devices()[0]:
        if d.name == name:
            did = getattr(d, 'id', None)
            if did:
                return did
    return None


# ---------------------------------------------------------------- 配置与还原
def _cfg_path():
    base = os.environ.get('LOCALAPPDATA') or tempfile.gettempdir()
    return os.path.join(base, 'ImmersiveAudio', 'config.json')


def cfg_load():
    try:
        with open(_cfg_path(), encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def cfg_save(**kw):
    p = _cfg_path()
    d = cfg_load()
    d.update(kw)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


def _route_file():
    return os.path.join(tempfile.gettempdir(), 'immersive_route.json')


def _save_route(prev_id, cable_id):
    try:
        with open(_route_file(), 'w', encoding='utf-8') as f:
            json.dump({'prev': prev_id, 'cable': cable_id}, f)
    except Exception:
        pass


def _clear_route():
    try:
        os.remove(_route_file())
    except Exception:
        pass


def recover_route():
    """上次异常退出没还原的话补上，避免系统声音一直卡在虚拟声卡里。"""
    try:
        from . import route
    except Exception:
        return False
    try:
        with open(_route_file(), encoding='utf-8') as f:
            r = json.load(f)
    except Exception:
        return False
    cur, _ = route.default_endpoint()
    done = False
    if cur and r.get('cable') and cur.upper() == r['cable'].upper():
        target = r.get('prev')
        if not target or target.upper() == r['cable'].upper():
            target = id_of(cfg_load().get('out', ''))
        if target:
            done = bool(route.set_default(target))
    _clear_route()
    return done


# ---------------------------------------------------------------- 处理流
class Stream:
    """
    采集 / 处理 / 播放各占一个线程，之间用有界队列解耦。

    为什么不能用单线程串起来：record() 会阻塞到下一块数据到齐（21 ms），
    play() 会阻塞到设备缓冲腾出空位（旧缓冲只有 10 ms，实测 30 ms）。
    两者相加就已经超过一块的时长，再加上 DSP，采集端必然每块都溢出丢数据，
    听感就是持续的爆音和卡顿。所以三件事必须分开：
        采集线程 → cap_q → 处理线程 → out_q → 播放线程
    播放线程是节拍器（play 按设备时钟阻塞），队列深度吸收调度抖动。
    所有状态放在 self 上，UI 只读。
    """

    def __init__(self, engine):
        self.engine = engine
        self.running = False
        self.error = None
        self.warn = None
        self.in_name = ''
        self.out_name = ''
        self.cable_name = ''
        self.level = 0.0
        self.rt = 0.0
        self.xrun = 0                    # 播放端断流次数
        self.dropped = 0                 # 队列满被丢掉的块数，联调时看这个
        self.routed = False
        self.sys_vol = 1.0               # 系统音量同步标量 (0.0~1.0)
        self.sys_mute = False            # 系统静音状态
        self._prev_default = None
        self._cable_id = None
        self._out_dev_id = None
        self._threads = []
        self._stop = threading.Event()
        self._lock = threading.Lock()

    # ---------------- 选设备
    def resolve(self, in_key=None, out_key=None):
        """定下 输出(耳机) / 输入(虚拟声卡回环) / 虚拟端点，结果写进配置。"""
        if sc is None:
            self.error = '缺少音频组件 (soundcard)'
            return False
        self.error = None
        self.warn = None
        cfg = cfg_load()

        outs, _ = devices(refresh=True)
        if not outs:
            self.error = '没有找到任何播放设备'
            return False

        # 输出：显式选择 → 上次记住 → 系统当前默认 → 第一个可用
        phys = [d for d in outs if not is_virtual(d.name)]
        by_name = {d.name: d for d in phys}
        out = by_name.get(out_key) or by_name.get(cfg.get('out'))
        cur_id, cur_name = None, None
        try:
            from . import route
            cur_id, cur_name = route.default_endpoint()
        except Exception:
            pass
        if out is None and cur_name and not is_virtual(cur_name):
            out = by_name.get(cur_name) or next(
                (d for d in phys if base_name(d.name) == base_name(cur_name)), None)
        if out is None and phys:
            out = phys[0]
        if out is None:
            self.error = '只有虚拟声卡可用，没有能出声的设备'
            return False
        self.out_dev, self.out_name = out, out.name
        self._out_dev_id = getattr(out, 'id', None) or id_of(self.out_name)
        try:
            from . import route
            v, m = route.get_volume(self._out_dev_id)
            if v is not None:
                self.sys_vol = v
                self.sys_mute = bool(m)
        except Exception:
            pass

        # 虚拟端点：真正能开流的那条
        self._cable_id, self.cable_name, _ = cable_render(cfg.get('cable'))
        if not self._cable_id:
            self.warn = '尚未安装虚拟声卡，点击「一键安装虚拟声卡」即可自动配置'
            in_key = None

        # 输入：显式选择 → 虚拟声卡自带的录音端点。
        # 录音端点（CABLE Output）是 2 声道直通；如果去抓 16 声道播放端点的
        # 回环，左右会串进来 −39 dB 的反相内容，声场发糊、听感像杂音。
        ins = _cable_inputs() or _loopbacks()
        inp = next((d for d in ins if d.name == in_key), None) if in_key else None
        if inp is None and ins:
            inp = ins[0]
        self.in_dev = inp
        self.in_name = inp.name if inp else ''
        if inp is None:
            self.error = '没有可用的输入通道'
            return False

        if is_virtual(self.out_name):
            self.warn = '输出不能选虚拟声卡，换一个耳机或音箱'
        elif not is_virtual(self.in_name):
            self.warn = '输入不是虚拟声卡，系统声音会被抓两次'
        elif not self._cable_id:
            self.warn = '虚拟声卡不可用'

        cfg_save(out=self.out_name, **{'in': self.in_name},
                 **({'cable': self.cable_name} if self.cable_name else {}),
                 out_id=self._out_id())
        return True

    def _out_id(self):
        """当前输出设备对应的系统端点 ID（用于接管后还原）。"""
        return id_of(self.out_name)

    # ---------------- 默认设备接管与系统音量同步
    def set_volume(self, vol=None, mute=None):
        """从面板或外部主动设置系统音量/静音，同步更新虚拟声卡与物理耳机端点。"""
        try:
            from . import route
        except Exception:
            return False
        if vol is not None:
            self.sys_vol = max(0.0, min(1.0, float(vol)))
        if mute is not None:
            self.sys_mute = bool(mute)
        out_id = self._out_dev_id or self._out_id()
        if out_id:
            route.set_volume(out_id, self.sys_vol, self.sys_mute)
        if self._cable_id and self.routed:
            route.set_volume(self._cable_id, self.sys_vol, self.sys_mute)
        return True

    def _route_in(self):
        if not self._cable_id or is_virtual(self.out_name):
            return False
        try:
            from . import route
        except Exception:
            return False
        out_id = self._out_dev_id or self._out_id()
        # 切换默认端点前，先把物理耳机的当前音量/静音同步到虚拟声卡端点，防止切过去瞬间音量跳变
        if out_id:
            v, m = route.get_volume(out_id)
            if v is not None:
                self.sys_vol = v
                self.sys_mute = bool(m)
                route.set_volume(self._cable_id, v, m)
        prev, _ = route.default_endpoint()
        if prev and prev.upper() == self._cable_id.upper():
            self.routed = True
            # 默认已经是虚拟声卡（上次没收尾），还原目标取自上次记住的物理输出
            self._prev_default = id_of(cfg_load().get('out', '')) or id_of(self.out_name)
            if self._prev_default and self._prev_default.upper() == self._cable_id.upper():
                self._prev_default = None
            return True
        if not route.set_default(self._cable_id):
            self.error = '切换系统默认输出失败'
            return False
        self._prev_default = prev
        _save_route(prev, self._cable_id)
        self.routed = True
        return True

    def _route_out(self):
        self.routed = False
        prev, self._prev_default = self._prev_default, None
        if not prev:
            _clear_route()
            return
        try:
            from . import route
            route.set_default(prev)
        except Exception:
            pass
        _clear_route()

    # ---------------- 线程
    def start(self):
        with self._lock:
            if self.running:
                return True
            if not hasattr(self, 'out_dev'):
                if not self.resolve():
                    return False
            self.error = None
            if not self._route_in() and not self.warn:
                self.error = self.error or '接管系统输出失败'
            self._stop.clear()
            self.cap_q = queue.Queue(QLEN)
            self.out_q = queue.Queue(QLEN)
            self.level = 0.0
            self.rt = 0.0
            self.xrun = 0
            self.dropped = 0
            self.running = True
            self._threads = [
                threading.Thread(target=self._play_loop, name='audio-out', daemon=True),
                threading.Thread(target=self._rec_loop, name='audio-in', daemon=True),
                threading.Thread(target=self._dsp_loop, name='audio-dsp', daemon=True),
                threading.Thread(target=self._vol_loop, name='audio-vol', daemon=True),
            ]
            for t in self._threads:
                t.start()
            return True

    def stop(self):
        with self._lock:
            self.running = False
            self._stop.set()
            ts, self._threads = self._threads, []
        for t in ts:
            if t.is_alive():
                t.join(timeout=1.5)
        self._route_out()

    def _put(self, q, item):
        """
        入队（永不阻塞）。两级时钟都由声卡驱动，速率天然一致；
        队列只吸收调度抖动，偶发满了就丢最旧的一块，保证贴住实时。
        """
        while True:
            try:
                q.put_nowait(item)
                return
            except queue.Full:
                self.dropped += 1
                try:
                    q.get_nowait()
                except queue.Empty:
                    return

    def _fail(self, e):
        msg = str(e)
        if '0x8889000a' in msg.lower():
            msg = '设备被系统改动，请重新点启动'
        else:
            msg = f'{type(e).__name__}: {msg}'
        self.error = msg
        self.running = False
        self._stop.set()

    def _rec_loop(self):
        try:
            with self.in_dev.recorder(samplerate=SR, channels=2,
                                      blocksize=SR // 10) as rec:
                while not self._stop.is_set():
                    self._put(self.cap_q, rec.record(numframes=BLOCK))
        except Exception as e:
            self._fail(e)

    def _play_loop(self):
        try:
            with self.out_dev.player(samplerate=SR, channels=2,
                                     blocksize=PLAY_BUF) as play:
                # 必须按设备周期（默认 10 ms）的整数倍写入。soundcard 的 play()
                # 在缓冲写满后，跨周期的那一截要干等一个完整周期；用 21 ms 的
                # 块去写，实测吞吐只有 34 kHz，等于每秒丢掉 30% 的音频 ——
                # 听起来就是持续的爆音和跳字。对齐之后吞吐回到 47.8 kHz。
                period = max(64, int(round(play.deviceperiod[0] * SR)))
                fifo = np.zeros((0, 2), dtype=np.float32)
                silence = np.zeros((period, 2), dtype=np.float32)
                # 漂移补偿：采集走虚拟声卡时钟，播放走耳机（蓝牙）时钟，Windows
                # 还会动态微调蓝牙消费速率（实测 ±1.5%）。靠裁块/补静音硬扛，
                # 每次都会造成波形上的硬跳变，引发相位不连续与调制失真。改成 ±3% 以内的线性
                # 插值变速连续跟踪：速率差变成不可闻的极缓慢音调微调。
                pend = np.zeros((1, 2), dtype=np.float32)   # 未消费输入，首帧留作插值参考
                pos = 0.0                                   # 读位置（相对 pend[0]，帧）
                TARGET = 3 * BLOCK                          # 目标积压（帧）
                TAU = 10.0 * SR                             # 积压偏差的修正时间常数
                while not self._stop.is_set():
                    try:
                        pend = np.vstack([pend, self.out_q.get(timeout=0.05)])
                    except queue.Empty:
                        if (len(pend) - 1 - pos +
                                self.out_q.qsize() * BLOCK) < period:
                            self.xrun += 1          # 断流就补一个周期，不能让设备饿死
                            fifo = np.vstack([fifo, silence])

                    backlog = (len(pend) - 1 - pos) + self.out_q.qsize() * BLOCK
                    s = min(max(1.0 + (TARGET - backlog) / TAU, 0.97), 1.03)
                    m = int((len(pend) - 2 - pos) * s)      # 本轮产出的输出帧数（预留 2 帧供三阶插值）
                    if m > 0:
                        p = pos + np.arange(m) / s
                        i0 = np.clip(p.astype(np.int64), 1, max(1, len(pend) - 3))
                        fr = (p - i0)[:, None]
                        # v3.0 四点三次 Hermite / Catmull-Rom 插值：
                        # 相比旧版两点线性插值，三次插值在 8-16 kHz 空气频段衰减接近 0 dB，
                        # 避免重采样把外部化耳廓谱线索抹平。
                        pm1 = pend[i0 - 1]
                        p0 = pend[i0]
                        p1 = pend[i0 + 1]
                        p2 = pend[i0 + 2]
                        c0 = p0
                        c1 = 0.5 * (p1 - pm1)
                        c2 = pm1 - 2.5 * p0 + 2.0 * p1 - 0.5 * p2
                        c3 = 0.5 * (p2 - pm1) + 1.5 * (p0 - p1)
                        y = (((c3 * fr + c2) * fr + c1) * fr + c0).astype(np.float32)
                        keep = max(0, int(i0[-1]) - 1)      # 保留前导帧供下轮三次插值
                        pend = pend[keep:]
                        pos = pos + m / s - keep
                        fifo = np.vstack([fifo, y])

                    k = len(fifo) // period
                    if k:
                        n = min(k, 8) * period
                        play.play(fifo[:n])
                        fifo = fifo[n:]
        except Exception as e:
            self._fail(e)

    def _dsp_loop(self):
        n, dsp_t, hot = 0, 0.0, 0
        try:
            while not self._stop.is_set():
                try:
                    x = self.cap_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                t1 = time.perf_counter()
                y = self.engine.process(x)
                dsp_t += time.perf_counter() - t1

                y = np.clip(y, -1.0, 1.0).astype(np.float32)
                if self.sys_mute:
                    y.fill(0.0)
                self._put(self.out_q, y)

                # 相位守卫：入/出两侧各由一块声卡时钟驱动，速率一致但相位会
                # 慢慢漂，队列被启动瞬态推满后会被钉在满位，之后每次调度抖动
                # 都撞墙丢块。涨过 6 块就裁回 3 块，把延迟锁在 64 ms 上下。
                while self.out_q.qsize() > 6:
                    try:
                        self.out_q.get_nowait()
                        self.dropped += 1
                    except queue.Empty:
                        break

                peak = float(np.max(np.abs(y)))
                self.level += (peak - self.level) * 0.25

                # 回授只会出现在「输入取自正在播放的那台设备」时，声音会一直顶在
                # 满刻度上；正常的满电平音乐不会连续 3 秒不回落，所以门槛放这里
                hot = hot + BLOCK if peak > 0.999 else 0
                if hot > 3 * SR:
                    self.error = '检测到回授，已停止。输入应选虚拟声卡'
                    break

                n += BLOCK
                if n >= SR:
                    self.rt = (n / SR) / max(dsp_t, 1e-6)
                    n, dsp_t, hot = 0, 0.0, 0
        except Exception as e:
            self._fail(e)
        finally:
            self.running = False
            self._stop.set()

    def _vol_loop(self):
        """
        双向系统音量桥接守护线程：
        虚拟声卡 (VB-Cable) 被接管为系统默认设备后，用户按键盘音量键或拖任务栏音量滑块
        改的是虚拟声卡的端点音量，但虚拟声卡驱动内部直通不衰减，导致音量调节失效；
        而蓝牙耳机上的物理按键改的又是耳机端点音量。
        本线程每 60 ms 双向同步虚拟声卡与物理输出端点的音量和静音状态，使系统音量调节完全恢复正常。
        """
        try:
            from . import route
        except Exception:
            return
        out_id = self._out_dev_id or self._out_id()
        cab_id = self._cable_id
        if not out_id:
            return
        last_v, last_m = route.get_volume(out_id)
        if last_v is None:
            last_v, last_m = 1.0, False
        self.sys_vol, self.sys_mute = last_v, bool(last_m)
        if cab_id and self.routed:
            route.set_volume(cab_id, last_v, last_m)

        while not self._stop.is_set():
            time.sleep(0.06)
            try:
                ov, om = route.get_volume(out_id)
                cv, cm = route.get_volume(cab_id) if (cab_id and self.routed) else (None, None)
                if cv is not None and (abs(cv - last_v) > 0.004 or cm != last_m):
                    # 系统默认端点（虚拟声卡）音量/静音被用户调节 -> 同步到物理耳机
                    last_v, last_m = cv, bool(cm)
                    self.sys_vol, self.sys_mute = last_v, last_m
                    route.set_volume(out_id, last_v, last_m)
                elif ov is not None and (abs(ov - last_v) > 0.004 or om != last_m):
                    # 物理耳机本身音量被调节（如蓝牙耳机按键） -> 同步回系统默认端点
                    last_v, last_m = ov, bool(om)
                    self.sys_vol, self.sys_mute = last_v, last_m
                    if cab_id and self.routed:
                        route.set_volume(cab_id, last_v, last_m)
            except Exception:
                pass
