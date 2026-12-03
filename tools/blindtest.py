#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
盲听测试工具（MUSHRA-lite，浏览器界面，可视化配置）。

用途：给每轮算法改动做定量 A/B 对比，代替"凭瞬时印象调参"。

用法（推荐直接双击 blindtest.bat，浏览器会自动打开配置页）：
    python tools/blindtest.py                  # 网页里选曲目/模式/轮次
    python tools/blindtest.py --audio xx.wav   # 跳过配置页直接开测
    python tools/blindtest.py --audio xx.wav --modes myroom,cafe --trials 3

流程：
    1. 曲目来自 testaudio/（内置 4 首已授权曲目，tools/make_testtracks.py 可重做）
    2. 每轮随机取不重叠片段，经各模式离线渲染
       （含隐藏参考=标准、低质锚点=3.5kHz低通）
    3. 响度对齐（可选）：把各条件 RMS 拉平到参考，只留质量差异
    4. 网页里每个条件以随机代号（A/B/C…）出现，自由回放、0-100 打分
    5. 全部轮次完成后揭晓代号→模式对照，结果写 results/*.csv

评分建议（MUSHRA 习惯）：
    100 = 与理想听感无法区分；锚点通常在 20 以下。
    对比的是"空间感/真实感/通透度"整体质量，不是个人口味。
"""

import argparse
import csv
import io
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import butter, lfilter, resample_poly

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from immersive import engine as eng

SR = eng.SR
FADE_MS = 15                      # 片段首尾淡入淡出，避免咔哒声
ANCHOR_FC = 3500.0                # 低质锚点：明显劣化但不至于完全没法听
CODES = 'ABCDEFGHJKLMNPQRST'      # 代号池（去掉易混的 I/O）
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTAUDIO = os.path.join(PROJ, 'testaudio')
MODE_LABELS = {'myroom': '我的房间', 'living': '客厅', 'cafe': '咖啡馆',
               'cinema': '影院', 'spatial': '空间音效'}


# ---------------------------------------------------------------- 曲目库
def list_tracks():
    """testaudio/ 里的曲目 + credits.json 的署名信息。"""
    try:
        with open(os.path.join(TESTAUDIO, 'credits.json'),
                  encoding='utf-8') as f:
            credits = {c['file']: c for c in json.load(f)}
    except Exception:
        credits = {}
    out = []
    if os.path.isdir(TESTAUDIO):
        for fn in sorted(os.listdir(TESTAUDIO)):
            if not fn.lower().endswith(('.wav', '.flac', '.mp3')):
                continue
            try:
                info = sf.info(os.path.join(TESTAUDIO, fn))
            except Exception:
                continue
            c = credits.get(fn, {})
            stem = os.path.splitext(fn)[0]
            out.append(dict(file=fn, title=c.get('title', stem + '（自选）'),
                            artist=c.get('artist', ''),
                            license=c.get('license', ''),
                            source=c.get('source', ''),
                            seconds=round(info.frames / info.samplerate, 1)))
    return out


# ---------------------------------------------------------------- 音频准备
def load_audio(path):
    """读音频（wav/flac/mp3），返回 float64 stereo (n,2) @48k。"""
    d, sr = sf.read(path, always_2d=True)
    d = d[:, :2].astype(np.float64)
    if sr != SR:
        g = np.gcd(sr, SR)
        d = resample_poly(d, SR // g, sr // g, axis=0)
    return d


def pick_segments(x, seconds, n):
    """n 个互不重叠的随机片段（避开最前 2 秒，那里常有起始瞬态）。"""
    L = int(seconds * SR)
    L -= L % eng.BLOCK
    lo, hi = int(2 * SR), len(x) - L
    if hi <= lo:
        reps = int(np.ceil(L * n / max(len(x), 1))) + 1
        x = np.tile(x, (reps, 1))
        hi = len(x) - L
        lo = 0
    starts = np.linspace(lo, hi, n + 1).astype(int)
    rng = np.random.default_rng()
    out = []
    for i in range(n):
        s = int(rng.integers(starts[i], max(starts[i + 1], starts[i] + 1)))
        out.append(x[s:s + L].copy())
    return out


def fade_edges(y):
    f = int(FADE_MS * SR / 1000)
    if 2 * f < len(y):
        w = np.hanning(2 * f)[:f]
        y[:f] *= w[:, None]
        y[-f:] *= w[::-1][:, None]
    return y


def lowpass_anchor(y, fc=ANCHOR_FC):
    b, a = butter(4, fc / (SR / 2), 'low')
    return lfilter(b, a, y, axis=0)


def loudmatch(y, ref_rms):
    """RMS 对齐到参考 + 峰值保护。"""
    r = np.sqrt(np.mean(y ** 2)) + 1e-12
    y = y * (ref_rms / r)
    pk = np.abs(y).max()
    if pk > 0.98:
        y *= 0.98 / pk
    return y


def to_wav_bytes(y):
    buf = io.BytesIO()
    # 注意：必须先乘 32767 再转 int16；直接 astype 会把 ±1 的
    # 浮点截断成 0（全程静音），这是"听不到声音"的根因
    wavfile.write(buf, SR, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


def prepare_stims(track_path, modes, trials, seconds, loud=True, log=print):
    """渲染全部条件。返回 dict: mode -> [seg, ...]（含 anchor 键）。"""
    x = load_audio(track_path)
    log(f'  曲目 {os.path.basename(track_path)} '
        f'{len(x) / SR:.0f} s，{trials} 轮 × {seconds:.0f} s')
    segs = pick_segments(x, seconds, trials)
    stim_modes = list(dict.fromkeys(modes + ['standard', 'anchor']))
    stims = {}
    t0 = time.perf_counter()
    for m in stim_modes:
        ys = []
        for s in segs:
            y = s.copy() if m == 'standard' else (
                lowpass_anchor(s) if m == 'anchor' else eng.render(s, m))
            if loud:
                y = loudmatch(y, np.sqrt(np.mean(s ** 2)))
            ys.append(fade_edges(y))
        stims[m] = ys
        log(f'  渲染 {MODE_LABELS.get(m, m):<10} 完成'
            f'（累计 {time.perf_counter() - t0:.0f} s）')
    return stims


# ---------------------------------------------------------------- 结果
def save_results(res_dir, session, rows, key, meta):
    os.makedirs(res_dir, exist_ok=True)
    csv_p = os.path.join(res_dir, f'blindtest_{session}.csv')
    with open(csv_p, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['session', 'trial', 'code', 'score', 'seconds'])
        for r in rows:
            w.writerow([session, r['trial'], r['code'], r['score'],
                        r.get('ts', '')])
    key_p = os.path.join(res_dir, f'blindtest_{session}_key.json')
    with open(key_p, 'w', encoding='utf-8') as f:
        json.dump({'session': session, 'key': key, **meta}, f,
                  ensure_ascii=False, indent=1)
    return csv_p, key_p


# ---------------------------------------------------------------- 页面
PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>沉浸声 · 盲听测试</title>
<style>
  body { font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
         max-width: 680px; margin: 24px auto; padding: 0 16px;
         color: #222; background: #fafafa; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .tip { color: #666; font-size: 13px; line-height: 1.6; }
  .card { background: #fff; border: 1px solid #e2e2e2; border-radius: 10px;
          padding: 16px; margin: 12px 0; }
  .row { display: flex; align-items: center; gap: 10px; margin: 10px 0; }
  .code { font-size: 18px; font-weight: 700; width: 28px; text-align: center; }
  .row audio { flex: 1; height: 36px; }
  .score { display: flex; align-items: center; gap: 8px; margin-top: 2px; }
  .score input[type=range] { flex: 1; }
  .val { width: 34px; text-align: right; font-variant-numeric: tabular-nums; }
  .scale { display: flex; justify-content: space-between; color: #999;
           font-size: 11px; margin-top: -2px; }
  button { padding: 8px 18px; border: 0; border-radius: 8px; cursor: pointer;
           background: #2563eb; color: #fff; font-size: 14px; }
  button:disabled { background: #bbb; cursor: default; }
  button.ghost { background: #eee; color: #333; }
  #reveal { white-space: pre-line; font-size: 14px; line-height: 1.7; }
  .hl { color: #2563eb; font-weight: 600; }
  label.opt { display: inline-flex; align-items: center; gap: 4px;
              margin-right: 12px; font-size: 14px; }
  select, input[type=number] { padding: 6px 8px; border: 1px solid #ccc;
                               border-radius: 6px; font-size: 14px; }
  fieldset { border: 0; padding: 0; margin: 6px 0; }
  .cfgrow { margin: 10px 0; }
  .cfgrow .cap { font-size: 13px; color: #555; margin-bottom: 4px; }
  #status { color: #2563eb; font-size: 13px; margin-left: 10px; }
</style>
</head>
<body>
<h1>沉浸声 · 盲听测试 <span id="prog" style="font-weight:400;color:#666;font-size:15px"></span><span id="status"></span></h1>
<p class="tip">每个代号是同一段音乐的不同处理，可反复回放对比。评分看整体质量
（空间感 / 真实感 / 通透度），100 = 与理想听感无法区分，锚点通常在 20 以下。
所有代号打完分后点「提交本轮」。答案在全部轮次结束后揭晓。</p>

<div class="card" id="cfg">
  <div class="cfgrow"><div class="cap">曲目（内置已授权测试曲目）</div>
    <select id="track" style="min-width:380px"></select></div>
  <div class="cfgrow"><div class="cap">参与对比的模式（隐藏参考与锚点自动加入）</div>
    <fieldset id="modebox"></fieldset></div>
  <div class="cfgrow">
    <label class="opt">轮数 <input type="number" id="trials" value="3"
      min="1" max="6" style="width:56px"></label>
    <label class="opt">片段时长
      <select id="secs"><option>10</option><option selected>15</option>
        <option>20</option><option>30</option></select> 秒</label>
    <label class="opt"><input type="checkbox" id="loud" checked> 响度对齐
      （只比质量，不比音量）</label>
  </div>
  <div style="text-align:right">
    <button id="gostart">开始测试</button>
  </div>
</div>

<div class="card" id="card" style="display:none"></div>
<div id="foot" style="text-align:right;display:none">
  <button class="ghost" id="stop">全部停止</button>
  <button id="submit" disabled>提交本轮</button>
</div>
<div class="card" id="revealCard" style="display:none">
  <div id="reveal"></div>
  <div style="text-align:right;margin-top:10px">
    <button id="close">结束并关闭</button>
  </div>
</div>
<script>
const MODE_LABELS = {myroom:'我的房间', living:'客厅', cafe:'咖啡馆',
                     cinema:'影院', spatial:'空间音效'};
let trials = 0, trial = -1;
const card = document.getElementById('card');
const cfg = document.getElementById('cfg');
const foot = document.getElementById('foot');
const submitB = document.getElementById('submit');
const prog = document.getElementById('prog');
const status = document.getElementById('status');

function esc(s){ return String(s).replace(/[&<>]/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }

async function init() {
  // 曲目下拉
  const tracks = await (await fetch('/api/tracks')).json();
  const sel = document.getElementById('track');
  sel.innerHTML = tracks.map(t =>
    `<option value="${esc(t.file)}">${esc(t.title)} — ${esc(t.artist)}` +
    `（${t.seconds}s, ${esc(t.license)}）</option>`).join('');
  // 模式复选框（默认全选）
  const mb = document.getElementById('modebox');
  mb.innerHTML = Object.entries(MODE_LABELS).map(([m, lab]) =>
    `<label class="opt"><input type="checkbox" checked value="${m}">${lab}</label>`).join('');
  // 已带命令行参数则跳过配置页
  const st = await (await fetch('/api/start')).json();
  if (st.started) beginTrialFlow(st.trials);
}

function beginTrialFlow(ntrials) {
  trials = ntrials;
  cfg.style.display = 'none';
  card.style.display = '';
  foot.style.display = '';
  nextTrial();
}

document.getElementById('gostart').onclick = async () => {
  const modes = [...document.querySelectorAll('#modebox input:checked')]
    .map(i => i.value);
  if (!modes.length) { alert('至少选一个模式'); return; }
  const body = {
    track: document.getElementById('track').value,
    modes, trials: Number(document.getElementById('trials').value),
    seconds: Number(document.getElementById('secs').value),
    loudmatch: document.getElementById('loud').checked
  };
  const b = document.getElementById('gostart');
  b.disabled = true;
  status.textContent = '渲染中（约 10–40 秒，取决于模式数与轮数）…';
  try {
    const r = await (await fetch('/api/setup', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    })).json();
    if (r.error) { alert(r.error); b.disabled = false;
      status.textContent = ''; return; }
    status.textContent = '';
    beginTrialFlow(r.trials);
  } catch (e) { alert('启动失败: ' + e); b.disabled = false;
    status.textContent = ''; }
};

async function nextTrial() {
  trial++;
  const r = await (await fetch(`/api/trial/${trial}`)).json();
  prog.textContent = `— 第 ${trial+1} / ${trials} 轮`;
  card.innerHTML = '';
  for (const it of r.order) {
    const d = document.createElement('div');
    d.innerHTML = `
      <div class="row">
        <div class="code">${esc(it.code)}</div>
        <audio controls preload="none" src="/audio/${trial}/${esc(it.code)}.wav"></audio>
      </div>
      <div class="score">
        <span style="font-size:12px;color:#999">0</span>
        <input type="range" min="0" max="100" value="50" data-code="${esc(it.code)}">
        <span class="val">50</span>
        <span style="font-size:12px;color:#999">100</span>
      </div>`;
    const sl = d.querySelector('input');
    const val = d.querySelector('.val');
    sl.addEventListener('input', () => val.textContent = sl.value);
    card.appendChild(d);
  }
  submitB.disabled = false;
  submitB.textContent = trial + 1 < trials ? '提交本轮' : '提交并揭晓';
}

// 播放互斥：点一个会暂停其它正在播的
document.addEventListener('play', e => {
  document.querySelectorAll('audio').forEach(a => { if (a !== e.target) a.pause(); });
}, true);

document.getElementById('stop').onclick = () =>
  document.querySelectorAll('audio').forEach(a => { a.pause(); a.currentTime = 0; });

submitB.onclick = async () => {
  const scores = {};
  card.querySelectorAll('input[type=range]').forEach(sl =>
    scores[sl.dataset.code] = Number(sl.value));
  const r = await (await fetch('/api/score', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({trial, scores})
  })).json();
  if (!r.done) { nextTrial(); return; }
  submitB.disabled = true;
  prog.textContent = '— 完成';
  card.style.display = 'none';
  foot.style.display = 'none';
  const rev = document.getElementById('revealCard');
  rev.style.display = '';
  let html = '<b>代号揭晓：</b><br>';
  for (const it of r.reveal) {
    html += `<span class="code">${esc(it.code)}</span> = ${esc(it.label)}` +
            ` — 平均 ${it.mean.toFixed(1)}（n=${it.n}）` +
            `${it.tag ? `<span class="hl">${esc(it.tag)}</span>` : ''}<br>`;
  }
  html += `<br>明细: ${esc(r.csv)}<br>对照: ${esc(r.key)}`;
  document.getElementById('reveal').innerHTML = html;
};

document.getElementById('close').onclick = async () => {
  await fetch('/api/shutdown', {method: 'POST'});
  document.body.innerHTML = '<p style="text-align:center;color:#666">已结束，可关闭此页面。</p>';
};

init();
</script>
</body>
</html>"""


# ---------------------------------------------------------------- 服务
class Session:
    """一次盲测的全部状态：条件表、轮次随机化、评分与落盘。"""

    def __init__(self, stims, trials, audio_name, loud, res_dir, seconds):
        self.stims = stims                 # mode -> [seg0, seg1, ...]
        self.modes = list(stims)
        self.trials = trials
        self.audio_name = audio_name
        self.loud = loud
        self.seconds = seconds
        self.res_dir = res_dir
        self.session = time.strftime('%Y%m%d_%H%M%S')
        self.rows = []                     # {'trial','code','score','ts'}
        self.orders = {}                   # trial -> [(code, mode)]
        self.rng = np.random.default_rng()
        self.lock = threading.Lock()
        self.finished = None               # (reveal, csv_p, key_p)

    def order(self, t):
        with self.lock:
            if t not in self.orders:
                pairs = [(CODES[i], m) for i, m in enumerate(self.modes)]
                self.rng.shuffle(pairs)
                self.orders[t] = pairs
            return list(self.orders[t])

    def score(self, t, scores):
        with self.lock:
            for c, v in scores.items():
                self.rows.append({'trial': t, 'code': c, 'score': int(v),
                                  'ts': time.strftime('%Y-%m-%d %H:%M:%S')})
            done = len(self.rows) >= self.trials * len(self.modes)
            out = {'done': done}
            if done:
                out['reveal'] = self._finish()
            return out

    def _finish(self):
        key = {t: {c: m for c, m in o} for t, o in self.orders.items()}
        meta = dict(audio=os.path.abspath(self.audio_name),
                    seconds=self.seconds, loudmatch=self.loud,
                    conditions=', '.join(self.modes))
        csv_p, key_p = save_results(self.res_dir, self.session,
                                    self.rows, key, meta)
        agg = {}
        for r in self.rows:
            m = key[r['trial']][r['code']]
            agg.setdefault(m, []).append(r['score'])
        reveal = []
        for m in self.modes:
            v = agg.get(m, [])
            tag = ''
            if m == 'standard':
                tag = '←隐藏参考'
            elif m == 'anchor':
                tag = '←锚点'
            lab = '锚点(3.5k低通)' if m == 'anchor' else \
                MODE_LABELS.get(m, eng.MODES.get(m, {}).get('label', m))
            code = next(c for t, o in sorted(self.orders.items())
                        for c, mm in o if mm == m)
            reveal.append({'code': code, 'label': lab,
                           'mean': float(np.mean(v)) if v else float('nan'),
                           'n': len(v), 'tag': tag})
        reveal.sort(key=lambda r: -r['mean'])
        self.finished = (reveal, csv_p, key_p)
        return reveal

    def wav(self, t, code):
        for c, m in self.orders.get(t, []):
            if c == code:
                return to_wav_bytes(self.stims[m][t])
        return None

    def paths(self):
        return self.finished[1], self.finished[2]


def make_handler(state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            # 打印每个请求到控制台：浏览器请求若没出现在这里，
            # 说明被代理/防火墙拦在服务之前
            try:
                sys.stdout.write('  [收到请求] %s\n' % (fmt % a))
                sys.stdout.flush()
            except Exception:
                pass

        def _send(self, code, body, ctype='application/json; charset=utf-8'):
            data = body if isinstance(body, bytes) else json.dumps(
                body, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _safe(self, fn):
            """任何 handler 异常都返回 500 而不是挂住连接。"""
            try:
                fn()
            except Exception as e:
                try:
                    self._send(500, {'error': f'{type(e).__name__}: {e}'})
                except Exception:
                    pass

        def do_GET(self):
            self._safe(lambda: self._do_get())

        def do_POST(self):
            self._safe(lambda: self._do_post())

        def _do_get(self):
            p = urlparse(self.path).path
            if p in ('/', '/index.html'):
                self._send(200, PAGE.encode('utf-8'), 'text/html; charset=utf-8')
            elif p == '/api/tracks':
                self._send(200, list_tracks())
            elif p == '/api/start':
                s = state.get('sess')
                self._send(200, {'started': s is not None,
                                 'trials': s.trials if s else 0})
            elif p.startswith('/api/trial/'):
                s = state['sess']
                t = int(p.rsplit('/', 1)[1])
                self._send(200, {'order': [{'code': c, 'mode': m}
                                           for c, m in s.order(t)]})
            elif p.startswith('/audio/'):
                parts = p.strip('/').split('/')
                data = state['sess'].wav(int(parts[1]),
                                         os.path.splitext(parts[2])[0]) \
                    if len(parts) == 3 else None
                if data is None:
                    self._send(404, {'error': 'not found'})
                else:
                    self._send(200, data, 'audio/wav')
            else:
                self._send(404, {'error': 'not found'})

        def _do_post(self):
            n = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(n) or b'{}')
            p = urlparse(self.path).path
            if p == '/api/setup':
                self._send(200, do_setup(body, state))
            elif p == '/api/score':
                self._send(200, state['sess'].score(int(body['trial']),
                                                    body['scores']))
            elif p == '/api/shutdown':
                self._send(200, {'ok': True})
                state['stop'].set()
            else:
                self._send(404, {'error': 'not found'})

    return H


def do_setup(body, state):
    """网页配置 → 渲染 → 新 Session。阻塞渲染，前端显示等待。"""
    global SEG_SECONDS
    try:
        tracks = {t['file']: t for t in list_tracks()}
        tf = body.get('track', '')
        if tf not in tracks:
            return {'error': f'未知曲目: {tf}'}
        modes = [m for m in body.get('modes', []) if m in MODE_LABELS]
        if not modes:
            return {'error': '至少选一个模式'}
        trials = int(body.get('trials', 3))
        trials = min(max(trials, 1), 6)
        seconds = int(body.get('seconds', 15))
        seconds = min(max(seconds, 10), 30)
        loud = bool(body.get('loudmatch', True))
        path = os.path.join(TESTAUDIO, tf)
        if tracks[tf]['seconds'] < seconds + 4:
            seconds = max(10, int(tracks[tf]['seconds']) - 6)
        stims = prepare_stims(path, modes, trials, seconds, loud,
                              log=lambda *a: None)
        state['sess'] = Session(stims, trials, path, loud,
                                state['res_dir'], seconds)
        return {'ok': True, 'trials': trials,
                'n_conditions': len(stims),
                'seconds_used': seconds}
    except Exception as e:
        return {'error': f'{type(e).__name__}: {e}'}


# ---------------------------------------------------------------- 主流程
SEG_SECONDS = 15


def _make_server(port, handler):
    """
    IPv4+IPv6 双栈监听（浏览器解析 localhost 会先试 ::1，
    只绑 IPv4 时个别环境会卡在 ::1 上）。IPv6 不可用则回退 IPv4。
    """
    import socket

    class Dual(ThreadingHTTPServer):
        address_family = socket.AF_INET6

        def server_bind(self):
            try:
                self.socket.setsockopt(socket.IPPROTO_IPV6,
                                       socket.IPV6_V6ONLY, 0)
            except OSError:
                pass
            super().server_bind()

    try:
        return Dual(('::', port), handler)
    except OSError:
        return ThreadingHTTPServer(('127.0.0.1', port), handler)


def main():
    global SEG_SECONDS
    ap = argparse.ArgumentParser(description='MUSHRA-lite 盲听测试（浏览器）')
    ap.add_argument('--audio', default=None,
                    help='WAV/FLAC 文件；省略则用 testaudio/ 内置曲目并在网页配置')
    ap.add_argument('--modes', default=None,
                    help='逗号分隔的模式（standard 自动作为隐藏参考加入）')
    ap.add_argument('--trials', type=int, default=3, help='轮数（不同片段）')
    ap.add_argument('--seconds', type=float, default=15, help='片段时长')
    ap.add_argument('--no-loudmatch', action='store_true',
                    help='不做响度对齐（保留各模式设计音量差）')
    ap.add_argument('--port', type=int, default=0,
                    help='指定端口（默认随机）')
    ap.add_argument('--no-browser', action='store_true',
                    help='不自动打开浏览器（测试/无头用）')
    ap.add_argument('--out', default=None, help='结果目录')
    args = ap.parse_args()

    state = {'stop': threading.Event(), 'sess': None,
             'res_dir': args.out or os.path.join(PROJ, 'results')}
    started = False

    if args.audio:
        if not os.path.isfile(args.audio):
            print(f'找不到音频文件: {args.audio}')
            return 1
        modes = [m.strip() for m in (args.modes or
                                     'myroom,living,cafe').split(',')
                 if m.strip() in MODE_LABELS]
        trials = min(max(args.trials, 1), 6)
        SEG_SECONDS = min(max(args.seconds, 10), 30)
        stims = prepare_stims(args.audio, modes, trials, SEG_SECONDS,
                              loud=not args.no_loudmatch)
        state['sess'] = Session(stims, trials, args.audio,
                                loud=not args.no_loudmatch,
                                res_dir=state['res_dir'],
                                seconds=SEG_SECONDS)
        started = True

    srv = _make_server(args.port, make_handler(state))
    port = srv.server_address[1]
    # 先启动服务循环再自检/开浏览器，顺序不能颠倒
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url_ip = f'http://127.0.0.1:{port}'
    url_local = f'http://localhost:{port}'
    print('\n' + '=' * 60)
    if started:
        print(f'  盲听测试已就绪')
    else:
        n = len(list_tracks())
        print(f'  盲听测试配置页（内置曲目 {n} 首）')
    print(f'  地址1: {url_local}')
    print(f'  地址2: {url_ip}')

    # ---- 自检：自己访问自己一次，验证服务真的可访问
    import urllib.request
    try:
        with urllib.request.urlopen(url_ip + '/api/start', timeout=5) as r:
            r.read()
        print('  自检: 服务可访问 ✓')
    except Exception as e:
        print(f'  自检失败 ✗ {type(e).__name__}: {e}')
        print('  （本机回环都不可达通常是安全软件拦截，请放行 Python）')
    print('=' * 60)

    # localhost 优先：多数代理配置会豁免 localhost，而 127.0.0.1
    # 可能被代理扩展（SwitchyOmega 等）或 PAC 拦截导致一直转圈
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url_local)).start()
    print('  浏览器将自动打开。如果一直转圈：')
    print('   1) 把上面的「地址2」手动复制到浏览器试试')
    print('   2) 检查浏览器代理插件/系统代理是否把 127.0.0.1 和')
    print('      localhost 也代理了（若有，加入直连例外或临时关闭）')
    print('   3) 若控制台没有「[收到请求]」字样，说明请求被拦截在')
    print('      服务之前；有但页面空白，请把本窗口内容发给我')
    print('  结束后点网页按钮或按 Ctrl+C 退出')

    try:
        while not state['stop'].is_set():
            state['stop'].wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        sess = state.get('sess')
        if sess and sess.finished:
            csv_p, key_p = sess.paths()
            print(f'\n共 {len(sess.rows)} 条评分')
            print(f'  明细: {csv_p}')
            print(f'  对照: {key_p}')
        else:
            print('\n测试未完成，未保存结果。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
