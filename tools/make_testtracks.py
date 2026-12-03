#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载并制作内置盲测曲目 → testaudio/*.wav（48k 立体声 16bit，≤120 s）。

选曲逻辑（覆盖盲测关心的维度）：
    人声民谣  —— 中置人声 + 宽伴奏，测 BGM 的中置处理与 side tighten
    人声电子  —— 人声 + 节奏瞬态，测压缩与空间分离
    管弦乐    —— 大动态（弱起渐强），测混响尾巴与 DRR 的远度
    键盘独奏  —— 密集瞬态 + 幽静尾音，测早期反射与"空气感"

全部为可自由使用的授权（CC-BY / 公有领域录音），授权信息写 credits.json。

    python tools/make_testtracks.py     # 已存在则跳过，--force 重做
"""

import json
import os
import sys
import urllib.parse
import urllib.request

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR_OUT = 48000
MAX_S = 120.0
TESTAUDIO = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'testaudio')

# name -> (archive.org 标识, 文件名, 起始秒, 时长秒, 标题, 艺术家, 许可, 来源)
TRACKS = [
    ('jamendo-116895',
     '01-993878-Hasenchat-Hello.mp3', 60.0, 100.0,
     'Hello', 'Hasenchat', 'CC-BY-SA 3.0（署名-相同方式共享）',
     'https://archive.org/details/jamendo-116895'),
    ('jamendo-116895',
     '03-993875-Hasenchat-Love will Survive.mp3', 60.0, 100.0,
     'Love will Survive', 'Hasenchat', 'CC-BY-SA 3.0（署名-相同方式共享）',
     'https://archive.org/details/jamendo-116895'),
    ('ballade-dautomne',
     "Ballade d'automne.flac", 6.0, 78.0,
     "Ballade d'automne", 'soochrys', 'CC-BY（署名）',
     'https://archive.org/details/ballade-dautomne'),
    ('blue-notes-in-sky',
     'Blue notes in sky.flac', 15.0, 100.0,
     'Blue Notes in Sky', 'soochrys', 'CC-BY（署名）',
     'https://archive.org/details/blue-notes-in-sky'),
    ('MusopenCollectionAsFlac',
     'Greig_PeerGynt/EdvardGrieg-PeerGyntSuiteNo.1Op.46-'
     '04-InTheHallOfTheMountainKing.flac', 20.0, 110.0,
     'Peer Gynt: In the Hall of the Mountain King', 'Edvard Grieg（Musopen 录音）',
     '公有领域（录音 Musopen）',
     'https://archive.org/details/MusopenCollectionAsFlac'),
    ('MusopenCollectionAsFlac',
     'Bach_GoldbergVariations/JohannSebastianBach-01-'
     'GoldbergVariationsBwv.988-Aria.flac', 30.0, 100.0,
     'Goldberg Variations BWV.988 - Aria', 'J. S. Bach（Musopen 录音）',
     '公有领域（录音 Musopen）',
     'https://archive.org/details/MusopenCollectionAsFlac'),
]

FNAME = {
    'Hello': 'vocal_hello.wav',
    'Love will Survive': 'vocal_lovewill.wav',
    "Ballade d'automne": 'vocal_ballade.wav',
    'Blue Notes in Sky': 'vocal_bluenotes.wav',
    'Peer Gynt: In the Hall of the Mountain King': 'classical_orch.wav',
    'Goldberg Variations BWV.988 - Aria': 'classical_aria.wav',
}


def download(identifier, fname, dst):
    url = ('https://archive.org/download/' + identifier + '/' +
           urllib.parse.quote(fname))
    print(f'  ↓ {fname[:58]} …')
    req = urllib.request.Request(url, headers={'User-Agent': 'immersive-poc/2.1'})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def process(src, t0, dur, dst):
    """解码 → 重采样 48k → 立体声 → 截段 → 峰值归一 -1 dBFS → 16bit WAV。"""
    d, sr = sf.read(src, always_2d=True)
    d = d[:, :2].astype(np.float64)
    if sr != SR_OUT:
        g = np.gcd(sr, SR_OUT)
        d = resample_poly(d, SR_OUT // g, sr // g, axis=0)
    i0 = min(int(t0 * SR_OUT), max(0, len(d) - 1))
    i1 = min(i0 + int(dur * SR_OUT), len(d))
    d = d[i0:i1]
    f = int(0.01 * SR_OUT)                       # 截段边界 10ms 淡入淡出
    w = np.hanning(2 * f)[:f]
    d[:f] *= w[:, None]
    d[-f:] *= w[::-1][:, None]
    pk = np.abs(d).max()
    if pk > 0:
        d *= (10 ** (-1.0 / 20.0)) / pk          # -1 dBFS
    sf.write(dst, d, SR_OUT, subtype='PCM_16')
    return len(d) / SR_OUT


def main():
    force = '--force' in sys.argv
    os.makedirs(TESTAUDIO, exist_ok=True)
    credits = []
    tmp = os.path.join(TESTAUDIO, '_dl')
    os.makedirs(tmp, exist_ok=True)
    try:
        for ident, fname, t0, dur, title, artist, lic, src in TRACKS:
            out = os.path.join(TESTAUDIO, FNAME[title])
            credits.append(dict(file=FNAME[title], title=title, artist=artist,
                                license=lic, source=src))
            if os.path.isfile(out) and not force:
                print(f'= {FNAME[title]} 已存在，跳过')
                continue
            raw = os.path.join(tmp, fname.replace('/', '__'))
            if not os.path.isfile(raw):
                download(ident, fname, raw)
            secs = process(raw, t0, dur, out)
            print(f'  ✓ {FNAME[title]}  {secs:.0f} s')
        # credits 始终按完整曲目表重建（部分下载时不截断已有条目）
        with open(os.path.join(TESTAUDIO, 'credits.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(credits, f, ensure_ascii=False, indent=1)
        print('完成 →', TESTAUDIO)
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)


if __name__ == '__main__':
    main()
