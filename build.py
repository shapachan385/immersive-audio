#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""打一个单文件安装包：build/沉浸声-Setup.exe"""

import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(ROOT, 'build')
DIST = os.path.join(ROOT, 'dist')
NAME = 'ImmersiveAudio'


def icon():
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    os.makedirs(BUILD, exist_ok=True)
    img = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((8, 8, 248, 248), radius=56, fill=(18, 21, 27, 255))
    for i, r in enumerate((92, 68, 44)):
        d.ellipse((128 - r, 128 - r, 128 + r, 128 + r),
                  outline=(91, 140, 255, 60 + i * 55), width=9)
    d.ellipse((112, 112, 144, 144), fill=(232, 236, 242, 255))
    p = os.path.join(BUILD, 'app.ico')
    img.save(p, sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    return p


def main():
    os.makedirs(BUILD, exist_ok=True)
    ico = icon()

    cmd = [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean',
           '--onefile', '--windowed', '--name', NAME,
           '--distpath', DIST, '--workpath', os.path.join(BUILD, 'tmp'),
           '--specpath', BUILD,
           '--add-data', os.path.join(ROOT, 'immersive', 'hrtf_data') + ';immersive/hrtf_data',
           '--add-data', os.path.join(ROOT, 'immersive', 'brir_data') + ';immersive/brir_data',
           '--add-data', os.path.join(ROOT, 'immersive', 'calib.json') + ';immersive',
           '--add-data', os.path.join(ROOT, 'immersive', 'vbcable') + ';immersive/vbcable',
           '--collect-all', 'webview',
           '--collect-all', 'pythonnet',
           '--collect-all', 'clr_loader',
           '--hidden-import', 'pystray._win32',
           '--hidden-import', 'clr',
           '--exclude-module', 'matplotlib',
           '--exclude-module', 'pytest',
           '--exclude-module', 'IPython',
           '--exclude-module', 'pandas',
           ]
    if ico:
        cmd += ['--icon', ico]
    cmd.append(os.path.join(ROOT, 'app_entry.py'))

    print('打包中 ...')
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        return r.returncode

    exe = os.path.join(DIST, NAME + '.exe')
    size = os.path.getsize(exe) / 1024 / 1024
    out = os.path.join(DIST, '沉浸声-Setup.exe')
    shutil.copy2(exe, out)
    print(f'\n完成：{out}  ({size:.1f} MB)')

    z = os.path.join(DIST, '沉浸声.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        f.write(out, '沉浸声-Setup.exe')
        f.write(os.path.join(ROOT, 'README.md'), '使用说明.md')
    print(f'分发包：{z}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
