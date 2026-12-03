# -*- coding: utf-8 -*-
"""单文件安装与内置虚拟声卡（VB-Cable）自动部署。"""

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time

APP = 'ImmersiveAudio'
NAME = '沉浸声'


def target_dir():
    base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    return os.path.join(base, 'Programs', APP)


def target_exe():
    return os.path.join(target_dir(), APP + '.exe')


def installed():
    return os.path.isfile(target_exe())


def at_target():
    """当前进程是否就是从安装位置跑起来的。"""
    try:
        return os.path.normcase(os.path.abspath(sys.executable)) == \
            os.path.normcase(os.path.abspath(target_exe()))
    except Exception:
        return False


def _vbcable_resource_dir():
    """定位随包内嵌的 VB-Cable 驱动目录。"""
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, 'vbcable')
    if os.path.isdir(cand):
        return cand
    base = getattr(sys, '_MEIPASS', None)
    if base:
        cand2 = os.path.join(base, 'immersive', 'vbcable')
        if os.path.isdir(cand2):
            return cand2
    return None


def has_vbcable():
    """检查系统当前是否已安装虚拟声卡端点。"""
    try:
        from . import audio, route
        for _, name in route.render_devices(active_only=False):
            if audio.is_virtual(name):
                return True
        outs, _ = audio.devices(refresh=True)
        return any(audio.is_virtual(d.name) for d in outs)
    except Exception:
        return False


def install_vbcable(interactive=True):
    """
    安装随包内置的 VB-Audio Virtual Cable 驱动（支持新电脑开箱即用）：
    1. 将驱动文件解压到临时目录；
    2. 通过 ShellExecuteW('runas') 提权静默调用 VBCABLE_Setup_x64.exe -i -h；
    3. 等待音频端点枚举生效。
    """
    if has_vbcable():
        return True, '虚拟声卡已就绪'
    src_dir = _vbcable_resource_dir()
    if not src_dir:
        return False, '未找到内置虚拟声卡驱动包'

    tmp_dir = os.path.join(tempfile.gettempdir(), 'immersive_vbcable_setup')
    try:
        os.makedirs(tmp_dir, exist_ok=True)
        for fn in os.listdir(src_dir):
            s = os.path.join(src_dir, fn)
            if os.path.isfile(s):
                shutil.copy2(s, os.path.join(tmp_dir, fn))
    except Exception as e:
        return False, f'释放驱动文件失败：{e}'

    setup_exe = os.path.join(tmp_dir, 'VBCABLE_Setup_x64.exe')
    if not os.path.isfile(setup_exe):
        return False, '缺少 VBCABLE_Setup_x64.exe'

    try:
        # 使用 PowerShell Start-Process -Verb RunAs -Wait 提权静默安装并在完成后返回
        ps_cmd = (
            f'Start-Process -FilePath "{setup_exe}" '
            f'-ArgumentList "-i","-h" -WorkingDirectory "{tmp_dir}" '
            f'-Verb RunAs -Wait'
        )
        subprocess.run(
            ['powershell', '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-Command', ps_cmd],
            capture_output=True, timeout=60, creationflags=0x08000000
        )
    except Exception as e:
        if not interactive:
            return False, f'驱动安装未完成：{e}'

    # 等待 Windows 音频服务枚举新设备（最多等 6 秒）
    for _ in range(12):
        time.sleep(0.5)
        if has_vbcable():
            return True, '虚拟声卡安装成功'

    return False, '驱动已执行安装，若未立即识别请重启电脑或重新插拔耳机'


def _shortcut(path, exe):
    ps = (
        '$s=(New-Object -ComObject WScript.Shell).CreateShortcut('
        f'"{path}");$s.TargetPath="{exe}";$s.WorkingDirectory='
        f'"{os.path.dirname(exe)}";$s.IconLocation="{exe},0";$s.Save()'
    )
    try:
        subprocess.run(['powershell', '-NoProfile', '-NonInteractive',
                        '-WindowStyle', 'Hidden', '-Command', ps],
                       capture_output=True, timeout=20,
                       creationflags=0x08000000)
    except Exception:
        pass


def _msg(text, title=NAME):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x40)
    except Exception:
        pass


def shortcut_paths():
    desk = os.path.join(os.path.expanduser('~'), 'Desktop')
    menu = os.path.join(os.environ.get('APPDATA', ''),
                        'Microsoft', 'Windows', 'Start Menu', 'Programs')
    return [os.path.join(desk, NAME + '.lnk'), os.path.join(menu, NAME + '.lnk')]


def ensure_shortcuts():
    """快捷方式被删/没建成时补上（只在缺失时动手）。"""
    exe = target_exe()
    if not os.path.isfile(exe):
        return
    for p in shortcut_paths():
        d = os.path.dirname(p)
        if os.path.isdir(d) and not os.path.isfile(p):
            _shortcut(p, exe)


def install():
    src = sys.executable
    dst = target_exe()
    if os.path.normcase(src) == os.path.normcase(dst):
        ensure_shortcuts()
        return 0

    os.makedirs(target_dir(), exist_ok=True)
    try:
        shutil.copy2(src, dst)
    except Exception as e:
        _msg(f'安装失败：{e}')
        return 1

    for p in shortcut_paths():
        if os.path.isdir(os.path.dirname(p)):
            _shortcut(p, dst)

    # 新电脑首次安装时，若未检测到虚拟声卡则自动触发内置驱动安装
    if not has_vbcable():
        install_vbcable(interactive=True)

    _launch(dst)
    return 0


def _launch(exe):
    """拉起来并彻底脱离父进程（父进程退出、或父进程所在作业关闭都带不走）。"""
    for flags in (0x00000008 | 0x01000000, 0x00000008, 0):
        try:
            subprocess.Popen([exe], close_fds=True, creationflags=flags)
            return
        except OSError:
            continue
        except Exception:
            break
    try:
        os.startfile(exe)
    except Exception:
        pass


def uninstall_shortcuts():
    for p in (os.path.join(os.path.expanduser('~'), 'Desktop', NAME + '.lnk'),
              os.path.join(os.environ.get('APPDATA', ''), 'Microsoft', 'Windows',
                           'Start Menu', 'Programs', NAME + '.lnk')):
        try:
            os.remove(p)
        except Exception:
            pass
