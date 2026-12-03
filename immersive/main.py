# -*- coding: utf-8 -*-
"""程序入口：引擎 + 音频线程 + 原生桌面窗口（pywebview）+ 托盘。"""

import atexit
import os
import signal
import sys
import threading
import urllib.request

from . import audio, brir as brirmod, engine as eng, hpeq, install, webui

PORT = int(os.environ.get('IMMERSIVE_PORT', '8637'))


class App:
    def __init__(self):
        cfg = audio.cfg_load()
        init_kernel = cfg.get('kernel')
        if init_kernel and init_kernel not in ('measured', 'synthetic') and not init_kernel.startswith('custom:'):
            init_kernel = None
        init_head = brirmod.resolve_head(cfg.get('head_model', 'ku100'))
        init_mode = cfg.get('mode', 'standard')
        if init_mode not in eng.MODES:
            init_mode = 'standard'
        self.engine = eng.Engine(init_mode, telemetry=True,
                                 kernel=init_kernel, head_model=init_head)
        if 'hp_strength' in cfg:
            try:
                self.engine.set_hp_strength(float(cfg['hp_strength']))
            except Exception:
                pass
        if 'vocal_recess' in cfg:
            try:
                self.engine.set_custom(vocal_recess=float(cfg['vocal_recess']))
            except Exception:
                pass
        self.stream = audio.Stream(self.engine)
        self.httpd = None
        self.win = None
        self.quit_evt = threading.Event()
        self._ready = False
        self._acting = False
        self._hp_auto = False
        self._really_quit = False
        self._tray_icon = None
        self._tray_ok = False
        self._notified_tray = False

    def sync_hp_for_device(self, dev_name=None):
        """按当前输出设备自动加载或匹配对应耳机补偿档案（支持多耳机切换自动记忆）。"""
        name = dev_name or self.stream.out_name
        cfg = audio.cfg_load()
        dev_hp = cfg.get('dev_hp') if isinstance(cfg.get('dev_hp'), dict) else {}
        if name and name in dev_hp:
            self.engine.set_hp_profile(dev_hp[name])
            self._hp_auto = False
            return
        matched = hpeq.match_device(name)
        if matched:
            self.engine.set_hp_profile(matched)
            self._hp_auto = True
        else:
            self.engine.set_hp_profile(cfg.get('hp_profile', 'flat'))
            self._hp_auto = False

    # ---------------- 预热
    def warm(self):
        """后台把当前内核其余模式的卷积核与标定算好，切模式才不卡。"""
        for m in eng.ORDER[1:]:
            try:
                self.engine._get(m)
            except Exception:
                pass
        self._ready = True

    # ---------------- 面板接口
    def render_preview(self, mode='cafe', seconds=4.0):
        """生成内置合成立体声测试片段（居中人声 + 宽声场和弦 + 瞬态鼓点），经指定模式与当前微调参数渲染为 WAV。"""
        import io
        from scipy.io import wavfile
        sr = eng.SR
        n = int(sr * min(max(float(seconds), 2.0), 8.0))
        n -= n % eng.BLOCK
        t = eng.np.arange(n) / sr
        vib = eng.np.sin(2 * eng.np.pi * 5.2 * t) * 3.0
        f_mel = eng.np.where((t % 2.0) < 1.0, 440.0, 523.25)
        vocal = 0.22 * eng.np.sin(2 * eng.np.pi * (f_mel + vib) * t) * (0.65 + 0.35 * eng.np.sin(2 * eng.np.pi * 2.0 * t))
        pad_l = 0.12 * (eng.np.sin(2 * eng.np.pi * 261.63 * t) + 0.6 * eng.np.sin(2 * eng.np.pi * 329.63 * t))
        pad_r = 0.12 * (eng.np.sin(2 * eng.np.pi * 329.63 * t) + 0.6 * eng.np.sin(2 * eng.np.pi * 392.00 * t))
        beat_env = eng.np.exp(-22.0 * (t % 0.5))
        kick = 0.28 * eng.np.sin(2 * eng.np.pi * (65.0 + 90.0 * beat_env) * t) * beat_env
        pluck_env = eng.np.exp(-38.0 * ((t + 0.25) % 0.5))
        pluck = 0.14 * (eng.np.sin(2 * eng.np.pi * 1760.0 * t) + 0.5 * eng.np.sin(2 * eng.np.pi * 3520.0 * t)) * pluck_env

        x = eng.np.column_stack([
            vocal + pad_l + kick + pluck * 0.8,
            vocal + pad_r + kick + pluck * 0.4,
        ])
        e = eng.Engine(mode if mode in eng.MODES else self.engine.mode,
                       kernel=self.engine.kernel,
                       head_model=self.engine.head_model)
        e.set_hp_profile(self.engine.hp_profile)
        e.set_hp_strength(self.engine.hp_strength)
        e.set_custom(**self.engine.custom)
        out = eng.np.zeros_like(x)
        for i in range(0, n, eng.BLOCK):
            out[i:i + eng.BLOCK] = e.process(x[i:i + eng.BLOCK])
        buf = io.BytesIO()
        wavfile.write(buf, sr, (eng.np.clip(out, -1.0, 1.0) * 32767).astype(eng.np.int16))
        return buf.getvalue()

    def render_ear_test(self, head_id='ku100'):
        return brirmod.render_ear_test(
            head_id=head_id,
            hp_profile=self.engine.hp_profile,
            hp_strength=self.engine.hp_strength,
        )

    def snapshot(self):
        outs, _ = audio.devices()
        cur_mode = self.engine.mode
        room_info = self.engine.room_info()
        return dict(
            modes=[dict(id=m, label=eng.MODES[m]['label'], sub=eng.MODES[m]['sub'],
                        kind=eng.MODES[m]['kind'])
                   for m in eng.ORDER],
            hp_profiles=hpeq.list_profiles(),
            hp_profile=self.engine.hp_profile,
            hp_strength=round(self.engine.hp_strength, 2),
            hp_auto=self._hp_auto,
            head_models=brirmod.list_heads(),
            head_model=self.engine.head_model,
            kernel=self.engine.kernel,
            has_measured=brirmod.has_builtin('cinema', self.engine.head_model),
            custom_brirs=brirmod.list_custom(),
            custom=self.engine.custom,
            telemetry=self.engine.telemetry,
            room=room_info,
            version=eng.VERSION,
            mode=cur_mode,
            running=self.stream.running,
            busy=self._acting,
            ready=self._ready,
            routed=self.stream.routed,
            sys_vol=round(self.stream.sys_vol, 3),
            sys_mute=self.stream.sys_mute,
            level=round(self.stream.level, 3),
            rt=round(self.stream.rt, 1),
            xrun=self.stream.xrun,
            dropped=self.stream.dropped,
            error=self.stream.error or '',
            warn=self.stream.warn or '',
            cable=self.stream.cable_name or '',
            ins=audio.input_choices(self.stream.cable_name, self.stream.in_name),
            outs=[d.name for d in outs if not audio.is_virtual(d.name)],
            **{'in': self.stream.in_name, 'out': self.stream.out_name},
        )

    def set_mode(self, mid):
        if mid in eng.MODES:
            self.engine.set_mode(mid)
            audio.cfg_save(mode=self.engine.mode)
            if self._tray_icon is not None:
                try:
                    self._tray_icon.update_menu()
                except Exception:
                    pass

    def set_hp(self, prof=None, strength=None):
        if prof is not None:
            self.engine.set_hp_profile(prof)
            self._hp_auto = False
            cfg = audio.cfg_load()
            dev_hp = cfg.get('dev_hp') if isinstance(cfg.get('dev_hp'), dict) else {}
            if self.stream.out_name:
                dev_hp[self.stream.out_name] = self.engine.hp_profile
            audio.cfg_save(hp_profile=self.engine.hp_profile, dev_hp=dev_hp)
        if strength is not None:
            self.engine.set_hp_strength(strength)
            audio.cfg_save(hp_strength=round(self.engine.hp_strength, 2))

    def import_hp(self, name, text, match_kw=''):
        ok, res, cnt = hpeq.import_autoeq(name, text, match_kw=match_kw)
        if ok:
            self.set_hp(prof=res)
            return True, f'已导入 {cnt} 段均衡器并启用', res
        return False, res, ''

    def delete_hp(self, pid):
        ok = hpeq.delete_custom(pid)
        if ok and self.engine.hp_profile == pid:
            self.set_hp(prof='flat')
        return ok

    def set_head(self, head_id):
        if self.engine.set_head_model(head_id):
            audio.cfg_save(head_model=self.engine.head_model)
            return True
        return False

    def set_kernel(self, kernel):
        if self.engine.set_kernel(kernel):
            audio.cfg_save(kernel=self.engine.kernel)
            return True
        return False

    def import_brir(self, name, b64_data):
        import base64
        try:
            raw = base64.b64decode(b64_data)
        except Exception as e:
            return False, f'文件解码失败：{e}', {}
        ok, cid_or_err, info = brirmod.import_wav_bytes(name, raw)
        if ok:
            self.engine.clear_custom_cache(cid_or_err)
            self.set_kernel(f'custom:{cid_or_err}')
            return True, f'已导入 {info.get("fmt", "WAV")} ({info.get("ms", 0)} ms) 并切换启用', info
        return False, cid_or_err, {}

    def delete_brir(self, cid):
        ok = brirmod.delete_custom(cid)
        self.engine.clear_custom_cache(cid)
        if ok and self.engine.kernel == f'custom:{cid}':
            self.set_kernel('measured' if brirmod.has_builtin('cinema', self.engine.head_model) else 'synthetic')
        return ok

    def set_custom(self, body):
        if body.get('reset'):
            self.engine.reset_custom()
            audio.cfg_save(vocal_recess=0.50)
        else:
            self.engine.set_custom(
                reverb=body.get('reverb'),
                width=body.get('width'),
                air=body.get('air'),
                gain_db=body.get('gain_db'),
                vocal_recess=body.get('vocal_recess'),
            )
            if body.get('vocal_recess') is not None:
                audio.cfg_save(vocal_recess=round(self.engine.custom['vocal_recess'], 2))

    def set_volume(self, vol=None, mute=None):
        self.stream.set_volume(vol, mute)

    def install_vbcable(self):
        ok, msg = install.install_vbcable(interactive=True)
        if ok:
            self.stream.resolve()
            self.sync_hp_for_device()
            if self.stream.cable_name and not self.stream.running:
                self.stream.start()
        return ok, msg

    def set_dev(self, in_name=None, out_name=None):
        def work():
            was = self.stream.running
            self.stream.stop()
            self.stream.resolve(in_name or self.stream.in_name,
                                out_name or self.stream.out_name)
            self.sync_hp_for_device()
            if was:
                self.stream.start()
        self._run(work)

    def toggle(self):
        def work():
            if self.stream.running:
                self.stream.stop()
            else:
                self.stream.start()
        self._run(work)

    def show_window(self):
        if self.win is not None:
            try:
                self.win.show()
                self.win.restore()
            except Exception:
                pass

    def hide_window(self):
        """关闭窗口时自动隐藏到系统托盘后台继续运行，不中断音频处理。"""
        if self.win is not None:
            try:
                self.win.hide()
            except Exception:
                pass
        if not self._notified_tray and self._tray_icon is not None:
            self._notified_tray = True
            try:
                self._tray_icon.notify('已转入后台托盘运行，双击托盘图标可恢复窗口', '沉浸声')
            except Exception:
                pass

    def _run(self, fn):
        """设备开关放到后台跑，面板请求立刻返回，点按钮不会像卡住。"""
        if self._acting:
            return

        def wrap():
            self._acting = True
            try:
                fn()
            finally:
                self._acting = False
        threading.Thread(target=wrap, daemon=True).start()

    def shutdown(self):
        if self._really_quit:
            return
        self._really_quit = True
        try:
            self.stream.stop()
        finally:
            self.quit_evt.set()
            if self._tray_icon is not None:
                try:
                    self._tray_icon.stop()
                except Exception:
                    pass
                self._tray_icon = None
            if self.win is not None:
                try:
                    self.win.destroy()
                except Exception:
                    pass

    # ---------------- 托盘
    def tray(self):
        try:
            import pystray
            from PIL import Image, ImageDraw
        except Exception:
            self._tray_ok = False
            return False

        img = Image.new('RGBA', (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((4, 4, 60, 60), fill=(17, 19, 23, 255))
        d.ellipse((15, 15, 49, 49), outline=(255, 255, 255, 120), width=3)
        d.ellipse((23, 23, 41, 41), fill=(18, 183, 106, 255))

        def open_ui(icon=None, item=None):
            self.show_window()

        def make_mode_cb(mid):
            def _cb(icon=None, item=None):
                self.set_mode(mid)
            return _cb

        def make_mode_chk(mid):
            return lambda item: self.engine.mode == mid

        def toggle_cb(icon=None, item=None):
            self.toggle()

        def quit_(icon=None, item=None):
            self.shutdown()

        mode_items = [
            pystray.MenuItem(
                eng.MODES[m]['label'],
                make_mode_cb(m),
                checked=make_mode_chk(m),
                radio=True,
            )
            for m in eng.ORDER
        ]

        icon = pystray.Icon('immersive', img, '沉浸声 · 后台运行中', menu=pystray.Menu(
            pystray.MenuItem('显示主窗口', open_ui, default=True),
            pystray.Menu.SEPARATOR,
            *mode_items,
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda item: '暂停沉浸声' if self.stream.running else '开启沉浸声',
                toggle_cb,
            ),
            pystray.MenuItem('退出沉浸声', quit_),
        ))
        self._tray_icon = icon
        self._tray_ok = True
        threading.Thread(target=icon.run, daemon=True).start()
        return True


def already_running():
    import socket
    s = socket.socket()
    s.settimeout(0.3)
    try:
        return s.connect_ex(('127.0.0.1', PORT)) == 0
    finally:
        s.close()


def _wakeup_existing():
    try:
        req = urllib.request.Request(
            f'http://127.0.0.1:{PORT}/api/show',
            data=b'{}',
            headers={'Content-Type': 'application/json'},
            method='POST'
        )
        urllib.request.urlopen(req, timeout=1.0)
    except Exception:
        pass


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv

    if getattr(sys, 'frozen', False) and '--portable' not in argv:
        if '--install' in argv:
            return install.install()
        if not install.at_target():
            return install.install()
        install.ensure_shortcuts()

    if '--restore' in argv:
        ok = audio.recover_route()
        msg = '已还原系统默认输出' if ok else '没有需要还原的路由'
        if getattr(sys, 'frozen', False):
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(None, msg, '沉浸声', 0x40)
            except Exception:
                pass
        print(msg)
        return 0

    if already_running():
        _wakeup_existing()
        return 0

    audio.recover_route()      # 上次异常退出残留的路由先还原

    # 新电脑首次运行若未检测到虚拟声卡，自动静默安装内置 VB-Cable 驱动
    if not install.has_vbcable():
        install.install_vbcable(interactive=True)

    app = App()
    atexit.register(app.shutdown)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda *a: app.shutdown())
        except Exception:
            pass

    app.stream.resolve()
    app.sync_hp_for_device()
    app.httpd = webui.serve(app, PORT)
    threading.Thread(target=app.warm, daemon=True).start()

    if app.stream.cable_name and not app.stream.warn:
        app.stream.start()

    app.tray()

    if '--no-open' not in argv:
        try:
            import webview
            app.win = webview.create_window(
                '沉浸声',
                f'http://127.0.0.1:{PORT}/',
                width=1160,
                height=760,
                min_size=(920, 640),
                background_color='#F4F5F7',
            )

            def _on_closing():
                # 按下右上角关闭按钮时自动隐藏到系统托盘后台继续运行，而非直接退出
                if app._tray_ok and not app._really_quit:
                    threading.Timer(0.02, app.hide_window).start()
                    return False
                return True

            app.win.events.closing += _on_closing
            webview.start()
            app.shutdown()
            return 0
        except Exception:
            pass

    app.quit_evt.wait()
    if app.httpd:
        app.httpd.shutdown()
    return 0
