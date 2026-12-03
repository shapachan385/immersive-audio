# -*- coding: utf-8 -*-
"""打包入口。"""
import os
import sys
import tempfile
import traceback


def _log():
    if not getattr(sys, 'frozen', False):
        return None
    p = os.path.join(tempfile.gettempdir(), 'immersive.log')
    f = open(p, 'w', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = f
    return f


if __name__ == '__main__':
    _log()
    try:
        print('frozen', getattr(sys, 'frozen', False), 'exe', sys.executable)
        from immersive.main import main
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                None, traceback.format_exc()[-600:], '沉浸声', 0x10)
        except Exception:
            pass
        raise
