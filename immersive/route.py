# -*- coding: utf-8 -*-
"""
Windows 默认播放设备切换（Core Audio / IPolicyConfig，纯 ctypes）。

用途：启动处理时把系统默认输出切到虚拟声卡，停止时切回原来的设备，
这样关掉程序后系统声音照常走原来的耳机/音箱。

只做三件事：枚举播放端点、读当前默认端点、把默认端点设成指定 ID。
"""

import ctypes
import winreg
from ctypes import POINTER, byref, c_float, c_int, c_long, c_uint, c_ushort, c_void_p, c_wchar_p

ole32 = ctypes.windll.ole32
HRESULT = c_long

CLSCTX_ALL = 0x17
PKEY_NAME = ('{A45C254E-DF1C-4EFD-8020-67D146A850E0}', 14)   # PKEY_Device_FriendlyName

REG_RENDER = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render"
REG_NAME = "{a45c254e-df1c-4efd-8020-67d146a850e0},2"
REG_STATE = "DeviceState"

CLSID_MMDeviceEnumerator = '{BCDE0395-E52F-467C-8E3D-C4579291692E}'
IID_IMMDeviceEnumerator = '{A95664D2-9614-4F35-A746-DE8DB63617E6}'
CLSID_CPolicyConfigClient = '{870AF99C-171D-4F9E-AF0D-E63DF40C2BC9}'
IID_IPolicyConfig = '{F8679F50-850A-41CF-9C72-430F290290C8}'
IID_IAudioEndpointVolume = '{5CDF2C82-841E-4546-9722-0CF74078229A}'


class GUID(ctypes.Structure):
    _fields_ = [('Data1', c_uint), ('Data2', c_ushort), ('Data3', c_ushort),
                ('Data4', ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, s):
        g = cls()
        ole32.CLSIDFromString(c_wchar_p(s), byref(g))
        return g


class PROPVARIANT(ctypes.Structure):
    _fields_ = [('vt', c_ushort), ('r1', c_ushort), ('r2', c_ushort),
                ('r3', c_ushort), ('p', c_void_p), ('q', c_void_p)]


def _call(iface, idx, argtypes, args):
    vtbl = ctypes.cast(iface, POINTER(POINTER(c_void_p)))[0]
    fn = ctypes.WINFUNCTYPE(HRESULT, c_void_p, *argtypes)(vtbl[idx])
    return fn(iface, *args)


def _release(iface):
    if iface:
        _call(iface, 2, [], ())


_com_ok = False


def _com():
    """初始化 COM。重复调用、切换过线程模式都视为可用，不抛异常。"""
    global _com_ok
    if _com_ok:
        return
    ole32.CoInitializeEx.argtypes = [c_void_p, c_uint]
    ole32.CoInitializeEx.restype = HRESULT
    hr = ole32.CoInitializeEx(None, 2)      # COINIT_APARTMENTTHREADED
    # S_OK / S_FALSE / RPC_E_CHANGED_MODE(-2147417850) 都能继续用
    _com_ok = hr in (0, 1, -2147417850)


def _create(clsid, iid):
    _com()
    ptr = c_void_p()
    hr = ole32.CoCreateInstance(byref(GUID.parse(clsid)), None, CLSCTX_ALL,
                                byref(GUID.parse(iid)), byref(ptr))
    if hr < 0 or not ptr:
        return None
    return ptr


# ---------------------------------------------------------------- 注册表枚举
def render_devices(active_only=True):
    """[(端点 ID, 名称)]。端点 ID 就是 SetDefaultEndpoint 要的字符串。"""
    out = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, REG_RENDER)
    except OSError:
        return out
    i = 0
    while True:
        try:
            guid = winreg.EnumKey(root, i)
        except OSError:
            break
        i += 1
        try:
            sub = winreg.OpenKey(root, guid)
            state = winreg.QueryValueEx(sub, REG_STATE)[0]
        except OSError:
            continue
        if active_only and state != 1:
            continue
        try:
            name = winreg.QueryValueEx(winreg.OpenKey(sub, 'Properties'), REG_NAME)[0]
        except OSError:
            continue
        out.append(('{0.0.0.00000000}.' + guid, name))
    return out


def find(name_part, active_only=True):
    """按名称片段找端点 ID（不分大小写）。"""
    part = name_part.upper()
    for dev_id, name in render_devices(active_only):
        if part in name.upper():
            return dev_id, name
    return None, None


def name_of(dev_id):
    for d, n in render_devices(False):
        if d.upper() == (dev_id or '').upper():
            return n
    return None


# ---------------------------------------------------------------- COM
def default_endpoint():
    """当前默认播放端点 (ID, 名称)；失败返回 (None, None)。"""
    enum = _create(CLSID_MMDeviceEnumerator, IID_IMMDeviceEnumerator)
    if not enum:
        return None, None
    try:
        dev = c_void_p()
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint(EDataFlow, ERole, IMMDevice**)
        hr = _call(enum, 4, [c_int, c_int, POINTER(c_void_p)], (0, 0, byref(dev)))
        if hr < 0 or not dev:
            return None, None
        try:
            pstr = c_wchar_p()
            # IMMDevice::GetId(LPWSTR*)
            hr = _call(dev, 5, [POINTER(c_wchar_p)], (byref(pstr),))
            dev_id = pstr.value if hr >= 0 else None

            store = c_void_p()
            # IMMDevice::OpenPropertyStore(DWORD, IPropertyStore**)
            hr = _call(dev, 4, [c_uint, POINTER(c_void_p)], (0, byref(store)))
            name = None
            if hr >= 0 and store:
                try:
                    pk = GUID.parse(PKEY_NAME[0])
                    pv = PROPVARIANT()
                    pk_struct = (ctypes.c_ubyte * 20).from_buffer_copy(
                        bytes(pk) + PKEY_NAME[1].to_bytes(4, 'little'))
                    # IPropertyStore::GetValue(const PROPERTYKEY*, PROPVARIANT*)
                    hr = _call(store, 5, [c_void_p, POINTER(PROPVARIANT)],
                               (ctypes.byref(pk_struct), byref(pv)))
                    if hr >= 0 and pv.vt == 31:          # VT_LPWSTR
                        name = ctypes.cast(pv.p, c_wchar_p).value
                    ole32.PropVariantClear(byref(pv))
                finally:
                    _release(store)
            return dev_id, name
        finally:
            _release(dev)
    finally:
        _release(enum)


def set_default(dev_id):
    """把默认播放端点设为 dev_id（控制台/多媒体/通信三个角色都设）。"""
    if not dev_id:
        return False
    cfg = _create(CLSID_CPolicyConfigClient, IID_IPolicyConfig)
    if not cfg:
        return False
    try:
        ok = True
        for role in (0, 1, 2):        # Console / Multimedia / Communications
            # IPolicyConfig::SetDefaultEndpoint(PCWSTR, ERole)
            if _call(cfg, 13, [c_wchar_p, c_int], (dev_id, role)) < 0:
                ok = False
        return ok
    finally:
        _release(cfg)


def _open_endpoint_volume(dev_id):
    """打开指定音频端点的 IAudioEndpointVolume 接口指针（调用方负责 _release）。"""
    if not dev_id:
        return None
    enum = _create(CLSID_MMDeviceEnumerator, IID_IMMDeviceEnumerator)
    if not enum:
        return None
    dev = c_void_p()
    try:
        # IMMDeviceEnumerator::GetDevice(LPCWSTR, IMMDevice**) -> vtable index 5
        hr = _call(enum, 5, [c_wchar_p, POINTER(c_void_p)], (dev_id, byref(dev)))
        if hr < 0 or not dev:
            return None
        try:
            aev = c_void_p()
            iid = GUID.parse(IID_IAudioEndpointVolume)
            # IMMDevice::Activate(REFIID, DWORD, PROPVARIANT*, void**) -> vtable index 3
            hr = _call(dev, 3, [POINTER(GUID), c_uint, c_void_p, POINTER(c_void_p)],
                       (byref(iid), CLSCTX_ALL, None, byref(aev)))
            if hr < 0 or not aev:
                return None
            return aev
        finally:
            _release(dev)
    finally:
        _release(enum)


def get_volume(dev_id):
    """读取指定端点的 (主音量标量 0.0~1.0, 是否静音 bool)；失败返回 (None, None)。"""
    aev = _open_endpoint_volume(dev_id)
    if not aev:
        return None, None
    try:
        vol = c_float()
        mute = c_int()
        # GetMasterVolumeLevelScalar -> index 9, GetMute -> index 15
        hr1 = _call(aev, 9, [POINTER(c_float)], (byref(vol),))
        hr2 = _call(aev, 15, [POINTER(c_int)], (byref(mute),))
        if hr1 < 0 or hr2 < 0:
            return None, None
        return float(vol.value), bool(mute.value)
    finally:
        _release(aev)


def set_volume(dev_id, vol=None, mute=None):
    """设置指定端点的主音量标量 (0.0~1.0) 和/或静音状态。"""
    aev = _open_endpoint_volume(dev_id)
    if not aev:
        return False
    try:
        ok = True
        if vol is not None:
            v = max(0.0, min(1.0, float(vol)))
            # SetMasterVolumeLevelScalar(float, LPCGUID) -> index 7
            if _call(aev, 7, [c_float, c_void_p], (c_float(v), None)) < 0:
                ok = False
        if mute is not None:
            # SetMute(BOOL, LPCGUID) -> index 14
            if _call(aev, 14, [c_int, c_void_p], (c_int(1 if mute else 0), None)) < 0:
                ok = False
        return ok
    finally:
        _release(aev)


def describe():
    """(默认端点 ID, 名称, 全部活动设备) —— 调试用。"""
    dev_id, name = default_endpoint()
    return dev_id, name, render_devices(True)


if __name__ == '__main__':
    ctypes.windll.shcore.SetProcessDpiAwareness(1) if hasattr(ctypes.windll, 'shcore') else None
    did, dname, devs = describe()
    print('默认:', dname, did)
    print('--- 活动设备 ---')
    for d, n in devs:
        print(('  * ' if d == did else '    ') + n, d)
    # 连续两次调用，验证 COM 重复初始化不报错
    print('再读一次:', default_endpoint()[1])
