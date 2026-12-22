# -*- coding: utf-8 -*-
"""X-Tributary 앱 아이콘 — xafs_analysis/assets/ 의 PNG 들(tools/make_icon.py 로 생성)을 한 QIcon 으로 묶는다."""
import glob
import os

from qtpy import QtGui

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets')


def app_icon():
    ic = QtGui.QIcon()
    for f in sorted(glob.glob(os.path.join(ASSETS, 'x_tributary_*.png'))):
        ic.addFile(f)
    return ic


def apply(app=None, window=None):
    """응용 프로그램·창에 아이콘을 적용한다(Windows 에서는 작업 표시줄이 python 이 아니라 이 앱으로 묶이게 AppUserModelID 도 지정)."""
    ic = app_icon()
    if ic.isNull():
        return ic
    if app is not None:
        app.setWindowIcon(ic)
    if window is not None:
        window.setWindowIcon(ic)
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('XTributary.XAFS.Analysis')
    except Exception:
        pass
    return ic
