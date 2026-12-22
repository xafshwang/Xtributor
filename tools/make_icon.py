# -*- coding: utf-8 -*-
"""X-Tributary 아이콘 생성 — Qt(QPainter)로 그려 xafs_analysis/assets/ 에 PNG(여러 크기)와 ICO 를 쓴다.

도안: 둥근 사각형 바탕(짙은 파랑→청록) 위에 EXAFS 진동(감쇠하는 사인파)과 그 감쇠 포락선(점선)만 그렸다.
실행: python tools/make_icon.py
"""
import math
import os
import sys

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy import QtCore, QtGui, QtWidgets  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'xafs_analysis', 'assets')


def render(size):
    img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32)
    img.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    s = size / 256.0
    p.scale(s, s)
    # 바탕
    bg = QtGui.QLinearGradient(0, 0, 256, 256)
    bg.setColorAt(0.0, QtGui.QColor('#12326b'))
    bg.setColorAt(1.0, QtGui.QColor('#0f7c8c'))
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(bg)
    p.drawRoundedRect(QtCore.QRectF(8, 8, 240, 240), 52, 52)
    # EXAFS 진동(감쇠하는 사인파)만 그린다 — 굵은 선 + 은은한 감쇠 포락선
    def wave_path(amp, cycles, decay, x0=26, x1=230, y0=128):
        path = QtGui.QPainterPath()
        n = 400
        for i in range(n + 1):
            t = i / float(n)
            y = y0 - amp * math.exp(-decay * t) * math.sin(2 * math.pi * cycles * t)
            x = x0 + (x1 - x0) * t
            path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
        return path
    p.setBrush(QtCore.Qt.NoBrush)
    env = QtGui.QPen(QtGui.QColor(255, 255, 255, 60), 4)
    env.setStyle(QtCore.Qt.DashLine)
    env.setCapStyle(QtCore.Qt.RoundCap)
    p.setPen(env)
    for sgn in (1, -1):                                              # 포락선(± 진폭 감쇠)
        ev = QtGui.QPainterPath()
        for i in range(0, 401, 4):
            t = i / 400.0
            x, y = 26 + 204 * t, 128 - sgn * 78 * math.exp(-1.6 * t)
            ev.moveTo(x, y) if i == 0 else ev.lineTo(x, y)
        p.drawPath(ev)
    grad = QtGui.QLinearGradient(26, 0, 230, 0)
    grad.setColorAt(0.0, QtGui.QColor('#ffffff'))
    grad.setColorAt(1.0, QtGui.QColor('#9fe7f0'))
    pen = QtGui.QPen(QtGui.QBrush(grad), 15)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.drawPath(wave_path(78, 3.2, 1.6))
    p.end()
    return img


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    os.makedirs(OUT, exist_ok=True)
    sizes = (16, 24, 32, 48, 64, 128, 256)
    for n in sizes:
        render(n).save(os.path.join(OUT, 'x_tributary_%d.png' % n))
    render(256).save(os.path.join(OUT, 'x_tributary.png'))
    try:
        from PIL import Image
        Image.open(os.path.join(OUT, 'x_tributary.png')).save(os.path.join(OUT, 'x_tributary.ico'), sizes=[(n, n) for n in sizes])
    except ImportError:
        render(256).save(os.path.join(OUT, 'x_tributary.ico'))
    print('아이콘을 썼습니다:', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
