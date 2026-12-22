# -*- coding: utf-8 -*-
"""FEFF 클러스터 3D 보기 — 흡수 원자를 중심에 두고 주변 원자 배치를 구(球)로 그린다.

OpenGL 을 쓰지 않는 소프트웨어 렌더링(QPainter)이라 GPU·드라이버에 상관없이 어디서나 동작한다.
마우스 왼쪽 드래그: 회전 · 휠: 확대/축소 · 더블클릭: 시점 초기화.
"""
import math

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets as W

from ..core.feff import element_color
from . import theme
from ..i18n import tx


class AtomView3D(W.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 220)
        self.setMouseTracking(False)
        self.cluster = None
        self.path = None                     # 강조할 FEFF 경로의 점들 [(x, y, z)] (흡수 원자에서 출발해 돌아오는 순서)
        self.yaw, self.pitch, self.zoom = 0.6, -0.45, 1.0
        self.show_bonds = True
        self.show_labels = False
        self.show_axes = True
        self.show_legend = True
        self.show_ring = True                # 흡수 원자 금색 고리
        self.show_info = True                # 아래쪽 안내 문구
        self.show_path = True                # 선택한 FEFF 경로 강조선
        self.size_scale = 1.0                # 원자 크기 배율
        self.hidden = set()                  # 숨길 원소 기호(흡수 원자는 항상 보임)
        self.bond_factor = 1.25              # 가장 가까운 이웃 거리 × 이 값 이내를 결합선으로
        self._drag = None
        self._transparent = False
        self._hit = []                     # 마지막으로 그린 (x, y, 반지름, 원자 번호)
        self.setCursor(QtCore.Qt.OpenHandCursor)

    # 상태 -----------------------------------------------------------------------
    def set_cluster(self, cluster):
        self.cluster = cluster
        self.path = None
        self.reset_view()

    def set_path(self, pts):
        self.path = [tuple(p) for p in pts] if pts else None
        self.update()

    def reset_view(self):
        self.yaw, self.pitch, self.zoom = 0.6, -0.45, 1.0
        self.update()

    def set_bonds(self, on):
        self.show_bonds = bool(on)
        self.update()

    def set_labels(self, on):
        self.show_labels = bool(on)
        self.update()

    OPTIONS = ('bonds', 'labels', 'axes', 'legend', 'ring', 'info', 'path')

    def set_options(self, **kw):
        """보기 옵션: bonds · labels · axes · legend · ring · info · path (bool), size(배율), bond_factor, hidden(숨길 원소 목록)."""
        for k in self.OPTIONS:
            if k in kw:
                setattr(self, 'show_' + k, bool(kw[k]))
        if 'size' in kw:
            self.size_scale = max(0.2, min(3.0, float(kw['size'])))
        if 'bond_factor' in kw:
            self.bond_factor = max(1.0, float(kw['bond_factor']))
        if 'hidden' in kw:
            self.hidden = set(kw['hidden'])
        self.update()

    def visible_mask(self):
        return [i == 0 or a['sym'] not in self.hidden for i, a in enumerate(self.cluster['atoms'])]

    def rotation(self):
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return Rx @ Ry

    def project(self, xyz):
        """원자 좌표(Å, N×3) → 화면 좌표(x, y 픽셀)와 깊이(+ 가 관찰자 쪽), 픽셀/Å 배율."""
        pts = np.asarray(xyz, dtype=float).reshape(-1, 3) @ self.rotation().T
        rmax = max((a['r'] for a in self.cluster['atoms']), default=1.0) + 1.0 if self.cluster else 1.0
        scale = min(self.width(), self.height()) * 0.46 * self.zoom / rmax
        cx, cy = self.width() / 2.0, self.height() / 2.0 + 6
        return cx + pts[:, 0] * scale, cy - pts[:, 1] * scale, pts[:, 2], scale

    # 그림 저장 -------------------------------------------------------------------
    def render_image(self, scale=3.0, transparent=False):
        """현재 시점 그대로 scale 배 해상도의 QImage 로 그린다(transparent: 배경 투명)."""
        scale = max(1.0, float(scale))
        img = QtGui.QImage(max(1, int(self.width() * scale)), max(1, int(self.height() * scale)),
                           QtGui.QImage.Format_ARGB32)
        img.fill(QtCore.Qt.transparent)
        self._transparent = bool(transparent)
        p = QtGui.QPainter(img)
        try:
            p.scale(scale, scale)
            self.render(p, QtCore.QPoint(0, 0), QtGui.QRegion(), W.QWidget.DrawChildren)     # 창 배경은 빼고 paintEvent 만
        finally:
            p.end()
            self._transparent = False
        return img

    def save_image(self, path, scale=3.0, transparent=False):
        """3D 그림을 파일로 저장한다(PNG·JPG·BMP·TIFF 는 확장자로 결정). JPG 는 투명을 지원하지 않아 배경을 채운다. 성공 여부 반환."""
        ext = str(path).lower().rsplit('.', 1)[-1]
        img = self.render_image(scale, transparent and ext in ('png', 'tif', 'tiff'))
        if ext in ('jpg', 'jpeg', 'bmp'):
            img = img.convertToFormat(QtGui.QImage.Format_RGB32)
        return bool(img.save(str(path)))

    # 입력 -----------------------------------------------------------------------
    def mousePressEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            self._drag = ev.position().toPoint() if hasattr(ev, 'position') else ev.pos()
            self.setCursor(QtCore.Qt.ClosedHandCursor)

    def mouseMoveEvent(self, ev):
        if self._drag is not None:
            p = ev.position().toPoint() if hasattr(ev, 'position') else ev.pos()
            self.yaw += (p.x() - self._drag.x()) * 0.01
            self.pitch = max(-math.pi / 2, min(math.pi / 2, self.pitch + (p.y() - self._drag.y()) * 0.01))
            self._drag = p
            self.update()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self.setCursor(QtCore.Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, ev):
        self.reset_view()

    def wheelEvent(self, ev):
        self.zoom = max(0.3, min(6.0, self.zoom * (1.12 ** (ev.angleDelta().y() / 120.0))))
        self.update()

    # 그리기 -----------------------------------------------------------------------
    def paintEvent(self, ev):
        t = theme.current()
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        if not self._transparent:
            p.fillRect(self.rect(), QtGui.QColor(t['plot_bg']))
        fg = QtGui.QColor(t['plot_fg'])
        muted = QtGui.QColor(t['muted'])
        if not self.cluster:
            p.setPen(muted)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter,
                       tx('Artemis 탭에서 CIF 를 불러오고 FEFF 를 계산하면\n흡수 원자 주변의 원자 배치가 여기에 표시됩니다'))
            return
        atoms = self.cluster['atoms']
        xyz = np.array([a['xyz'] for a in atoms])
        X, Y, Z, scale = self.project(xyz)
        self._hit = []
        vis = self.visible_mask()
        zmin, zmax = float(Z.min()), float(Z.max())
        span = max(zmax - zmin, 1e-6)

        # 결합선(흡수 원자 ↔ 첫 껍질 이웃)
        if self.show_bonds and len(atoms) > 1:
            d0 = min(a['r'] for a in atoms[1:])
            p.setPen(QtGui.QPen(QtGui.QColor(120, 128, 140, 150), 1.6))
            for i, a in enumerate(atoms[1:], 1):
                if vis[i] and a['r'] <= d0 * self.bond_factor:
                    p.drawLine(QtCore.QPointF(X[0], Y[0]), QtCore.QPointF(X[i], Y[i]))
        # 선택한 FEFF 경로
        if self.show_path and self.path and len(self.path) >= 2:
            pa = np.asarray(self.path, dtype=float)
            px, py, _, _ = self.project(pa)
            pen = QtGui.QPen(QtGui.QColor(t['accent']), 3.2)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            p.setPen(pen)
            for k in range(len(pa) - 1):
                p.drawLine(QtCore.QPointF(px[k], py[k]), QtCore.QPointF(px[k + 1], py[k + 1]))
        # 구: 먼 것부터
        for i in np.argsort(Z):
            if not vis[i]:
                continue
            a = atoms[i]
            near = (Z[i] - zmin) / span                          # 0(먼) ~ 1(가까운)
            rad = max(3.0, a['rad'] * scale * (0.34 if i else 0.42) * self.size_scale) * (0.85 + 0.3 * near)
            base = QtGui.QColor(element_color(a['sym']))
            hi = base.lighter(165)
            lo = base.darker(150 + int(40 * (1 - near)))
            g = QtGui.QRadialGradient(QtCore.QPointF(X[i] - rad * 0.35, Y[i] - rad * 0.35), rad * 1.25)
            g.setColorAt(0.0, hi)
            g.setColorAt(0.55, base)
            g.setColorAt(1.0, lo)
            p.setBrush(QtGui.QBrush(g))
            p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 90), 1.0))
            p.drawEllipse(QtCore.QPointF(X[i], Y[i]), rad, rad)
            if i == 0 and self.show_ring:                         # 흡수 원자 표시: 바깥 고리
                p.setBrush(QtCore.Qt.NoBrush)
                p.setPen(QtGui.QPen(QtGui.QColor('#ffb300'), 2.4))
                p.drawEllipse(QtCore.QPointF(X[i], Y[i]), rad + 4, rad + 4)
            self._hit.append((float(X[i]), float(Y[i]), float(rad), int(i)))
            if self.show_labels and (i == 0 or a['r'] < 4.2):
                p.setPen(fg)
                p.drawText(QtCore.QPointF(X[i] + rad + 2, Y[i] - rad * 0.2), a['sym'] if i else a['sym'] + ' (absorber)')
        # 범례 · 안내
        f = p.font()
        f.setPointSizeF(max(8.0, f.pointSizeF() - 1))
        p.setFont(f)
        if self.show_legend:
            y = 16
            counts = {}
            for i, a in enumerate(atoms):
                if vis[i]:
                    counts[a['sym']] = counts.get(a['sym'], 0) + 1
            for sym in self.cluster['elements']:
                if sym not in counts:
                    continue
                p.setBrush(QtGui.QColor(element_color(sym)))
                p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 90), 1))
                p.drawEllipse(QtCore.QPointF(14, y), 5, 5)
                p.setPen(fg)
                p.drawText(QtCore.QPointF(26, y + 4), '%s  ×%d' % (sym, counts[sym]))
                y += 17
        if self.show_info:
            p.setPen(muted)
            p.drawText(10, self.height() - 8,
                       tx('흡수 원자 %s (중심, 금색 고리) · 반경 %.1f Å · 원자 %d개   |   드래그: 회전 · 휠: 확대/축소 · 더블클릭: 초기화')
                       % (self.cluster['absorber'], self.cluster['radius'], sum(vis)))
        if self.show_axes:                                            # 축 표시(오른쪽 아래)
            ax = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]) @ self.rotation().T
            o = QtCore.QPointF(self.width() - 46, self.height() - 38)
            for vec, col, nm in zip(ax, ('#d62728', '#2ca02c', '#1f77b4'), 'xyz'):
                p.setPen(QtGui.QPen(QtGui.QColor(col), 2))
                q = QtCore.QPointF(o.x() + vec[0] * 22, o.y() - vec[1] * 22)
                p.drawLine(o, q)
                p.drawText(QtCore.QPointF(q.x() + 3, q.y() + 3), nm)
