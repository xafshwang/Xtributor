# -*- coding: utf-8 -*-
"""PlotCanvas 에 섞이는 기능 믹스인: 글리치 도구 · 범위 지정 · 피팅 곡선/표 흡수단 겹침."""
import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets as W
from .quality_panel import EDGE_COLOR, GLITCH_COLOR, candidates
from ..i18n import tx


MARK_COLOR = '#00b8d4'                                     # 글리치로 표시한 점(◆) — 곡선(검정·빨강·파랑)·후보(초록)와 겹치지 않는 청록


E0_COLOR = '#7b1fa2'                                       # E0 선(보라) — Background(빨강)와 구분


_TABLE_EDGES = None


def table_edges():
    """[(에너지 eV, '원소 엣지')] — xraydb 의 K/L1/L2/L3 흡수단(Z 11~92, 3.5~26 keV). 처음 한 번만 만든다. 실패하면 빈 목록.
    PALADIN(BL8C) 의 '표 흡수단 표시' 와 같은 목록 — 이종 엣지(다른 원소의 흡수단)가 어느 원소인지 눈으로 알아보는 보조선."""
    global _TABLE_EDGES
    if _TABLE_EDGES is None:
        out = []
        try:
            import xraydb
            for z in range(11, 93):
                sym = xraydb.atomic_symbol(z)
                for name, e in xraydb.xray_edges(sym).items():
                    if name in ('K', 'L1', 'L2', 'L3') and 3500.0 <= e.energy <= 26000.0:
                        out.append((float(e.energy), '%s %s' % (sym, name)))
        except Exception:
            out = []
        _TABLE_EDGES = sorted(out)
    return _TABLE_EDGES


class GlitchToolsMixin:
    """글리치 도구(μ(E) 전용): 점 선택·후보 표시·제거 버튼 줄, 표시한 점(◆)과 PALADIN 후보 마커 그리기.

    필요한 속성: area, kind, cur, plot, opt, bar2, btn_pick/btn_remove/…(이 믹스인이 만든다), kweight(), k_mode.
    """

    # μ(E) 전용: 글리치 선택·제거 · 표 흡수단 ---------------------------------------------
    def _build_glitch_tools(self):
        b2 = self.bar2
        self.btn_search = W.QPushButton('Glitch Search')
        self.btn_search.setToolTip(tx('현재 그룹에서 AI 로 글리치 후보를 탐색합니다. 후보는 μ(E)(초록 원)와 k 그래프에 표시됩니다. 표시 후 Mark candidates → Remove marked.'))
        self.btn_search.clicked.connect(lambda: self.area.glitch_action.emit('search'))
        b2.addWidget(self.btn_search)
        self.btn_pick = W.QPushButton('Select points')
        self.btn_pick.setObjectName('chip')
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip(tx('켠 뒤 μ(E) 위의 점을 클릭하면 글리치로 표시(◆)합니다. 표시한 점을 다시 클릭하면 해제됩니다.'))
        b2.addWidget(self.btn_pick)
        self.btn_mark_cand = W.QPushButton('Mark candidates')
        self.btn_mark_cand.setToolTip(tx('PALADIN 이 찾은 글리치 후보를 모두 표시(◆)합니다. 판독 전이면 먼저 판독합니다.'))
        self.btn_mark_cand.clicked.connect(lambda: self.area.glitch_action.emit('mark_candidates'))
        b2.addWidget(self.btn_mark_cand)
        self.btn_remove = W.QPushButton('Remove marked')
        self.btn_remove.setToolTip(tx('표시한 점을 데이터에서 제거하고 다시 분석합니다. 이 그룹의 열 지정·모드를 바꿔도 같은 점이 계속 빠집니다.'))
        self.btn_remove.clicked.connect(lambda: self.area.glitch_action.emit('remove'))
        b2.addWidget(self.btn_remove)
        self.btn_clear = W.QPushButton('Clear marks')
        self.btn_clear.setToolTip(tx('표시(◆)만 모두 지웁니다(데이터는 그대로).'))
        self.btn_clear.clicked.connect(lambda: self.area.glitch_action.emit('clear'))
        b2.addWidget(self.btn_clear)
        self.btn_restore = W.QPushButton('Restore removed')
        self.btn_restore.setToolTip(tx('제거했던 점을 모두 되살리고 다시 분석합니다.'))
        self.btn_restore.clicked.connect(lambda: self.area.glitch_action.emit('restore'))
        b2.addWidget(self.btn_restore)
        b2.addStretch(1)
        self._sync_tools(None)
        self._build_pick_tools()

    def _sync_tools(self, grp):
        if self.kind != 'E':
            return
        nm = len(grp.marked_e) if grp is not None else 0
        nr = len(grp.removed_e) if grp is not None else 0
        has = grp is not None and not grp.frozen
        self.btn_remove.setText('Remove marked (%d)' % nm)
        self.btn_remove.setEnabled(has and nm > 0)
        self.btn_clear.setEnabled(nm > 0)
        self.btn_restore.setText('Restore removed (%d)' % nr)
        self.btn_restore.setEnabled(has and nr > 0)
        self.btn_mark_cand.setEnabled(has)
        self.btn_search.setEnabled(grp is not None)
        self.btn_pick.setEnabled(grp is not None)

    def toggle_nearest(self, x, y, tol=0.03):
        """μ(E) 위의 (x, y)(화면 좌표) 에서 가장 가까운 데이터 점의 글리치 표시를 켜고 끈다. 화면 크기 대비 tol 안에 있을 때만."""
        g = self.cur
        if g is None or g.result is None or self.kind != 'E':
            return None
        xs, ys, ok = self._marker_xy(g, g.energy, 'E')
        ys = ys * g.mult + g.yoff
        (x0, x1), (y0, y1) = self.plot.plotItem.vb.viewRange()
        d = np.hypot((xs - x) / max(x1 - x0, 1e-12), (ys - y) / max(y1 - y0, 1e-12))
        i = int(np.argmin(d))
        if d[i] > tol:
            return None
        with self.area.edit_ctx('Mark glitch point', g):
            on = g.toggle_mark(float(g.energy[i]))
        self._keep_view = True                           # 점을 고른 뒤에도 보던 확대 범위를 유지
        self.area.changed.emit()
        return float(g.energy[i]), on

    # PALADIN 후보 마커(E·k 그래프) -----------------------------------------------
    def _marker_xy(self, grp, energies, kind):
        """후보 에너지(파일 원본 기준, eV) → 이 그래프의 좌표. 그릴 수 없는 점은 제외한다."""
        r = grp.result
        p = grp.params
        e = np.asarray(energies, dtype=float) + float(grp.eshift or 0.0)     # 분석에 쓴 에너지축(shift 반영)
        if kind == 'E':
            o = self.opt
            if o['norm'].isChecked():
                y = r.flat if p.flatten else r.norm
            elif o['mu'].isChecked():
                y = r.mu
            else:
                y = r.flat if p.flatten else r.norm
            return e - r.e0, np.interp(e, r.energy, y), np.ones(len(e), bool)
        ok = e > r.e0
        k = 0.512316 * np.sqrt(np.where(ok, e - r.e0, 0.0))
        kw = self.kweight(p.kweight)
        return k, np.interp(k, r.k, r.chi * r.k ** kw), ok

    def _draw_marked(self, grp, pl, mult, yoff):
        """글리치로 표시한 점(빨간 ◆)."""
        if not grp.marked_e:
            return
        x, y, ok = self._marker_xy(grp, grp.marked_e, 'E')
        pl.addItem(pg.ScatterPlotItem(x, y * mult + yoff, symbol='d', size=13, pen=pg.mkPen('#006064', width=1),
                                      brush=pg.mkBrush(MARK_COLOR), name='Marked glitch'), ignoreBounds=True)

    def _visible_candidates(self, grp):
        """PALADIN 후보 중 이미 제거한 글리치 점 자리의 것은 뺀다(제거한 점 ±½ 간격 이내)."""
        rows = candidates(grp.quality)
        if not grp.removed_e or not rows:
            return rows
        step = float(np.median(np.diff(grp.energy))) if grp.energy is not None and len(grp.energy) > 2 else 1.0
        tol = max(1e-3, 0.5 * step)
        rem = np.asarray(grp.removed_e, dtype=float)
        return [r for r in rows if float(np.min(np.abs(rem - r['energy']))) > tol]

    def _draw_markers(self, grp, kind, pl, mult, yoff):
        a, q = self.area, grp.quality
        if not a.show_markers or not q or kind not in ('E', 'k') or (kind == 'k' and self.k_mode != 'k'):
            return
        rows = self._visible_candidates(grp)
        if not rows:
            return
        noBrush = pg.mkBrush(0, 0, 0, 0)

        def add(sel, symbol, color, size, name, weak=False):
            if not sel:
                return
            x, y, ok = self._marker_xy(grp, [r['energy'] for r in sel], kind)
            if not ok.any():
                return
            col = pg.mkColor(color)
            if weak:
                col.setAlpha(110)
            item = pg.ScatterPlotItem(x[ok], y[ok] * mult + yoff, symbol=symbol, size=size,
                                      pen=pg.mkPen(col, width=1 if weak else 2), brush=noBrush,
                                      name=None if weak else name)
            pl.addItem(item, ignoreBounds=True)

        g = [r for r in rows if r['type'] == 'glitch']      # 글리치 후보만 다룬다(이종 엣지·Noisy 는 표시하지 않음)
        ed = []
        add([r for r in g if not r['candidate']], 'o', GLITCH_COLOR, 7, None, weak=True)
        add([r for r in ed if not r['candidate']], 't', EDGE_COLOR, 7, None, weak=True)
        add([r for r in g if r['candidate']], 'o', GLITCH_COLOR, 16, 'Glitch candidate')
        add([r for r in ed if r['candidate']], 't', EDGE_COLOR, 16, 'Edge candidate')
        if a.highlight is not None:                  # 표에서 고른 점 강조
            x, y, ok = self._marker_xy(grp, [a.highlight], kind)
            if ok.any():
                pl.addItem(pg.ScatterPlotItem(x[ok], y[ok] * mult + yoff, symbol='o', size=26,
                                              pen=pg.mkPen('#ff0066', width=2), brush=noBrush), ignoreBounds=True)


class RangePickMixin:
    """E0 · pre-edge · normalization 범위를 그래프에서 지정(클릭·끌기) — μ(E) 전용.

    필요한 속성: area, kind, cur, plot, bar3, btn_pick, toggle_nearest()(GlitchToolsMixin).
    """

    # 그래프에서 E0 · 범위 지정 -----------------------------------------------------------
    PICKS = (('e0', 'E0', tx('켜면 E0 선(빨강)만 표시됩니다. 선을 끌거나 원하는 위치를 클릭해 E0 를 지정합니다.')),
             ('pre', 'Pre-edge range', tx('켜면 pre-edge 범위(파랑)만 표시됩니다. 경계를 끌어 조정합니다(가운데를 끌면 범위 전체 이동).')),
             ('norm', 'Normalization range', tx('켜면 normalization 범위(주황)만 표시됩니다. 경계를 끌어 조정합니다(가운데를 끌면 범위 전체 이동).')))

    def _build_pick_tools(self):
        b3 = self.bar3
        self.pick_btns = {'glitch': self.btn_pick}
        for key, text, tip in self.PICKS:
            b = W.QPushButton(text)
            b.setObjectName('chip')
            b.setCheckable(True)
            b.setToolTip(tip)
            b.toggled.connect(lambda on, k=key: self._pick_mode_toggled(k, on))
            self.pick_btns[key] = b
            b3.addWidget(b)
        self.btn_pick.toggled.connect(lambda on: self._pick_mode_toggled('glitch', on))
        self.pick_hint = W.QLabel('')
        self.pick_hint.setObjectName('muted')
        b3.addWidget(self.pick_hint)
        b3.addStretch(1)
        self.chip_tab = W.QPushButton('Tabulate edges')
        self.chip_tab.setObjectName('chip')
        self.chip_tab.setCheckable(True)
        self.chip_tab.setToolTip(tx('스캔 범위 안에 있는 다른 원소의 K/L 흡수단 표 에너지를 점선으로 보여 줍니다(자기 흡수단 제외). 이종 엣지가 어느 원소인지 알아볼 때 씁니다.'))
        self.chip_tab.toggled.connect(self._emit)
        b3.addWidget(self.chip_tab)

    def pick_mode(self):
        return next((k for k, b in self.pick_btns.items() if b.isChecked()), None)

    def _pick_mode_toggled(self, key, on):
        if on:
            for k, b in self.pick_btns.items():                # 지정 모드는 한 번에 하나만
                if k != key and b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)
        hints = {'e0': tx('E0 선을 끌거나 클릭'), 'pre': tx('파란 영역의 경계를 끌기'), 'norm': tx('주황 영역의 경계를 끌기'), 'glitch': ''}
        self.pick_hint.setText(hints.get(key, '') if on else '')
        self.plot.setCursor(QtCore.Qt.CrossCursor if self.pick_mode() else QtCore.Qt.ArrowCursor)
        self.area.changed.emit()                               # 범위 표시/안내선 갱신

    def pick_x(self, x):
        """E0 모드에서 화면 좌표 x(E − E0, eV)를 E0 로 지정한다(클릭). 모드는 계속 켜 둔다. 다른 모드에서는 None."""
        g = self.cur
        if g is None or g.result is None or self.pick_mode() != 'e0':
            return None
        d = {'e0': round(float(x) + float(g.result.e0), 2)}
        self.area.param_pick.emit(d)
        return d

    def _dragged(self, d):
        """끌어서 바꾼 E0·범위를 적용한다. 그리기 도중에 항목이 지워지지 않도록 이벤트 루프로 넘긴다."""
        QtCore.QTimer.singleShot(0, lambda: self.area.param_pick.emit(d))

    def _draw_ranges(self, grp, pl):
        """켜 둔 지정 모드의 항목만 그린다(E0 → 선, Pre-edge → 파란 영역, Normalization → 주황 영역). 모두 끌어서 조정할 수 있다."""
        mode = self.pick_mode()
        if mode not in ('e0', 'pre', 'norm'):
            return
        r = grp.result
        d = r.pre_edge_details
        if mode == 'e0':
            e0line = pg.InfiniteLine(pos=0.0, angle=90, movable=True, pen=pg.mkPen(E0_COLOR, width=2, style=QtCore.Qt.DashDotLine),
                                     hoverPen=pg.mkPen(E0_COLOR, width=4), label='E0',
                                     labelOpts={'position': 0.06, 'color': E0_COLOR})
            e0line.sigPositionChangeFinished.connect(lambda ln, r=r: self._dragged({'e0': round(float(ln.value()) + float(r.e0), 2)}))
            pl.addItem(e0line, ignoreBounds=True)
            return
        lo, hi, col, keys = ((d.pre1, d.pre2, (31, 119, 180, 45), ('pre1', 'pre2')) if mode == 'pre'
                             else (d.norm1, d.norm2, (255, 127, 14, 45), ('norm1', 'norm2')))
        if lo is not None and hi is not None:
            reg = pg.LinearRegionItem(values=(float(lo), float(hi)), movable=True, brush=pg.mkBrush(*col), pen=pg.mkPen(col[:3], width=2))
            reg.sigRegionChangeFinished.connect(
                lambda rg, k=keys: self._dragged({k[0]: round(min(rg.getRegion()), 1), k[1]: round(max(rg.getRegion()), 1)}))
            pl.addItem(reg, ignoreBounds=True)

    def _on_click(self, ev):
        mode = self.pick_mode()
        if mode is None or self.cur is None or ev.button() != QtCore.Qt.LeftButton:
            return
        vb = self.plot.plotItem.vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pt = vb.mapSceneToView(ev.scenePos())
        if mode == 'glitch':
            if self.toggle_nearest(pt.x(), pt.y()) is not None:
                ev.accept()
        elif self.pick_x(pt.x()) is not None:
            ev.accept()


class FitOverlayMixin:
    """Artemis 피팅 곡선(k·R)과 표 흡수단 점선(μ(E))을 그래프에 겹쳐 그린다.

    필요한 속성: area, plot, kind, k_mode, chk_tab(표 흡수단 칩), kweight(), rweight(), rrange(), erange().
    """

    def _fit_on(self, grp):
        f = getattr(grp, 'fit', None)
        return bool(f) and f.get('ok') and self.area.fit_visible

    def _fit_pen(self, color=None):
        """피팅 곡선 펜 — 기본은 굵은 빨강, 겹쳐 그리기에서는 그룹 색의 파선(데이터 곡선과 구분)."""
        if color is None:
            return pg.mkPen('#d62728', width=1.8)
        return pg.mkPen(color, width=2.2, style=QtCore.Qt.DashLine)

    def _draw_fit_k(self, grp, pl, mult, yoff, color=None):
        """k 그래프: Artemis 피팅 곡선(빨강)과(옵션) 경로별 기여를 k-weight 를 맞춰 겹쳐 그린다."""
        if not self._fit_on(grp):
            return
        f, kw = grp.fit, self.kweight(grp.params.kweight)
        pl.plot(f['k'], f['model'] * f['k'] ** kw * mult + yoff, pen=self._fit_pen(color), name='Fit' if color is None else grp.name + ' Fit')
        if self.area.fit_paths:
            for pth in f['paths']:
                pl.plot(pth['k'], pth['chi'] * pth['k'] ** kw * mult + yoff,
                        pen=pg.mkPen((90, 90, 90, 160), width=1, style=QtCore.Qt.DashLine), name='path %s' % pth['label'])

    def _ft_mag(self, grp, k, chi, w):
        """곡선 하나를 현재 그룹의 k 창(kmin/kmax/dk/window)으로 푸리에 변환한 (r, |χ(R)|)."""
        from larch import Group
        from larch.xafs import xftf
        p = grp.params
        g2 = Group(k=np.asarray(k), chi=np.asarray(chi))
        xftf(g2, kmin=p.kmin, kmax=grp.kmax_used if grp.kmax_used is not None else float(np.max(k)), dk=p.dk, window=p.window, kweight=w)
        return g2.r, g2.chir_mag

    def _draw_fit_r(self, grp, pl, mult, yoff, color=None):
        """R 그래프: 피팅 곡선의 |χ(R)| 을 데이터와 같은 변환·weight 로 겹쳐 그린다."""
        if not self._fit_on(grp):
            return
        f, w = grp.fit, self.rweight(grp)
        rlo, rhi = self.rrange()
        r, mag = self._ft_mag(grp, f['k'], f['model'], w)
        sel = (r >= rlo) & (r <= rhi)
        pl.plot(r[sel], mag[sel] * mult + yoff, pen=self._fit_pen(color), name='Fit |χ(R)|' if color is None else grp.name + ' Fit')
        if self.area.fit_paths:
            for pth in f['paths']:
                rp, mp = self._ft_mag(grp, pth['k'], pth['chi'], w)
                s2 = (rp >= rlo) & (rp <= rhi)
                pl.plot(rp[s2], mp[s2] * mult + yoff, pen=pg.mkPen((90, 90, 90, 160), width=1, style=QtCore.Qt.DashLine),
                        name='path %s' % pth['label'])

    def _draw_table_edges(self, grp, pl):
        """표 흡수단 점선 — 스캔 범위 안의 다른 원소 K/L 엣지(자기 흡수단 ±40 eV 제외)."""
        if not self.chip_tab.isChecked():
            return
        r = grp.result
        lo, hi = self.erange()
        e_lo, e_hi = float(np.min(r.energy)), float(np.max(r.energy))
        for e, lbl in table_edges():
            x = e - r.e0
            if e_lo <= e <= e_hi and lo <= x <= hi and abs(x) > 40.0:
                ln = pg.InfiniteLine(pos=x, angle=90, pen=pg.mkPen((120, 120, 120), width=1, style=QtCore.Qt.DotLine),
                                     label=lbl, labelOpts={'position': 0.96, 'color': (110, 110, 110), 'rotateAxis': (1, 0)})
                ln.table_label = lbl
                pl.addItem(ln, ignoreBounds=True)
