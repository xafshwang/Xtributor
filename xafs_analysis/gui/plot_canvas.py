# -*- coding: utf-8 -*-
"""그래프 한 칸(XAFS μ(E) · EXAFS in k · EXAFS in R) — 제목줄·전용 컨트롤·그리기·글리치/범위 지정 도구·피팅 곡선 겹침."""
import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets as W
from . import theme
from .plot_tools import E0_COLOR, FitOverlayMixin, GlitchToolsMixin, MARK_COLOR, RangePickMixin, table_edges
from ..i18n import tx

__all__ = ['PlotCanvas', 'PlotWindow', 'MARK_COLOR', 'E0_COLOR', 'table_edges']


class PlotWindow(W.QWidget):
    """그래프 하나를 메인 창에서 떼어 낼 때(Pop out) 쓰는 별도 창. 그래프마다 창은 하나만 만들고, 닫으면 다시 붙는다."""

    def __init__(self, parent, canvas):
        super().__init__(parent, QtCore.Qt.Window)
        self.canvas = canvas
        self.setWindowTitle('X-Tributary [Plot] — %s' % canvas.title.strip())
        self.lay = W.QVBoxLayout(self)
        self.lay.setContentsMargins(6, 6, 6, 6)
        self.resize(900, 620)

    def closeEvent(self, ev):
        self.canvas.dock()                     # 닫으면 그래프를 메인 창으로 되돌린다
        ev.accept()


class PlotCanvas(GlitchToolsMixin, RangePickMixin, FitOverlayMixin, W.QFrame):
    """그래프 '모듈' 하나 — XAFS μ(E) · EXAFS in k · EXAFS in R 중 하나. 제목줄·전용 컨트롤·그리기 설정을 모듈마다 따로 가진다.
    같은 종류를 여러 개 두어도 서로 영향을 주지 않는다(예: k-weight 가 다른 두 개의 EXAFS in k)."""
    TITLES = {'E': 'XAFS   μ(E)', 'k': 'EXAFS in k   k^w·χ(k)', 'R': 'EXAFS in R   |χ(R)|'}
    K_TITLES = {'k': 'EXAFS in k   k^w·χ(k)', 'q': tx('EXAFS in q   χ(q) — R 범위 역푸리에'),
                'kq': tx('EXAFS in k + q   k^w·χ(k) 와 χ(q)')}
    CHIPS = [('mu', 'μ(E)', True), ('bkg', 'Background', True), ('pre', 'pre-edge', False),
             ('post', 'post-edge', False), ('norm', 'Normalized', False),
             ('d1', 'Derivative', False), ('d2', '2nd deriv.', False)]

    def __init__(self, area, kind, title=None):
        super().__init__()
        self.setObjectName('card')
        title = title or self.TITLES[kind]
        self.area, self.kind, self.title = area, kind, title
        self._win = None                       # 떼어 낸 창(필요할 때 한 번만 만든다)
        self.popped = False
        self.k_mode = 'k'                      # EXAFS 그래프 보기: 'k' χ(k) / 'q' χ(q) / 'kq' 둘 다
        self.opt, self.kw_buttons, self.kmode_buttons = {}, {}, {}
        self.rkw_buttons = {}                  # R 그래프의 k-weight 선택(R 모듈만)
        self._keep_view = False                # True 면 다음 draw 가 사용자가 확대·이동한 보기 범위를 유지(글리치 표시·제거 때 줌아웃 방지)
        self.cur = None                        # 지금 그려 둔 그룹(점 선택에 쓴다; 겹쳐 그리기·빈 화면이면 None)
        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(6)
        self.head = W.QHBoxLayout()
        self.head.setSpacing(6)
        t = W.QLabel(title)
        t.setObjectName('cardTitle')
        self.title_lab = t
        self.head.addWidget(t)
        self.head.addStretch(1)
        self.btn_pop = W.QPushButton('Pop out')
        self.btn_pop.setToolTip(tx('이 그래프를 별도 창으로 떼어 냅니다(그래프마다 창은 하나만 열립니다). 창을 닫으면 다시 붙습니다.'))
        self.btn_pop.clicked.connect(lambda: self.dock() if self.popped else self.pop_out())
        self.head.addWidget(self.btn_pop)
        lay.addLayout(self.head)
        self._lay = lay
        # 컨트롤은 용도별 '행'으로 나눈다(왼쪽 라벨 + 버튼들): Display(표시) · AI Detection · Glitch edit · E0 / ranges
        self.bar = self._row('Display')        # 표시: 곡선 칩·보기 방식·범위
        if kind == 'E':
            self.bar2 = self._row('Glitch edit')        # 글리치 선택·제거
            self.bar3 = self._row('E0 / ranges')        # E0·pre-edge·normalization 범위 지정
        elif kind == 'k':
            self.bar2 = self._row('Style')              # 선/점(AI 탐색 표시는 μ(E) 의 설정을 따른다)
        self._build_controls()
        self.plot = pg.PlotWidget()
        self.plot.addLegend(offset=(-10, 10))
        if kind == 'E':
            self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.placeholder = W.QLabel(tx('그래프가 별도 창에 열려 있습니다.  [Dock] 을 누르거나 그 창을 닫으면 여기로 돌아옵니다.'))
        self.placeholder.setObjectName('muted')
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.placeholder.hide()
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.placeholder, 1)
        self.apply_theme()

    def _row(self, text):
        """왼쪽에 고정 폭 라벨이 붙은 컨트롤 행을 만들어 카드에 더한다."""
        row = W.QHBoxLayout()
        row.setSpacing(6)
        lab = W.QLabel(text)
        lab.setObjectName('muted')
        lab.setFixedWidth(96)
        row.addWidget(lab)
        self._lay.addLayout(row)
        self._row_label = getattr(self, '_row_label', {})
        self._row_label[text] = lab
        return row

    # 설정 저장·복원 ---------------------------------------------------------------------
    def get_prefs(self):
        """그래프 한 칸의 보기 설정(칩·범위·k-weight·보기 모드·표현)."""
        if self.kind == 'E':
            return dict(opt=[k for k, b in self.opt.items() if b.isChecked()], emin=self.emin.text(), emax=self.emax.text(),
                        style=self.style, tab=self.chip_tab.isChecked())
        if self.kind == 'k':
            style = (getattr(self, '_style_before', None) or self.style) if self.style_widget.isHidden() else self.style
            return dict(kw=next((k for k, b in self.kw_buttons.items() if b.isChecked()), '2'), kmode=self.k_mode, style=style)
        return dict(rmin=self.rplot_min.text(), rmax=self.rplot_max.text(),
                    rkw=next((k for k, b in self.rkw_buttons.items() if b.isChecked()), 'kw'))

    def set_prefs(self, d):
        """저장해 둔 설정을 되돌린다(그리기 신호는 내지 않는다 — 호출한 쪽이 한 번에 다시 그린다)."""
        area = self.area
        area.blockSignals(True)
        try:
            if self.kind == 'E':
                keys = set(d.get('opt', [k for k, _, c in self.CHIPS if c]))
                for k, b in self.opt.items():
                    b.setChecked(k in keys)
                self.emin.setText(str(d.get('emin', '-200')))
                self.emax.setText(str(d.get('emax', '800')))
                if d.get('style') in self.style_buttons:
                    self.set_style(d['style'])
                self.chip_tab.setChecked(bool(d.get('tab', False)))
            elif self.kind == 'k':
                self.kw_buttons.get(str(d.get('kw', '2')), self.kw_buttons['2']).setChecked(True)
                mode = d.get('kmode', 'k')
                self.set_k_mode(mode if mode in self.K_TITLES else 'k')
                if d.get('style') in self.style_buttons:
                    self.set_style(d['style'])
            else:
                self.rplot_min.setText(str(d.get('rmin', '0')))
                self.rplot_max.setText(str(d.get('rmax', '6')))
                self.rkw_buttons.get(str(d.get('rkw', 'kw')), self.rkw_buttons['kw']).setChecked(True)
        finally:
            area.blockSignals(False)

    def minimumSizeHint(self):
        """컨트롤이 많아도 최소 폭을 작게 둔다 — k 와 R 이 같은 폭으로 나뉘도록(좁으면 컨트롤이 잘릴 수 있음)."""
        return QtCore.QSize(260, 180)

    def add_head_widget(self, w):
        """제목줄의 Pop out 버튼 앞에 위젯을 넣는다."""
        self.head.insertWidget(self.head.count() - 1, w)

    def _emit(self, *_):
        self.area.changed.emit()

    # 종류별 컨트롤 ---------------------------------------------------------------
    def _build_controls(self):
        kind = self.kind
        if kind == 'E':
            self.chip_box = W.QWidget()
            cl = W.QHBoxLayout(self.chip_box)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(6)
            for key, text, checked in self.CHIPS:
                b = W.QPushButton(text)
                b.setObjectName('chip')
                b.setCheckable(True)
                b.setChecked(checked)
                b.toggled.connect(self._emit)
                self.opt[key] = b
                cl.addWidget(b)
            self.bar.addWidget(self.chip_box)
            self.bar.addSpacing(10)
            self.bar.addWidget(self._style_box())
            self.bar.addStretch(1)
            self.range_box = W.QWidget()
            rl = W.QHBoxLayout(self.range_box)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.addWidget(W.QLabel('Emin'))
            self.emin = W.QLineEdit('-200')
            self.emin.setFixedWidth(60)
            rl.addWidget(self.emin)
            rl.addWidget(W.QLabel('Emax'))
            self.emax = W.QLineEdit('800')
            self.emax.setFixedWidth(60)
            rl.addWidget(self.emax)
            self.emin.editingFinished.connect(self._emit)
            self.emax.editingFinished.connect(self._emit)
            self.bar.addWidget(self.range_box)                 # 표시 에너지 범위는 Display 행의 오른쪽 끝
            self._build_glitch_tools()
        elif kind == 'k':
            self.kw_box = W.QWidget()
            kl = W.QHBoxLayout(self.kw_box)
            kl.setContentsMargins(0, 0, 0, 0)
            kl.setSpacing(0)
            lab = W.QLabel('k-weight  ')
            lab.setObjectName('muted')
            kl.addWidget(lab)
            self.kw_group = W.QButtonGroup(self)
            for k in ('0', '1', '2', '3', 'kw'):
                b = W.QPushButton(k)
                b.setObjectName('seg')
                b.setCheckable(True)
                self.kw_group.addButton(b)
                self.kw_buttons[k] = b
                kl.addWidget(b)
                b.toggled.connect(self._emit)
            self.kw_buttons['2'].setChecked(True)
            self.kmode_box = W.QWidget()                       # 보기 모드: k | q | k + q
            ml = W.QHBoxLayout(self.kmode_box)
            ml.setContentsMargins(0, 0, 0, 0)
            ml.setSpacing(0)
            mlab = W.QLabel('view  ')
            mlab.setObjectName('muted')
            ml.addWidget(mlab)
            self.kmode_group = W.QButtonGroup(self)
            for key, text, tip in (('k', 'k', tx('χ(k) — k-weight 를 고를 수 있음')),
                                   ('q', 'q', tx('χ(q) — 역푸리에 변환(R 범위로 거른 신호)')),
                                   ('kq', 'k + q', tx('χ(k) 위에 거른 χ(q) 를 겹쳐 비교(FT 에 쓴 k-weight 사용)'))):
                b = W.QPushButton(text)
                b.setObjectName('seg')
                b.setCheckable(True)
                b.setToolTip(tip)
                self.kmode_group.addButton(b)
                self.kmode_buttons[key] = b
                ml.addWidget(b)
                b.toggled.connect(lambda on, k=key: on and self.set_k_mode(k))
            self.kmode_buttons['k'].setChecked(True)
            self.bar.addWidget(self.kmode_box)
            self.bar.addSpacing(14)
            self.bar.addWidget(self.kw_box)
            self.bar.addStretch(1)
            self.style_widget = self._style_box()
            self.bar2.addWidget(self.style_widget)
            self.bar2.addStretch(1)
        else:
            self.rplot_min = W.QLineEdit('0')                  # R 그래프 표시 범위(기본 0–6 Å)
            self.rplot_max = W.QLineEdit('6')
            for ed in (self.rplot_min, self.rplot_max):
                ed.setFixedWidth(48)
                ed.setToolTip(tx('R 그래프에 표시할 범위(Å). 푸리에 변환 범위(rmin/rmax)와는 별개입니다.'))
                ed.editingFinished.connect(self._emit)
            self.bar.addWidget(W.QLabel('Rmin'))
            self.bar.addWidget(self.rplot_min)
            self.bar.addWidget(W.QLabel('Rmax'))
            self.bar.addWidget(self.rplot_max)
            self.bar.addSpacing(14)
            self.rkw_box = W.QWidget()                         # R 공간 weight: 어떤 k-weight 로 푸리에 변환한 |χ(R)| 을 볼지
            wl = W.QHBoxLayout(self.rkw_box)
            wl.setContentsMargins(0, 0, 0, 0)
            wl.setSpacing(0)
            wlab = W.QLabel('weight  ')
            wlab.setObjectName('muted')
            wl.addWidget(wlab)
            self.rkw_group = W.QButtonGroup(self)
            for k, tip in (('0', tx('k⁰ 가중 FT')), ('1', tx('k¹ 가중 FT')), ('2', tx('k² 가중 FT')), ('3', tx('k³ 가중 FT')),
                           ('kw', tx('분석(Forward FT)에 쓴 k-weight 그대로'))):
                b = W.QPushButton(k)
                b.setObjectName('seg')
                b.setCheckable(True)
                b.setToolTip(tx('R 그래프를 ') + tip + tx(' 로 다시 계산해 보여 줍니다(분석 값은 바뀌지 않음).'))
                self.rkw_group.addButton(b)
                self.rkw_buttons[k] = b
                wl.addWidget(b)
                b.toggled.connect(self._emit)
            self.rkw_buttons['kw'].setChecked(True)
            self.bar.addWidget(self.rkw_box)
            self.bar.addStretch(1)

    STYLES = (('line', 'Line', tx('선으로 그립니다')), ('points', 'Points', tx('점으로 그립니다(측정 간격 확인용)')),
              ('both', 'Both', tx('선과 점을 함께 그립니다')))

    def _style_box(self):
        """표현 방식(선·점·둘 다) — R 공간 그래프를 뺀 모듈에서만 쓴다."""
        box = W.QWidget()
        sl = W.QHBoxLayout(box)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        self.style = 'line'
        self.style_buttons = {}
        grp = W.QButtonGroup(box)
        for key, text, tip in self.STYLES:
            b = W.QPushButton(text)
            b.setObjectName('seg')
            b.setCheckable(True)
            b.setToolTip(tip)
            grp.addButton(b)
            self.style_buttons[key] = b
            sl.addWidget(b)
            b.toggled.connect(lambda on, k=key: on and self.set_style(k))
        self.style_buttons['line'].setChecked(True)
        self._style_grp = grp
        return box

    def hide_style_row(self, hide):
        """Artemis 배치에서는 k 그래프의 Style(선/점) 행을 숨기고 선으로 고정한다. 되돌리면 이전 표현으로 복원."""
        if self.kind != 'k' or not hasattr(self, 'style_widget'):
            return
        self._row_label['Style'].setVisible(not hide)
        self.style_widget.setVisible(not hide)
        if hide:
            self._style_before = self.style
            if self.style != 'line':
                self.set_style('line')
        elif getattr(self, '_style_before', None) and self._style_before != self.style:
            self.set_style(self._style_before)
            self._style_before = None

    def set_style(self, style):
        """그리기 방식: 'line' · 'points' · 'both' (R 모듈은 선 고정)."""
        if self.kind == 'R':
            raise ValueError(tx('R 공간 그래프는 선으로만 그립니다'))
        if style not in dict((k, 0) for k, _, _ in self.STYLES):
            raise ValueError(tx("style 은 'line' / 'points' / 'both' 중 하나"))
        self.style = style
        if not self.style_buttons[style].isChecked():
            self.style_buttons[style].setChecked(True)
            return
        self.area.changed.emit()

    LINE_ONLY = ('k-window', 'Background', 'pre-edge', 'post-edge')      # 보조선은 점 표현에서도 선으로만 그린다

    def _styled(self, kw):
        """plot() 인자의 pen 을 선택한 표현(점/선+점)에 맞게 바꾼다. R 모듈과 'line' 은 그대로."""
        st = getattr(self, 'style', 'line')
        pen = kw.get('pen')
        if self.kind == 'R' or st == 'line' or pen is None or kw.get('name') in self.LINE_ONLY:
            return kw
        col = pg.mkPen(pen).color()
        kw = dict(kw, symbol='o', symbolSize=4, symbolPen=None, symbolBrush=pg.mkBrush(col))
        if st == 'points':
            kw['pen'] = None
        return kw

    def set_k_mode(self, mode):
        """EXAFS 그래프의 보기를 바꾼다: 'k'(χ(k)) · 'q'(χ(q)) · 'kq'(겹쳐 비교)."""
        if self.kind != 'k':
            raise ValueError(tx('k 보기 모드는 EXAFS in k 모듈에만 있습니다'))
        if mode not in self.K_TITLES:
            raise ValueError(tx("k 그래프 모드는 'k' / 'q' / 'kq' 중 하나"))
        self.k_mode = mode
        if not self.kmode_buttons[mode].isChecked():
            self.kmode_buttons[mode].setChecked(True)          # 코드에서 바꿔도 버튼이 따라간다(이 안에서 다시 호출되지 않음)
            return
        self.kw_box.setVisible(mode == 'k')                    # k-weight 는 k 보기에서만 의미가 있다
        self.title_lab.setText(self.K_TITLES[mode])
        self.area.changed.emit()

    def kweight(self, default):
        for k, rb in self.kw_buttons.items():
            if rb.isChecked():
                return default if k == 'kw' else int(k)
        return 2

    def rweight(self, grp):
        """R 그래프에 쓰는 k-weight: 'kw' 면 분석(FT)에 쓴 값, 아니면 선택한 정수."""
        for k, b in self.rkw_buttons.items():
            if b.isChecked():
                return grp.params.kweight if k == 'kw' else int(k)
        return grp.params.kweight

    def chir(self, grp):
        """(r, |χ(R)|, Re[χ(R)]). 선택한 weight 가 분석의 k-weight 와 같으면 분석 결과를 그대로, 다르면 같은 k-창으로 다시 변환한다."""
        r, p = grp.result, grp.params
        w = self.rweight(grp)
        if w == p.kweight:
            return r.r, r.chir_mag, r.chir_re
        from larch import Group
        from larch.xafs import xftf
        g2 = Group(k=np.asarray(r.k), chi=np.asarray(r.chi))
        kmax = grp.kmax_used if grp.kmax_used is not None else float(np.max(r.k))
        xftf(g2, kmin=p.kmin, kmax=kmax, dk=p.dk, window=p.window, kweight=w)
        return g2.r, g2.chir_mag, g2.chir_re

    def rrange(self):
        try:
            lo, hi = float(self.rplot_min.text()), float(self.rplot_max.text())
            if hi > lo:
                return lo, hi
        except (ValueError, AttributeError):
            pass
        return 0.0, 6.0

    def erange(self):
        try:
            return float(self.emin.text()), float(self.emax.text())
        except (ValueError, AttributeError):
            return -200.0, 800.0

    # 테마 · 떼어 내기 ---------------------------------------------------------
    def apply_theme(self):
        t = theme.current()
        pl = self.plot
        pl.setBackground(t['plot_bg'])
        for ax in ('left', 'bottom'):
            a = pl.getAxis(ax)
            a.setPen(t['plot_fg'])
            a.setTextPen(t['plot_fg'])
        pl.showGrid(x=True, y=True, alpha=t['grid_alpha'])
        leg = pl.plotItem.legend
        if leg is not None:
            leg.setLabelTextColor(t['plot_fg'])

    def pop_out(self):
        """이 그래프를 별도 창으로 띄운다. 이미 떼어 냈으면 새로 만들지 않고 그 창을 앞으로 가져온다."""
        if self._win is None:
            self._win = PlotWindow(self.window(), self)
        if not self.popped:
            self.layout().removeWidget(self.plot)
            self._win.lay.addWidget(self.plot)
            self.placeholder.show()
            self.popped = True
            self.btn_pop.setText('Dock')
            g = self.window().frameGeometry()
            self._win.move(g.left() + 90, g.top() + 110)
        self._win.show()
        if self._win.isMinimized():
            self._win.showNormal()
        self._win.raise_()
        self._win.activateWindow()

    def dock(self):
        if not self.popped:
            return
        self._win.lay.removeWidget(self.plot)
        self.layout().insertWidget(self.layout().indexOf(self.placeholder), self.plot, 1)
        self.plot.show()
        self.placeholder.hide()
        self.popped = False
        self.btn_pop.setText('Pop out')
        self._win.hide()

    # 그리기 -------------------------------------------------------------------
    @staticmethod
    def _qmask(r):
        """q 격자는 30 Å⁻¹ 까지 있으나 데이터는 k 최댓값까지만 있으므로 그 범위만 그린다."""
        return r.q <= float(np.max(r.k))

    def _draw_overlay(self, groups):
        """체크한 그룹들을 이 그래프에 겹쳐 그린다(그래프 종류에 맞는 곡선 하나씩)."""
        pl, kind = self.plot, self.kind
        pal = theme.OVERLAY
        lo, hi = self.erange()
        labels = {'E': ('Energy relative to E0 (eV)', 'Normalized μ(E)'), 'k': ('k (Å⁻¹)', 'k<sup>w</sup>·χ(k)'),
                  'R': ('R (Å)', '|χ(R)|')}
        if kind == 'k' and self.k_mode == 'q':
            labels['k'] = ('q (Å⁻¹)', 'Re[χ(q)]')
        pl.setLabel('bottom', labels[kind][0])
        pl.setLabel('left', labels[kind][1])
        for i, g in enumerate(groups):
            r = g.result
            if r is None:
                continue
            pen = pg.mkPen(pal[i % len(pal)], width=1.6)
            if kind == 'E':
                e = r.energy - r.e0
                sel = (e >= lo) & (e <= hi)
                x, y = e[sel], (r.flat if g.params.flatten else r.norm)[sel]
            elif kind == 'k':
                mode = self.k_mode
                if mode in ('q', 'kq') and hasattr(r, 'chiq_re'):          # q: 역푸리에(R 범위 필터) 결과
                    qpen = pg.mkPen(pal[i % len(pal)], width=1.6, style=QtCore.Qt.DashLine if mode == 'kq' else QtCore.Qt.SolidLine)
                    qm = self._qmask(r)
                    pl.plot(r.q[qm], np.asarray(r.chiq_re, dtype=float)[qm] * g.mult + g.yoff,
                            **self._styled(dict(pen=qpen, name=g.name if mode == 'q' else g.name + ' χ(q)')))
                if mode == 'q':
                    continue
                kw = g.params.kweight if mode == 'kq' else self.kweight(g.params.kweight)
                x, y = r.k, r.chi * r.k ** kw
            else:
                rlo, rhi = self.rrange()
                rr, mag, _ = self.chir(g)
                sel = (rr >= rlo) & (rr <= rhi)
                x, y = rr[sel], mag[sel]
            pl.plot(x, np.asarray(y, dtype=float) * g.mult + g.yoff, **self._styled(dict(pen=pen, name=g.name)))
            if kind == 'k' and self.k_mode == 'k':                          # 피팅 결과는 Overlay 와 상관없이 보인다(그룹 색의 파선)
                self._draw_fit_k(g, pl, g.mult, g.yoff, pal[i % len(pal)])
            elif kind == 'R':
                self._draw_fit_r(g, pl, g.mult, g.yoff, pal[i % len(pal)])
        pl.enableAutoRange()

    HINTS = {'E': tx('데이터가 없습니다\nFile ▸ Open data file(s)…  (Ctrl+O)  로 불러오세요\n\nX-Tributary — a companion to Demeter and Larch'),
             'k': tx('그룹을 선택하면\nEXAFS χ(k) 가 표시됩니다'), 'R': tx('그룹을 선택하면\n|χ(R)| 이 표시됩니다')}

    def _empty_hint(self):
        pl = self.plot
        ti = pg.TextItem(self.HINTS.get(self.kind, ''), color=theme.current()['muted'], anchor=(0.5, 0.5))
        pl.addItem(ti)
        ti.setPos(0.5, 0.5)
        pl.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)

    def draw(self, grp, overlay=None):
        pl, kind = self.plot, self.kind
        keep, self._keep_view = self._keep_view, False
        vb = pl.plotItem.vb
        saved = (self.cur is not None and self.cur is grp and not overlay and keep and
                 ([bool(a) for a in vb.state['autoRange'][:2]], [list(r) for r in vb.viewRange()]))
        pl.clear()
        self.cur = None
        self._sync_tools(None)
        if pl.plotItem.legend is not None:
            pl.plotItem.legend.clear()
        if overlay:                                       # 체크한 그룹 겹쳐 그리기
            self._draw_overlay(overlay)
            return
        if grp is None or grp.result is None:
            self._empty_hint()
            return
        r, p = grp.result, grp.params
        self.cur = grp
        self._sync_tools(grp)
        C = theme.current()['curves']
        pen = lambda c, w=1.5, s=None: pg.mkPen(c, width=w, style=s or QtCore.Qt.SolidLine)
        mult, yoff = grp.mult, grp.yoff                 # Plot multiplier / y-axis offset

        def plot(x, y, **kw):
            return pl.plot(x, np.asarray(y, dtype=float) * mult + yoff, **self._styled(kw))

        if kind == 'E':
            lo, hi = self.erange()
            e = r.energy - r.e0
            pl.setLabel('bottom', 'Energy relative to E0 (eV)')
            sel = (e >= lo) & (e <= hi)
            o = self.opt
            if o['mu'].isChecked():
                plot(e[sel], r.mu[sel], pen=pen(C['mu']), name='μ(E)')
            if o['bkg'].isChecked():
                plot(e[sel], r.bkg[sel], pen=pen(C['bkg']), name='Background')
            if o['pre'].isChecked():
                plot(e[sel], r.pre_edge[sel], pen=pen(C['pre'], 1, QtCore.Qt.DashLine), name='pre-edge')
            if o['post'].isChecked():
                plot(e[sel], (r.post_edge)[sel], pen=pen(C['post'], 1, QtCore.Qt.DashLine), name='post-edge')
            if o['norm'].isChecked():
                plot(e[sel], (r.flat if p.flatten else r.norm)[sel], pen=pen(C['norm']), name='Normalized')
            if o['d1'].isChecked():
                plot(e[sel], np.gradient(r.norm, r.energy)[sel], pen=pen(C['d1']), name='Derivative')
            if o['d2'].isChecked():
                plot(e[sel], np.gradient(np.gradient(r.norm, r.energy), r.energy)[sel],
                     pen=pen(C['d2']), name='2nd derivative')
            pl.setLabel('left', 'μ(E)')
        elif kind == 'k':
            mode, has_q = self.k_mode, hasattr(r, 'chiq_re')
            if mode == 'q':                                # q 보기: 역푸리에(R 범위로 거른) χ(q)
                pl.setLabel('bottom', 'q (Å⁻¹)')
                pl.setLabel('left', 'χ(q)')
                if has_q:
                    qm = self._qmask(r)
                    plot(r.q[qm], r.chiq_re[qm], pen=pen(C['chi']), name='Re[χ(q)]')
                    plot(r.q[qm], r.chiq_mag[qm], pen=pen(C['chiq_mag'], 1), name='|χ(q)|')
            else:
                # k + q: χ(q) 는 FT 에 쓴 k-weight 가 걸린 신호이므로, 비교가 되도록 같은 k-weight 로 그린다
                kw = p.kweight if mode == 'kq' else self.kweight(p.kweight)
                pl.setLabel('bottom', 'k, q (Å⁻¹)' if mode == 'kq' else 'k (Å⁻¹)')
                pl.setLabel('left', ('k<sup>%g</sup>·χ(k)  /  χ(q)' if mode == 'kq' else 'k<sup>%g</sup>·χ(k)') % kw)
                plot(r.k, r.chi * r.k ** kw, pen=pen(C['chi']), name='χ(k)')
                if mode == 'kq' and has_q:
                    qm = self._qmask(r)
                    plot(r.q[qm], r.chiq_re[qm], pen=pen(C['chi2'], 1.6), name='Re[χ(q)] (R %g–%g Å)' % (p.rmin, p.rmax))
                elif hasattr(r, 'kwin'):
                    plot(r.k, r.kwin * np.max(np.abs(r.chi * r.k ** kw)),
                         pen=pen(C['win'], 1, QtCore.Qt.DashLine), name='k-window')
        else:
            pl.setLabel('bottom', 'R (Å)')
            pl.setLabel('left', '|χ(R)|')
            rlo, rhi = self.rrange()
            rr, mag, re_ = self.chir(grp)
            sel = (rr >= rlo) & (rr <= rhi)
            w = self.rweight(grp)
            pl.setLabel('left', '|χ(R)|  (k<sup>%g</sup>)' % w)
            plot(rr[sel], mag[sel], pen=pen(C['chi']), name='|χ(R)|')
            plot(rr[sel], re_[sel], pen=pen(C['chir_re'], 1), name='Re[χ(R)]')
        if kind == 'k' and self.k_mode == 'k':
            self._draw_fit_k(grp, pl, mult, yoff)
        elif kind == 'R':
            self._draw_fit_r(grp, pl, mult, yoff)
        if kind == 'E':
            self._draw_ranges(grp, pl)
            self._draw_table_edges(grp, pl)
            self._draw_marked(grp, pl, mult, yoff)
        self._draw_markers(grp, kind, pl, mult, yoff)
        pl.enableAutoRange()
        if saved:                                         # 확대·이동한 축은 그 범위를 그대로 둔다
            auto, view = saved
            if not auto[0]:
                vb.setXRange(view[0][0], view[0][1], padding=0)
            if not auto[1]:
                vb.setYRange(view[1][0], view[1][1], padding=0)
