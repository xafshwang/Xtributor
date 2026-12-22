# -*- coding: utf-8 -*-
"""그래프 영역: 비율 유지 분할기, Athena 배치(XAFS 위 · k | R 아래) ↔ Artemis 배치(위 Fit 설정, 가운데 k | R, 아래 피팅 결과) 전환."""
import contextlib
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets as W
from .atom_view import AtomView3D
from .plot_canvas import PlotCanvas
from ..i18n import tx


class RatioSplitter(W.QSplitter):
    """창 크기가 바뀌어도 칸 비율을 그대로 유지하는 분할기. 사용자가 경계를 끌면 그때의 비율을 새 기준으로 삼는다."""

    def __init__(self, orientation, ratio=(1, 1), parent=None):
        super().__init__(orientation, parent)
        self.ratio = list(ratio)
        self.default = list(ratio)
        self._applying = False
        self.splitterMoved.connect(self._remember)

    def reset(self):
        """처음 비율로 되돌린다."""
        self.set_ratio(self.default)

    def set_ratio(self, ratio):
        self.ratio = list(ratio)
        self._apply()

    def _total(self):
        return self.width() if self.orientation() == QtCore.Qt.Horizontal else self.height()

    def _apply(self):
        tot = self._total() - self.handleWidth() * max(0, self.count() - 1)
        if tot <= 0 or self.count() != len(self.ratio):
            return
        shown = [not self.widget(i).isHidden() for i in range(self.count())]
        if not all(shown):                               # 숨긴 칸이 있으면 Qt 가 보이는 칸에 공간을 준다(비율은 다시 보일 때 적용)
            return
        s = float(sum(self.ratio))
        self._applying = True
        try:
            self.setSizes([int(tot * r / s) for r in self.ratio])
        finally:
            self._applying = False

    def _remember(self, *_):
        if not self._applying:
            sz = self.sizes()
            if sum(sz) > 0 and all(v > 0 for v in sz):
                self.ratio = [float(v) for v in sz]

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._apply()

    def showEvent(self, ev):
        super().showEvent(ev)
        self._apply()


class PlotArea(W.QWidget):
    """오른쪽 그래프 영역 — XAFS(μ(E)) 를 위에 크게, EXAFS in k · EXAFS in R 을 아래에 나란히 **동시에** 보여 준다.

    그래프(PlotCanvas)마다 설정(표시 칩·범위·k-weight·선/점 표현·PALADIN 표시)이 따로 있다.
    `plot`/`kind`/`_set_kind` 는 '활성 그래프'(마지막으로 지정한 그래프)를 가리키는 호환용 속성이다.
    """
    changed = QtCore.Signal()
    param_pick = QtCore.Signal(dict)                     # 그래프에서 지정한 E0·범위 값 {'e0': ..} · {'pre1': .., 'pre2': ..} · {'norm1': .., 'norm2': ..}
    glitch_action = QtCore.Signal(str)                   # μ(E) 의 글리치 도구: 'mark_candidates' · 'remove' · 'clear' · 'restore'
    KINDS = ('E', 'k', 'R')

    def __init__(self):
        super().__init__()
        pg.setConfigOptions(antialias=True)
        self.kind = 'E'
        self.show_markers = True              # PALADIN 후보 마커 표시(숨은 AI 패널의 스위치)
        self.fit_visible = True               # Artemis 피팅 곡선 표시
        self.fit_paths = False                # 경로별 기여 곡선 표시
        self.edit_ctx = lambda desc, g: contextlib.nullcontext()      # MainWindow 가 실행 취소 구간으로 바꿔 끼운다
        self.highlight = None                 # 표에서 고른 후보의 에너지(eV)
        self.panels = [PlotCanvas(self, k) for k in self.KINDS]
        E, K, R = self.panels
        self.canvases = dict(zip(self.KINDS, self.panels))
        self.chip_overlay = W.QPushButton('Overlay checked')
        self.chip_overlay.setObjectName('chip')
        self.chip_overlay.setCheckable(True)
        self.chip_overlay.setToolTip(tx('Data groups 목록에서 체크한 그룹들을 세 그래프 모두에 겹쳐 그립니다.'))
        self.chip_overlay.toggled.connect(lambda *_: self.changed.emit())
        E.add_head_widget(self.chip_overlay)

        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        # 3D 구조 카드 — 화면에서는 Artemis 패널(모델 편집 아래)에 놓인다(MainWindow 가 옮긴다)
        self.artemis_mode = False
        self.view3d = AtomView3D()
        card3d = W.QFrame()
        card3d.setObjectName('card')
        cl = W.QVBoxLayout(card3d)
        cl.setContentsMargins(12, 8, 12, 10)
        cl.setSpacing(6)
        hl = W.QHBoxLayout()
        tl = W.QLabel('3D structure')
        tl.setObjectName('cardTitle')
        hl.addWidget(tl)
        hl.addStretch(1)
        self.chk_bonds = W.QCheckBox('Bonds')                 # 머리줄 빠른 토글(View ▸ 3D view options 와 같은 값)
        self.chk_bonds.setChecked(True)
        self.chk_labels = W.QCheckBox('Labels')
        self.chk_labels.setToolTip(tx('원자 라벨(원소 기호) 켜기/끄기'))
        self.chk_bonds.toggled.connect(self.view3d.set_bonds)
        self.chk_labels.toggled.connect(self.view3d.set_labels)
        hl.addWidget(self.chk_bonds)
        hl.addWidget(self.chk_labels)
        btn_reset = W.QPushButton('Reset view')
        btn_reset.clicked.connect(self.view3d.reset_view)
        hl.addWidget(btn_reset)
        self.btn_save3d = W.QPushButton(tx('그림 저장…'))
        self.btn_save3d.setToolTip(tx('현재 시점 그대로의 3D 구조를 이미지 파일(PNG·JPG·TIFF)로 저장합니다. 해상도는 화면의 3배입니다.'))
        self.btn_save3d.clicked.connect(lambda *_: self.save_3d_image())
        hl.addWidget(self.btn_save3d)
        cl.addLayout(hl)
        cl.addWidget(self.view3d, 1)
        self.card3d = card3d
        card3d.setMinimumHeight(180)

        def card(margins=(12, 8, 12, 10)):
            c = W.QFrame()
            c.setObjectName('card')
            l = W.QVBoxLayout(c)
            l.setContentsMargins(*margins)
            l.setSpacing(6)
            return c, l
        # Artemis 배치: 위 Fit 설정(한 줄 카드), 가운데 [k | R], 아래 피팅 결과(Parameters · Correlation · Datasets · Report)
        self.fit_card, self.fit_host_layout = card((12, 8, 12, 8))
        self.fit_card.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Maximum)
        self.result_card, self.result_host_layout = card()
        self.art_bottom = RatioSplitter(QtCore.Qt.Horizontal, (1, 1))     # k : R = 1 : 1
        self.art_split = RatioSplitter(QtCore.Qt.Vertical, (3, 2))        # 그래프 : 결과 = 3 : 2
        self.art_split.setChildrenCollapsible(False)
        self.art_split.addWidget(self.art_bottom)
        self.art_split.addWidget(self.result_card)
        self.art_box = W.QWidget()
        ab = W.QVBoxLayout(self.art_box)
        ab.setContentsMargins(0, 0, 0, 0)
        ab.setSpacing(8)
        ab.addWidget(self.fit_card)
        ab.addWidget(self.art_split, 1)
        self.art_box.hide()
        self.vsplit = W.QSplitter(QtCore.Qt.Vertical)
        self.hsplit = W.QSplitter(QtCore.Qt.Horizontal)
        self.hsplit.addWidget(K)
        self.hsplit.addWidget(R)
        self.hsplit.setSizes([1, 1])
        self.hsplit.setStretchFactor(0, 1)
        self.hsplit.setStretchFactor(1, 1)
        self.hsplit.setChildrenCollapsible(False)
        self.vsplit.addWidget(E)
        self.vsplit.addWidget(self.hsplit)
        self.vsplit.setSizes([520, 440])
        lay.addWidget(self.vsplit)
        lay.addWidget(self.art_box)

    # 설정 저장·복원 ---------------------------------------------------------------------
    @staticmethod
    def _norm(sizes):
        t = float(sum(sizes))
        return [round(1000 * v / t) for v in sizes] if t > 0 else None

    def reset_layout(self):
        """그래프 영역 분할을 기본값으로(Athena: XAFS 위 · k|R 아래, Artemis: 그래프:결과 3:2, k:R 1:1)."""
        self._athena_ratio = None
        if self.artemis_mode:
            for spl in (self.art_split, self.art_bottom):
                spl.reset()
        else:
            self.art_split.ratio, self.art_bottom.ratio = list(self.art_split.default), list(self.art_bottom.default)
            tot = max(self.vsplit.height(), 2)
            self.vsplit.setSizes([int(tot * 520 / 960), int(tot * 440 / 960)])
            self.hsplit.setSizes([1, 1])

    def get_prefs(self):
        if not self.artemis_mode:                                  # Athena 배치의 분할 비율(Artemis 배치일 때는 마지막으로 본 값을 유지)
            self._athena_ratio = dict(v=self._norm(self.vsplit.sizes()), h=self._norm(self.hsplit.sizes()))
        return dict(overlay=self.chip_overlay.isChecked(), athena=getattr(self, '_athena_ratio', None),
                    artemis=dict(results=list(self.art_split.ratio), bottom=list(self.art_bottom.ratio)),
                    canvases={k: c.get_prefs() for k, c in self.canvases.items()})

    def set_prefs(self, d):
        self.blockSignals(True)
        try:
            for k, c in self.canvases.items():
                if isinstance(d.get('canvases', {}).get(k), dict):
                    c.set_prefs(d['canvases'][k])
            self.chip_overlay.setChecked(bool(d.get('overlay', False)))
        finally:
            self.blockSignals(False)
        # 화면 분할 비율(athena · artemis)은 저장만 하고 시작할 때는 기본 배치로 연다 — 지난번에 망가진 비율이 이어지지 않도록

    def save_3d_image(self, path=None, transparent=None):
        """3D 구조 그림을 파일로 저장한다. path 가 없으면 저장 대화상자(투명 배경 PNG 선택 가능)를 연다. 저장한 경로(취소·실패는 None)."""
        v = self.view3d
        if not v.cluster:
            W.QMessageBox.information(self, tx('그림 저장'), tx('저장할 3D 구조가 없습니다. 먼저 CIF 를 불러오세요.'))
            return None
        if path is None:
            f_png, f_tr, f_jpg, f_tif = 'PNG (*.png)', tx('PNG 투명 배경 (*.png)'), 'JPEG (*.jpg)', 'TIFF (*.tif)'
            name = '%s_structure.png' % v.cluster.get('absorber', 'structure')
            path, flt = W.QFileDialog.getSaveFileName(self, tx('3D 구조 그림 저장'), name, ';;'.join((f_png, f_tr, f_jpg, f_tif)))
            if not path:
                return None
            transparent = flt == f_tr
            if '.' not in path.replace('\\', '/').rsplit('/', 1)[-1]:
                path += {f_jpg: '.jpg', f_tif: '.tif'}.get(flt, '.png')
        if not v.save_image(path, 3.0, bool(transparent)):
            W.QMessageBox.warning(self, tx('그림 저장'), tx('그림을 저장하지 못했습니다: %s') % path)
            return None
        return path

    def set_artemis_mode(self, on):
        """Artemis 배치(위 Fit 설정, 가운데 k | R, 아래 결과) ↔ 기본 배치(XAFS 위, k | R 아래)."""
        on = bool(on)
        if on == self.artemis_mode:
            return
        self.artemis_mode = on
        E, K, R = self.panels
        if on:
            self.art_bottom.addWidget(K)                      # 아래 줄: Athena 처럼 왼쪽 k, 오른쪽 R
            self.art_bottom.addWidget(R)
            self.vsplit.hide()
            self.art_box.show()
            for spl in (self.art_split, self.art_bottom):
                spl.set_ratio(spl.ratio)                          # 마지막으로 쓴 비율(기본 그래프:결과 3:2, k:R 1:1)을 다시 적용 — 창 크기를 바꿔도 유지
            K.hide_style_row(True)                           # Artemis 의 k 그래프에는 Style(선/점) 행이 필요 없다
        else:
            self.hsplit.addWidget(K)
            self.hsplit.addWidget(R)
            self.hsplit.setSizes([1, 1])
            K.hide_style_row(False)
            self.art_box.hide()
            self.vsplit.show()
        K.show()
        R.show()

    # 호환용 속성 ----------------------------------------------------------------------
    opt = property(lambda self: self.canvases['E'].opt)
    emin = property(lambda self: self.canvases['E'].emin)
    emax = property(lambda self: self.canvases['E'].emax)
    kw_buttons = property(lambda self: self.canvases['k'].kw_buttons)
    kmode_buttons = property(lambda self: self.canvases['k'].kmode_buttons)
    kw_box = property(lambda self: self.canvases['k'].kw_box)
    k_mode = property(lambda self: self.canvases['k'].k_mode)
    rplot_min = property(lambda self: self.canvases['R'].rplot_min)
    rplot_max = property(lambda self: self.canvases['R'].rplot_max)

    def set_k_mode(self, mode):
        self.canvases['k'].set_k_mode(mode)

    @property
    def plot(self):
        return self.canvases[self.kind].plot

    def _set_kind(self, k):
        self.kind = k if k in self.canvases else 'E'

    @property
    def popped(self):
        return any(c.popped for c in self.panels)

    def kweight(self, default):
        return self.canvases['k'].kweight(default)

    def rrange(self):
        return self.canvases['R'].rrange()

    def erange(self):
        return self.canvases['E'].erange()

    def apply_theme(self):
        for c in self.panels:
            c.apply_theme()

    def draw(self, grp, overlay=None):
        for c in self.panels:
            c.draw(grp, overlay)

    def pop_out(self, kind='E'):
        self.canvases[kind].pop_out()

    def dock(self):
        for c in self.panels:
            c.dock()
