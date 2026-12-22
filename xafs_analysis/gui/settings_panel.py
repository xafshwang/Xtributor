# -*- coding: utf-8 -*-
"""현재 그룹 설정 패널(Athena 의 Normalization · Background · Forward/Backward FT 입력) — 접히는 구역 머리글 포함."""
import numpy as np
from qtpy import QtCore, QtWidgets as W
from ..core.analysis import E0_MODES
from ..i18n import tx


def _ro_edit(width=None, text=''):
    e = W.QLineEdit(text)
    if width:
        e.setFixedWidth(width)
    return e


class _SectionHeader(W.QWidget):
    """설정 패널의 구역 제목 — 클릭하면 그 구역(본문)이 접히고 펴진다."""

    def __init__(self, title):
        super().__init__()
        self.body = None
        self.title = title
        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(4)
        self.btn = W.QPushButton()
        self.btn.setObjectName('secbtn')
        self.btn.setCheckable(True)
        self.btn.setChecked(True)
        self.btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.btn.setToolTip(tx('클릭하면 이 구역을 접거나 폅니다'))
        self.btn.toggled.connect(self._toggle)
        lay.addWidget(self.btn)
        self._toggle(True)

    def attach(self, body):
        self.body = body
        body.setVisible(self.btn.isChecked())

    def _toggle(self, on):
        self.btn.setText(('▾   ' if on else '▸   ') + self.title.upper())
        if self.body is not None:
            self.body.setVisible(on)


_SECTIONS = []


def _section(title):
    h = _SectionHeader(title)
    _SECTIONS.append(h)
    return h


class SettingsPanel(W.QWidget):
    """현재 그룹 설정 패널. 위젯은 이름으로 `self.f[...]` 에 모아 둔다."""

    edited = QtCore.Signal(str)            # 사용자가 바꾼 항목의 키

    NUM_KEYS = ('eshift', 'e0', 'pre1', 'pre2', 'norm1', 'norm2', 'step', 'rbkg', 'bkg_kw', 'bkg_kmin',
                'bkg_kmax', 'kmin', 'kmax', 'dk', 'kweight', 'rmin', 'rmax', 'dr', 'mult', 'yoff')
    COMBO_KEYS = ('mode', 'e0_mode', 'clamp_lo', 'clamp_hi', 'window', 'rwindow')
    CHECK_KEYS = ('flatten', 'fixstep', 'freeze')

    def __init__(self, ncols=1):
        super().__init__()
        self.f = {}
        self._busy = False
        root = W.QHBoxLayout(self)                       # ncols 열로 나란히(기본 1열: 좁고 긴 영역용)
        root.setContentsMargins(6, 4, 10, 4)
        root.setSpacing(24)
        cols = [W.QVBoxLayout() for _ in range(ncols)]
        for c in cols:
            c.setSpacing(4)
            root.addLayout(c, 0)
        root.addStretch(1)
        self.columns = cols
        outer = cols[0]                                  # 1열: Current group

        E = lambda w=56, t='': _ro_edit(w, t)
        lab = lambda t: W.QLabel(t)
        f = self.f

        def grid():
            g = W.QGridLayout()
            g.setHorizontalSpacing(6)
            g.setVerticalSpacing(5)
            g.setColumnMinimumWidth(0, 112)
            return g

        # 모든 행을 '라벨 | 입력 | 라벨 | 입력' 최대 4칸으로 맞춰 가로 폭을 줄였다(약 360 px).
        # --- Current group ---
        outer.addWidget(_section('Current group'))
        g = grid()
        g.addWidget(lab('File'), 0, 0)
        f['file'] = W.QLineEdit()
        f['file'].setReadOnly(True)
        f['file'].setMinimumWidth(40)
        g.addWidget(f['file'], 0, 1, 1, 4)
        g.addWidget(lab('Element'), 1, 0)
        f['element'] = E(56)
        g.addWidget(f['element'], 1, 1)
        g.addWidget(lab('Edge'), 1, 2)
        f['edge'] = W.QComboBox()
        f['edge'].addItems(['K', 'L1', 'L2', 'L3'])
        g.addWidget(f['edge'], 1, 3, 1, 2)
        g.addWidget(lab('Energy shift'), 2, 0)
        f['eshift'] = E(56, '0')
        g.addWidget(f['eshift'], 2, 1)
        f['freeze'] = W.QCheckBox('Freeze')
        g.addWidget(f['freeze'], 2, 3, 1, 2)
        f['mode'] = W.QComboBox(self)                    # 화면에는 표시하지 않는다(내부 상태용) — 열 지정은 목록 우클릭 'Columns…'
        f['mode'].addItems(['transmission', 'fluorescence', 'fluorescence_me4', 'reference', 'mu', 'custom'])
        f['mode'].hide()
        self._attach(outer, g)

        outer = cols[min(1, ncols - 1)]                  # 2열(ncols>=2 일 때): Normalization and background removal
        # --- Normalization and background removal ---
        outer.addWidget(_section('Normalization and background removal'))
        g = grid()
        g.addWidget(lab('E0'), 0, 0)
        f['e0'] = E(72)
        g.addWidget(f['e0'], 0, 1)
        g.addWidget(lab('Edge step'), 0, 2)
        f['step'] = E(64)
        g.addWidget(f['step'], 0, 3)
        f['fixstep'] = W.QCheckBox('fix')
        g.addWidget(f['fixstep'], 0, 4)
        g.addWidget(lab('E0 detection'), 1, 0)
        f['e0_mode'] = W.QComboBox()
        for code, text in E0_MODES:
            f['e0_mode'].addItem(text, code)
        f['e0_mode'].addItem('Manual (typed / picked)', 'manual')
        f['e0_mode'].setToolTip(tx('E0 를 자동으로 찾는 방법. E0 칸에 직접 입력하거나 그래프에서 지정하면 Manual 이 됩니다.'))
        g.addWidget(f['e0_mode'], 1, 1, 1, 4)
        g.addWidget(lab('Normalization order'), 2, 0)
        f['nnorm'] = {}
        row = W.QHBoxLayout()
        bgrp = W.QButtonGroup(self)
        for n in (1, 2, 3):
            rb = W.QRadioButton(str(n))
            bgrp.addButton(rb)
            f['nnorm'][n] = rb
            row.addWidget(rb)
        f['nnorm'][3].setChecked(True)
        row.addStretch(1)
        g.addLayout(row, 2, 1, 1, 4)
        g.addWidget(lab('Pre-edge range'), 3, 0)
        f['pre1'], f['pre2'] = E(), E()
        g.addWidget(f['pre1'], 3, 1)
        g.addWidget(lab('to'), 3, 2, QtCore.Qt.AlignCenter)
        g.addWidget(f['pre2'], 3, 3)
        g.addWidget(lab('Normalization range'), 4, 0)
        f['norm1'], f['norm2'] = E(), E()
        g.addWidget(f['norm1'], 4, 1)
        g.addWidget(lab('to'), 4, 2, QtCore.Qt.AlignCenter)
        g.addWidget(f['norm2'], 4, 3)
        f['flatten'] = W.QCheckBox('Flatten normalized data')
        f['flatten'].setChecked(True)
        g.addWidget(f['flatten'], 5, 0, 1, 5)
        g.addWidget(lab('Rbkg'), 6, 0)
        f['rbkg'] = E()
        g.addWidget(f['rbkg'], 6, 1)
        g.addWidget(lab('k-weight'), 6, 2)
        f['bkg_kw'] = E(44)
        g.addWidget(f['bkg_kw'], 6, 3)
        g.addWidget(lab('Spline range in k'), 7, 0)
        f['bkg_kmin'], f['bkg_kmax'] = E(), E()
        g.addWidget(f['bkg_kmin'], 7, 1)
        g.addWidget(lab('to'), 7, 2, QtCore.Qt.AlignCenter)
        g.addWidget(f['bkg_kmax'], 7, 3)
        g.addWidget(lab('Clamp low'), 8, 0)
        f['clamp_lo'] = W.QComboBox()
        f['clamp_lo'].addItems(['none', 'slight', 'weak', 'medium', 'strong', 'rigid'])
        g.addWidget(f['clamp_lo'], 8, 1)
        g.addWidget(lab('high'), 8, 2, QtCore.Qt.AlignCenter)
        f['clamp_hi'] = W.QComboBox()
        f['clamp_hi'].addItems(['none', 'slight', 'weak', 'medium', 'strong', 'rigid'])
        g.addWidget(f['clamp_hi'], 8, 3, 1, 2)
        self._attach(outer, g)

        outer = cols[min(2, ncols - 1)]                  # 3열(ncols>=3 일 때): Forward FT + Backward FT
        # --- Forward FT ---
        outer.addWidget(_section('Forward Fourier transform'))
        g = grid()
        g.addWidget(lab('k-range'), 0, 0)
        f['kmin'], f['kmax'] = E(), E()
        g.addWidget(f['kmin'], 0, 1)
        g.addWidget(lab('to'), 0, 2, QtCore.Qt.AlignCenter)
        g.addWidget(f['kmax'], 0, 3)
        g.addWidget(lab('dk'), 1, 0)
        f['dk'] = E()
        g.addWidget(f['dk'], 1, 1)
        g.addWidget(lab('window'), 1, 2)
        f['window'] = W.QComboBox()
        f['window'].addItems(['hanning', 'kaiser', 'welch', 'parzen', 'sine', 'gaussian'])
        g.addWidget(f['window'], 1, 3, 1, 2)
        g.addWidget(lab('arbitrary k-weight'), 2, 0)
        f['kweight'] = E()
        g.addWidget(f['kweight'], 2, 1)
        f['phcorr'] = W.QCheckBox('phase correction')
        g.addWidget(f['phcorr'], 2, 3, 1, 2)
        self._attach(outer, g)

        # --- Backward FT ---
        outer.addWidget(_section('Backward Fourier transform'))
        g = grid()
        g.addWidget(lab('R-range'), 0, 0)
        f['rmin'], f['rmax'] = E(), E()
        g.addWidget(f['rmin'], 0, 1)
        g.addWidget(lab('to'), 0, 2, QtCore.Qt.AlignCenter)
        g.addWidget(f['rmax'], 0, 3)
        g.addWidget(lab('dR'), 1, 0)
        f['dr'] = E()
        g.addWidget(f['dr'], 1, 1)
        g.addWidget(lab('window'), 1, 2)
        f['rwindow'] = W.QComboBox()
        f['rwindow'].addItems(['hanning', 'kaiser', 'welch', 'parzen', 'sine', 'gaussian'])
        g.addWidget(f['rwindow'], 1, 3, 1, 2)
        self._attach(outer, g)

        outer = cols[0]
        # Plot multiplier / y offset: 화면에서는 제거(기본 1·0 유지) — 내부 값으로만 남겨 둔다
        f['mult'], f['yoff'] = E(56, '1'), E(56, '0')
        for k in ('mult', 'yoff'):
            f[k].setParent(self)
            f[k].hide()
        for k in self.NUM_KEYS:
            if k not in ('eshift', 'mult', 'yoff') and isinstance(f.get(k), W.QLineEdit):
                f[k].setPlaceholderText('auto')
        for c in cols:
            c.addStretch(1)
        self._wire()

    @staticmethod
    def _attach(outer, g):
        body = W.QWidget()
        g.setContentsMargins(2, 2, 2, 8)
        body.setLayout(g)
        outer.addWidget(body)
        _SECTIONS[-1].attach(body)

    def _wire(self):
        """위젯 변경 → edited(key). 값 표시 중(_busy)에는 보내지 않는다."""
        f = self.f
        emit = lambda key: (lambda *_: None if self._busy else self.edited.emit(key))
        for k in self.NUM_KEYS:
            f[k].editingFinished.connect(emit(k))
        for k in self.COMBO_KEYS:
            f[k].currentIndexChanged.connect(emit(k))
        for k in self.CHECK_KEYS:
            f[k].toggled.connect(emit(k))
        for n, rb in f['nnorm'].items():
            rb.toggled.connect(lambda on, n=n: on and not self._busy and self.edited.emit('nnorm'))

    def set_frozen(self, frozen):
        """Freeze: 파라미터 입력 위젯을 잠근다(Freeze 체크 자체는 남긴다)."""
        for k, w in self.f.items():
            if k == 'freeze' or k == 'file':
                continue
            if isinstance(w, dict):
                for rb in w.values():
                    rb.setEnabled(not frozen)
            else:
                w.setEnabled(not frozen)

    # 표시 -------------------------------------------------------------
    @staticmethod
    def _fmt(v, nd=3):
        if v is None:
            return ''
        return ('%.*f' % (nd, v)).rstrip('0').rstrip('.') if isinstance(v, (float, np.floating)) else str(v)

    def show_group(self, grp):
        self._busy = True
        try:
            self._show_group(grp)
        finally:
            self._busy = False

    def _show_group(self, grp):
        f = self.f
        if grp is None:
            for k, w in f.items():
                if isinstance(w, W.QLineEdit):
                    w.clear()
            f['freeze'].setChecked(False)
            self.set_frozen(False)
            return
        r, p = grp.result, grp.params
        f['file'].setText(grp.filename)
        f['mode'].setCurrentText(grp.mode)
        f['element'].setText(grp.element)
        if grp.edge:
            f['edge'].setCurrentText(grp.edge)
        f['eshift'].setText(self._fmt(grp.eshift, 3) or '0')
        f['mult'].setText(self._fmt(grp.mult, 4) or '1')
        f['yoff'].setText(self._fmt(grp.yoff, 4) or '0')
        f['freeze'].setChecked(grp.frozen)
        f['fixstep'].setChecked(p is not None and p.step is not None)
        self.set_frozen(grp.frozen)
        if r is None:
            return
        f['e0'].setText(self._fmt(r.e0, 2))
        f['e0_mode'].setCurrentIndex(f['e0_mode'].findData('manual' if p.e0 is not None else p.e0_mode))
        f['nnorm'][int(getattr(r, 'nnorm', p.nnorm))].setChecked(True)
        f['pre1'].setText(self._fmt(r.pre_edge_details.pre1, 1))
        f['pre2'].setText(self._fmt(r.pre_edge_details.pre2, 1))
        f['norm1'].setText(self._fmt(r.pre_edge_details.norm1, 1))
        f['norm2'].setText(self._fmt(r.pre_edge_details.norm2, 1))
        f['step'].setText(self._fmt(r.edge_step, 4))
        f['flatten'].setChecked(p.flatten)
        f['rbkg'].setText(self._fmt(p.rbkg))
        f['bkg_kw'].setText(self._fmt(p.bkg_kw))
        f['bkg_kmin'].setText(self._fmt(p.bkg_kmin))
        f['bkg_kmax'].setText(self._fmt(p.bkg_kmax if p.bkg_kmax is not None else float(r.k.max())))
        f['clamp_lo'].setCurrentText(p.clamp_lo)
        f['clamp_hi'].setCurrentText(p.clamp_hi)
        f['kmin'].setText(self._fmt(p.kmin))
        f['kmax'].setText(self._fmt(getattr(grp, 'kmax_used', p.kmax)))
        f['dk'].setText(self._fmt(p.dk))
        f['window'].setCurrentText(p.window)
        f['kweight'].setText(self._fmt(p.kweight))
        f['rmin'].setText(self._fmt(p.rmin))
        f['rmax'].setText(self._fmt(p.rmax))
        f['dr'].setText(self._fmt(p.dr))
        f['rwindow'].setCurrentText(p.rwindow)
