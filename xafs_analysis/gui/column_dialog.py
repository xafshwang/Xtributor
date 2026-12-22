# -*- coding: utf-8 -*-
"""Athena 의 "Column selection" 에 해당하는 대화상자 — 파일을 열 때 에너지·분자·분모 열을 확인·수정한다.

BL8C 형식에서는 Mode 만으로 충분하지만 다른 시설의 데이터는 열 구성이 제각각이므로, 열 조합을 직접 지정하게 한다.
초기값은 이름·헤더 규칙과 데이터 기반 자동 추론(core.columns.infer_specs)의 제안이다 — 제안은 확정이 아니다.
"""
import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtGui, QtWidgets as W

from ..core.columns import ColumnSpec, compute, compute_with_info, is_confident
from . import theme
from ..i18n import tx

TEXT_LINES = 300
# Preprocess·Rebin 설정 필드(제안을 적용해도 사용자가 켠 처리는 유지한다)
PROC_FIELDS = ('skip_first', 'skip_last', 'trunc', 'trunc_min', 'trunc_max', 'despike', 'despike_sigma', 'rebin',
               'rebin_e0', 'rebin_pre1', 'rebin_pre2', 'rebin_pre_step', 'rebin_xanes_step', 'rebin_exafs1',
               'rebin_exafs2', 'rebin_kstep', 'rebin_method')


class ColumnDialog(W.QDialog):
    def __init__(self, parent, table, suggestions, text='', n_remaining=0, initial=None):
        super().__init__(parent)
        self.setWindowTitle('Column selection — %s' % table.name)
        self.table = table
        self.names = [str(c) for c in table.columns]
        self.suggestions = suggestions
        self.n = len(self.names)
        self._busy = False

        root = W.QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        split = W.QSplitter(QtCore.Qt.Horizontal)                # 오른쪽 파일 미리보기가 더 넓은 몫을 차지한다
        split.setChildrenCollapsible(False)
        root.addWidget(split)
        left_w = W.QWidget()
        left = W.QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(6)
        split.addWidget(left_w)

        # --- 제안 ---------------------------------------------------------
        sl = W.QVBoxLayout()
        sl.setSpacing(2)
        sl.addWidget(W.QLabel(tx('<b>Suggestion</b> <span style="color:#777">(자동 추론 — 제안일 뿐 확정이 아닙니다)</span>')))
        self.sug_combo = W.QComboBox()
        self.sug_combo.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)   # 긴 제안 문구가 왼쪽 폭을 키우지 않게
        self.sug_combo.setMinimumContentsLength(28)
        for sc, sp, why in suggestions:
            self.sug_combo.addItem('%s   [%s]' % (sp.expression(self.names), why[:90]))
        self.sug_combo.activated.connect(self._apply_suggestion)
        sl.addWidget(self.sug_combo)
        self.conf = W.QLabel()
        self.conf.setWordWrap(True)
        if not suggestions:
            self.conf.setText(tx('자동으로 제안할 조합을 찾지 못했습니다. 열을 직접 선택하세요.'))
            self.conf.setStyleSheet('color:#d03a3a')
        elif suggestions[0][0] >= 99 or is_confident(suggestions):
            self.conf.setText(tx('제안이 일관됩니다. 그래도 아래 미리보기로 확인하세요.'))
            self.conf.setStyleSheet('color:#2e9e4f')
        else:
            self.conf.setText(tx('후보 점수가 비슷해 자동으로 확정하기 어렵습니다. 미리보기를 보고 직접 확인하세요.'))
            self.conf.setStyleSheet('color:#e08a00')
        sl.addWidget(self.conf)
        left.addLayout(sl)

        # --- 열 격자: Energy(라디오) / Numerator·Denominator(체크) --------------
        self.energy_group = W.QButtonGroup(self)
        self.energy_btn, self.num, self.den = [], [], []
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(6)
        for r, t in ((2, 'Energy'), (3, 'Numerator'), (4, 'Denominator')):
            grid.addWidget(W.QLabel(t), r, 0)
        for i, nm in enumerate(self.names):
            num_lab = W.QLabel('<b>%d</b>' % (i + 1))
            num_lab.setAlignment(QtCore.Qt.AlignCenter)
            name_lab = W.QLabel(nm if len(nm) <= 8 else nm[:7] + '…')
            name_lab.setToolTip(nm)
            name_lab.setStyleSheet('font-size:10px;color:#555')
            name_lab.setAlignment(QtCore.Qt.AlignCenter)
            grid.addWidget(num_lab, 0, i + 1)
            grid.addWidget(name_lab, 1, i + 1)
            rb = W.QRadioButton()
            self.energy_group.addButton(rb, i)
            cn, cd = W.QCheckBox(), W.QCheckBox()
            for w in (rb, cn, cd):
                w.setToolTip('%d: %s' % (i + 1, nm))
            grid.addWidget(rb, 2, i + 1, QtCore.Qt.AlignCenter)
            grid.addWidget(cn, 3, i + 1, QtCore.Qt.AlignCenter)
            grid.addWidget(cd, 4, i + 1, QtCore.Qt.AlignCenter)
            self.energy_btn.append(rb)
            self.num.append(cn)
            self.den.append(cd)
            rb.toggled.connect(self._update)
            cn.toggled.connect(self._update)
            cd.toggled.connect(self._update)
        holder = W.QWidget()
        holder.setLayout(grid)
        scroll = W.QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(128)
        scroll.setFrameShape(W.QFrame.NoFrame)
        scroll.setMinimumWidth(min(560, 90 + 38 * self.n))
        left.addWidget(scroll)

        # --- 옵션 ---------------------------------------------------------
        opt = W.QHBoxLayout()
        self.cb_ln = W.QCheckBox('Natural log')
        self.cb_inv = W.QCheckBox('Invert')
        opt.addWidget(self.cb_ln)
        opt.addWidget(self.cb_inv)
        opt.addWidget(W.QLabel('× constant'))
        self.ed_const = W.QLineEdit('1')
        self.ed_const.setFixedWidth(60)
        opt.addWidget(self.ed_const)
        opt.addStretch(1)
        b = W.QPushButton('Clear num')
        b.clicked.connect(lambda: self._clear(self.num))
        opt.addWidget(b)
        b = W.QPushButton('Clear den')
        b.clicked.connect(lambda: self._clear(self.den))
        opt.addWidget(b)
        left.addLayout(opt)
        opt2 = W.QHBoxLayout()
        opt2.addWidget(W.QLabel('Data type'))
        self.cmb_type = W.QComboBox()
        self.cmb_type.addItems(['μ(E)', 'Normalized μ(E)'])
        opt2.addWidget(self.cmb_type)
        opt2.addWidget(W.QLabel('Energy units'))
        self.cmb_units = W.QComboBox()
        self.cmb_units.addItems(['eV', 'keV'])
        opt2.addWidget(self.cmb_units)
        opt2.addStretch(1)
        left.addLayout(opt2)
        for w in (self.cb_ln, self.cb_inv):
            w.toggled.connect(self._update)
        self.ed_const.textChanged.connect(self._update)
        self.cmb_type.currentIndexChanged.connect(self._update)
        self.cmb_units.currentIndexChanged.connect(self._update)

        self.expr = W.QLabel()
        self.expr.setWordWrap(True)
        self.expr.setObjectName('codebox')
        left.addWidget(W.QLabel('μ(E) ='))
        left.addWidget(self.expr)
        self.err = W.QLabel()
        self.err.setWordWrap(True)
        self.err.setStyleSheet('color:#d03a3a')
        left.addWidget(self.err)

        # --- 미리보기 -----------------------------------------------------
        t = theme.current()
        self.pw = pg.PlotWidget(background=t['plot_bg'])
        for ax in ('left', 'bottom'):
            self.pw.getAxis(ax).setPen(t['plot_fg'])
            self.pw.getAxis(ax).setTextPen(t['plot_fg'])
        self.pw.setMinimumHeight(150)
        self.pw.showGrid(x=True, y=True, alpha=0.25)

        # --- 탭: Reference -------------------------------------------------
        tabs = W.QTabWidget()
        ref = W.QWidget()
        rl = W.QVBoxLayout(ref)
        self.cb_ref = W.QCheckBox(tx('Import reference channel (별도 그룹으로 추가)'))
        rl.addWidget(self.cb_ref)
        rg = W.QGridLayout()
        rg.addWidget(W.QLabel('Numerator'), 0, 0)
        rg.addWidget(W.QLabel('Denominator'), 1, 0)
        rg.setVerticalSpacing(2)
        self.rnum, self.rden = [], []
        for i in range(self.n):
            a, d = W.QCheckBox(), W.QCheckBox()
            a.setToolTip('%d: %s' % (i + 1, self.names[i]))
            d.setToolTip(a.toolTip())
            rg.addWidget(a, 0, i + 1, QtCore.Qt.AlignCenter)
            rg.addWidget(d, 1, i + 1, QtCore.Qt.AlignCenter)
            self.rnum.append(a)
            self.rden.append(d)
            a.toggled.connect(self._update)
            d.toggled.connect(self._update)
        rl.addLayout(rg)
        self.cb_rln = W.QCheckBox('Natural log')
        self.cb_rln.setChecked(True)
        rl.addWidget(self.cb_rln)
        rl.addStretch(1)
        self.cb_ref.toggled.connect(self._update)
        self.cb_rln.toggled.connect(self._update)

        def edit(w=64, text=''):
            e = W.QLineEdit(text)
            e.setFixedWidth(w)
            e.textChanged.connect(self._update)
            return e

        # --- Preprocess ---------------------------------------------------------
        pre = W.QWidget()
        pg_ = W.QGridLayout(pre)
        pg_.setHorizontalSpacing(8)
        pg_.addWidget(W.QLabel('Remove first'), 0, 0)
        self.sp_skip1 = W.QSpinBox()
        self.sp_skip1.setRange(0, 100000)
        self.sp_skip1.valueChanged.connect(self._update)
        pg_.addWidget(self.sp_skip1, 0, 1)
        pg_.addWidget(W.QLabel('points      last'), 0, 2)
        self.sp_skip2 = W.QSpinBox()
        self.sp_skip2.setRange(0, 100000)
        self.sp_skip2.valueChanged.connect(self._update)
        pg_.addWidget(self.sp_skip2, 0, 3)
        pg_.addWidget(W.QLabel('points'), 0, 4)
        self.cb_trunc = W.QCheckBox('Truncate to energy range')
        self.cb_trunc.toggled.connect(self._update)
        pg_.addWidget(self.cb_trunc, 1, 0, 1, 2)
        self.ed_tmin, self.ed_tmax = edit(), edit()
        pg_.addWidget(W.QLabel('from'), 1, 2)
        pg_.addWidget(self.ed_tmin, 1, 3)
        lb = W.QLabel('to (eV)')
        lb.setToolTip(tx('절대 에너지(eV). 비우면 제한 없음'))
        pg_.addWidget(lb, 1, 4)
        pg_.addWidget(self.ed_tmax, 1, 5)
        self.cb_despike = W.QCheckBox('Remove spikes (deglitch)')
        self.cb_despike.setToolTip(tx('중앙값 필터 잔차가 σ × MAD 를 넘는 점을 제거합니다. '
                                   '분해능이 높은 XANES 의 실제 뾰족한 피처도 지울 수 있으니 미리보기로 확인하세요.'))
        self.cb_despike.toggled.connect(self._update)
        pg_.addWidget(self.cb_despike, 2, 0, 1, 2)
        self.ed_sigma = edit(48, '6')
        pg_.addWidget(W.QLabel('threshold (σ)'), 2, 2)
        pg_.addWidget(self.ed_sigma, 2, 3)
        self.lbl_proc_pre = W.QLabel('')
        self.lbl_proc_pre.setObjectName('muted')
        self.lbl_proc_pre.setWordWrap(True)
        pg_.addWidget(self.lbl_proc_pre, 3, 0, 1, 6)
        pg_.setColumnStretch(5, 1)
        pg_.setRowStretch(4, 1)
        tabs.addTab(pre, 'Preprocess')

        # --- Rebin ---------------------------------------------------------------
        rb = W.QWidget()
        rg = W.QGridLayout(rb)
        rg.setHorizontalSpacing(8)
        self.cb_rebin = W.QCheckBox('Rebin onto a standard 3-region grid (pre-edge · XANES · EXAFS in k)')
        self.cb_rebin.toggled.connect(self._update)
        rg.addWidget(self.cb_rebin, 0, 0, 1, 6)
        rg.addWidget(W.QLabel('E0 (eV)'), 1, 0)
        self.ed_rb_e0 = edit(72)
        self.ed_rb_e0.setPlaceholderText('auto')
        rg.addWidget(self.ed_rb_e0, 1, 1)
        rg.addWidget(W.QLabel('Pre-edge: from'), 2, 0)
        self.ed_rb_pre1, self.ed_rb_pre2, self.ed_rb_pre_step = edit(60, '-200'), edit(60, '-30'), edit(60, '10')
        rg.addWidget(self.ed_rb_pre1, 2, 1)
        rg.addWidget(W.QLabel('to'), 2, 2)
        rg.addWidget(self.ed_rb_pre2, 2, 3)
        rg.addWidget(W.QLabel('step (eV)'), 2, 4)
        rg.addWidget(self.ed_rb_pre_step, 2, 5)
        rg.addWidget(W.QLabel('XANES: to'), 3, 0)
        self.ed_rb_exafs1, self.ed_rb_xanes_step = edit(60, '50'), edit(60, '0.5')
        rg.addWidget(self.ed_rb_exafs1, 3, 1)
        rg.addWidget(W.QLabel('step (eV)'), 3, 4)
        rg.addWidget(self.ed_rb_xanes_step, 3, 5)
        rg.addWidget(W.QLabel('EXAFS: to'), 4, 0)
        self.ed_rb_exafs2, self.ed_rb_kstep = edit(60), edit(60, '0.05')
        self.ed_rb_exafs2.setPlaceholderText('end')
        rg.addWidget(self.ed_rb_exafs2, 4, 1)
        rg.addWidget(W.QLabel('k step (Å⁻¹)'), 4, 4)
        rg.addWidget(self.ed_rb_kstep, 4, 5)
        rg.addWidget(W.QLabel('Method'), 5, 0)
        self.cmb_rb_method = W.QComboBox()
        self.cmb_rb_method.addItems(['boxcar', 'centroid', 'spline'])
        self.cmb_rb_method.currentIndexChanged.connect(self._update)
        rg.addWidget(self.cmb_rb_method, 5, 1, 1, 2)
        hint = W.QLabel(tx('구간 경계는 E0 기준 eV 입니다. EXAFS 구간은 k 공간에서 일정한 간격으로 나눕니다.'))
        hint.setObjectName('muted')
        hint.setWordWrap(True)
        rg.addWidget(hint, 6, 0, 1, 6)
        self.lbl_proc_rb = W.QLabel('')
        self.lbl_proc_rb.setObjectName('muted')
        self.lbl_proc_rb.setWordWrap(True)
        rg.addWidget(self.lbl_proc_rb, 7, 0, 1, 6)
        rg.setColumnStretch(5, 1)
        rg.setRowStretch(8, 1)
        tabs.addTab(rb, 'Rebin')

        self._proc_error = ''
        tabs.insertTab(0, ref, 'Reference')          # 가장 먼저 보이는 탭
        tabs.setCurrentIndex(0)
        self.tabs = tabs
        left.addWidget(tabs)

        self.cb_rest = None
        if n_remaining > 0:
            self.cb_rest = W.QCheckBox(tx('같은 열 구성의 나머지 파일(%d개)에도 적용') % n_remaining)
            self.cb_rest.setChecked(True)
            left.addWidget(self.cb_rest)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok_btn = bb.button(W.QDialogButtonBox.Ok)
        left.addWidget(bb)

        # --- 오른쪽: 원본 텍스트 --------------------------------------------
        right_w = W.QWidget()
        right = W.QVBoxLayout(right_w)
        right.setContentsMargins(6, 0, 0, 0)
        split.addWidget(right_w)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 6)
        right.addWidget(self.pw, 1)                                    # 미리보기 plot: 오른쪽 위(파일 미리보기와 1:1)
        right.addWidget(W.QLabel(tx('<b>File preview</b> (처음 %d줄)') % TEXT_LINES))
        self.txt = W.QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        f.setPointSize(9)
        self.txt.setFont(f)
        self.txt.setPlainText('\n'.join(text.splitlines()[:TEXT_LINES]))
        self.txt.setMinimumWidth(420)
        right.addWidget(self.txt, 1)
        self.resize(1480, 880)
        split.setSizes([590, 890])

        first = initial or (suggestions[0][1] if suggestions else None)
        self.set_spec(first if first is not None else ColumnSpec(energy=0))

    # ------------------------------------------------------------------
    def _clear(self, boxes):
        for b in boxes:
            b.setChecked(False)

    def _apply_suggestion(self, idx):
        if 0 <= idx < len(self.suggestions):
            keep = self.spec()
            sp = self.suggestions[idx][1].copy()
            sp.use_ref, sp.ref_numer, sp.ref_denom, sp.ref_ln = keep.use_ref, keep.ref_numer, keep.ref_denom, keep.ref_ln
            for k in PROC_FIELDS:
                setattr(sp, k, getattr(keep, k))
            self.set_spec(sp)

    def set_spec(self, sp):
        """ColumnSpec → 위젯."""
        self._busy = True
        try:
            if 0 <= sp.energy < self.n:
                self.energy_btn[sp.energy].setChecked(True)
            for i in range(self.n):
                self.num[i].setChecked(i in sp.numer)
                self.den[i].setChecked(i in sp.denom)
                self.rnum[i].setChecked(i in sp.ref_numer)
                self.rden[i].setChecked(i in sp.ref_denom)
            self.cb_ln.setChecked(sp.ln)
            self.cb_inv.setChecked(sp.invert)
            self.ed_const.setText('%g' % sp.const)
            self.cmb_type.setCurrentIndex(1 if sp.dtype == 'norm' else 0)
            self.cmb_units.setCurrentText(sp.units)
            self.cb_ref.setChecked(sp.use_ref)
            self.cb_rln.setChecked(sp.ref_ln)
            self.sp_skip1.setValue(int(sp.skip_first))
            self.sp_skip2.setValue(int(sp.skip_last))
            self.cb_trunc.setChecked(sp.trunc)
            fmt = lambda v: '' if v is None else '%g' % v
            self.ed_tmin.setText(fmt(sp.trunc_min))
            self.ed_tmax.setText(fmt(sp.trunc_max))
            self.cb_despike.setChecked(sp.despike)
            self.ed_sigma.setText('%g' % sp.despike_sigma)
            self.cb_rebin.setChecked(sp.rebin)
            self.ed_rb_e0.setText(fmt(sp.rebin_e0))
            self.ed_rb_pre1.setText('%g' % sp.rebin_pre1)
            self.ed_rb_pre2.setText('%g' % sp.rebin_pre2)
            self.ed_rb_pre_step.setText('%g' % sp.rebin_pre_step)
            self.ed_rb_xanes_step.setText('%g' % sp.rebin_xanes_step)
            self.ed_rb_exafs1.setText('%g' % sp.rebin_exafs1)
            self.ed_rb_exafs2.setText(fmt(sp.rebin_exafs2))
            self.ed_rb_kstep.setText('%g' % sp.rebin_kstep)
            self.cmb_rb_method.setCurrentText(sp.rebin_method)
        finally:
            self._busy = False
        self._update()

    def spec(self):
        """위젯 → ColumnSpec."""
        try:
            const = float(self.ed_const.text())
        except ValueError:
            const = float('nan')
        sp = ColumnSpec(
            energy=max(0, self.energy_group.checkedId()),
            numer=[i for i, b in enumerate(self.num) if b.isChecked()],
            denom=[i for i, b in enumerate(self.den) if b.isChecked()],
            ln=self.cb_ln.isChecked(), invert=self.cb_inv.isChecked(), const=const,
            units=self.cmb_units.currentText(), dtype='norm' if self.cmb_type.currentIndex() == 1 else 'mu',
            use_ref=self.cb_ref.isChecked(),
            ref_numer=[i for i, b in enumerate(self.rnum) if b.isChecked()],
            ref_denom=[i for i, b in enumerate(self.rden) if b.isChecked()],
            ref_ln=self.cb_rln.isChecked())
        self._proc_error = self._read_processing(sp)
        return sp

    def _read_processing(self, sp):
        """Preprocess·Rebin 위젯 → sp 의 처리 필드. 숫자가 아닌 입력이 있으면 오류 문구를 돌려준다(없으면 '')."""
        def num(edit, label, blank_ok):
            t = edit.text().strip()
            if not t:
                if blank_ok:
                    return None
                raise ValueError(tx('%s 값을 입력하세요.') % label)
            try:
                return float(t)
            except ValueError:
                raise ValueError(tx('%s 가 숫자가 아닙니다.') % label)
        try:
            sp.skip_first, sp.skip_last = int(self.sp_skip1.value()), int(self.sp_skip2.value())
            sp.trunc = self.cb_trunc.isChecked()
            sp.trunc_min, sp.trunc_max = num(self.ed_tmin, 'Truncate from', True), num(self.ed_tmax, 'Truncate to', True)
            sp.despike = self.cb_despike.isChecked()
            sp.despike_sigma = num(self.ed_sigma, 'Spike threshold', False)
            sp.rebin = self.cb_rebin.isChecked()
            sp.rebin_e0 = num(self.ed_rb_e0, 'Rebin E0', True)
            sp.rebin_pre1 = num(self.ed_rb_pre1, 'Pre-edge from', False)
            sp.rebin_pre2 = num(self.ed_rb_pre2, 'Pre-edge to', False)
            sp.rebin_pre_step = num(self.ed_rb_pre_step, 'Pre-edge step', False)
            sp.rebin_xanes_step = num(self.ed_rb_xanes_step, 'XANES step', False)
            sp.rebin_exafs1 = num(self.ed_rb_exafs1, 'XANES to', False)
            sp.rebin_exafs2 = num(self.ed_rb_exafs2, 'EXAFS to', True)
            sp.rebin_kstep = num(self.ed_rb_kstep, 'k step', False)
            sp.rebin_method = self.cmb_rb_method.currentText()
            for v, nm in ((sp.rebin_pre_step, 'Pre-edge step'), (sp.rebin_xanes_step, 'XANES step'), (sp.rebin_kstep, 'k step'),
                          (sp.despike_sigma, 'Spike threshold')):
                if v <= 0:
                    raise ValueError(tx('%s 는 0보다 커야 합니다.') % nm)
            if sp.rebin and sp.rebin_pre2 <= sp.rebin_pre1:
                raise ValueError(tx('Pre-edge 의 끝은 시작보다 커야 합니다.'))
            if sp.rebin and sp.rebin_exafs1 <= sp.rebin_pre2:
                raise ValueError(tx('XANES 의 끝은 Pre-edge 의 끝보다 커야 합니다.'))
        except ValueError as ex:
            return str(ex)
        return ''

    @property
    def apply_to_rest(self):
        return bool(self.cb_rest and self.cb_rest.isChecked())

    def _update(self, *_):
        if self._busy:
            return
        sp = self.spec()
        self.expr.setText(sp.expression(self.names))
        err = ''
        self.pw.clear()
        if self._proc_error:
            err = self._proc_error
        elif sp.const != sp.const:
            err = tx('Multiplicative constant 가 숫자가 아닙니다.')
        else:
            try:
                e, mu, info = compute_with_info(sp, self.table.data)
                if sp.has_processing():                      # 처리 전 신호를 회색 점선으로 함께 보여 준다
                    e0_, mu0_, _ = compute_with_info(sp, self.table.data, apply_processing=False)
                    self.pw.plot(e0_, mu0_, pen=pg.mkPen('#9aa0aa', width=1, style=QtCore.Qt.DashLine))
                small = len(e) < 700
                self.pw.plot(e, mu, pen=pg.mkPen('#d62728', width=1.5),
                             **(dict(symbol='o', symbolSize=4, symbolBrush='#d62728', symbolPen=None) if small and sp.rebin else {}))
                parts = ['%d → %d points' % (info['n_in'], info['n_out'])]
                if info['skipped']:
                    parts.append(tx('앞/뒤 제거 %d') % info['skipped'])
                if info['truncated']:
                    parts.append(tx('범위 밖 %d') % info['truncated'])
                if info['spikes']:
                    parts.append(tx('스파이크 %d') % info['spikes'])
                if info['rebinned']:
                    parts.append('Rebin(E0 %.2f eV)' % info['e0'])
                msg = ' · '.join(parts) if sp.has_processing() else ''
                self.lbl_proc_pre.setText(msg)
                self.lbl_proc_rb.setText(msg)
                self.pw.setLabel('bottom', 'Energy (eV)')
                self.pw.setLabel('left', 'μ(E)')
            except ValueError as ex:
                err = str(ex)
            if sp.use_ref and not err:
                try:
                    from ..core.columns import compute_reference
                    e2, m2 = compute_reference(sp, self.table.data)
                    self.pw.plot(e2, m2, pen=pg.mkPen('#1f77b4', width=1, style=QtCore.Qt.DashLine))
                except ValueError as ex:
                    err = 'Reference: ' + str(ex)
        if err:
            self.lbl_proc_pre.setText('')
            self.lbl_proc_rb.setText('')
        self.err.setText(err)
        self.ok_btn.setEnabled(not err)
