# -*- coding: utf-8 -*-
"""Group ▸ Align / calibrate energy… — 기준시료의 E0 를 표준 에너지(또는 첫 줄의 기준)에 맞추도록 그룹들의 Energy shift 를 정하는 창."""
from qtpy import QtCore, QtWidgets as W

from ..core import align
from ..i18n import tx


class AlignDialog(W.QDialog):
    """rows: 대상 그룹들, all_groups: 기준시료로 고를 수 있는 모든 그룹. 확인하면 `shifts()` 가 {그룹: eshift} 를 돌려준다."""

    def __init__(self, rows, all_groups, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Align / calibrate energy')
        self.resize(760, 460)
        self.rows, self.all = list(rows), list(all_groups)
        lay = W.QVBoxLayout(self)
        note = W.QLabel(tx('기준시료(reference)의 E0 를 목표 에너지에 맞추도록 각 그룹의 Energy shift 를 정합니다. 시료와 같이 읽힌 기준시료(<이름>_ref)가 있으면 기본으로 그것을 씁니다.'))
        note.setWordWrap(True)
        note.setObjectName('muted')
        lay.addWidget(note)
        self.rb_cal = W.QRadioButton(tx('표준 에너지로 보정 (calibrate):'))
        self.rb_cal.setChecked(True)
        self.spin = W.QDoubleSpinBox()
        self.spin.setRange(1.0, 120000.0)
        self.spin.setDecimals(3)
        self.spin.setSuffix(' eV')
        self.lab_std = W.QLabel('')
        self.lab_std.setObjectName('muted')
        row = W.QHBoxLayout()
        row.addWidget(self.rb_cal)
        row.addWidget(self.spin)
        row.addWidget(self.lab_std, 1)
        lay.addLayout(row)
        self.rb_first = W.QRadioButton(tx("첫 줄 기준시료의 E0 에 맞춤 (align)"))
        lay.addWidget(self.rb_first)
        self.chk_ref = W.QCheckBox(tx('시료와 따로 있는 기준시료 그룹에도 같은 shift 적용'))
        self.chk_ref.setChecked(True)
        lay.addWidget(self.chk_ref)
        self.tab = W.QTableWidget(len(self.rows), 4)
        self.tab.setHorizontalHeaderLabels(['Group', 'Reference', tx('기준 E0 (eV)'), 'Shift (eV)'])
        self.tab.verticalHeader().setVisible(False)
        self.tab.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.tab.horizontalHeader().setStretchLastSection(True)
        self.tab.setColumnWidth(0, 220)
        self.tab.setColumnWidth(1, 200)
        self.tab.setColumnWidth(2, 120)
        self.combos = []
        for r, g in enumerate(self.rows):
            self.tab.setItem(r, 0, W.QTableWidgetItem(g.name))
            cmb = W.QComboBox()
            for h in self.all:
                cmb.addItem(h.name + (tx('  (자기 자신)') if h is g else ''), h)
            cmb.setCurrentIndex(self.all.index(align.default_reference(g, self.all)))
            cmb.currentIndexChanged.connect(self.refresh)
            self.tab.setCellWidget(r, 1, cmb)
            self.combos.append(cmb)
        lay.addWidget(self.tab, 1)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.ok_btn = bb.button(W.QDialogButtonBox.Ok)
        self.spin.valueChanged.connect(self.refresh)
        self.rb_cal.toggled.connect(self.refresh)
        self._init_standard()
        self.refresh()

    def _init_standard(self):
        """표준 에너지의 기본값: 첫 줄 기준시료의 원소·흡수단 표 값(없으면 그 기준시료의 측정 E0)."""
        ref = self.combos[0].currentData() if self.combos else None
        e, label = align.edge_energy(ref) if ref is not None else (None, '')
        if e is None and ref is not None:
            e = align.raw_e0(ref)
        self.spin.blockSignals(True)
        self.spin.setValue(float(e) if e else 7112.0)
        self.spin.blockSignals(False)
        self.lab_std.setText(tx('표 값: %s') % label if label else '')

    def pairs(self):
        return [(g, c.currentData()) for g, c in zip(self.rows, self.combos)]

    def target(self):
        if self.rb_cal.isChecked() or not self.rows:
            return float(self.spin.value())
        first = align.raw_e0(self.combos[0].currentData())
        return first if first is not None else float(self.spin.value())

    def shifts(self):
        """{그룹: 새 eshift} — 기준시료가 따로 있고 체크했으면 그 기준시료 그룹에도 같은 값을 준다."""
        out = align.compute_shifts(self.pairs(), self.target())
        if self.chk_ref.isChecked():
            for g, ref in self.pairs():
                if ref is not g and g in out and ref not in out:
                    out[ref] = out[g]
        return out

    def refresh(self, *_):
        sh = align.compute_shifts(self.pairs(), self.target())
        for r, (g, ref) in enumerate(self.pairs()):
            e0 = align.raw_e0(ref)
            for c, text in ((2, '—' if e0 is None else '%.3f' % e0), (3, '—' if g not in sh else '%+.3f' % sh[g])):
                it = W.QTableWidgetItem(text)
                it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.tab.setItem(r, c, it)
        self.ok_btn.setEnabled(bool(sh))
