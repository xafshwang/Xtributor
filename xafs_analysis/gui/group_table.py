# -*- coding: utf-8 -*-
"""Data groups 표(이름·AI 판정·원소/흡수단·E0·step·모드·점 수·파일). QListWidget 과 같은 호출을 받는다."""
from qtpy import QtCore, QtGui, QtWidgets as W
from . import theme
from .quality_panel import CATEGORY, badge_icon, category_of, tooltip
from ..i18n import tx


class _RowItem:
    """표의 한 행을 QListWidgetItem 처럼 다루는 프록시(아이콘·툴팁·텍스트·선택) — 기존 호출부와의 호환용."""

    def __init__(self, table, row):
        self.t, self.r = table, row

    def row(self):
        return self.r

    def _cells(self):
        return [W.QTableWidget.item(self.t, self.r, c) for c in (0, 1)]

    def text(self):
        return self._cells()[0].text()

    def setIcon(self, icon):
        self._cells()[0].setIcon(icon)

    def icon(self):
        return self._cells()[0].icon()

    def setToolTip(self, tip):
        for c in self._cells():
            c.setToolTip(tip)

    def toolTip(self):
        return self._cells()[0].toolTip()

    def setSelected(self, on=True):
        idx = self.t.model().index(self.r, 0)
        flag = QtCore.QItemSelectionModel.Select if on else QtCore.QItemSelectionModel.Deselect
        self.t.selectionModel().select(idx, flag | QtCore.QItemSelectionModel.Rows)


class GroupTable(W.QTableWidget):
    """Data groups — 모든 파일을 한눈에 보는 표(이름·AI 판정·원소/흡수단·E0·edge step·모드·점 수·파일).

    QListWidget 과 같은 호출(currentRow/setCurrentRow/item/row/selectedItems/takeItem/count)을 받아 기존 코드가 그대로 동작한다.
    """
    currentRowChanged = QtCore.Signal(int)
    checksChanged = QtCore.Signal()                       # 체크 표시가 바뀜
    renamed = QtCore.Signal(int, str)                     # 이름 칸을 더블클릭해 고침(행, 새 이름)
    COLS = ('Name', 'AI check', 'Edge', 'E0 (eV)', 'Step', 'Mode', 'Points', 'File')

    def __init__(self):
        super().__init__(0, len(self.COLS))
        self.setHorizontalHeaderLabels(list(self.COLS))
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(26)
        self.setEditTriggers(W.QAbstractItemView.DoubleClicked | W.QAbstractItemView.EditKeyPressed)   # 더블클릭·F2: 이름 바꾸기
        self.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setTextElideMode(QtCore.Qt.ElideMiddle)
        h = self.horizontalHeader()
        h.setStretchLastSection(True)
        h.setSectionResizeMode(W.QHeaderView.Interactive)
        for i, w in enumerate((140, 74, 44, 64, 56, 92, 46)):
            self.setColumnWidth(i, w)
        self._filling = False
        for c in range(1, len(self.COLS)):                # 목록에는 이름(체크박스·AI 색 점)만 보인다 — 세부 값은 툴팁
            self.setColumnHidden(c, True)
        h.setVisible(False)
        h.setSectionResizeMode(0, W.QHeaderView.Stretch)
        self.currentCellChanged.connect(lambda r, c, pr, pc: r != pr and self.currentRowChanged.emit(r))
        self.itemChanged.connect(self._item_changed)

    def _item_changed(self, it):
        """이름 칸이 바뀐 것이 체크 표시 변경인지 이름 편집인지 구분한다(편집이면 renamed, 아니면 checksChanged)."""
        if it.column() != 0 or self._filling:
            return
        text = it.text()
        if text != it.data(QtCore.Qt.UserRole):
            self.renamed.emit(it.row(), text)
        else:
            self.checksChanged.emit()

    # --- 표시 ---------------------------------------------------------------
    def _set(self, r, c, text, align=None, color=None, tip=None):
        it = W.QTableWidget.item(self, r, c)
        if it is None:
            it = W.QTableWidgetItem()
            if c == 0:                                    # 이름 칸 앞에 체크박스(Athena 의 그룹 표시 체크)
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Unchecked)
            self.setItem(r, c, it)
        it.setText(text)
        if c == 0:
            it.setData(QtCore.Qt.UserRole, text)              # 마지막으로 프로그램이 넣은 이름(편집과 체크 변경을 구분)
        if align is not None:
            it.setTextAlignment(align | QtCore.Qt.AlignVCenter)
        if color is not None:
            it.setForeground(QtGui.QColor(color))
        if tip is not None:
            it.setToolTip(tip)
        return it

    def fill(self, r, grp):
        self._filling = True                              # 값 갱신이 체크 변경 신호로 오인되지 않게
        try:
            self._fill(r, grp)
        finally:
            self._filling = False

    def _fill(self, r, grp):
        q = grp.quality
        cat = category_of(q) if q is not None else None
        label, color, _ = CATEGORY.get(cat, (tx('미판독'), theme.current()['muted'], 3))
        tip = tooltip(q) if q is not None else tx('AI 판독 전 (선택 기능)')
        res0 = grp.result
        info = '%s\nEdge %s · E0 %s eV · step %s · mode %s\n%s' % (
            grp.name, ('%s %s' % (grp.element, grp.edge)).strip() or '—',
            '%.2f' % res0.e0 if res0 is not None else '—', '%.4g' % res0.edge_step if res0 is not None else '—',
            grp.mode, grp.filename or '(merged / imported)')
        pi = grp.process_info
        if pi and pi.get('n_out') != pi.get('n_in'):
            info += tx('\n전처리/Rebin: %d → %d points') % (pi['n_in'], pi['n_out'])
        name = self._set(r, 0, grp.name, tip=info + '\n' + tip)
        name.setIcon(badge_icon(cat or 'excluded'))
        self._set(r, 1, label, color=color, tip=tip)
        res = grp.result
        right = QtCore.Qt.AlignRight
        self._set(r, 2, ('%s %s' % (grp.element, grp.edge)).strip() or '—')
        self._set(r, 3, '%.2f' % res.e0 if res is not None else '—', right)
        self._set(r, 4, '%.4g' % res.edge_step if res is not None else '—', right)
        self._set(r, 5, grp.mode + (' ⚠' if grp.note else ''), tip=grp.note or None)
        self._set(r, 6, str(len(grp.energy)) if grp.energy is not None else '—', right)
        self._set(r, 7, grp.filename or '(merged / imported)', tip=grp.filename or None)

    def add_group(self, grp):
        r = self.rowCount()
        self.insertRow(r)
        self.fill(r, grp)
        return r

    # --- QListWidget 호환 ------------------------------------------------------
    def checked_rows(self):
        return [r for r in range(self.rowCount()) if W.QTableWidget.item(self, r, 0).checkState() == QtCore.Qt.Checked]

    def set_all_checked(self, on):
        self._filling = True
        try:
            for r in range(self.rowCount()):
                W.QTableWidget.item(self, r, 0).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        finally:
            self._filling = False
        self.checksChanged.emit()

    def set_checked_rows(self, rows):
        rows = set(rows)
        self._filling = True
        try:
            for r in range(self.rowCount()):
                W.QTableWidget.item(self, r, 0).setCheckState(QtCore.Qt.Checked if r in rows else QtCore.Qt.Unchecked)
        finally:
            self._filling = False
        self.checksChanged.emit()

    def count(self):
        return self.rowCount()

    def setCurrentRow(self, r):
        self.setCurrentCell(r, 0)

    def takeItem(self, r):
        self.removeRow(r)

    def item(self, row, col=None):
        if col is not None:
            return W.QTableWidget.item(self, row, col)
        return _RowItem(self, row)

    def row(self, item):
        return item.r if isinstance(item, _RowItem) else W.QTableWidget.row(self, item)

    def selectedItems(self):
        return [_RowItem(self, r) for r in sorted({i.row() for i in self.selectedIndexes()})]
