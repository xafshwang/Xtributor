# -*- coding: utf-8 -*-
"""PALADIN 데이터 품질 패널 + 그룹 목록 배지.

결과는 **참고용 힌트**다 — 자동으로 확정·저장하지 않고, 데이터를 바꾸지도 않는다(BL8C 원칙).
"""
from qtpy import QtCore, QtGui, QtWidgets as W
from ..i18n import tx

# 카테고리 → (표시 이름, 색, 단계)  단계: 0 양호 / 1 주의 / 2 문제 / 3 판정 불가
CATEGORY = {
    'clean': (tx('이상 없음'), '#2e9e4f', 0),
    'glitch': (tx('글리치 의심'), '#e08a00', 1),
    'edge': (tx('이종 엣지 의심'), '#e08a00', 1),
    'bkg_anomaly': (tx('배경 이상 의심'), '#e08a00', 1),
    'noisy': (tx('Noisy 의심'), '#d03a3a', 2),
    'test': (tx('Test/미측정 의심'), '#d03a3a', 2),
    'excluded': (tx('판정 대상 아님'), '#8a8f98', 3),
    'error': (tx('판정 실패'), '#9aa0aa', 3),
}
GLITCH_COLOR = '#2ca02c'     # 글리치 후보(속 빈 원) — BL8C 와 같은 색
EDGE_COLOR = '#1f77b4'       # 이종 엣지 후보(속 빈 세모)


def category_of(q):
    return (q or {}).get('predicted_category') or 'excluded'


def badge_icon(cat, size=14):
    color = QtGui.QColor(CATEGORY.get(cat, CATEGORY['excluded'])[1])
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setBrush(color)
    p.setPen(QtGui.QPen(color.darker(130), 1))
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QtGui.QIcon(pm)


def tooltip(q):
    cat = category_of(q)
    t = '%s' % CATEGORY.get(cat, CATEGORY['excluded'])[0]
    if q:
        if q.get('exclude_reason') or q.get('error'):
            t += '\n%s' % (q.get('exclude_reason') or q.get('error'))
        elif 'prob_noisy' in q:
            t += tx('\nTest %.0f%% · Noisy %.0f%% · 글리치 후보 %d · 이종 엣지 후보 %d') % (
                100 * (q.get('prob_test') or 0), 100 * (q.get('prob_noisy') or 0),
                q.get('n_glitch_in_range', 0), q.get('n_edge_candidates', 0))
    return t + tx('\n(PALADIN 참고용 힌트)')


def candidates(q):
    """후보 점 목록: [{'type','energy','k','p','candidate'(임계값 이상 여부)}] — 에너지 순."""
    if not q or 'glitch_points' not in q:
        return []
    gset, eset = set(q.get('glitch_candidates') or []), set(q.get('edge_candidates') or [])
    rows = [dict(type='glitch', energy=p['energy'], k=p.get('k'), p=p['p'], candidate=p['i'] in gset)
            for p in q.get('glitch_points') or []]
    rows += [dict(type='edge', energy=p['energy'], k=p.get('k'), p=p['p'], candidate=p['i'] in eset)
             for p in q.get('edge_points') or []]
    return sorted(rows, key=lambda r: r['energy'])


class QualityPanel(W.QFrame):
    rerun_requested = QtCore.Signal()
    markers_toggled = QtCore.Signal(bool)
    point_selected = QtCore.Signal(float)           # 표에서 고른 후보의 에너지(eV)

    def __init__(self):
        super().__init__()
        self.setObjectName('flat')                       # 하단 탭 안에 들어가므로 카드 테두리를 두지 않는다
        outer = W.QHBoxLayout(self)                      # 왼쪽 아래 넓은 영역: 왼쪽 요약 / 오른쪽 후보 표
        outer.setContentsMargins(14, 6, 14, 6)
        outer.setSpacing(18)
        lay = W.QVBoxLayout()
        outer.addLayout(lay, 0)
        rcol = W.QVBoxLayout()
        outer.addLayout(rcol, 1)

        top = W.QHBoxLayout()
        self.dot = W.QLabel()
        self.dot.setFixedSize(18, 18)
        top.addWidget(self.dot)
        self.verdict = W.QLabel('—')
        self.verdict.setStyleSheet('font-size:14px;font-weight:bold')
        self.verdict.setWordWrap(True)                  # 좁은 열에서 판정 문구가 잘리지 않게
        top.addWidget(self.verdict, 1)
        top2 = W.QHBoxLayout()                          # 버튼 줄은 따로
        self.btn = W.QPushButton('Run AI check')
        self.btn.setToolTip(tx('PALADIN AI 판독을 현재 그룹에 실행합니다(선택 기능, 파일당 약 0.2~1.6초).'))
        self.btn.clicked.connect(self.rerun_requested)
        top2.addWidget(self.btn)
        self.chk_auto = W.QCheckBox('Auto')
        self.chk_auto.setToolTip(tx('파일을 열 때 AI 판독을 자동으로 실행합니다(파일당 0.2~1.6초라 느려집니다. 기본 꺼짐).'))
        top2.addWidget(self.chk_auto)
        top2.addStretch(1)
        lay.addLayout(top)
        lay.addLayout(top2)

        self.note = W.QLabel('')
        self.note.setWordWrap(True)
        lay.addWidget(self.note)

        grid = W.QGridLayout()
        self.vals = {}
        for r, (key, text) in enumerate([('item', 'Item'), ('test', 'Test'),
                                         ('noisy', 'Noisy'), ('bkg', tx('배경 이상')),
                                         ('glitch', tx('글리치')), ('edge', tx('이종 엣지')),
                                         ('e0', 'E0 / step')]):
            col = 0 if r < 4 else 3                         # 요약값은 두 묶음으로 나눠 높이를 줄인다
            lab = W.QLabel(text)
            lab.setObjectName('muted')
            lab.setToolTip({'item': tx('0단계: 분석 대상 Item 선택'), 'test': tx('1단계: Test/미측정 확률'), 'noisy': tx('2단계: Noisy 확률'),
                            'bkg': tx('2b: 배경 이상'), 'glitch': tx('3단계: 글리치 후보(임계값 이상)'), 'edge': tx('3단계: 이종 엣지 후보'),
                            'e0': tx('PALADIN 기본 정규화 기준의 E0 / edge step')}[key])
            grid.addWidget(lab, r % 4, col)
            v = W.QLabel('—')
            v.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            v.setWordWrap(True)
            self.vals[key] = v
            grid.addWidget(v, r % 4, col + 1)
        lay.addLayout(grid)

        self.show_markers = W.QCheckBox('Show candidate markers on plot')
        self.show_markers.setChecked(True)
        self.show_markers.toggled.connect(self.markers_toggled)
        rcol.addWidget(self.show_markers)

        self.table = W.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Type', 'E eV', 'k', 'p'])
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        for c in range(3):                              # 좁은 열에서 k·p 가 가려지지 않게 내용 폭에 맞춘다
            self.table.horizontalHeader().setSectionResizeMode(c, W.QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(80)
        self.table.itemSelectionChanged.connect(self._row_selected)
        rcol.addWidget(self.table, 1)

        self.foot = W.QLabel('')
        self.foot.setWordWrap(True)
        self.foot.setObjectName('muted')
        rcol.addWidget(self.foot)
        self._rows = []
        self.set_result(None)

    # ------------------------------------------------------------------
    def _row_selected(self):
        r = self.table.currentRow()
        if 0 <= r < len(self._rows):
            self.point_selected.emit(float(self._rows[r]['energy']))

    @staticmethod
    def _pct(v):
        return '—' if v is None else '%.1f%%' % (100 * v)

    def set_result(self, q):
        cat = category_of(q) if q is not None else None
        label, color, _ = CATEGORY.get(cat, (tx('판정 전'), '#8a94a6', 3))
        self.dot.setPixmap(badge_icon(cat or 'excluded', 18).pixmap(18, 18) if cat else QtGui.QPixmap())
        self.verdict.setText(label)
        self.verdict.setStyleSheet('font-size:14px;font-weight:bold;color:%s' % color)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self._rows = []
        for v in self.vals.values():
            v.setText('—')
        self.btn.setText('Re-run' if q else 'Run AI check')
        if not q:
            self.note.setText(tx('AI 판독은 선택 기능입니다. 원하면 [Run AI check] 또는 Quality 메뉴에서 실행하세요.'))
            self.note.setVisible(True)
            self.foot.setText(tx('결과는 참고용 힌트이며 자동으로 확정·저장되지 않습니다.'))
            self.table.blockSignals(False)
            return
        msg = q.get('exclude_reason') or q.get('error') or ''
        self.note.setText(msg)
        self.note.setVisible(bool(msg))
        if 'prob_noisy' in q:
            conf = q.get('item_confidence')
            self.vals['item'].setText('%s%s' % (q.get('item_name', '—'),
                                                ' (%.0f%%)' % (100 * conf) if conf is not None else ''))
            self.vals['test'].setText(self._pct(q.get('prob_test')))
            self.vals['noisy'].setText(self._pct(q.get('prob_noisy')))
            self.vals['bkg'].setText(self._pct(q.get('prob_bkg_anomaly')) if q.get('prob_bkg_anomaly') is not None
                                     else tx('평가 안 됨'))
            self.vals['glitch'].setText(tx('%d개 (k≤14: %d, 임계 %.2f)') % (
                q.get('n_glitch_candidates', 0), q.get('n_glitch_in_range', 0), q.get('glitch_threshold') or 0))
            self.vals['edge'].setText(tx('%d개') % q.get('n_edge_candidates', 0))
            es = q.get('edge_step')
            self.vals['e0'].setText('%s / %s' % ('%.2f' % q['e0'] if q.get('e0') else '—',
                                                 '%.3f' % es if es is not None else '—'))
        self._rows = candidates(q)
        self.table.setRowCount(len(self._rows))
        for i, r in enumerate(self._rows):
            cells = ['%s%s' % ('Glitch' if r['type'] == 'glitch' else 'Edge', '' if r['candidate'] else tx(' (약)')),
                     '%.2f' % r['energy'], '' if r['k'] is None else '%.2f' % r['k'], '%.3f' % r['p']]
            for c, t in enumerate(cells):
                it = W.QTableWidgetItem(t)
                it.setForeground(QtGui.QColor(GLITCH_COLOR if r['type'] == 'glitch' else EDGE_COLOR)
                                 if r['candidate'] else QtGui.QColor('#999'))
                self.table.setItem(i, c, it)
        m = q.get('model') or {}
        self.foot.setText(tx('모델 %s (%s) · 결과는 참고용 힌트이며 자동으로 확정·저장되지 않습니다.')
                          % (m.get('file', '—'), m.get('sha256_16', '')))
        self.table.blockSignals(False)
