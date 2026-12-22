# -*- coding: utf-8 -*-
"""Artemis 탭 — CIF 구조를 불러와 흡수 원자를 고르고 FEFF6L 을 돌려, 중심 원자 주변의 원자 배치(3D)와 경로 목록을 보여 준다.

3D 그림은 오른쪽 그래프 영역(PlotArea 의 AtomView3D)에 나온다. 이 패널은 입력(CIF·흡수 원자·edge·반경)과 결과 표만 맡는다.
EXAFS 피팅(guess/def/set, 경로 합산·최소제곱)은 아직 없다.
"""
import contextlib
import copy
import functools
import json
import os
import re

from qtpy import QtCore, QtGui, QtWidgets as W

from ..core import feff, fit as fitmod, pathmodel as pm
from ..i18n import tx


# 경로 표의 칸(왼쪽부터). 경로 번호 칸은 두지 않고, N 의 기본값이 degeneracy 라 Degen 칸도 따로 두지 않는다(빈 N 칸에 회색으로 표시).
FIELDS = (('use', '✔'), ('legs', 'Legs'), ('reff', 'Reff (Å)'), ('label', 'Label'), ('n', 'N'), ('s02', 'S0²'), ('e0', 'ΔE0'),
          ('dr', 'ΔR'), ('ss', 'σ²'), ('ei', 'Ei'), ('c3', '3rd'), ('c4', '4th'))
ADVANCED = ('ei', 'c3', 'c4')                       # 기본은 숨김(More 로 표시)
ROLE_PATH, ROLE_KEY, ROLE_HINT = QtCore.Qt.UserRole, QtCore.Qt.UserRole + 2, QtCore.Qt.UserRole + 1
COL_VAR, COL_EXPR, COL_ERR = '#1f6fd1', '#2e8b3d', '#ffd6d6'


def _edits(desc):
    """경로 입력(변수·표)을 바꾸는 메서드에 붙인다 — 바꾸기 전후 상태를 undo_state 신호로 알려 실행 취소할 수 있게 한다."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *a, **k):
            with self._edit(desc):
                return fn(self, *a, **k)
        return wrapper
    return deco


def _num(x):
    """표 칸 문자열 → 숫자(가능하면). Excel 에서 숫자로 읽히게 한다."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


class _PlaceholderDelegate(W.QStyledItemDelegate):
    """빈 칸에 기본값을 회색 글씨로 보여 준다(N 은 degeneracy, S0² 는 1, 나머지는 0)."""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        hint = index.data(ROLE_HINT)
        if hint and not index.data(QtCore.Qt.DisplayRole):
            painter.save()
            painter.setPen(QtGui.QColor('#9aa3b2'))
            painter.drawText(option.rect.adjusted(6, 0, -6, 0), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, str(hint))
            painter.restore()


DEFAULT_RADIUS = 4.0                                              # FEFF Radius 기본값(Å) — 클수록 경로가 많아져 import 뒤 계산이 느려진다


def _model_item(name, summary):
    """Model groups 목록 항목. 이름이 요약(구조식·껍질)과 같으면 한 번만 보인다(예: LiNiO2 로 바꾸면 'LiNiO2   LiNiO2' 가 되지 않게)."""
    it = W.QListWidgetItem(name if name.strip() == summary.strip() else '%s   %s' % (name, summary))
    it.setData(QtCore.Qt.UserRole, summary)
    return it


class _ModelNameDelegate(W.QStyledItemDelegate):
    """Model groups 목록 항목의 이름 편집기: 편집 중에는 이름만 보이고(형식 요약 제외), 확정하면 패널의 rename_model 로 반영한다."""

    def __init__(self, panel):
        super().__init__(panel.model_list)
        self.panel = panel

    def createEditor(self, parent, option, index):
        return W.QLineEdit(parent)

    def setEditorData(self, editor, index):
        r = index.row()
        editor.setText(self.panel.models[r]['name'] if 0 <= r < len(self.panel.models) else '')
        editor.selectAll()

    def setModelData(self, editor, model, index):
        self.panel.rename_model(index.row(), editor.text())


class ArtemisPanel(W.QWidget):
    cluster_changed = QtCore.Signal(object)          # 3D 보기에 보낼 클러스터(None: 비우기)
    path_selected = QtCore.Signal(object)            # 선택한 FEFF 경로의 점들 [(x, y, z)] 또는 None
    view_options_changed = QtCore.Signal(dict)       # 3D 보기/숨기기 옵션(view_options() 의 값)
    undo_state = QtCore.Signal(str, object, object)  # (설명, 이전 상태, 이후 상태) — 경로 입력·변수를 바꿀 때
    fit_finished = QtCore.Signal(object)             # 피팅을 마치거나 지운 데이터 그룹(그래프를 다시 그리라는 신호)
    fit_view_changed = QtCore.Signal(bool, bool)     # (피팅 곡선 표시, 경로별 곡선 표시)
    fit_group_selected = QtCore.Signal(object)       # 일괄 피팅 요약 표에서 고른 데이터 그룹

    def __init__(self):
        super().__init__()
        self.structure = None
        self.cluster = None                           # FEFF 에 넣는 클러스터
        self.display_cluster = None                   # 3D 에 그리는 클러스터(CIF 모델은 cluster 와 같다)
        self.shell_mode = False                       # 현재 모델이 CIF 없는 '껍질 모델'인가
        self._shell_busy = False
        self.models = []                              # 불러온 CIF 목록(Model groups 탭): dict(name, path, structure, sites, site, edge, radius, ms)
        self.cur_model = -1
        self.result = None                            # 마지막 FEFF 실행 결과(core.feff.run_feff6)
        self._best_shared = {}                        # Best → vars 로 변수 표에 넣은 값(이름 → 식) — 그 뒤 손으로 고친 변수는 데이터별 시작값을 쓰지 않는다
        self.vars = []                                # 피팅 변수 [dict(name, kind, expr)] — 모델마다 기억
        self.rows = {}                                # 경로별 입력 {경로 번호: dict(include, label, n, s02, …)}
        self.show_adv = False                         # Ei·3rd·4th 칸 표시
        self._filling = False
        self._edit_depth = 0
        self.get_group = lambda: None                 # 현재 선택한 데이터 그룹(MainWindow 가 연결)
        self.start_dir = ''                           # CIF 열기 대화상자의 시작 폴더(마지막으로 연 곳)
        self.get_targets = lambda: []                 # 피팅할 데이터 그룹들(MainWindow 가 연결: 체크한 그룹 → 선택한 그룹들 → 현재 그룹)
        self.last_fit = None
        self.batch = []                               # 마지막 일괄 피팅 결과 [(그룹, 결과 dict 또는 None, 메시지)]
        self.sites = []
        self._busy = False
        self.feff_body = W.QWidget()                  # FEFF 입력 화면(모델·경로·변수·로그) — 그래프 영역 왼쪽 위 카드에 놓인다(MainWindow)
        lay = W.QVBoxLayout(self.feff_body)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(8)
        t = W.QLabel(tx('Artemis — FEFF 경로 모델'))
        t.setObjectName('cardTitle')
        lay.addWidget(t)
        row = W.QHBoxLayout()
        self.btn_import = W.QPushButton('Import CIF…')
        self.btn_import.setToolTip(tx('결정 구조(CIF)를 불러옵니다. 흡수 원자를 고르면 그 원자를 중심으로 FEFF 가 쓰는 원자 배치를 만들어 3D 로 보여 줍니다.'))
        self.btn_import.clicked.connect(self.import_cif)
        row.addWidget(self.btn_import)
        self.btn_new_shell = W.QPushButton('New shell model')
        self.btn_new_shell.setToolTip(tx('CIF 가 없는 시료(단일 원자·비정질·용액 등)용: 흡수 원자와 껍질(원소·N·R)을 직접 입력해 모델을 만듭니다.'))
        self.btn_new_shell.clicked.connect(lambda: self.new_shell_model())
        row.addWidget(self.btn_new_shell)
        self.file_lab = W.QLabel(tx('(CIF 를 불러오세요)'))
        self.file_lab.setObjectName('muted')
        self.file_lab.setWordWrap(True)
        row.addWidget(self.file_lab, 1)
        leftcol = W.QVBoxLayout()                       # 위 줄 왼쪽: 불러오기 버튼·정보, 오른쪽: 흡수 원자·edge·반경·MS
        leftcol.addLayout(row)
        self.info = W.QLabel('')
        self.info.setObjectName('muted')
        self.info.setWordWrap(True)
        leftcol.addWidget(self.info)

        g = W.QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.addWidget(W.QLabel('Absorber'), 0, 0)
        self.cmb_site = W.QComboBox()
        self.cmb_site.setToolTip(tx('흡수(중심) 원자로 쓸 자리. 대칭으로 같은 자리는 하나로 묶여 있습니다.'))
        g.addWidget(self.cmb_site, 0, 1)
        g.addWidget(W.QLabel('Edge'), 0, 2)
        self.cmb_edge = W.QComboBox()
        self.cmb_edge.addItems(['K', 'L1', 'L2', 'L3'])
        g.addWidget(self.cmb_edge, 0, 3)
        g.addWidget(W.QLabel('Radius (Å)'), 0, 4)
        self.spin_r = W.QDoubleSpinBox()
        self.spin_r.setRange(2.0, 9.0)
        self.spin_r.setSingleStep(0.5)
        self.spin_r.setValue(DEFAULT_RADIUS)
        self.spin_r.setToolTip(tx('FEFF 의 RMAX — 중심 원자 주변 반경이자 경로 반길이(Reff) 한도입니다. 렌더링 범위도 이 값을 따릅니다. 원자가 %d개를 넘으면 가까운 순으로 자릅니다.') % feff.MAX_ATOMS)
        g.addWidget(self.spin_r, 0, 5)
        g.setColumnStretch(1, 3)
        g.setColumnStretch(3, 1)
        g.setColumnStretch(5, 1)
        self.chk_ms = W.QCheckBox('Multiple scattering (Reff ≤ Radius)')
        self.chk_ms.setChecked(True)
        self.chk_ms.setToolTip(tx('켜면 단일 산란 반경(Radius)에 들어오는 다중 산란 경로(다리 3~4개)도 포함합니다. 끄면 단일 산란만 계산합니다.'))
        self.chk_ms.toggled.connect(self._params_changed)
        g.addWidget(W.QLabel('Mix site'), 1, 0)                       # 혼합 점유: 예) 층상 산화물(NMC)의 TM 자리 = Ni/Mn/Co
        self.cmb_mix_host = W.QComboBox()
        self.cmb_mix_host.setToolTip(tx('여러 원소가 섞여 자리를 차지하는 원소(예: NMC 의 TM 자리 → Co). 이 원소의 원자를 오른쪽 비율대로 섞어 바꿉니다. (none) 이면 섞지 않습니다.'))
        g.addWidget(self.cmb_mix_host, 1, 1)
        g.addWidget(W.QLabel('Fractions'), 1, 2)
        self.ed_mix = W.QLineEdit()
        self.ed_mix.setPlaceholderText(tx('예: Ni 0.6 Mn 0.2 Co 0.2  (비율은 합 1 로 정규화)'))
        self.ed_mix.setToolTip(tx('섞을 원소와 비율. 이웃 TM 원자는 가까운 순서로 이 비율에 맞게 배정되어 껍질마다 고르게 섞입니다.'))
        g.addWidget(self.ed_mix, 1, 3, 1, 3)
        g.addWidget(W.QLabel('Absorber as'), 2, 0)
        self.cmb_mix_abs = W.QComboBox()
        self.cmb_mix_abs.setToolTip(tx('흡수 원자가 Mix site 원소의 자리일 때 그 원자를 이 원소로 둡니다(예: Ni K-edge 분석 → Ni, Mn K-edge → Mn).'))
        g.addWidget(self.cmb_mix_abs, 2, 1)
        g.addWidget(self.chk_ms, 2, 2, 1, 4)
        self.cmb_mix_host.currentIndexChanged.connect(self._mix_changed)
        self.ed_mix.editingFinished.connect(self._mix_changed)
        self.cmb_mix_abs.currentIndexChanged.connect(self._params_changed)
        lay.addLayout(leftcol)
        self.setup_page = W.QWidget()                    # 흡수 원자·edge·반경·MS 는 표 탭 줄의 'Setup' 탭에 둔다(아래 표 영역이 세로로 커지도록)
        sp = W.QVBoxLayout(self.setup_page)
        sp.setContentsMargins(8, 10, 8, 6)
        sp.addLayout(g)
        sp.addStretch(1)
        # 화면에서 뺀 컨트롤(Run FEFF · Auto-run · Save feff.inp · Run fit): 동작·설정 저장은 그대로 유지하되 숨겨 둔다 — FEFF 는 가져오기·설정 변경 때 자동 실행
        self.btn_run = W.QPushButton('Run FEFF')
        self.btn_run.setToolTip(tx('feff.inp 를 만들어 FEFF6L 로 계산하고 경로 목록을 채웁니다(보통 1초 이내).'))
        self.btn_run.clicked.connect(self.run_feff)
        self.chk_auto = W.QCheckBox('Auto-run on import')
        self.chk_auto.setChecked(True)
        self.btn_save = W.QPushButton('Save feff.inp…')
        self.btn_save.clicked.connect(lambda: self.save_inp())
        self.btn_run_fit_top = W.QPushButton('Run fit ▶')
        self.btn_run_fit_top.setToolTip(tx('바로 피팅합니다(파라미터 패널 Artemis 탭의 Fit 화면과 같은 동작).'))
        self.btn_run_fit_top.clicked.connect(lambda: self.run_fit())
        g.addWidget(self.btn_run, 3, 0, 1, 2)                          # 설정을 바꾼 뒤 경로를 다시 만든다(껍질 모델 포함)
        self.lab_run = W.QLabel('')
        self.lab_run.setObjectName('muted')
        g.addWidget(self.lab_run, 3, 2, 1, 4)
        for w in (self.chk_auto, self.btn_save, self.btn_run_fit_top):
            w.setParent(self.feff_body)
            w.hide()

        self.tabs = W.QTabWidget()
        self.shell_tab = W.QTableWidget(0, 4)
        self.shell_tab.setHorizontalHeaderLabels(['Neighbor', 'N', 'R (Å)', 'Rel. amp'])
        self.shell_tab.horizontalHeaderItem(3).setToolTip(tx('1st shell 을 1 로 한 EXAFS 신호 크기 추정 — k 3–12 평균 N·|F(k)|·exp(-2R/λ)/R² (FEFF 실행 뒤 표시, σ² 감쇠 제외).'))
        self.shell_tab.verticalHeader().setVisible(False)
        self.shell_tab.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.shell_tab.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.shell_tab.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.shell_tab.horizontalHeader().setStretchLastSection(True)
        self.shell_tab.setAlternatingRowColors(True)
        # FEFF paths: 경로별 피팅 입력 표(N · S0² · ΔE0 · ΔR · σ² · Ei · 3rd · 4th)
        self.paths_page = W.QWidget()
        pl = W.QVBoxLayout(self.paths_page)
        pl.setContentsMargins(4, 6, 4, 4)
        pl.setSpacing(4)
        tr = W.QHBoxLayout()
        tr.setSpacing(6)
        self.btn_adv = W.QPushButton('More')
        self.btn_adv.setCheckable(True)
        self.btn_adv.setMinimumWidth(72)                   # 글자가 잘리지 않게 고정 폭 대신 최소 폭
        self.btn_adv.setToolTip(tx('Ei · 3rd · 4th 칸을 표시/숨깁니다.'))
        self.btn_adv.toggled.connect(self.set_show_advanced)
        tr.addWidget(self.btn_adv)
        self.btn_qf = W.QPushButton('Quick fill')
        self.btn_qf.setToolTip(tx('공통 amp(S0²)·enot(ΔE0)와 껍질별 dr_·ss_ 변수를 만들어 경로 표를 채웁니다. 다중 산란 경로는 지나는 단일 산란 껍질 변수에서 파생(ΔR=평균, σ²=합). 이후 자유롭게 고칠 수 있습니다.'))
        self.btn_qf.clicked.connect(self.quick_fill)
        tr.addWidget(self.btn_qf)
        self.btn_all = W.QPushButton('All')
        self.btn_all.setToolTip(tx('모든 경로를 포함(✔)합니다.'))
        self.btn_all.clicked.connect(lambda: self.set_all_included(True))
        tr.addWidget(self.btn_all)
        self.btn_none = W.QPushButton('None')
        self.btn_none.setToolTip(tx('모든 경로를 제외합니다.'))
        self.btn_none.clicked.connect(lambda: self.set_all_included(False))
        tr.addWidget(self.btn_none)
        tr.addStretch(1)
        pl.addLayout(tr)
        self.chk_tie = W.QCheckBox('Tie overlapping shells (< 0.1 Å)')          # Quick fill 옵션
        self.chk_tie.setChecked(True)
        self.chk_tie.setToolTip(tx('Quick fill 이 거의 같은 거리(0.1 Å 이내)에 겹친 껍질(예: Li 3.00 Å · TM 3.02 Å)에도 변수를 따로 만들되, 가장 무거운 원소 껍질만 guess 로 두고 나머지는 def(= 그 변수)로 둡니다. 겹친 껍질은 R 공간에서 분리할 수 없어 따로 피팅하면 값이 비물리적으로 달아나므로, 분리하고 싶으면 Variables 표에서 해당 변수의 종류를 guess 로 바꾸세요.'))
        pl.addWidget(self.chk_tie)
        lr = W.QHBoxLayout()                                                      # dr_ · ss_ 한계(Quick fill 이 range 로 만들고, [Apply] 로 기존 변수에도 적용)
        lr.setSpacing(4)
        self.chk_limit = W.QCheckBox('Limit dr / σ²')
        self.chk_limit.setChecked(True)
        self.chk_limit.setToolTip(tx('켜면 Quick fill 이 dr_·ss_ 변수를 한계가 있는 range 로 만듭니다. 한계가 없으면 신호가 약한 경로의 값이 비물리적으로 달아납니다.'))
        lr.addWidget(self.chk_limit)
        self.spin_dr = W.QDoubleSpinBox()
        self.spin_dr.setRange(0.01, 2.0)
        self.spin_dr.setDecimals(2)
        self.spin_dr.setSingleStep(0.05)
        self.spin_dr.setValue(pm.LIMITS['dr'][1])
        self.spin_dr.setPrefix('dr ± ')
        self.spin_dr.setSuffix(' Å')
        self.spin_ss = W.QDoubleSpinBox()
        self.spin_ss.setRange(0.001, 0.2)
        self.spin_ss.setDecimals(3)
        self.spin_ss.setSingleStep(0.005)
        self.spin_ss.setValue(pm.LIMITS['ss'][1])
        self.spin_ss.setPrefix('σ² 0 – ')
        for sp in (self.spin_dr, self.spin_ss):
            sp.setKeyboardTracking(False)
            sp.wheelEvent = lambda ev: ev.ignore()                                # 마우스 휠로 값이 바뀌지 않게
            lr.addWidget(sp)
        self.btn_limit = W.QPushButton('Set limits')
        self.btn_limit.setToolTip(tx('이미 있는 dr_·ss_ 변수(guess·range)에 위 한계를 적용합니다. 시작값이 한계 밖이면 한계 안으로 옮깁니다.'))
        self.btn_limit.clicked.connect(lambda *_: self.apply_limits())
        lr.addWidget(self.btn_limit)
        lr.addStretch(1)
        pl.addLayout(lr)
        self.path_tab = W.QTableWidget(0, 0)
        self.path_tab.setItemDelegate(_PlaceholderDelegate(self.path_tab))
        self.path_tab.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.path_tab.setAlternatingRowColors(True)
        self.path_tab.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.path_tab.customContextMenuRequested.connect(self._path_menu)
        self.path_tab.itemChanged.connect(self._on_cell_changed)
        self.path_tab.itemSelectionChanged.connect(self._on_path_row)
        pl.addWidget(self.path_tab, 1)
        hint = W.QLabel(tx('칸에는 숫자 · 변수 이름 · 수식(예: amp, 0.9, amp*N, = ss_O1*2)을 씁니다. 수식 안의 새 변수는 Variables 에 guess 로 자동 등록됩니다. 빈 칸은 기본값(회색). 우클릭: 변수 넣기·새 변수.'))
        hint.setObjectName('muted')
        hint.setWordWrap(True)
        pl.addWidget(hint)
        # Variables: guess / def / set
        self.vars_page = W.QWidget()
        vl = W.QVBoxLayout(self.vars_page)
        vl.setContentsMargins(4, 6, 4, 4)
        vl.setSpacing(4)
        vr = W.QHBoxLayout()
        for text, fn, tip in (('Add', lambda: self.add_variable(), tx('변수를 한 줄 더합니다.')),
                              ('Remove', lambda: self.remove_variable(self.var_tab.currentRow()), tx('선택한 변수를 지웁니다.')),
                              ('Save…', lambda: self.save_model_dialog(), tx('변수와 경로 입력을 JSON 으로 저장합니다.')),
                              ('Load…', lambda: self.load_model_dialog(), tx('저장한 변수·경로 입력을 불러옵니다.'))):
            b = W.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: f())
            b.setSizePolicy(W.QSizePolicy.Minimum, W.QSizePolicy.Fixed)
            vr.addWidget(b)
        vr.addStretch(1)
        vl.addLayout(vr)
        self.var_tab = W.QTableWidget(0, 6)
        self.var_tab.setHorizontalHeaderLabels(['Name', 'Kind', 'Value / Expr', 'Value', 'Min', 'Max'])
        self.var_tab.verticalHeader().setVisible(False)
        self.var_tab.horizontalHeader().setStretchLastSection(True)
        self.var_tab.setAlternatingRowColors(True)
        self.var_tab.setColumnWidth(0, 90)
        self.var_tab.setColumnWidth(1, 92)
        self.var_tab.setColumnWidth(2, 130)
        self.var_tab.itemChanged.connect(self._on_var_edit)
        vl.addWidget(self.var_tab, 1)
        vh = W.QLabel(tx('guess: 피팅으로 정해질 값(시작값) · def: 다른 변수의 수식 · set: 고정값 · skip: 파라미터에 넣지 않음(경로 ✔ 를 해제하면 그 경로만 쓰던 guess 는 자동으로 skip)'))
        vh.setObjectName('muted')
        vh.setWordWrap(True)
        vl.addWidget(vh)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.shell_page = W.QWidget()
        sl = W.QVBoxLayout(self.shell_page)
        sl.setContentsMargins(4, 6, 4, 4)
        sl.setSpacing(4)
        self.shell_bar = W.QWidget()                              # 껍질 모델일 때만 보인다
        sb = W.QHBoxLayout(self.shell_bar)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(6)
        sb.addWidget(W.QLabel('Absorber'))
        self.shell_abs = W.QLineEdit('Fe')
        self.shell_abs.setFixedWidth(48)
        self.shell_abs.setToolTip(tx('흡수 원자의 원소 기호(예: Fe)'))
        self.shell_abs.editingFinished.connect(self._on_shell_abs)
        sb.addWidget(self.shell_abs)
        self.btn_add_shell = W.QPushButton('Add shell')
        self.btn_add_shell.clicked.connect(lambda: self.add_shell())
        sb.addWidget(self.btn_add_shell)
        self.btn_del_shell = W.QPushButton('Remove shell')
        self.btn_del_shell.clicked.connect(lambda: self.remove_shell())
        sb.addWidget(self.btn_del_shell)
        sb.addStretch(1)
        sl.addWidget(self.shell_bar)
        sl.addWidget(self.shell_tab, 1)
        self.shell_hint = W.QLabel('')
        self.shell_hint.setObjectName('muted')
        self.shell_hint.setWordWrap(True)
        sl.addWidget(self.shell_hint)
        self.shell_bar.hide()
        self.shell_tab.itemChanged.connect(self._on_shell_edit)
        self.tabs.addTab(self.setup_page, 'Setup')
        self.tabs.addTab(self.shell_page, 'Shells')
        self.tabs.addTab(self.paths_page, 'FEFF paths')
        self.tabs.addTab(self.vars_page, 'Variables')                # 변수 정의 — 경로 표 바로 옆, 세로 전체 높이
        self.fit_page = self._build_fit_tab()               # Fit 화면 — 파라미터 패널의 Artemis 탭 본문(아래에서 이 패널에 붙인다)
        self.tabs.addTab(self.log, 'Log')
        self.view_page = self._build_view_tab()             # 탭이 아니라 View ▸ 3D view options… 팝업 창에 들어간다(MainWindow)
        lay.addWidget(self.tabs, 1)
        note = W.QLabel(tx('CIF → FEFF 경로 → 경로별 입력(FEFF paths · Variables) → 오른쪽 Fit 에서 Larch feffit 피팅. Fit background · phase correction 은 아직 없습니다.'))
        note.setObjectName('muted')
        note.setWordWrap(True)
        lay.addWidget(note)
        # Model groups: 불러온 CIF 목록(메인 창의 'Model groups' 탭에 들어간다)
        self.model_box = W.QWidget()
        ml = W.QVBoxLayout(self.model_box)
        ml.setContentsMargins(8, 8, 8, 8)
        ml.setSpacing(6)
        self.model_list = W.QListWidget()
        self.model_list.setToolTip(tx('불러온 CIF 구조. 선택하면 Artemis 탭과 3D 보기가 그 구조로 바뀝니다(흡수 원자·edge·반경 설정은 모델마다 기억).'))
        self.model_list.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.model_list.customContextMenuRequested.connect(self._model_menu)
        self.model_list.currentRowChanged.connect(self.select_model)
        self.model_list.setItemDelegate(_ModelNameDelegate(self))             # 더블클릭으로 모델 이름 바꾸기
        self.model_list.itemDoubleClicked.connect(self._edit_model_name)
        ml.addWidget(self.model_list, 1)
        mrow = W.QHBoxLayout()
        self.btn_rm = W.QPushButton('Remove')
        self.btn_rm.clicked.connect(lambda: self.remove_model(self.model_list.currentRow()))
        mrow.addWidget(self.btn_rm)
        self.btn_import_model = W.QPushButton('Import')
        self.btn_import_model.setToolTip(tx('결정 구조(CIF)를 불러와 모델 목록에 추가합니다.'))
        self.btn_import_model.clicked.connect(self.import_cif)
        mrow.addWidget(self.btn_import_model)
        mrow.addStretch(1)
        ml.addLayout(mrow)
        self.model_count = W.QLabel('0 models')
        self.model_count.setObjectName('muted')
        ml.addWidget(self.model_count)
        self.cmb_site.currentIndexChanged.connect(self._params_changed)
        self.cmb_edge.currentIndexChanged.connect(self._params_changed)
        self.spin_r.editingFinished.connect(self._params_changed)
        # 이 패널(파라미터 도크의 Artemis 탭) = 모델 편집(위) + 3D 구조(아래, MainWindow 가 넣는다).
        # Fit 설정(fit_page)과 결과(results_box)는 그래프 영역의 Artemis 배치(위·아래 카드)에 놓인다.
        from .plot_area import RatioSplitter
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        self.editor_split = RatioSplitter(QtCore.Qt.Vertical, (3, 2))      # 모델 편집 : 3D = 3 : 2
        self.editor_split.setChildrenCollapsible(False)
        self.editor_split.addWidget(self.feff_body)
        outer.addWidget(self.editor_split, 1)
        self._set_enabled(False)

    # 설정 저장·복원 ---------------------------------------------------------------------
    def get_prefs(self):
        v = self.view_options()
        v.pop('hidden', None)
        return dict(radius=self.spin_r.value(), edge=self.cmb_edge.currentText(), ms=self.chk_ms.isChecked(), auto=self.chk_auto.isChecked(),
                    start_dir=self.start_dir,
                    fit=dict(kmin=self.fit_kmin.text(), kmax=self.fit_kmax.text(), dk=self.fit_dk.text(), window=self.fit_window.currentText(),
                             rmin=self.fit_rmin.text(), rmax=self.fit_rmax.text(), space=self.fit_space.currentText(),
                             kw=[k for k, c in self.fit_kw.items() if c.isChecked()], other=self.fit_kw_other.isChecked(),
                             other_val=self.fit_kw_val.text(), chain=self.chk_chain.isChecked(),
                             retry=self.chk_retry.isChecked(), tries=self.spin_tries.value(),
                             plot=self.chk_fit_plot.isChecked(), paths=self.chk_fit_paths.isChecked()),
                    view=v, editor=list(self.editor_split.ratio))

    def set_prefs(self, d):
        self._busy = True
        try:
            if isinstance(d.get('radius'), (int, float)) and 2.0 <= d['radius'] <= 9.0:
                self.spin_r.setValue(float(d['radius']))
            if d.get('edge') in ('K', 'L1', 'L2', 'L3'):
                self.cmb_edge.setCurrentText(d['edge'])
            self.chk_ms.setChecked(bool(d.get('ms', True)))
            self.chk_auto.setChecked(bool(d.get('auto', True)))
            self.start_dir = str(d.get('start_dir') or '')
        finally:
            self._busy = False
        f = d.get('fit') or {}
        for edit, key in ((self.fit_kmin, 'kmin'), (self.fit_kmax, 'kmax'), (self.fit_dk, 'dk'), (self.fit_rmin, 'rmin'),
                          (self.fit_rmax, 'rmax'), (self.fit_kw_val, 'other_val')):
            if key in f:
                edit.setText(str(f[key]))
        if f.get('window') in fitmod.WINDOWS:
            self.fit_window.setCurrentText(f['window'])
        if f.get('space') in fitmod.SPACES:
            self.fit_space.setCurrentText(f['space'])
        if isinstance(f.get('kw'), list):
            for k, c in self.fit_kw.items():
                c.setChecked(k in f['kw'])
        self.fit_kw_other.setChecked(bool(f.get('other', False)))
        self.chk_chain.setChecked(bool(f.get('chain', False)))
        self.chk_retry.setChecked(bool(f.get('retry', False)))
        if isinstance(f.get('tries'), int) and 2 <= f['tries'] <= 20:
            self.spin_tries.setValue(f['tries'])
        self.chk_fit_plot.setChecked(bool(f.get('plot', True)))
        self.chk_fit_paths.setChecked(bool(f.get('paths', False)))
        v = d.get('view') or {}
        for key, c in self.view_chk.items():
            if key in v:
                c.setChecked(bool(v[key]))
        if isinstance(v.get('size'), (int, float)):
            self.sld_size.setValue(int(round(v['size'] * 100)))
        if isinstance(v.get('bond_factor'), (int, float)):
            self.spin_bond.setValue(float(v['bond_factor']))
        self.chk_show3d.setChecked(bool(v.get('show', True)))
        # 모델 편집 : 3D 비율('editor')은 시작할 때 기본값으로 연다

    # 3D 보기/숨기기 옵션 -------------------------------------------------------------------
    def _build_view_tab(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        v.setContentsMargins(10, 10, 10, 8)
        v.setSpacing(6)
        self.chk_show3d = W.QCheckBox('Show 3D structure')
        self.chk_show3d.setToolTip(tx('끄면 그래프 영역의 3D 창을 숨기고 Fit 이 위 줄 전체 폭을 씁니다.'))
        v.addWidget(self.chk_show3d)
        self.view_chk = {}
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)
        items = (('bonds', 'Bonds (absorber ↔ 1st shell)', True), ('labels', 'Atom labels', False),
                 ('ring', 'Absorber ring', True), ('path', 'Selected path highlight', True),
                 ('legend', 'Legend', True), ('axes', 'Axes', True), ('info', 'Info line', True))
        for n, (key, text, on) in enumerate(items):
            c = W.QCheckBox(text)
            c.setChecked(on)
            c.toggled.connect(self._emit_view)
            self.view_chk[key] = c
            grid.addWidget(c, n // 2, n % 2)
        v.addLayout(grid)
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel('Atom size'))
        self.sld_size = W.QSlider(QtCore.Qt.Horizontal)
        self.sld_size.setRange(40, 200)
        self.sld_size.setValue(100)
        self.sld_size.valueChanged.connect(self._emit_view)
        row.addWidget(self.sld_size, 1)
        self.lab_size = W.QLabel('100 %')
        self.lab_size.setMinimumWidth(44)
        row.addWidget(self.lab_size)
        v.addLayout(row)
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel('Bond length ×'))
        self.spin_bond = W.QDoubleSpinBox()
        self.spin_bond.setRange(1.0, 2.0)
        self.spin_bond.setSingleStep(0.05)
        self.spin_bond.setValue(1.25)
        self.spin_bond.setToolTip(tx('가장 가까운 이웃 거리의 몇 배 이내를 결합선으로 그릴지(첫 껍질 기준).'))
        self.spin_bond.valueChanged.connect(self._emit_view)
        row.addWidget(self.spin_bond)
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(W.QLabel('Elements (uncheck to hide)'))
        self.elem_list = W.QListWidget()
        self.elem_list.setMaximumHeight(120)
        self.elem_list.itemChanged.connect(self._emit_view)
        v.addWidget(self.elem_list)
        v.addStretch(1)
        self._hidden_elems = set()
        self.chk_show3d.setChecked(True)
        self.chk_show3d.toggled.connect(self._emit_view)
        return w

    def _fill_elements(self, cluster):
        """클러스터에 있는 원소 목록(체크 = 표시). 흡수 원자는 항상 보이므로 원소 기호 옆에 표시만 한다. 이전에 숨긴 원소는 유지."""
        self.elem_list.blockSignals(True)
        self.elem_list.clear()
        for sym in (cluster['elements'] if cluster else []):
            it = W.QListWidgetItem(sym + ('   (absorber atom always shown)' if cluster and sym == cluster['absorber'] else ''))
            it.setData(QtCore.Qt.UserRole, sym)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Unchecked if sym in self._hidden_elems else QtCore.Qt.Checked)
            self.elem_list.addItem(it)
        self.elem_list.blockSignals(False)

    def view_options(self):
        hidden = [self.elem_list.item(i).data(QtCore.Qt.UserRole) for i in range(self.elem_list.count())
                  if self.elem_list.item(i).checkState() != QtCore.Qt.Checked]
        d = {k: c.isChecked() for k, c in self.view_chk.items()}
        d.update(show=self.chk_show3d.isChecked(), size=self.sld_size.value() / 100.0, bond_factor=self.spin_bond.value(), hidden=hidden)
        return d

    def _emit_view(self, *_):
        self.lab_size.setText('%d %%' % self.sld_size.value())
        d = self.view_options()
        if self.elem_list.count():
            self._hidden_elems = set(d['hidden'])
        self.view_options_changed.emit(d)

    def _set_enabled(self, on):
        for w in (self.cmb_edge, self.btn_run, self.btn_save):
            w.setEnabled(on)
        for w in (self.cmb_site, self.spin_r, self.chk_ms, self.cmb_mix_host, self.ed_mix, self.cmb_mix_abs):               # 껍질 모델에서는 쓰지 않는다(반경은 껍질에서 정해짐, 다중 산란 없음)
            w.setEnabled(on and not self.shell_mode)

    # CIF ------------------------------------------------------------------------
    def import_cif(self):
        path, _ = W.QFileDialog.getOpenFileName(self, 'Import CIF', self.start_dir, 'CIF (*.cif);;All files (*)')
        if path:
            self.start_dir = os.path.dirname(path)
            self.load_cif(path)

    def load_cif(self, path):
        """CIF 를 읽어 모델 목록(Model groups)에 등록하고 선택한다. 이미 불러온 파일이면 그 모델을 선택만 한다. 성공 여부를 돌려준다."""
        key = os.path.abspath(path)
        for i, m in enumerate(self.models):
            if m.get('path') and os.path.abspath(m['path']) == key:
                self.model_list.setCurrentRow(i)
                return True
        W.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            st, mix0 = feff.load_structure_mix(path)
            sites = feff.absorber_sites(st)
        except Exception as e:
            W.QApplication.restoreOverrideCursor()
            W.QMessageBox.warning(self, 'Import CIF', str(e))
            return False
        W.QApplication.restoreOverrideCursor()
        # 기본 흡수 원자: 가장 무거운 원소(전이금속)의 첫 자리
        zmax = max(range(len(sites)), key=lambda k: st[sites[k][0]].specie.Z)
        m = dict(name=os.path.basename(path), path=path, structure=st, sites=sites, site=zmax, edge='K',
                 radius=DEFAULT_RADIUS, ms=self.chk_ms.isChecked(), ran=False)         # 새 CIF 는 항상 4 Å 로 시작(FEFF 계산을 가볍게)
        if mix0:
            m['mix'] = mix0                                     # 부분 점유 CIF: 조성에서 만든 기본 혼합
        self.models.append(m)
        it = _model_item(m['name'], st.composition.reduced_formula)
        it.setToolTip(path)
        self.model_list.addItem(it)
        self.model_count.setText('%d model%s' % (len(self.models), '' if len(self.models) == 1 else 's'))
        self.model_list.setCurrentRow(len(self.models) - 1)          # → select_model
        return True

    def select_model(self, i):
        """Model groups 에서 모델을 고른다: 패널 입력을 그 모델의 설정으로 바꾸고 클러스터(와 필요하면 FEFF)를 다시 만든다."""
        if self._busy or not 0 <= i < len(self.models):
            return
        self._store_current()
        self.cur_model = i
        m = self.models[i]
        self.vars = copy.deepcopy(m.get('pm', {}).get('vars', []))
        self.rows = copy.deepcopy(m.get('pm', {}).get('rows', {}))
        self._fill_var_table()
        if m.get('kind') == 'shell':
            self._select_shell_model(m)
            return
        self.shell_mode = False
        self.shell_bar.hide()
        self.shell_tab.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.shell_hint.setText('')
        self.shell_tab.setHorizontalHeaderLabels(['Neighbor', 'N', 'R (Å)', 'Rel. amp'])
        st = m['structure']
        self.structure, self.sites = st, m['sites']
        self.file_lab.setText(m['name'])
        self.file_lab.setToolTip(m['path'])
        a, b, c = st.lattice.abc
        self.info.setText('%s · %d atoms/cell · a,b,c = %.3f, %.3f, %.3f Å' % (st.composition.reduced_formula, len(st), a, b, c))
        self._busy = True
        self.cmb_site.clear()
        for k, sym, label in m['sites']:
            self.cmb_site.addItem(label, k)
        self.cmb_site.setCurrentIndex(m['site'])
        self.cmb_edge.setCurrentText(m['edge'])
        self.spin_r.setValue(m['radius'])
        self.chk_ms.setChecked(m['ms'])
        self._load_mix(m.get('mix'), st)
        self._busy = False
        self._set_enabled(True)
        self.rebuild_cluster()
        if self.chk_auto.isChecked():
            self.run_feff()

    def _store_current(self):
        """지금 패널 설정을 현재 모델에 기억해 둔다."""
        if 0 <= self.cur_model < len(self.models):
            m = self.models[self.cur_model]
            if m.get('kind') == 'shell':
                m.update(edge=self.cmb_edge.currentText(), absorber=self.shell_abs.text().strip(), shells=self._shell_data(strict=False),
                         pm=dict(vars=copy.deepcopy(self.vars), rows=copy.deepcopy(self.rows)))
                return
            m.update(site=max(0, self.cmb_site.currentIndex()), edge=self.cmb_edge.currentText(),
                     radius=self.spin_r.value(), ms=self.chk_ms.isChecked(), mix=self._mix_state(),
                     pm=dict(vars=copy.deepcopy(self.vars), rows=copy.deepcopy(self.rows)))

    # 프로젝트 저장·복원 ------------------------------------------------------------------
    def project_state(self):
        """Artemis 상태(모델 목록·현재 모델·Fit 설정)를 JSON 가능한 dict 로. 구조는 CIF 텍스트로 담는다. 피팅 결과는 담지 않는다."""
        self._store_current()
        models = []
        for m in self.models:
            d = {k: copy.deepcopy(v) for k, v in m.items() if k not in ('structure', 'sites', 'ran')}
            d['pm'] = dict(vars=copy.deepcopy(m.get('pm', {}).get('vars', [])),
                           rows={str(k): copy.deepcopy(v) for k, v in m.get('pm', {}).get('rows', {}).items()})
            if m.get('structure') is not None:
                d['cif'] = str(m['structure'].to(fmt='cif'))
            models.append(d)
        return dict(models=models, current=self.cur_model, prefs=self.get_prefs())

    def project_extras(self):
        """Artemis 단독 파일에 함께 넣는 사람이 읽을 수 있는 보조 파일 {경로: 텍스트}: 모델마다 CIF · feff.inp · variables.txt."""
        self._store_current()
        out = {}
        for n, m in enumerate(self.models, 1):
            base = 'models/%02d_%s/' % (n, ''.join(c if c.isalnum() or c in '-_.' else '_' for c in m['name']))
            try:
                if m.get('kind') == 'shell':
                    fc, _ = feff.build_shell_cluster(m['absorber'], m['shells'])
                    ms = False
                else:
                    out[base + 'structure.cif'] = str(m['structure'].to(fmt='cif'))
                    fc = feff.build_cluster(m['structure'], m['sites'][m['site']][0], m['radius'], mix=self._mix_arg(m.get('mix')))
                    ms = bool(m['ms'])
                out[base + 'feff.inp'] = feff.feff_input(fc, edge=m['edge'], ms=ms)
            except Exception as e:
                out[base + 'feff_inp_error.txt'] = '%s: %s\n' % (type(e).__name__, e)
            lines = [tx('# %s — guess / def / set / skip  (이름  종류  식·시작값)') % m['name']]
            for v in m.get('pm', {}).get('vars', []):
                lines.append('%s	%s	%s' % (v['name'], v['kind'], v['expr']))
            lines += ['', tx('# 경로 입력 (경로 번호: ✔ N S0² ΔE0 ΔR σ² Ei 3rd 4th)')]
            for k, r in sorted(m.get('pm', {}).get('rows', {}).items()):
                lines.append('%s	%s	%s' % (k, '✔' if r.get('include') else '-', '	'.join(str(r.get(c, '')) for c in pm.KEYS)))
            out[base + 'variables.txt'] = '\n'.join(lines) + '\n'
        return out

    def load_project_state(self, d, replace=True):
        """project_state() 의 결과로 모델 목록을 복원한다. replace=True 면 기존 모델을 모두 지우고, False 면 뒤에 덧붙인다.
        FEFF 는 마지막에 선택한 모델 하나만 돌린다(자동 실행이 켜져 있을 때). 복원한 모델 수를 돌려준다."""
        models = (d or {}).get('models') or []
        if replace:
            self._busy = True
            while self.models:
                self.models.pop()
                self.model_list.takeItem(self.model_list.count() - 1)
            self._busy = False
            self.cur_model = -1
            self.remove_model_empty_state()
            pf = (d or {}).get('prefs')                                 # 모델이 없는 상태에서 설정을 먼저 적용(모델을 다시 만들지 않게)
            if pf:
                try:
                    self.set_prefs(pf)
                except Exception:
                    pass
        else:
            self._store_current()
        added = 0
        for md in models:
            m = {k: copy.deepcopy(v) for k, v in md.items() if k != 'cif'}
            m['pm'] = dict(vars=copy.deepcopy(md.get('pm', {}).get('vars', [])),
                           rows={int(k): copy.deepcopy(v) for k, v in md.get('pm', {}).get('rows', {}).items()})
            m['ran'] = False
            if m.get('kind') != 'shell':
                try:
                    st = feff.load_structure_text(md['cif'])
                    m['structure'], m['sites'] = st, feff.absorber_sites(st)
                    m['site'] = min(int(m.get('site', 0)), len(m['sites']) - 1)
                except Exception as e:
                    self.log.appendPlainText(tx('모델 %s 를 복원하지 못했습니다: %s') % (m.get('name'), e))
                    continue
            else:
                m.update(structure=None, sites=[])
            self._append_model_item(m)
            added += 1
        if added:
            first = len(self.models) - added
            cur = int((d or {}).get('current', 0))
            cur = first + (cur if 0 <= cur < added else 0) if replace else len(self.models) - 1
            self.cur_model = -1
            self.model_list.setCurrentRow(cur)                          # → select_model
        return added

    def remove_model_empty_state(self):
        """모델이 하나도 없을 때의 빈 화면 상태(remove_model 의 마지막 가지와 같다)."""
        self.structure, self.cluster, self.display_cluster, self.result, self.sites = None, None, None, None, []
        self.shell_mode = False
        self.shell_bar.hide()
        self.shell_tab.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.shell_hint.setText('')
        self.file_lab.setText(tx('(CIF 를 불러오거나 New shell model 로 시작하세요)'))
        self.info.setText('')
        self.cmb_site.clear()
        self._fill_elements(None)
        self.shell_tab.setRowCount(0)
        self.vars, self.rows = [], {}
        self._rebuild_path_table()
        self._fill_var_table()
        self.log.clear()
        self._set_enabled(False)
        self.model_count.setText('0 models')
        self.cluster_changed.emit(None)

    def _append_model_item(self, m):
        """모델 dict 를 목록에 넣고 항목을 만든다(선택·FEFF 실행은 하지 않는다)."""
        self.models.append(m)
        if m.get('kind') == 'shell':
            it = _model_item(m['name'], m['absorber'] + '–' + ','.join('%s×%g' % (s['sym'], s['n']) for s in m['shells']))
        else:
            it = _model_item(m['name'], m['structure'].composition.reduced_formula)
        it.setToolTip(m.get('path') or tx('CIF 없는 껍질 모델'))
        self._busy = True
        self.model_list.addItem(it)
        self._busy = False
        self.model_count.setText('%d model%s' % (len(self.models), '' if len(self.models) == 1 else 's'))
        return it

    def _edit_model_name(self, item):
        item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
        self.model_list.editItem(item)

    def rename_model(self, i, name):
        """모델 i 의 이름을 바꾼다(목록 글자의 이름 부분만 교체). 빈 이름이거나 같으면 무시하고 성공 여부를 돌려준다."""
        name = (name or '').strip()
        if not 0 <= i < len(self.models) or not name or name == self.models[i]['name']:
            return False
        it = self.model_list.item(i)
        old = self.models[i]['name']
        summary = it.data(QtCore.Qt.UserRole)
        if summary is None:
            text = it.text()
            summary = text[len(old):].strip() if text.startswith(old) else ''
        it.setText(name if not summary or name.strip() == summary.strip() else '%s   %s' % (name, summary))
        it.setData(QtCore.Qt.UserRole, summary)
        self.models[i]['name'] = name
        if i == self.cur_model:
            self.file_lab.setText(name)
        return True

    def duplicate_model(self, i=None):
        """모델 항목을 복제해 목록 끝에 추가하고 선택한다 — 구조·흡수 원자·edge·반경·MS·껍질·Variables·경로 입력을 모두 복사하므로
        복제본에서 조건을 바꿔 가며 서로 다른 피팅을 해 볼 수 있다. 복제된 모델(dict)을 돌려준다(없으면 None)."""
        if i is None:
            i = self.model_list.currentRow()
        if not 0 <= i < len(self.models):
            return None
        self._store_current()
        src = self.models[i]
        m = {k: (v if k == 'structure' else copy.deepcopy(v)) for k, v in src.items()}        # 구조는 읽기 전용이라 공유
        base = src['name'].split(' (copy')[0]
        names = {x['name'] for x in self.models}
        n = 1
        while (base + ' (copy)' if n == 1 else '%s (copy %d)' % (base, n)) in names:
            n += 1
        m['name'] = base + (' (copy)' if n == 1 else ' (copy %d)' % n)
        m['ran'] = False
        self.models.append(m)
        if m.get('kind') == 'shell':
            it = _model_item(m['name'], m['absorber'] + '–' + ','.join('%s×%g' % (s['sym'], s['n']) for s in m['shells']))
        else:
            it = _model_item(m['name'], m['structure'].composition.reduced_formula)
        it.setToolTip(tx('%s 의 복제본') % src['name'])
        self.model_list.addItem(it)
        self.model_count.setText('%d model%s' % (len(self.models), '' if len(self.models) == 1 else 's'))
        self.model_list.setCurrentRow(len(self.models) - 1)           # → select_model
        return m

    def remove_model(self, i):
        if not 0 <= i < len(self.models):
            return False
        self._busy = True
        self.models.pop(i)
        self.model_list.takeItem(i)
        self._busy = False
        self.model_count.setText('%d model%s' % (len(self.models), '' if len(self.models) == 1 else 's'))
        self.cur_model = -1
        if self.models:
            self.model_list.setCurrentRow(min(i, len(self.models) - 1))
            self.select_model(self.model_list.currentRow())
        else:
            self.structure, self.cluster, self.display_cluster, self.result, self.sites = None, None, None, None, []
            self.shell_mode = False
            self.shell_bar.hide()
            self.shell_tab.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
            self.shell_hint.setText('')
            self.file_lab.setText(tx('(CIF 를 불러오거나 New shell model 로 시작하세요)'))
            self.info.setText('')
            self.cmb_site.clear()
            self._fill_elements(None)
            self.shell_tab.setRowCount(0)
            self.vars, self.rows = [], {}
            self._rebuild_path_table()
            self._fill_var_table()
            self.log.clear()
            self._set_enabled(False)
            self.cluster_changed.emit(None)
        return True

    def _model_menu(self, pos):
        it = self.model_list.itemAt(pos)
        if it is None:
            return
        m = W.QMenu(self)
        m.addAction('Duplicate this model', lambda: self.duplicate_model(self.model_list.row(it)))
        m.addAction('Remove this model', lambda: self.remove_model(self.model_list.row(it)))
        m.exec(self.model_list.viewport().mapToGlobal(pos))

    # 껍질 모델(CIF 없음) ---------------------------------------------------------------
    def new_shell_model(self, absorber='Fe', shells=None, name=None, edge='K'):
        """CIF 없이 흡수 원자와 껍질(원소·N·R)을 직접 입력하는 모델을 Model groups 에 추가하고 선택한다."""
        if shells is None:
            shells = [dict(sym='O', n=6, r=2.0)]
        n = 1 + sum(1 for m in self.models if m.get('kind') == 'shell')
        m = dict(kind='shell', name=name or 'Shell model %d' % n, path=None, structure=None, sites=[], site=0, edge=edge,
                 radius=4.0, ms=False, absorber=absorber, shells=[dict(s) for s in shells], ran=False)
        self.models.append(m)
        it = _model_item(m['name'], absorber + '–' + ','.join('%s×%g' % (s['sym'], s['n']) for s in shells))
        it.setToolTip(tx('CIF 없는 껍질 모델 — Artemis 의 Shells 탭에서 편집'))
        self.model_list.addItem(it)
        self.model_count.setText('%d model%s' % (len(self.models), '' if len(self.models) == 1 else 's'))
        self.model_list.setCurrentRow(len(self.models) - 1)           # → select_model
        return m

    def _select_shell_model(self, m):
        self.shell_mode = True
        self.structure, self.sites = None, []
        self.file_lab.setText(m['name'])
        self.file_lab.setToolTip(tx('CIF 없는 껍질 모델'))
        self.info.setText(tx('Shell model — Shells 탭에서 흡수 원자와 껍질(원소·N·R)을 편집합니다. 단일 산란 경로만 계산합니다(MS 없음).'))
        self._busy = True
        self.cmb_site.clear()
        self.cmb_edge.setCurrentText(m['edge'])
        self.chk_ms.setChecked(False)
        self.shell_abs.setText(m.get('absorber', 'Fe'))
        self._busy = False
        self.shell_bar.show()
        self.shell_tab.setEditTriggers(W.QAbstractItemView.DoubleClicked | W.QAbstractItemView.EditKeyPressed | W.QAbstractItemView.AnyKeyPressed)
        self.shell_tab.setHorizontalHeaderLabels(['Element', 'N', 'R (Å)', 'Rel. amp'])
        self._fill_shell_table(m.get('shells', []))
        self._set_enabled(True)
        self.tabs.setCurrentWidget(self.shell_page)
        self.rebuild_cluster()
        if self.chk_auto.isChecked() and self.cluster is not None:
            self.run_feff()

    def _fill_shell_table(self, shells):
        tb = self.shell_tab
        self._shell_busy = True
        tb.blockSignals(True)
        try:
            tb.setRowCount(len(shells))
            for r, s in enumerate(shells):
                for c, v in enumerate((str(s['sym']), '%g' % float(s['n']), '%g' % float(s['r']))):
                    it = W.QTableWidgetItem(v)
                    if c:
                        it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                    tb.setItem(r, c, it)
        finally:
            tb.blockSignals(False)
            self._shell_busy = False

    def _shell_data(self, strict=True):
        """껍질 표 → [dict(sym, n, r)]. strict=True 면 잘못된 칸이 있을 때 ValueError(칸을 빨갛게 표시), False 면 읽을 수 있는 것만."""
        out, bad = [], []
        tb = self.shell_tab
        for r in range(tb.rowCount()):
            cells = [tb.item(r, c).text().strip() if tb.item(r, c) is not None else '' for c in range(3)]
            problem = None
            try:
                sym, n, rr = cells[0], float(cells[1]), float(cells[2])
                if not feff.element_ok(sym):
                    problem = (0, tx('원소 기호가 올바르지 않습니다'))
                elif not n > 0:
                    problem = (1, tx('N 은 0 보다 커야 합니다'))
                elif not 0.5 <= rr <= 10.0:
                    problem = (2, tx('R 은 0.5 ~ 10 Å 범위여야 합니다'))
            except ValueError:
                problem = (1 if cells[1] and not cells[1].replace('.', '', 1).isdigit() else 2, tx('숫자가 아닙니다'))
            for c in range(3):
                it = tb.item(r, c)
                if it is not None:
                    it.setBackground(QtGui.QBrush(QtGui.QColor('#ffd6d6' if problem and problem[0] == c else QtCore.Qt.transparent)))
                    it.setToolTip(problem[1] if problem and problem[0] == c else '')
            if problem:
                bad.append(tx('%d 행: %s') % (r + 1, problem[1]))
            else:
                out.append(dict(sym=sym, n=n, r=rr))
        if bad and strict:
            raise ValueError('; '.join(bad))
        return out

    def _rebuild_shell_cluster(self):
        """껍질 표에서 FEFF 용·3D 용 클러스터를 만든다. 입력이 잘못되면 칸을 빨갛게 표시하고 이전 클러스터를 그대로 둔다."""
        try:
            shells = self._shell_data(strict=True)
            fc, dc = feff.build_shell_cluster(self.shell_abs.text(), shells)
        except ValueError as e:
            self.shell_hint.setText('⚠ %s' % e)
            self.shell_hint.setStyleSheet('color:#b00020')
            return None
        self.shell_hint.setText(tx('흡수 원자 %s · 껍질 %d개 · FEFF 는 껍질마다 단일 산란 경로 1개(degeneracy 1)를 만들고, 경로 표의 N 칸에 배위수가 들어갑니다.') % (
            fc['absorber'], len(shells)))
        self.shell_hint.setStyleSheet('')
        self.cluster, self.display_cluster = fc, dc
        self.result = None
        self._rebuild_path_table()
        self.log.setPlainText(tx('껍질 모델: 흡수 원자 %s, %s') % (fc['absorber'], ', '.join('%s N=%g R=%g Å' % (s['sym'], s['n'], s['r']) for s in shells)))
        self._fill_elements(dc)
        self.cluster_changed.emit(dc)
        return fc

    def _on_shell_edit(self, _item=None):
        if self._shell_busy or not self.shell_mode:
            return
        self._store_current()
        if self.rebuild_cluster() is not None and self.chk_auto.isChecked():
            self.run_feff()

    def _on_shell_abs(self):
        if self.shell_mode and not self._busy:
            self._on_shell_edit()

    def add_shell(self, sym='O', n=1, r=None):
        """껍질 한 줄을 더한다(R 기본값: 마지막 껍질 + 0.5 Å)."""
        if not self.shell_mode:
            return False
        tb = self.shell_tab
        if r is None:
            try:
                r = float(tb.item(tb.rowCount() - 1, 2).text()) + 0.5 if tb.rowCount() else 2.0
            except (AttributeError, ValueError):
                r = 2.0
        shells = self._shell_data(strict=False) + [dict(sym=sym, n=n, r=r)]
        self._fill_shell_table(shells)
        self._on_shell_edit()
        return True

    def remove_shell(self, row=None):
        if not self.shell_mode:
            return False
        tb = self.shell_tab
        row = tb.currentRow() if row is None else row
        if not 0 <= row < tb.rowCount():
            return False
        tb.removeRow(row)
        self._on_shell_edit()
        return True

    def _prefill_shell_n(self, force=False):
        """껍질 모델: FEFF 경로(껍질당 degeneracy 1)의 N 칸에 그 껍질의 배위수를 넣는다. 직접 고친 N 은 건드리지 않는다."""
        if not self.shell_mode:
            return
        shells = self._shell_data(strict=False)
        for p in self._paths():
            if p['nleg'] != 2 or not p['legs']:
                continue
            sym = p['legs'][0][4]
            best = min((s for s in shells if s['sym'] == sym), key=lambda s: abs(s['r'] - p['reff']), default=None)
            row = self.rows.get(p['index'])
            if best is None or row is None or abs(best['r'] - p['reff']) > 0.05:
                continue
            if force or row.get('n_auto') or row['n'] == '':
                row['n'] = '%g' % best['n']
                row['n_auto'] = True

    # 클러스터 · FEFF ----------------------------------------------------------------
    def _params_changed(self, *_):
        if not self._busy and (self.structure is not None or self.shell_mode):
            self._store_current()
            if self.rebuild_cluster() is not None and self.chk_auto.isChecked():
                self.run_feff()                                      # 설정을 바꾸면 경로도 바로 다시 만든다(Run FEFF 로 수동 실행도 가능)

    # 혼합 점유(Mix site) ------------------------------------------------------------------
    def _mix_state(self):
        """패널의 Mix 입력 → 모델에 저장할 dict(host, text, absorber), 없으면 None."""
        host = self.cmb_mix_host.currentText()
        if not host or host == '(none)':
            return None
        return dict(host=host, text=self.ed_mix.text().strip(), absorber=self.cmb_mix_abs.currentText())

    @staticmethod
    def _mix_arg(state=None, panel=None):
        """저장된 mix dict → build_cluster 에 넘길 dict(host, fractions, absorber). 잘못된 비율이면 None."""
        state = state if state is not None else panel
        if not state or not state.get('host') or not str(state.get('text', '')).strip():
            return None
        try:
            return dict(host=state['host'], fractions=feff.parse_mix(state['text']), absorber=state.get('absorber'))
        except ValueError:
            return None

    def _load_mix(self, mix, structure):
        """모델의 Mix 설정을 패널에 채운다(구조의 원소 목록이 host 후보)."""
        self.cmb_mix_host.blockSignals(True)
        self.cmb_mix_host.clear()
        self.cmb_mix_host.addItems(['(none)'] + sorted({sp.symbol for sp in structure.composition.elements}))
        mix = mix or {}
        self.cmb_mix_host.setCurrentText(mix.get('host') or '(none)')
        self.cmb_mix_host.blockSignals(False)
        self.ed_mix.setText(mix.get('text', ''))
        self._fill_mix_abs(mix.get('absorber'))

    def _fill_mix_abs(self, keep=None):
        self.cmb_mix_abs.blockSignals(True)
        self.cmb_mix_abs.clear()
        try:
            names = list(feff.parse_mix(self.ed_mix.text())) if self.cmb_mix_host.currentText() not in ('', '(none)') else []
        except ValueError:
            names = []
        self.cmb_mix_abs.addItems(names)
        if keep in names:
            self.cmb_mix_abs.setCurrentText(keep)
        self.cmb_mix_abs.setEnabled(bool(names) and not self.shell_mode)
        self.cmb_mix_abs.blockSignals(False)

    def _mix_changed(self, *_):
        if self._busy:
            return
        if self.cmb_mix_host.currentText() not in ('', '(none)') and not self.ed_mix.text().strip():
            self.ed_mix.setText('%s 1' % self.cmb_mix_host.currentText())          # 비율을 비워 두면 그 원소 100%
        try:
            if self.ed_mix.text().strip():
                feff.parse_mix(self.ed_mix.text())
            self.ed_mix.setStyleSheet('')
        except ValueError as e:
            self.ed_mix.setStyleSheet('border:1px solid #d03a3a')
            self.ed_mix.setToolTip(str(e))
        self._fill_mix_abs(self.cmb_mix_abs.currentText())
        self._params_changed()

    def rebuild_cluster(self):
        if self.shell_mode:
            return self._rebuild_shell_cluster()
        if self.structure is None or self.cmb_site.currentIndex() < 0:
            return None
        try:
            self.cluster = feff.build_cluster(self.structure, self.cmb_site.currentData(), self.spin_r.value(), mix=self._mix_arg(self._mix_state()))
        except Exception as e:
            W.QMessageBox.warning(self, 'FEFF cluster', str(e))
            return None
        self.result = None
        self._rebuild_path_table()
        sh = feff.shells(self.cluster)
        self.shell_tab.setRowCount(len(sh))
        for r, (sym, n, d) in enumerate(sh):
            for c, v in enumerate((sym, str(n), '%.4f' % d)):
                it = W.QTableWidgetItem(v)
                if c:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.shell_tab.setItem(r, c, it)
        self.log.setPlainText(tx('클러스터: 흡수 원자 %s, 반경 %.1f Å, 원자 %d개(%s)') % (
            self.cluster['absorber'], self.cluster['radius'], self.cluster['n_atoms'], ', '.join(self.cluster['elements'])))
        self.display_cluster = self.cluster
        self._fill_elements(self.cluster)
        self.cluster_changed.emit(self.cluster)
        return self.cluster

    def run_feff(self):
        """현재 클러스터로 feff.inp 를 쓰고 FEFF6L 을 돌려 경로 목록을 채운다."""
        if self.cluster is None and self.rebuild_cluster() is None:
            return None
        W.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            res = feff.run_feff6(self.cluster, self.cmb_edge.currentText(), ms=self.chk_ms.isChecked())
        finally:
            W.QApplication.restoreOverrideCursor()
        self.result = res
        paths = res['paths']
        self._sync_rows(paths)
        self._rebuild_path_table()
        self.log.setPlainText(res['message'] + '\n\n' + res['log'][-3000:])
        self.lab_run.setText(re.sub(r' \([^)]*\)', '', res['message'], count=1))
        if self.tabs.currentWidget() is not self.setup_page or not paths:         # Setup 탭에서 고치는 중이면 그 자리에 머문다
            self.tabs.setCurrentWidget(self.paths_page if paths else self.log)
        self.cluster_changed.emit(self.display_cluster or self.cluster)
        self._update_shell_amp()
        return res

    def _update_shell_amp(self):
        """Shells 표의 'Rel. amp' 열: 1st shell(첫 줄) 대비 EXAFS 신호 크기 — FEFF 경로 파일(feffNNNN.dat)에서 계산한다."""
        tb = self.shell_tab
        paths = [p for p in self._paths() if p.get('nleg') == 2]
        wd = (self.result or {}).get('workdir')
        amps = []
        for r in range(tb.rowCount()):
            a = None
            try:
                n, d = float(tb.item(r, 1).text()), float(tb.item(r, 2).text())
                best = min(paths, key=lambda p: abs(p['reff'] - d), default=None)
                if best is not None and abs(best['reff'] - d) < 0.1 and wd:
                    a = feff.path_amplitude(os.path.join(wd, 'feff%04d.dat' % best['index']), n, best['reff'])
            except (AttributeError, ValueError):
                pass
            amps.append(a)
        ref = amps[0] if amps and amps[0] else None
        tb.blockSignals(True)
        try:
            for r, a in enumerate(amps):
                it = W.QTableWidgetItem('' if ref is None or a is None else '%.2f' % (a / ref))
                it.setFlags(QtCore.Qt.ItemIsEnabled)
                it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                tb.setItem(r, 3, it)
        finally:
            tb.blockSignals(False)

    # 실행 취소 지원 ---------------------------------------------------------------------
    @contextlib.contextmanager
    def _edit(self, desc):
        """변수·경로 입력을 바꾸는 구간. 가장 바깥 구간이 끝날 때 상태가 달라졌으면 undo_state 를 낸다(안쪽 구간은 합쳐진다)."""
        if self._edit_depth:
            yield
            return
        before = (copy.deepcopy(self.vars), copy.deepcopy(self.rows))
        self._edit_depth += 1
        try:
            yield
        finally:
            self._edit_depth -= 1
            after = (copy.deepcopy(self.vars), copy.deepcopy(self.rows))
            if after != before:
                self.undo_state.emit(desc, before, after)

    def restore_pm(self, state):
        """저장해 둔 (변수, 경로 입력) 상태로 되돌린다(실행 취소/다시 실행에서 부른다)."""
        self._edit_depth += 1
        try:
            self.vars, self.rows = copy.deepcopy(state[0]), copy.deepcopy(state[1])
            self._fill_var_table()
            self._rebuild_path_table()
        finally:
            self._edit_depth -= 1

    # 경로 표 ---------------------------------------------------------------------------
    def _paths(self):
        return self.result['paths'] if self.result else []

    def _fields(self):
        return list(FIELDS)

    def _sync_rows(self, paths):
        """FEFF 를 다시 돌린 뒤: 같은 번호·같은 Reff 의 경로는 입력을 유지하고, 새 경로는 빈 행으로 만든다."""
        rows = {}
        for p in paths:
            old = self.rows.get(p['index'])
            if old is not None and abs(old.get('reff', p['reff']) - p['reff']) < 1e-3:
                rows[p['index']] = old
            else:
                r = pm.new_row(p)
                r.update(label=pm.default_label(p), reff=p['reff'])
                rows[p['index']] = r
        self.rows = rows
        self._prefill_shell_n()

    def set_show_advanced(self, on):
        self.show_adv = bool(on)
        self._rebuild_path_table()

    @_edits('Include paths')
    def set_all_included(self, on):
        before = self._used_vars()
        for p in self._paths():
            self.rows[p['index']]['include'] = bool(on)
        self._sync_skip(before)
        self._rebuild_path_table()

    def _used_vars(self):
        """포함(✔)한 경로의 칸이 직접·간접으로 쓰는 변수 이름 집합."""
        texts = [str(r.get(k, '')) for i, r in self.rows.items() if r.get('include') for k in pm.KEYS]
        return pm.used_names(self.vars, texts)

    def _sync_skip(self, before):
        """경로 ✔ 변경 뒤: 더는 포함된 경로가 쓰지 않게 된 guess 변수는 skip 으로, 다시 쓰이게 된 자동 skip 변수는 원래 종류로 되돌린다."""
        after = self._used_vars()
        changed = []
        for v in self.vars:
            n = v['name']
            if v['kind'] in pm.FREE and n in before and n not in after:
                v['kind'], v['was'] = 'skip', v['kind']
                changed.append(n)
            elif v['kind'] == 'skip' and v.get('was') and n in after:
                v['kind'] = v.pop('was')
                changed.append(n)
        if changed:
            self._fill_var_table()
            self.log.appendPlainText(tx('경로 ✔ 변경에 따라 변수 %s 의 종류를 자동으로 바꿨습니다(skip ↔ guess).') % ', '.join(changed))

    def _rebuild_path_table(self):
        tb, paths, fields = self.path_tab, self._paths(), self._fields()
        sel = self._selected_path_indices()
        self._filling = True
        tb.blockSignals(True)
        try:
            tb.clear()
            tb.setSelectionBehavior(W.QAbstractItemView.SelectRows)
            tb.setRowCount(len(paths))
            tb.setColumnCount(len(fields))
            tb.setHorizontalHeaderLabels([t for _, t in fields])
            tb.verticalHeader().setVisible(False)            # 경로 번호는 보이지 않는다
            tb.horizontalHeader().setStretchLastSection(False)
            for pi, p in enumerate(paths):
                row = self.rows[p['index']]
                for fi, (key, title) in enumerate(fields):
                    it = W.QTableWidgetItem()
                    it.setData(ROLE_PATH, pi)
                    it.setData(ROLE_KEY, key)
                    flags = QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEnabled
                    if key == 'use':
                        flags |= QtCore.Qt.ItemIsUserCheckable
                        it.setCheckState(QtCore.Qt.Checked if row['include'] else QtCore.Qt.Unchecked)
                    elif key == 'legs':
                        it.setText(str(p['nleg']))
                        it.setTextAlignment(QtCore.Qt.AlignCenter)
                    elif key == 'reff':
                        it.setText('%.3f' % p['reff'])
                        it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                    else:
                        flags |= QtCore.Qt.ItemIsEditable
                        it.setText(row['label'] if key == 'label' else row[key])
                        if key != 'label':
                            it.setData(ROLE_HINT, '%g' % (p['degen'] if key == 'n' else pm.DEFAULTS[key]))
                    it.setFlags(flags)
                    tb.setItem(pi, fi, it)
            for fi, (key, title) in enumerate(fields):
                tb.setColumnHidden(fi, key in ADVANCED and not self.show_adv)
                tb.setColumnWidth(fi, {'use': 34, 'legs': 42, 'reff': 62, 'label': 78}.get(key, 60))
        finally:
            tb.blockSignals(False)
            self._filling = False
        self._refresh_cells()
        if sel:
            self._select_paths(sel)

    def _item_path_key(self, it):
        pi, key = it.data(ROLE_PATH), it.data(ROLE_KEY)
        paths = self._paths()
        if pi is None or key is None or not 0 <= pi < len(paths):
            return None, None
        return paths[pi]['index'], key

    def cell_item(self, path_index, key):
        """경로 번호·칸 이름으로 표의 항목을 찾는다(방향에 상관없이)."""
        for r in range(self.path_tab.rowCount()):
            for c in range(self.path_tab.columnCount()):
                it = self.path_tab.item(r, c)
                if it is not None and it.data(ROLE_KEY) == key and self._item_path_key(it)[0] == path_index:
                    return it
        return None

    @_edits('Edit path cell')
    def _on_cell_changed(self, it):
        if self._filling:
            return
        idx, key = self._item_path_key(it)
        if idx is None:
            return
        row = self.rows[idx]
        if key == 'use':
            before = self._used_vars()
            row['include'] = it.checkState() == QtCore.Qt.Checked
            self._sync_skip(before)
        elif key == 'label':
            row['label'] = it.text().strip()
        elif key in pm.KEYS:
            row[key] = it.text().strip()
            if key == 'n':
                row['n_auto'] = False                                      # 직접 고친 N 은 껍질 표가 바뀌어도 덮어쓰지 않는다
            self._auto_register(row[key], key, idx)
        self._refresh_cells()

    def _auto_register(self, text, key, path_index):
        """칸 입력(변수 이름 하나 또는 수식)에 아직 없는 변수 이름이 있으면 Variables 에 guess 로 자동 등록한다.
        시작값: S0²=0.9, σ²=0.003, N=경로 degeneracy, 그 밖 0(Variables 탭에서 바꿀 수 있음). 함수 이름(sqrt 등)·pi 는 등록하지 않는다.
        등록한 이름들의 목록을 돌려준다."""
        names = pm.expr_names(text)
        known = {v['name'] for v in self.vars}
        new = [n for n in names if n not in known]
        if not new:
            return []
        path = next((p for p in self._paths() if p['index'] == path_index), None)
        val = pm.guess_start(key, path)
        for n in new:
            self.vars.append(dict(name=n, kind='guess', expr='%g' % val))
        self._fill_var_table()
        self.log.appendPlainText(tx('변수 %s 를 guess 로 자동 등록했습니다(시작값 %g) — Variables 탭에서 바꿀 수 있습니다.') % (
            ', '.join('"%s"' % n for n in new), val))
        return new

    def _refresh_cells(self):
        """칸 색으로 상태를 보인다: 숫자=기본색, 변수=파랑, 수식=초록, 오류=빨간 배경(툴팁에 이유), 빈 칸=회색 기본값."""
        values, errs = pm.eval_variables(self.vars)
        names = {v['name'] for v in self.vars}
        paths = {p['index']: p for p in self._paths()}
        self._filling = True
        try:
            for r in range(self.path_tab.rowCount()):
                for c in range(self.path_tab.columnCount()):
                    it = self.path_tab.item(r, c)
                    if it is None:
                        continue
                    idx, key = self._item_path_key(it)
                    if key not in pm.KEYS:
                        continue
                    kind, val, msg = pm.classify(self.rows[idx][key], values, names)
                    it.setBackground(QtGui.QBrush(QtGui.QColor(COL_ERR if kind == 'error' else QtCore.Qt.transparent)))
                    it.setForeground(QtGui.QBrush(QtGui.QColor({'var': COL_VAR, 'expr': COL_EXPR, 'error': '#b00020'}.get(kind, '#222222'))))
                    it.setToolTip(msg if kind == 'error' else ('= %.6g' % val if val is not None and kind in ('var', 'expr') else
                                                               tx('기본값 %s') % it.data(ROLE_HINT) if kind == 'default' else ''))
        finally:
            self._filling = False

    def cell_status(self, path_index, key):
        """(종류, 값, 메시지) — 시험·검증용."""
        values, _ = pm.eval_variables(self.vars)
        return pm.classify(self.rows[path_index][key], values, {v['name'] for v in self.vars})

    def resolved(self):
        """포함(✔)한 경로의 Larch 파라미터 값 [(경로, {키: 값}, [오류])]."""
        values, _ = pm.eval_variables(self.vars)
        names = {v['name'] for v in self.vars}
        return [(p, ) + pm.resolve(self.rows[p['index']], p, values, names) for p in self._paths() if self.rows[p['index']]['include']]

    def _selected_path_indices(self):
        paths = self._paths()
        if not paths:
            return []
        tb = self.path_tab
        idxs = set()
        for i in tb.selectedIndexes():
            it = tb.item(i.row(), i.column())
            if it is not None and it.data(ROLE_PATH) is not None and 0 <= it.data(ROLE_PATH) < len(paths):
                idxs.add(paths[it.data(ROLE_PATH)]['index'])
        return sorted(idxs)

    def _select_paths(self, path_indices):
        tb = self.path_tab
        tb.blockSignals(True)
        tb.clearSelection()
        for i in path_indices:
            it = self.cell_item(i, 'legs')
            if it is not None:
                tb.selectRow(it.row())
        tb.blockSignals(False)

    def _on_path_row(self):
        sel = self._selected_path_indices()
        if not sel or self.result is None:
            self.path_selected.emit(None)
            return
        pth = next(p for p in self.result['paths'] if p['index'] == sel[0])
        self.path_selected.emit([(0.0, 0.0, 0.0)] + [(x, y, z) for x, y, z, _, _ in pth['legs']])

    def _path_menu(self, pos):
        """우클릭: 선택한 칸에 변수 넣기 / 비우기 / 새 변수(guess·def·set)."""
        tb = self.path_tab
        items = [tb.item(i.row(), i.column()) for i in tb.selectedIndexes()]
        items = [it for it in items if it is not None and it.data(ROLE_KEY) in pm.KEYS]
        cur = tb.itemAt(pos)
        if not items and cur is not None and cur.data(ROLE_KEY) in pm.KEYS:
            items = [cur]
        if not items:
            return
        self._build_path_menu(items, cur).exec(tb.viewport().mapToGlobal(pos))

    def _build_path_menu(self, items, cur=None):
        """경로 표 우클릭 메뉴(시험에서 exec 없이 확인할 수 있게 따로 만든다)."""
        m = W.QMenu(self)
        vm = m.addMenu('Use variable')
        for v in self.vars:
            vm.addAction(v['name'], lambda n=v['name']: self.set_cells(items, n))
        vm.setEnabled(bool(self.vars))
        m.addAction('Clear (default)', lambda: self.set_cells(items, ''))
        m.addAction('Apply this path\'s parameters to checked paths', lambda: self.apply_current_to('checked', source=cur))
        m.addAction('Apply this path\'s parameters to all paths', lambda: self.apply_current_to('all', source=cur))
        m.addSeparator()
        m.addAction('New guess variable', lambda: self._new_guess_for(items))
        m.addAction('New def variable (expression)…', lambda: self._new_def_for(items[0]))
        m.addAction('New set variable (fixed)…', lambda: self._new_set_for(items[0]))
        return m

    @_edits('Set path cells')
    def set_cells(self, items, text):
        """선택한 칸들에 같은 텍스트(변수 이름·수식·숫자)를 넣는다."""
        for it in items:
            idx, key = self._item_path_key(it)
            if idx is not None and key in pm.KEYS:
                self.rows[idx][key] = text
                self._auto_register(text, key, idx)
        self._rebuild_path_table()

    def _auto_name(self, it):
        idx, key = self._item_path_key(it)
        base = {'n': 'n', 's02': 'amp', 'e0': 'enot', 'dr': 'dr', 'ss': 'ss', 'ei': 'ei', 'c3': 'c3', 'c4': 'c4'}[key]
        names = {v['name'] for v in self.vars}
        name = '%s_p%d' % (base, idx)
        k = 2
        while name in names:
            name = '%s_p%d_%d' % (base, idx, k)
            k += 1
        return name

    def new_variable_for(self, it, kind, expr=None):
        name = self._auto_name(it)
        self.add_variable(name, kind, '0' if expr is None else expr, refresh=False)
        return name

    def _new_guess_for(self, items):
        with self._edit('New guess variable'):
            self.set_cells(items, self.new_variable_for(items[0], 'guess'))

    def _new_def_for(self, it):
        t, ok = W.QInputDialog.getText(self, 'New def variable', tx('수식 (예: ss_O1*2 + 0.001):'))
        if ok and t.strip():
            with self._edit('New def variable'):
                self.set_cells([it], self.new_variable_for(it, 'def', t.strip()))

    def _new_set_for(self, it):
        t, ok = W.QInputDialog.getText(self, 'New set variable', tx('고정값:'))
        if ok and t.strip():
            with self._edit('New set variable'):
                self.set_cells([it], self.new_variable_for(it, 'set', t.strip()))

    # 현재 경로의 입력을 다른 경로에 복사 -----------------------------------------------------------
    @_edits('Apply path parameters')
    def apply_current_to(self, scope, source=None):
        """고른(현재) 경로의 N·S0²·ΔE0·ΔR·σ²·Ei·3rd·4th 입력을 scope 의 다른 경로에 똑같이 넣는다.
        scope: 'checked'(체크(✔)한 경로) 또는 'all'(모든 경로). 라벨과 ✔ 는 건드리지 않는다. 입력을 받은 경로 수를 돌려준다(원본이 없으면 -1)."""
        if source is not None and hasattr(source, 'data'):               # 우클릭한 칸의 경로
            src, _ = self._item_path_key(source)
        else:
            sel = self._selected_path_indices()
            src = sel[0] if sel else None
        if src is None or src not in self.rows:
            self.log.appendPlainText(tx('입력을 복사할 경로를 먼저 표에서 선택하세요.'))
            return -1
        srow = self.rows[src]
        targets = [i for i, r in self.rows.items() if i != src and (scope == 'all' or r['include'])]
        for i in targets:
            for k in pm.KEYS:
                self.rows[i][k] = srow[k]
        self._rebuild_path_table()
        self.log.appendPlainText(tx('경로 %d 의 파라미터 입력을 %s %d개 경로에 적용했습니다.') % (
            src, tx('모든') if scope == 'all' else tx('체크한'), len(targets)))
        return len(targets)

    # 피팅 ------------------------------------------------------------------------------
    def _fit_section(self, v, title, layout):
        """Fit 화면의 접히는 구역(Athena 설정 패널의 구역 머리글과 같은 방식): 머리글을 누르면 본문이 접히고 펴진다."""
        from .settings_panel import _SectionHeader
        h = _SectionHeader(title)
        v.addWidget(h)
        body = W.QWidget()
        layout.setContentsMargins(2, 2, 2, 6)
        body.setLayout(layout)
        v.addWidget(body)
        h.attach(body)
        return h

    def _build_fit_tab(self):
        """Fit 설정 카드(그래프 영역 맨 위): 첫 줄 실행 버튼, 그 아래 두 열 — [Fitting range · k-weight] | [Options].
        결과 표(Parameters · Correlation · Datasets · Report)는 따로 self.results_box 로 만든다(그래프 아래 카드)."""
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        run_row = W.QHBoxLayout()
        run_row.setSpacing(6)
        ft = W.QLabel('Fit')
        ft.setObjectName('cardTitle')
        run_row.addWidget(ft)
        self.btn_fit = W.QPushButton('Run fit')
        self.btn_fit.setObjectName('primary')
        self.btn_fit.setToolTip(tx('포함(✔)한 경로와 변수로 Larch feffit 를 실행합니다. 대상은 Data groups 에서 체크한 그룹(없으면 선택한 그룹들, 그것도 없으면 현재 그룹)입니다. 둘 이상이면 먼저 확인을 묻습니다.'))
        self.btn_fit.clicked.connect(self.run_fit)
        run_row.addWidget(self.btn_fit)
        self.btn_fit_clear = W.QPushButton('Clear')
        self.btn_fit_clear.setToolTip(tx('대상 그룹의 피팅 결과를 지웁니다.'))
        self.btn_fit_clear.clicked.connect(self.clear_fit)
        run_row.addWidget(self.btn_fit_clear)
        self.btn_fit_apply = W.QPushButton('Best → vars')
        self.btn_fit_apply.setToolTip(tx('피팅된 값을 guess 변수의 시작값으로 되돌려 넣습니다. 여러 데이터를 피팅했으면 데이터마다 자기 베스트 값을 기억해, 다시 피팅할 때 각 데이터가 자기 값에서 시작합니다(변수 표에는 지금 보는 데이터의 값이 보입니다).'))
        self.btn_fit_apply.clicked.connect(lambda *_: self.apply_best_fit())
        run_row.addWidget(self.btn_fit_apply)
        self.fit_stats = W.QLabel(tx('피팅 전'))
        self.fit_stats.setObjectName('muted')
        self.fit_stats.setWordWrap(True)
        run_row.addWidget(self.fit_stats, 1)
        v.addLayout(run_row)
        cols = W.QHBoxLayout()
        cols.setSpacing(18)
        v.addLayout(cols)

        def column():
            c = W.QVBoxLayout()
            c.setSpacing(2)
            cols.addLayout(c)
            return c
        E = lambda t, wd=52: self._fit_edit(t, wd)
        g = W.QGridLayout()
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(4)
        g.addWidget(W.QLabel('k'), 0, 0)
        self.fit_kmin = E('3')
        g.addWidget(self.fit_kmin, 0, 1)
        g.addWidget(W.QLabel('–'), 0, 2)
        self.fit_kmax = E('')
        self.fit_kmax.setPlaceholderText('auto')
        g.addWidget(self.fit_kmax, 0, 3)
        g.addWidget(W.QLabel('dk'), 0, 4)
        self.fit_dk = E('1', 40)
        g.addWidget(self.fit_dk, 0, 5)
        g.addWidget(W.QLabel('R'), 1, 0)
        self.fit_rmin = E('1')
        g.addWidget(self.fit_rmin, 1, 1)
        g.addWidget(W.QLabel('–'), 1, 2)
        self.fit_rmax = E('3')
        g.addWidget(self.fit_rmax, 1, 3)
        for lab, tip in ((self.fit_kmin, 'kmin (Å⁻¹)'), (self.fit_kmax, 'kmax (Å⁻¹)'), (self.fit_rmin, 'rmin (Å)'), (self.fit_rmax, 'rmax (Å)')):
            lab.setToolTip(tip)
        self.fit_window = W.QComboBox()
        self.fit_window.addItems(list(fitmod.WINDOWS))
        self.fit_window.setToolTip(tx('k 공간 창 함수'))
        g.addWidget(self.fit_window, 2, 0, 1, 4)
        self.fit_space = W.QComboBox()
        self.fit_space.addItems(list(fitmod.SPACES))
        self.fit_space.setToolTip(tx('피팅할 공간: R(|χ(R)|·Re·Im) · k · q'))
        g.addWidget(self.fit_space, 2, 4, 1, 2)
        left = column()                                   # 왼쪽 열: Fitting range 아래 k-weight / 오른쪽 열: Options — 카드 폭을 줄여 그래프 영역이 좁은 창에서도 들어가게
        self._fit_section(left, 'Fitting range', g)
        kw = W.QGridLayout()
        kw.setHorizontalSpacing(4)
        kw.setVerticalSpacing(4)
        self.fit_kw = {}
        for i, k in enumerate((1, 2, 3)):
            c = W.QCheckBox(str(k))
            c.setChecked(True)
            self.fit_kw[k] = c
            kw.addWidget(c, 0, i)
        self.fit_kw_other = W.QCheckBox('other')
        kw.addWidget(self.fit_kw_other, 1, 0, 1, 2)
        self.fit_kw_val = E('0.5', 40)
        kw.addWidget(self.fit_kw_val, 1, 2)
        self._fit_section(left, 'k-weight', kw)
        left.addStretch(1)
        opt = W.QVBoxLayout()
        opt.setSpacing(4)
        self.chk_chain = W.QCheckBox('Start each from previous fit')
        self.chk_chain.setToolTip(tx('켜면 앞 그룹의 피팅 결과를 다음 그룹의 시작값으로 씁니다(온도·시간 시리즈처럼 비슷한 데이터에 유리).'))
        opt.addWidget(self.chk_chain)
        self.chk_retry = W.QCheckBox('Retry from scattered starts')
        self.chk_retry.setToolTip(tx('켜면 데이터마다 시작값을 흩뿌려 여러 번 피팅하고, 모든 변수에 오차가 잡힌 결과 중 R-factor 가 가장 낮은 것을 채택합니다. 첫 시도는 현재 시작값입니다. 시작값이 나쁠 때 엉뚱한 곳에 수렴하는 것을 줄여 줍니다(dr_ · ss_ · amp · enot 변수만 흩뿌림, range 변수는 한계 안에서).'))
        self.spin_tries = W.QSpinBox()
        self.spin_tries.setRange(2, 20)
        self.spin_tries.setValue(3)
        self.spin_tries.setSuffix(tx(' 회'))
        self.spin_tries.setToolTip(tx('데이터 하나당 피팅 시도 횟수(첫 시도 포함).'))
        self.spin_tries.setEnabled(False)
        self.chk_retry.toggled.connect(self.spin_tries.setEnabled)
        row = W.QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.chk_retry)
        row.addWidget(self.spin_tries)
        row.addStretch(1)
        opt.addLayout(row)
        self.chk_fit_plot = W.QCheckBox('Plot fit')
        self.chk_fit_plot.setChecked(True)
        self.chk_fit_plot.setToolTip(tx('k·R 그래프에 피팅 곡선(빨강)을 겹쳐 그립니다.'))
        self.chk_fit_paths = W.QCheckBox('Show paths')
        self.chk_fit_paths.setToolTip(tx('경로별 기여 곡선도 함께 그립니다.'))
        row = W.QHBoxLayout()
        row.setSpacing(12)
        for c in (self.chk_fit_plot, self.chk_fit_paths):
            c.toggled.connect(lambda *_: self.fit_view_changed.emit(self.chk_fit_plot.isChecked(), self.chk_fit_paths.isChecked()))
            row.addWidget(c)
        row.addStretch(1)
        opt.addLayout(row)
        right = column()
        self._fit_section(right, 'Options', opt)
        right.addStretch(1)
        cols.addStretch(1)
        # ---- 결과(그래프 아래 카드) ----
        self.results_box = W.QWidget()
        rv = W.QVBoxLayout(self.results_box)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(4)
        self.fit_results = W.QTabWidget()
        self.fit_tab = W.QTableWidget(0, 4)
        self.fit_tab.setHorizontalHeaderLabels(['Variable', 'Value', '± error', 'Init'])
        self.fit_corr = W.QTableWidget(0, 0)                    # 변수별 상관계수(최근에 본 피팅 결과)
        self.fit_corr.setToolTip(tx('피팅 결과의 변수 사이 상관계수. |값|이 1 에 가까우면 두 변수를 따로 정하기 어렵습니다(0.7 이상 주황, 0.9 이상 빨강).'))
        self.fit_summary = W.QTableWidget(0, 3)                  # 일괄 피팅 요약: 그룹마다 한 줄
        self.fit_summary.setHorizontalHeaderLabels(['Group', 'R-factor', 'red χ²'])
        for tb in (self.fit_tab, self.fit_summary, self.fit_corr):
            tb.verticalHeader().setVisible(tb is self.fit_corr)
            tb.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
            tb.setAlternatingRowColors(True)
            tb.horizontalHeader().setStretchLastSection(True)
        self.fit_summary.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.fit_summary.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.fit_summary.itemSelectionChanged.connect(self._on_summary_row)
        self.fit_report = W.QPlainTextEdit()
        self.fit_report.setReadOnly(True)
        f = self.fit_report.font()
        f.setFamily('Consolas')
        self.fit_report.setFont(f)
        self.fit_results.addTab(self.fit_tab, 'Parameters')
        self.fit_results.addTab(self.fit_corr, 'Correlation')
        self.fit_results.addTab(self.fit_summary, 'Datasets')
        self.fit_results.addTab(self.fit_report, 'Report')
        rv.addWidget(self.fit_results, 1)
        return w

    @staticmethod
    def _fit_edit(text, width):
        e = W.QLineEdit(text)
        e.setFixedWidth(width)
        return e

    def fit_settings(self, grp=None):
        """Fit 탭의 설정 → run_fit 의 settings(숫자가 아니면 FitError)."""
        def num(edit, name, allow_blank=False):
            t = edit.text().strip()
            if not t and allow_blank:
                return None
            try:
                return float(t)
            except ValueError:
                raise fitmod.FitError(tx('%s 값이 숫자가 아닙니다: "%s"') % (name, t))
        kmax = num(self.fit_kmax, 'kmax', True)
        if kmax is None and grp is not None and grp.kmax_used:
            kmax = float(grp.kmax_used)
        other = num(self.fit_kw_val, 'other k-weight') if self.fit_kw_other.isChecked() else None
        return dict(kmin=num(self.fit_kmin, 'kmin'), kmax=kmax, dk=num(self.fit_dk, 'dk'), window=self.fit_window.currentText(),
                    rmin=num(self.fit_rmin, 'rmin'), rmax=num(self.fit_rmax, 'rmax'), space=self.fit_space.currentText(),
                    kw=[k for k, c in self.fit_kw.items() if c.isChecked()], other_kw=other)

    def _fit_msg(self, text, error=False):
        self.fit_stats.setText(('⚠ ' if error else '') + text)
        self.fit_stats.setStyleSheet('color:#b00020' if error else '')
        self.fit_report.setPlainText(text)
        self.log.appendPlainText(text)

    # 대상 그룹 ------------------------------------------------------------------------------
    def fit_target_groups(self):
        """피팅할 데이터 그룹들 — Data groups 목록에서 체크한 그룹, 없으면 선택(하이라이트)한 그룹들, 없으면 현재 그룹."""
        return list(self.get_targets())

    def confirm_multi(self, groups):
        """대상이 여러 개일 때 확인을 받는다(아니오면 피팅하지 않는다)."""
        names = [g.name for g in groups]
        shown = ', '.join(names[:6]) + (' …' if len(names) > 6 else '')
        ans = W.QMessageBox.question(
            self, 'Fit', tx('다수의 데이터(%d개)가 선택되었습니다.\n해당 데이터를 모두 이 모델에 피팅합니까?\n\n%s') % (len(groups), shown),
            W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No)
        return ans == W.QMessageBox.Yes

    def confirm_variable_count(self, grp, variables):
        """피팅 전 점검: 피팅할 변수가 독립 데이터 점보다 많거나 같으면 계속할지 묻는다(아니오면 False). 그 외에는 True."""
        items = [(p, self.rows[p['index']]) for p in self._paths() if self.rows[p['index']]['include']]
        try:
            pc = fitmod.precheck(grp.result.k, items, variables, self.fit_settings(grp))
        except Exception:
            return True
        self.last_precheck = pc
        if pc['level'] != 'error':
            return True
        ans = W.QMessageBox.question(
            self, 'Fit', tx('피팅할 변수(%d개)가 독립 데이터 점(%.1f개)보다 많거나 같습니다.\n이 상태의 결과는 믿기 어렵습니다 — 경로를 줄이거나 변수를 묶거나 skip 으로 바꾸거나, R·k 범위를 넓혀 보세요.\n\n그래도 피팅합니까?\n\n변수: %s')
            % (pc['nvar'], pc['nidp'], ', '.join(pc['names'])), W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No)
        return ans == W.QMessageBox.Yes

    # 피팅 실행 ----------------------------------------------------------------------------
    def _fit_one(self, grp, variables):
        """데이터 그룹 하나를 피팅한다. 반환 (결과 dict 또는 None, 메시지). 입력 문제는 FitError 로 메시지에 담는다."""
        if grp is None or grp.result is None:
            return None, tx('피팅할 데이터 그룹이 없습니다. Athena 탭에서 데이터를 불러와 그룹을 선택하세요.')
        items = [(p, self.rows[p['index']]) for p in self._paths() if self.rows[p['index']]['include']]
        try:
            res = fitmod.run_fit(grp.result.k, grp.result.chi, self.result['workdir'], items, variables, self.fit_settings(grp))
        except fitmod.FitError as e:
            return None, str(e)
        except Exception as e:
            return None, tx('피팅 중 오류: %s: %s') % (type(e).__name__, e)
        return res, res['message']

    def _fit_with_retries(self, grp, variables, index=0):
        """_fit_one 에 재시도를 붙인다. 재시도가 꺼져 있으면 한 번만 피팅한다. 켜져 있으면 첫 시도는 주어진 시작값, 나머지는 시작값을 흩뿌려
        시도하고, 모든 변수에 오차가 잡힌 결과 중 R-factor 가 가장 낮은 것을(없으면 R-factor 가 가장 낮은 것을) 돌려준다. 반환 (결과, 메시지, 시도 횟수)."""
        res, msg = self._fit_one(grp, variables)
        if not self.chk_retry.isChecked():
            return res, msg, 1
        import numpy as np
        rng = np.random.default_rng(1000 + index)
        tries = [(res, msg)]
        for _ in range(self.spin_tries.value() - 1):
            tries.append(self._fit_one(grp, pm.scatter_start(variables, rng)))
        good = [t for t in tries if t[0] is not None]
        if not good:
            return res, msg, len(tries)
        clean = [t for t in good if all(p['stderr'] is not None for p in t[0]['params'] if p['kind'] in pm.FREE)]
        r, m = min(clean or good, key=lambda t: t[0]['stats']['rfactor'])
        return r, m, len(tries)

    def run_fit(self):
        """대상 그룹(체크한 그룹들, 없으면 현재 그룹)을 포함(✔)한 FEFF 경로와 변수로 피팅한다. 그룹마다 따로 피팅해 `group.fit` 에 붙이고,
        여러 개면 요약 표에 모은다. 그룹 하나면 그 결과 dict(실패하면 None), 여러 개면 결과 목록(실패한 그룹은 None)을 돌려준다."""
        groups = self.fit_target_groups()
        if not groups:
            self._fit_msg(tx('피팅할 데이터 그룹이 없습니다. Athena 탭에서 데이터를 불러와 그룹을 선택하세요.'), True)
            return None
        if self.result is None or not self.result.get('paths'):
            self._fit_msg(tx('FEFF 경로가 없습니다. CIF 를 불러오고 Run FEFF 를 먼저 실행하세요.'), True)
            return None
        if len(groups) > 1 and not self.confirm_multi(groups):          # "다수의 데이터가 선택되었습니다 …" 경고
            self.fit_stats.setText(tx('피팅을 취소했습니다(%d개 데이터 선택됨).') % len(groups))
            return None
        variables = copy.deepcopy(self.vars)
        if not self.confirm_variable_count(groups[0], variables):            # 변수 ≥ 독립 점이면 먼저 묻는다
            self.fit_stats.setText(tx('피팅을 취소했습니다(변수가 독립 데이터 점보다 많음).'))
            return None
        self.batch = []
        W.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            for i, g in enumerate(groups):
                own = getattr(g, 'var_start', None)
                if own and not self.chk_chain.isChecked():                  # Best → vars 로 기억한 이 데이터의 베스트 값에서 시작(그 뒤 손으로 고친 변수는 제외)
                    for v in variables:
                        if v['kind'] in pm.FREE and v['name'] in own and v['expr'] == self._best_shared.get(v['name']):
                            v['expr'] = own[v['name']]
                res, msg, _ = self._fit_with_retries(g, variables, i)
                if res is not None:                                     # 실패한 그룹은 이전 결과를 그대로 둔다
                    g.fit = res
                self.batch.append((g, res, msg))
                if res is not None and self.chk_chain.isChecked():          # 다음 그룹은 이 결과에서 시작
                    best = {p['name']: p['value'] for p in res['params'] if p['kind'] in pm.FREE}
                    for v in variables:
                        if v['kind'] in pm.FREE and v['name'] in best:
                            v['expr'] = '%.8g' % best[v['name']]
                if len(groups) > 1:
                    self.fit_stats.setText(tx('피팅 중 … %d / %d  (%s)') % (i + 1, len(groups), g.name))
                    W.QApplication.processEvents()
        finally:
            W.QApplication.restoreOverrideCursor()
        self._fill_summary()
        cur = self.get_group()
        ok = [b for b in self.batch if b[1] is not None]
        show = next((b for b in self.batch if b[0] is cur), None) or (ok[0] if ok else self.batch[0])
        if show[1] is not None:
            self.last_fit = show[1]
            self._show_fit(show[1])
        else:
            self._fit_msg(show[2], True)
        if len(groups) > 1:
            self.fit_stats.setText(tx('%d개 그룹 피팅 완료 (성공 %d, 실패 %d) — 표의 줄을 누르면 그 그룹의 결과를 봅니다.%s') % (
                len(groups), len(ok), len(groups) - len(ok), '' if len(ok) == len(groups) else tx('  ⚠ 실패한 그룹: ') + ', '.join(
                    b[0].name for b in self.batch if b[1] is None)))
        self.fit_results.setCurrentWidget(self.fit_summary if len(groups) > 1 else self.fit_tab)
        for g in groups:
            self.fit_finished.emit(g)
        if len(groups) == 1:
            return self.batch[0][1]
        return [b[1] for b in self.batch]

    def _shell_reff(self, names):
        """거리 변수(경로의 ΔR 칸에 변수 이름만 적힌 단일 산란 경로) → 그 경로들의 모델 거리 Reff 평균(Å). 총 거리 = Reff + ΔR."""
        acc = {}
        for p in self._paths():
            row = self.rows.get(p['index'])
            if row and row.get('include') and p['nleg'] == 2:
                e = str(row.get('dr', '')).strip()
                if e in names:
                    acc.setdefault(e, []).append(p['reff'])
        return {k: sum(v) / len(v) for k, v in acc.items()}

    def _fill_summary(self):
        """Datasets 표: 그룹마다 R-factor · reduced χ² · guess 변수의 값과 ± 오차."""
        names = []
        for _, res, _ in self.batch:
            for p in (res['params'] if res else []):
                if p['kind'] in pm.FREE and p['name'] not in names:
                    names.append(p['name'])
        reff = self._shell_reff(names)                      # 거리 변수 → 모델 거리(Reff) — 값 + Reff 합산 열을 덧붙인다
        tb = self.fit_summary
        tb.blockSignals(True)
        tb.setColumnCount(3 + sum(3 if n in reff else 2 for n in names))
        heads = ['Group', 'R-factor', 'red χ²']
        for n in names:
            heads += [n, '± ' + n] + (['R(%s)' % n] if n in reff else [])
        tb.setHorizontalHeaderLabels(heads)
        tb.setRowCount(len(self.batch))
        for r, (g, res, msg) in enumerate(self.batch):
            cells = [g.name]
            if res is None:
                cells += [tx('⚠ 실패'), ''] + [''] * (sum(3 if n in reff else 2 for n in names))
            else:
                pv = {p['name']: p for p in res['params']}
                cells += ['%.4g' % res['stats']['rfactor'], '%.4g' % res['stats']['chi2_reduced']]
                for n in names:
                    p = pv.get(n)
                    if p is None:
                        cells += ['', ''] + ([''] if n in reff else [])
                        continue
                    cells.append('%.5g' % p['value'])
                    cells.append('—' if p['stderr'] is None else '%.3g' % p['stderr'])
                    if n in reff:
                        cells.append('%.4f' % (reff[n] + p['value']))
            for c, text in enumerate(cells):
                it = W.QTableWidgetItem(text)
                if c:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                if res is None:
                    it.setToolTip(msg)
                    it.setForeground(QtGui.QBrush(QtGui.QColor('#b00020')))
                tb.setItem(r, c, it)
        tb.blockSignals(False)

    def _sheet_rows(self, tb):
        """표 위젯 → 행 목록(머리줄 포함). 세로 머리글이 보이는 표(Correlation)는 첫 열에 넣는다."""
        hh = [tb.horizontalHeaderItem(c).text() if tb.horizontalHeaderItem(c) else '' for c in range(tb.columnCount())]
        vh = tb is self.fit_corr            # 상관표만 행 이름이 있다
        rows = [([''] if vh else []) + hh]
        for r in range(tb.rowCount()):
            row = [tb.verticalHeaderItem(r).text() if tb.verticalHeaderItem(r) else ''] if vh else []
            row += [tb.item(r, c).text() if tb.item(r, c) else '' for c in range(tb.columnCount())]
            rows.append(row)
        return rows

    def save_sheet(self, path=None, table=None):
        """Parameters · Correlation · Datasets 표를 CSV(.csv, Excel 에서 바로 열림) 또는 Excel(.xlsx)로 저장한다. 저장한 경로(취소·실패는 None)."""
        tb = table if table is not None else self.fit_results.currentWidget()
        if tb not in (self.fit_tab, self.fit_corr, self.fit_summary):
            W.QMessageBox.information(self, tx('표 저장'), tx('Parameters · Correlation · Datasets 탭에서 저장할 수 있습니다.'))
            return None
        rows = self._sheet_rows(tb)
        if tb.rowCount() == 0:
            W.QMessageBox.information(self, tx('표 저장'), tx('저장할 내용이 없습니다. 먼저 피팅을 실행하세요.'))
            return None
        if path is None:
            nm = {id(self.fit_tab): 'parameters', id(self.fit_corr): 'correlation', id(self.fit_summary): 'datasets'}[id(tb)]
            path, _ = W.QFileDialog.getSaveFileName(self, tx('표 저장'), nm + '.csv', 'CSV (*.csv);;Excel (*.xlsx)')
            if not path:
                return None
        try:
            if path.lower().endswith('.xlsx'):
                import openpyxl
                wb = openpyxl.Workbook()
                ws = wb.active
                for row in rows:
                    ws.append([_num(x) for x in row])
                wb.save(path)
            else:
                import csv
                with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
                    csv.writer(fh).writerows(rows)
        except Exception as e:
            W.QMessageBox.warning(self, tx('표 저장'), tx('저장하지 못했습니다: %s') % e)
            return None
        return path

    def _on_summary_row(self):
        rows = {i.row() for i in self.fit_summary.selectedIndexes()}
        if not rows or not self.batch:
            return
        g, res, msg = self.batch[min(rows)]
        if res is not None:
            self.last_fit = res
            self._show_fit(res)
        else:
            self._fit_msg(msg, True)
        self.fit_group_selected.emit(g)

    def show_fit_for(self, grp):
        """다른 그룹을 선택하면 Fit 탭에도 그 그룹의 피팅 결과를 보인다(없으면 비움)."""
        res = getattr(grp, 'fit', None) if grp is not None else None
        if res:
            self.last_fit = res
            self._show_fit(res)
        elif not self.batch or all(b[0] is not grp for b in self.batch):
            self.last_fit = None
            self.fit_tab.setRowCount(0)
            self._fill_correlation(None)
            self.fit_report.clear()
            self.fit_stats.setText(tx('피팅 전') if grp is not None else '')
            self.fit_stats.setStyleSheet('')

    def _show_fit(self, res):
        self.fit_stats.setText(res['message'])
        self.fit_stats.setStyleSheet('')
        self.fit_report.setPlainText(res['report'])
        self.fit_tab.setRowCount(len(res['params']))
        for r, p in enumerate(res['params']):
            vals = (p['name'] + ('' if p['kind'] in pm.FREE else '  (%s)' % p['kind']), '%.6g' % p['value'],
                    '—' if p['stderr'] is None else '%.3g' % p['stderr'], str(p['init']))
            for c, v in enumerate(vals):
                it = W.QTableWidgetItem(v)
                if c:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.fit_tab.setItem(r, c, it)
        self._fill_correlation(res)

    def _fill_correlation(self, res):
        """Correlation 탭: 피팅 결과의 변수 상관 행렬(공분산을 못 구했으면 비운다). |r|≥0.7 주황, ≥0.9 빨강."""
        tb = self.fit_corr
        cr = (res or {}).get('correl')
        if not cr:
            tb.setRowCount(0)
            tb.setColumnCount(0)
            return
        names, m = cr['names'], cr['matrix']
        tb.setRowCount(len(names))
        tb.setColumnCount(len(names))
        tb.setHorizontalHeaderLabels(names)
        tb.setVerticalHeaderLabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                v = m[i][j]
                it = W.QTableWidgetItem('—' if v != v else '%.2f' % v)
                it.setTextAlignment(QtCore.Qt.AlignCenter)
                a = abs(v) if v == v else 0.0
                if i == j:
                    it.setForeground(QtGui.QBrush(QtGui.QColor('#999999')))
                elif a >= 0.9:
                    it.setBackground(QtGui.QBrush(QtGui.QColor(230, 90, 90, 150)))
                elif a >= 0.7:
                    it.setBackground(QtGui.QBrush(QtGui.QColor(245, 170, 70, 140)))
                tb.setItem(i, j, it)

    def clear_fit(self):
        """대상 그룹(체크한 그룹들, 없으면 현재 그룹)의 피팅 결과를 지운다."""
        groups = self.fit_target_groups()
        for g in groups:
            g.fit = None
        self.last_fit = None
        self.batch = []
        self.fit_tab.setRowCount(0)
        self._fill_correlation(None)
        self.fit_summary.setRowCount(0)
        self.fit_report.clear()
        self.fit_stats.setText(tx('피팅 전'))
        self.fit_stats.setStyleSheet('')
        for g in groups:
            self.fit_finished.emit(g)
        if not groups:
            self.fit_finished.emit(None)

    @_edits('Best fit to variables')
    def apply_best_fit(self):
        """피팅으로 얻은 값을 guess 변수의 시작값으로 되돌려 넣는다(set·def 는 그대로). 바꾼 변수 수를 돌려준다."""
        res = self.last_fit
        if not res:
            return 0
        best = {p['name']: p['value'] for p in res['params'] if p['kind'] in pm.FREE}
        for g, r, _ in self.batch:                                          # 데이터마다 자기 베스트 값을 기억
            if r is not None:
                g.var_start = {p['name']: '%.6g' % p['value'] for p in r['params'] if p['kind'] in pm.FREE}
        cur = self.get_group()
        if cur is not None and getattr(cur, 'fit', None) is res:
            cur.var_start = {k: '%.6g' % v for k, v in best.items()}
        n = 0
        self._best_shared = {}
        for v in self.vars:
            if v['kind'] in pm.FREE and v['name'] in best:
                v['expr'] = self._best_shared[v['name']] = '%.6g' % best[v['name']]
                n += 1
        self._fill_var_table()
        self._refresh_cells()
        return n

    # 변수 표 ---------------------------------------------------------------------------
    def _fill_var_table(self):
        tb = self.var_tab
        tb.blockSignals(True)
        self._filling = True
        try:
            tb.setRowCount(0)
            values, errs = pm.eval_variables(self.vars)
            tb.setRowCount(len(self.vars))
            for r, v in enumerate(self.vars):
                it0 = W.QTableWidgetItem(v['name'])
                if v['kind'] == 'skip':
                    it0.setForeground(QtGui.QBrush(QtGui.QColor('#999999')))
                tb.setItem(r, 0, it0)
                cmb = W.QComboBox()
                cmb.addItems(list(pm.KINDS))
                cmb.setCurrentText(v['kind'])
                cmb.currentIndexChanged.connect(lambda _=0, c=cmb: self._on_var_kind(c))
                tb.setCellWidget(r, 1, cmb)
                tb.setItem(r, 2, W.QTableWidgetItem(v['expr']))
                res = W.QTableWidgetItem('%.6g' % values[v['name']] if v['name'] in values else '⚠ ' + errs.get(v['name'], ''))
                res.setFlags(QtCore.Qt.ItemIsEnabled)
                if v['name'] not in values:
                    res.setForeground(QtGui.QBrush(QtGui.QColor('#b00020')))
                    res.setToolTip(errs.get(v['name'], ''))
                tb.setItem(r, 3, res)
                for c, key in ((4, 'min'), (5, 'max')):                       # 범위는 range 종류에서만 입력한다(빈칸 = 제한 없음)
                    bi = W.QTableWidgetItem(str(v.get(key, '') or ''))
                    if v['kind'] != 'range':
                        bi.setFlags(QtCore.Qt.NoItemFlags)
                        bi.setText('')
                    else:
                        bi.setToolTip(tx('피팅 중 이 변수가 가질 수 있는 %s 값(빈칸이면 제한 없음).') % (tx('최소') if key == 'min' else tx('최대')))
                    tb.setItem(r, c, bi)
        finally:
            self._filling = False
            tb.blockSignals(False)

    def _collect_vars(self):
        out = []
        for r in range(self.var_tab.rowCount()):
            nm = self.var_tab.item(r, 0)
            ex = self.var_tab.item(r, 2)
            cmb = self.var_tab.cellWidget(r, 1)
            d = dict(name=nm.text().strip() if nm else '', kind=cmb.currentText() if cmb else 'guess',
                     expr=ex.text().strip() if ex else '0')
            old = self.vars[r] if r < len(self.vars) else {}
            if d['kind'] == 'range':
                for key, c in (('min', 4), ('max', 5)):
                    it = self.var_tab.item(r, c)
                    d[key] = it.text().strip() if it else ''
            if d['kind'] == 'skip' and old.get('kind') == 'skip' and old.get('was'):
                d['was'] = old['was']                                # 자동 skip 표시는 종류를 그대로 둘 때만 유지
                for key in ('min', 'max'):                                   # 되돌릴 때 range 의 한계가 사라지지 않게
                    if key in old:
                        d[key] = old[key]
            out.append(d)
        return out

    @_edits('Edit variable')
    def _on_var_edit(self, *_):
        if self._filling:
            return
        self.vars = self._collect_vars()
        self._fill_var_table()
        self._refresh_cells()

    def _on_var_kind(self, cmb):
        if not self._filling:
            self._on_var_edit()

    @_edits('Add variable')
    def add_variable(self, name=None, kind='guess', expr='0', refresh=True):
        if not name:
            names = {v['name'] for v in self.vars}
            k = 1
            while 'var%d' % k in names:
                k += 1
            name = 'var%d' % k
        self.vars.append(dict(name=name, kind=kind, expr=str(expr)))
        if refresh:
            self._fill_var_table()
            self._refresh_cells()
        else:
            self._fill_var_table()
        return name

    @_edits('Remove variable')
    def remove_variable(self, row):
        if not 0 <= row < len(self.vars):
            return False
        self.vars.pop(row)
        self._fill_var_table()
        self._refresh_cells()
        return True

    def limits(self):
        """화면의 한계값 → {'dr': (-x, x), 'ss': (0, y)}."""
        return {'dr': (-self.spin_dr.value(), self.spin_dr.value()), 'ss': (0.0, self.spin_ss.value())}

    @_edits('Limit dr / ss')
    def apply_limits(self):
        """이름이 dr_ · ss_ 로 시작하는 guess·range 변수를 한계가 있는 range 로 바꾼다. 바꾼 변수 수를 돌려준다."""
        lim, n = self.limits(), 0
        for v in self.vars:
            key = 'dr' if v['name'].startswith('dr_') else 'ss' if v['name'].startswith('ss_') else None
            if key and v['kind'] in pm.FREE:
                pm.with_limits(v, lim[key])
                n += 1
        self._fill_var_table()
        self._refresh_cells()
        return n

    @_edits('Quick fill paths')
    def quick_fill(self):
        """공통 amp·enot + 껍질별 dr_/ss_ 변수를 만들어 모든 경로 입력을 채운다(다중 산란은 단일 산란 변수에서 파생)."""
        paths = self._paths()
        if not paths:
            return False
        mx = self._mix_arg(self._mix_state())
        info = []
        try:
            rmax = float(self.fit_rmax.text())
        except ValueError:
            rmax = None
        vars_, rows = pm.quick_fill(paths, rmax=rmax, mixed=list(mx['fractions']) if mx else (), limits=self.limits() if self.chk_limit.isChecked() else None, merge=pm.MERGE_DIST if self.chk_tie.isChecked() else 0, info=info)
        self.last_quickfill_ties = info
        out = [p for p in paths if p['nleg'] == 2 and not rows[p['index']]['include']]
        if out:
            self.log.appendPlainText(tx('피팅 범위(R ≤ %.2f Å) 밖의 단일 산란 경로 %d개는 포함하지 않았습니다(필요하면 ✔ 로 직접 포함하세요): %s')
                                     % (rmax, len(out), ', '.join('%s %.2f Å' % (rows[p['index']]['label'], p['reff']) for p in out)))
        if info:
            self.log.appendPlainText(tx('겹친 껍질의 변수를 def 로 묶었습니다(필요하면 guess 로 바꿔 분리): ') + ', '.join('%s ← %s' % (rep, '+'.join(o)) for rep, o in info))
        keep = [v for v in self.vars if v['name'] not in {x['name'] for x in vars_}]
        self.vars = keep + vars_
        self.rows = rows
        self._prefill_shell_n(force=True)
        self._fill_var_table()
        self._rebuild_path_table()
        return True

    # 저장 · 불러오기 ------------------------------------------------------------------------
    def model_dict(self):
        return dict(version=1, vars=copy.deepcopy(self.vars),
                    rows={str(k): copy.deepcopy(v) for k, v in self.rows.items()})

    def save_model_json(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.model_dict(), f, ensure_ascii=False, indent=1)
        return True

    @_edits('Load path model')
    def load_model_json(self, path):
        try:
            with open(path, encoding='utf-8') as f:
                d = json.load(f)
            vars_ = [dict(name=str(v['name']), kind=v['kind'] if v['kind'] in pm.KINDS else 'guess', expr=str(v['expr']),
                          **({k: str(v.get(k, '')) for k in ('min', 'max')} if v['kind'] == 'range' or v.get('was') == 'range' else {}),
                          **({'was': str(v['was'])} if v['kind'] == 'skip' and v.get('was') else {}))
                     for v in d.get('vars', [])]
            rows = {int(k): v for k, v in d.get('rows', {}).items()}
        except (OSError, ValueError, KeyError, TypeError) as e:
            W.QMessageBox.warning(self, 'Load model', tx('파일을 읽지 못했습니다: %s') % e)
            return False
        self.vars = vars_
        for k, r in rows.items():                                     # 빠진 칸은 빈 값으로 채운다
            base = pm.new_row()
            base.update(r)
            rows[k] = base
        self.rows = rows
        self._sync_rows(self._paths())
        self._fill_var_table()
        self._rebuild_path_table()
        return True

    def save_model_dialog(self):
        path, _ = W.QFileDialog.getSaveFileName(self, 'Save path model', 'path_model.json', 'JSON (*.json)')
        if path:
            self.save_model_json(path)

    def load_model_dialog(self):
        path, _ = W.QFileDialog.getOpenFileName(self, 'Load path model', '', 'JSON (*.json)')
        if path:
            self.load_model_json(path)

    def save_inp(self, path=None):
        if self.cluster is None:
            return False
        if path is None:
            path, _ = W.QFileDialog.getSaveFileName(self, 'Save feff.inp', 'feff.inp', 'FEFF input (*.inp);;All files (*)')
            if not path:
                return False
        with open(path, 'w', encoding='utf-8') as f:
            f.write(feff.feff_input(self.cluster, self.cmb_edge.currentText(), ms=self.chk_ms.isChecked()))
        return True
