# -*- coding: utf-8 -*-
"""X-Tributary 메인 창 — 일체형(한 창) 레이아웃, 밝은 테마 기본(다크는 View > Theme).

  ┌ 헤더 ─ [Open] [Run AI check] [Auto] │ 그룹·E0·Edge·step·Mode 카드 │ AI 판정 배지 ┐
  ├ 왼쪽 ─────────────┬ 가운데 ───────────────────────────────────────────────┤
  │ Data groups 목록  │ 그래프 탭(Energy·k·R·q·k+q) + 툴바(칩·k-weight·범위)  │
  │ Parameters(Athena │ 그래프(내장, 필요하면 Pop out 으로 별도 창)            │
  │  설정 패널)       │ 하단: AI data quality(PALADIN) — 요약 + 후보 표       │
  └───────────────────┴──────────────────────────────────────────────────────┘
"""
from qtpy import QtCore, QtGui, QtWidgets as W
from . import nowheel, theme
from .about import APP_NAME, AboutDialog, SUBTITLE, TITLE
from .actions_edit import EditActionsMixin
from .actions_file import FileActionsMixin
from .actions_group import GroupActionsMixin
from .actions_quality import QualityActionsMixin
from .artemis_panel import ArtemisPanel
from .docks import DOCK_RATIO, DOCK_RATIO_ART, DockMixin, DockTitleBar
from .group_table import GroupTable
from .plot_area import PlotArea, RatioSplitter
from .prefs import Prefs
from .plot_canvas import PlotCanvas, PlotWindow
from .plot_tools import E0_COLOR, MARK_COLOR, table_edges
from .quality_panel import QualityPanel
from .settings_panel import SettingsPanel
from .side_pane import SidePane
from .undo import UndoMixin, UndoStack
from .view3d_window import View3DOptionsWindow
from ..core.analysis import Params, analyze
from .. import i18n
from . import appicon
from ..i18n import tx

__all__ = ['DOCK_RATIO', 'DockTitleBar', 'E0_COLOR', 'GroupTable', 'MARK_COLOR', 'MainWindow', 'PlotArea', 'PlotCanvas', 'PlotWindow', 'RatioSplitter', 'SettingsPanel', 'table_edges']



class MainWindow(FileActionsMixin, GroupActionsMixin, EditActionsMixin, QualityActionsMixin, DockMixin, UndoMixin,
                 W.QMainWindow):
    def __init__(self, settings_path=None):
        super().__init__()
        self.setWindowTitle(TITLE)                                    # X-Tributary — a companion to Demeter and Larch
        appicon.apply(window=self)                                    # 앱 아이콘(assets/x_tributary_*.png)
        self.resize(1560, 940)
        self.setWindowState(self.windowState() | QtCore.Qt.WindowMaximized)     # 기본은 전체 화면(최대화)으로 시작
        self.groups = []
        self.dual = False                                             # 듀얼 모니터: 그룹·파라미터 도크를 다른 모니터로 띄운 상태
        self.undo_stack = UndoStack(100)                              # Ctrl+Z / Ctrl+Y
        self.dock_ratio = dict(DOCK_RATIO)                            # 도크 폭 비율(창 크기가 바뀌어도 유지, 사용자가 끌면 그 비율로 갱신) — Athena 모드
        self.dock_ratio_art = dict(DOCK_RATIO_ART)                    # Artemis 모드의 도크 폭 비율(모델 편집 표가 넓어야 해서 따로 기억)
        self._dock_applying = False
        self._dock_in_resize = False
        self._dock_last = {}
        self._undo_depth = 0
        self._undo_busy = False
        theme.apply_theme('light')                                   # 밝은 톤이 기본(View > Theme 로 전환)
        nowheel.install()                                            # 마우스 휠로 설정값이 바뀌지 않게 한다
        self._build_toolbar()
        self._build_menu()

        # 2열: Athena | Artemis (세로 한 열) ----------------------------------------------
        self.settings = SettingsPanel(ncols=1)
        self.settings.edited.connect(self._on_edit)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.settings)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.param_tabs = W.QTabWidget()
        self.param_tabs.addTab(scroll, 'Athena')
        self.param_tabs.setTabToolTip(0, tx('Athena — 정규화·배경 제거·푸리에 변환 파라미터'))
        self.artemis = ArtemisPanel()
        self.param_tabs.addTab(self.artemis, 'Artemis')
        self.param_tabs.setTabToolTip(1, tx('Artemis — CIF 구조 → FEFF 계산 → 3D 원자 배치 → EXAFS 피팅'))
        self.param_tabs.tabBar().hide()                              # Athena ↔ Artemis 전환은 메뉴 막대 오른쪽의 모드 버튼으로(화면 전체 배치가 바뀐다)
        self.param_tabs.setDocumentMode(True)
        self.param_tabs.setMinimumWidth(430)
        self.mode_corner = corner = W.QWidget(self.menuBar())        # 메뉴 막대 오른쪽: 현재 그룹 이름 · [Athena | Artemis]
        cl = W.QHBoxLayout(corner)
        cl.setContentsMargins(0, 2, 8, 2)
        cl.setSpacing(0)
        self.title_lab = W.QLabel('<untitled>')                      # 현재 그룹 이름(+ ⚠ 알림) — _update_title 이 갱신
        self.title_lab.setObjectName('groupName')
        self.title_lab.setContentsMargins(8, 0, 14, 0)
        self.title_lab.setMaximumWidth(260)
        cl.addWidget(self.title_lab)
        self.btn_reset_layout = W.QToolButton()
        self.btn_reset_layout.setText('⟲')
        self.btn_reset_layout.setAutoRaise(True)
        self.btn_reset_layout.setToolTip(tx('화면 배치를 기본값으로 (Ctrl+Shift+0): 패널을 왼쪽에 다시 붙이고 패널 폭·그래프 분할을 처음 비율로'))
        self.btn_reset_layout.clicked.connect(lambda _=False: self.reset_layout())
        cl.addWidget(self.btn_reset_layout)
        self.mode_buttons = {}
        grp = W.QButtonGroup(self)
        grp.setExclusive(True)
        for i, (name, tip, key) in enumerate((('Athena', tx('Athena — 정규화·배경 제거·푸리에 변환 (Ctrl+F1)'), 'F1'),
                                              ('Artemis', tx('Artemis — 모델(CIF·FEFF 경로·변수) 편집과 EXAFS 피팅 (Ctrl+F2)'), 'F2'))):
            b = W.QPushButton(name)
            b.setObjectName('chip')
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setShortcut('Ctrl+' + key)
            b.setMinimumWidth(84)
            grp.addButton(b, i)
            cl.addWidget(b)
            self.mode_buttons[name] = b
        self.mode_buttons['Athena'].setChecked(True)
        grp.idClicked.connect(self.param_tabs.setCurrentIndex)
        self.menuBar().setCornerWidget(corner, QtCore.Qt.TopRightCorner)

        # 오른쪽: 그래프 3개 동시 표시(XAFS 위, EXAFS in k · R 아래) -------------------------
        self.plots = PlotArea()
        self.plots.changed.connect(self.refresh_plot)
        self.plots.glitch_action.connect(self.glitch_action)
        self.artemis.cluster_changed.connect(self.plots.view3d.set_cluster)
        self.artemis.path_selected.connect(self.plots.view3d.set_path)
        self.artemis.view_options_changed.connect(self._apply_view_options)
        self.artemis.undo_state.connect(self._push_artemis_undo)
        # Artemis 배치(3열): 왼쪽 목록 [Data groups + Models] · 가운데 Artemis 탭 [모델 편집 + 3D 구조] · 오른쪽 그래프 영역 [Fit 설정 · k | R · 결과]
        self.artemis.editor_split.addWidget(self.plots.card3d)
        self.plots.fit_host_layout.addWidget(self.artemis.fit_page)
        self.plots.result_host_layout.addWidget(self.artemis.results_box, 1)
        self.artemis.get_group = self.current                        # 피팅 데이터는 지금 선택한 데이터 그룹
        self.artemis.get_targets = self.fit_targets                  # Run fit 의 대상 데이터
        self.artemis.fit_group_selected.connect(self._select_group)
        self.artemis.fit_finished.connect(lambda g: self.refresh_plot())
        self.artemis.fit_view_changed.connect(self._on_fit_view)
        self.plots.edit_ctx = lambda desc, g: self.undoable(desc, [g])      # 그래프에서 점을 표시할 때도 실행 취소 가능
        for key, chk in (('bonds', self.plots.chk_bonds), ('labels', self.plots.chk_labels)):      # 머리줄 → Artemis 탭
            chk.toggled.connect(lambda on, k=key: self.artemis.view_chk[k].setChecked(on))
        self.param_tabs.currentChanged.connect(self._on_param_tab)
        self.plots.param_pick.connect(self.apply_picked)

        # 1열: 탭 [Data groups(이름만) | AI data quality] ---------------------------------------
        self.listw = GroupTable()
        self.listw.currentRowChanged.connect(self._on_select)
        self.listw.renamed.connect(self.rename_group)
        self.listw.checksChanged.connect(self._on_checks_changed)
        self.listw.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.listw.customContextMenuRequested.connect(self._group_menu)
        gtab = W.QWidget()
        gl = W.QVBoxLayout(gtab)
        gl.setContentsMargins(8, 8, 8, 8)
        gl.setSpacing(6)
        gl.addWidget(self.listw, 1)
        row = W.QHBoxLayout()                                        # 체크박스 도구: 전체/해제 + 체크한 그룹에 대한 작업
        row.setSpacing(4)
        b = W.QPushButton('All')
        b.setToolTip(tx('모든 그룹 체크'))
        b.clicked.connect(lambda: self.listw.set_all_checked(True))
        row.addWidget(b)
        b = W.QPushButton('None')
        b.setToolTip(tx('모든 체크 해제'))
        b.clicked.connect(lambda: self.listw.set_all_checked(False))
        row.addWidget(b)
        self.checked_menu = W.QMenu('Checked groups', self)          # 우클릭 메뉴의 하위 메뉴로 쓴다
        self.checked_menu.addAction('Merge checked (μ(E))', lambda: self.merge_selected('mu'))
        self.checked_menu.addAction('Merge checked (normalized μ(E))', lambda: self.merge_selected('norm'))
        self.checked_menu.addAction('Run AI check on checked', self.run_quality_selected)
        self.checked_menu.addSeparator()
        self.checked_menu.addAction('Remove checked', self.remove_checked)
        b = W.QPushButton('Import')
        b.setToolTip(tx('데이터 파일을 불러와 그룹으로 추가합니다(File ▸ Open data file(s)…).'))
        b.clicked.connect(lambda: self.open_files())
        row.addWidget(b)
        row.addStretch(1)
        gl.addLayout(row)
        self.group_count = W.QLabel('0 groups')
        self.group_count.setObjectName('muted')
        gl.addWidget(self.group_count)

        self.quality = QualityPanel()
        self.quality.rerun_requested.connect(lambda: self.run_quality(self.current(), force=True))
        self.quality.markers_toggled.connect(self._on_markers_toggled)
        self.quality.point_selected.connect(self._on_point_selected)
        self.quality.chk_auto.setChecked(self.act_auto_quality.isChecked())
        self.quality.chk_auto.toggled.connect(self.act_auto_quality.setChecked)       # 패널 ↔ 메뉴 동기화
        self.act_auto_quality.toggled.connect(self.quality.chk_auto.setChecked)
        self.quality_enabled = True
        self.side = SidePane(gtab, self.artemis.model_box)           # Data groups 위 + Models 아래(Artemis 모드에서 함께 보인다)
        self.side.setMinimumWidth(200)
        self.artemis.model_list.model().rowsInserted.connect(lambda *_: self.side.set_model_count(self.artemis.model_list.count()))
        self.artemis.model_list.model().rowsRemoved.connect(lambda *_: self.side.set_model_count(self.artemis.model_list.count()))

        # 도킹(기본): Data groups · Parameters 는 메인 창 왼쪽에 붙는 도크 — 끌어서 위치를 바꾸거나(위·아래·오른쪽·탭 겹침),
        # 제목줄의 버튼으로 떼어 내(floating) 다른 모니터에 둘 수 있다 -------------------------------------
        self.quality.setParent(self)                           # AI 패널은 화면에 두지 않는다(판독 결과는 목록의 점·툴팁·그래프 마커로)
        self.quality.hide()
        self.setDockNestingEnabled(True)
        self.docks = {}
        for key, title, widget in (('groups', 'Groups', self.side), ('params', 'Parameters', self.param_tabs)):
            d = W.QDockWidget(title, self)
            d.setObjectName('dock_' + key)
            d.setWidget(widget)
            d.setFeatures(W.QDockWidget.DockWidgetMovable | W.QDockWidget.DockWidgetFloatable | W.QDockWidget.DockWidgetClosable)
            d.setAllowedAreas(QtCore.Qt.AllDockWidgetAreas)
            d.visibilityChanged.connect(lambda on, k=key: self._dock_visibility(k, on))
            d.setTitleBarWidget(DockTitleBar(d, lambda k=key: self.toggle_panel_float(k)))
            d.installEventFilter(self)                              # 도크를 끌어 폭을 바꾸면 그 비율을 기억
            d.topLevelChanged.connect(self._dock_top_changed)      # 제목줄을 끌어 다시 붙여도 기억한 비율로
            d.setProperty('dock_key', key)
            d.addAction(self.act_undo)                              # 떼어 낸(floating) 도크에서도 Ctrl+Z / Ctrl+Y
            d.addAction(self.act_redo)
            d.addAction(self.act_dock_all)                          # 떼어 낸 도크에서도 Ctrl+Shift+D 로 다시 붙이기
            self.docks[key] = d
        self.dock_groups, self.dock_params = self.docks['groups'], self.docks['params']
        self._dock_default()
        root = W.QWidget()
        rl = W.QVBoxLayout(root)
        rl.setContentsMargins(10, 8, 10, 6)
        rl.setSpacing(8)
        rl.addWidget(self.plots, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage('Welcome to %s — %s · Larch %s based · Help ▸ About for acknowledgements' % (
            APP_NAME, SUBTITLE, self._larch_ver()))
        # 설정 자동 유지: 시작할 때 저장된 보기 설정을 불러오고, 15초마다·종료할 때 저장한다(따로 저장할 필요 없음)
        self.prefs = Prefs(settings_path)
        self._no_save = False
        self.last_dir = ''
        self._state_window = {}
        self._default_state = self.collect_state()                   # '모두 기본값으로' 가 되돌아갈 기준(저장된 설정을 적용하기 전)
        self.load_settings()
        self._prefs_timer = QtCore.QTimer(self)
        self._prefs_timer.setInterval(15000)
        self._prefs_timer.timeout.connect(self.save_settings)
        self._prefs_timer.start()

    @property
    def plot_window(self):
        """떼어 낸 그래프 창(Pop out 한 적이 없으면 None)."""
        c = self.plots.canvases.get('E')
        return c._win if c is not None else None

    @staticmethod
    def _larch_ver():
        try:
            import larch
            return larch.__version__
        except Exception:
            return '?'

    def _build_toolbar(self):
        """도구 막대는 두지 않는다. 패널 전환 동작(Groups/Parameters/AI/Minimal/Dual)은 눈에 안 보이는 QAction 으로만 만들어
        단축키(Ctrl+1/2/3, F10, F9)와 View 메뉴에서 쓴다."""
        self.toolbar = None
        self.cmb_group = W.QComboBox(self)                   # 내부 동기화용(화면에는 표시하지 않음)
        self.cmb_group.hide()
        self.cmb_group.activated.connect(lambda i: self.listw.setCurrentRow(i) if 0 <= i < len(self.groups) else None)
        self.act_panels = {}
        for key, text in (('groups', 'Show data groups'), ('params', 'Show parameters')):
            a = QtGui.QAction(text, self)
            a.setCheckable(True)
            a.setChecked(True)
            a.setShortcut('Ctrl+%d' % (len(self.act_panels) + 1))
            a.toggled.connect(self._apply_panels)
            self.addAction(a)
            self.act_panels[key] = a
        self.act_minimal = QtGui.QAction('Minimal layout (hide all panels)', self)
        self.act_minimal.setCheckable(True)
        self.act_minimal.setShortcut('F10')
        self.act_minimal.toggled.connect(self.set_minimal)
        self.addAction(self.act_minimal)
        self.act_dual = QtGui.QAction('Dual-monitor layout (separate controls window)', self)
        self.act_dual.setCheckable(True)
        self.act_dual.setShortcut('F9')
        self.act_dual.toggled.connect(self.set_dual)
        self.addAction(self.act_dual)

    def _build_menu(self):
        mb = self.menuBar()
        self.menus = {}                                   # 이름 → QMenu (참조 유지·테스트용)
        m = mb.addMenu('&File')
        a = m.addAction('Open data file(s)…')
        a.setShortcut('Ctrl+O')
        a.triggered.connect(self.open_files)
        # 다른 시설의 데이터는 열 구성이 달라 열 선택을 확인해야 하므로 기본은 켜짐(Athena 와 같은 동작)
        self.act_column_dialog = m.addAction('Show column selection dialog when opening files')
        self.act_column_dialog.setCheckable(True)
        self.act_column_dialog.setChecked(True)
        m.addSeparator()
        m.addAction('Save current group: normalized μ(E) (.nor)…', lambda: self.export_current('norm'))
        m.addAction('Save current group: χ(k) (.chi)…', lambda: self.export_current('chi'))
        m.addAction('Save current group: χ(R) (.chir)…', lambda: self.export_current('chir'))
        m.addSeparator()
        a = m.addAction('Save project — Athena + Artemis (.xtrib)', lambda: self.save_project())
        a.setShortcut('Ctrl+S')
        a.setToolTip(tx('이미 저장하거나 연 프로젝트 파일에 바로 저장합니다. 처음이면 파일 이름을 묻습니다.'))
        a = m.addAction('Save project as…', lambda: self.save_project(ask=True))
        a.setShortcut('Ctrl+Shift+S')
        m.addAction('Open project (.xtrib)…', lambda: self.open_project())
        m.addAction('Save Athena only — Athena project (.prj, Demeter compatible)…', self.export_prj)
        m.addAction('Save Artemis only (.xart)…', lambda: self.save_artemis_project())
        m.addAction('Open Artemis project (.xart)…', lambda: self.open_artemis_project())
        sm = m.addMenu('Save fit table (CSV / Excel)')                 # Artemis 피팅 결과 표 — 탭 옆 버튼 대신 File 메뉴에서
        sm.setToolTip(tx('Artemis 의 피팅 결과 표를 CSV 또는 Excel 파일로 저장합니다.'))
        self.menus['Save fit table'] = sm
        for label, attr in (('Parameters…', 'fit_tab'), ('Correlation…', 'fit_corr'), ('Datasets…', 'fit_summary')):
            sm.addAction(label, lambda _=False, a=attr: self.artemis.save_sheet(table=getattr(self.artemis, a)))
        m.addSeparator()
        m.addSeparator()
        m.addAction('Reset saved settings', self.reset_saved_settings)
        m.addSeparator()
        m.addAction('Exit', self.close)
        em = mb.addMenu('&Edit')
        self.act_undo = em.addAction('Undo')
        self.act_undo.setShortcut('Ctrl+Z')
        self.act_undo.triggered.connect(self.undo)
        self.act_redo = em.addAction('Redo')
        self.act_redo.setShortcuts(['Ctrl+Y', 'Ctrl+Shift+Z'])
        self.act_redo.triggered.connect(self.redo)
        self._update_undo_actions()
        g = mb.addMenu('&Group')
        g.addAction('Remove current group', self.remove_current)
        g.addAction('Remove checked groups', self.remove_checked)
        g.addAction('Check all groups', lambda: self.listw.set_all_checked(True))
        g.addAction('Uncheck all groups', lambda: self.listw.set_all_checked(False))
        g.addSeparator()
        g.addAction('Align / calibrate energy…', self.align_energy)
        g.addAction('Apply current parameters to all groups', self.apply_to_all)
        g.addAction('Reset current group to automatic parameters', self.reset_current)
        pm = mb.addMenu('&Plot')
        pm.addAction('Pop out XAFS plot', lambda: self.plots.pop_out('E'))
        pm.addAction('Pop out EXAFS in k plot', lambda: self.plots.pop_out('k'))
        pm.addAction('Pop out EXAFS in R plot', lambda: self.plots.pop_out('R'))
        pm.addAction('Dock all plots back into the main window', lambda: self.plots.dock())
        pm.addSeparator()
        pm.addAction('WT-EXAFS (wavelet k–R map)…', self.show_wavelet)
        qm = mb.addMenu('&Quality')
        qm.addAction('Run AI check on current group', lambda: self.run_quality(self.current(), force=True))
        qm.addAction('Run AI check on selected groups', self.run_quality_selected)
        qm.addAction('Run AI check on all groups', self.run_quality_all)
        qm.addSeparator()
        # AI 판독은 선택 기능: 기본은 꺼짐(파일당 0.2~1.6초 걸려 일괄 로딩이 느려지므로)
        self.act_auto_quality = qm.addAction('Run AI check automatically when loading (slower)')
        self.act_auto_quality.setCheckable(True)
        self.act_auto_quality.setChecked(False)
        qm.addSeparator()
        qm.addAction('Export AI check report (CSV)…', lambda: self.export_report('csv'))
        qm.addAction('Export AI check report (HTML)…', lambda: self.export_report('html'))
        menu = mb.addMenu('Merge')                                   # 구현되지 않은 메뉴(Energy·Mark·Freeze·Monitor)는 뺐다 — 기능을 만들 때 다시 추가
        self.menus['Merge'] = menu
        menu.addAction('Merge selected groups (μ(E))', lambda: self.merge_selected('mu'))
        menu.addAction('Merge selected groups (normalized μ(E))', lambda: self.merge_selected('norm'))
        vm = mb.addMenu('&View')
        tm = vm.addMenu('Theme')
        self.theme_actions = {}
        grp_t = QtGui.QActionGroup(self)
        for nm in ('dark', 'light'):
            a = tm.addAction(nm.capitalize())
            a.setCheckable(True)
            a.setChecked(nm == 'light')
            grp_t.addAction(a)
            a.triggered.connect(lambda _=False, n=nm: self.set_theme(n))
            self.theme_actions[nm] = a
        lm = vm.addMenu('Language')                                  # 한국어 / English — 다음 실행부터 적용
        grp_l = QtGui.QActionGroup(self)
        self.lang_actions = {}
        for code, name in (('ko', '한국어'), ('en', 'English')):
            a = lm.addAction(name)
            a.setCheckable(True)
            a.setChecked(code == i18n.language())
            grp_l.addAction(a)
            a.triggered.connect(lambda _=False, c=code: self.set_language_pref(c))
            self.lang_actions[code] = a
        vm.addSeparator()
        vm.addAction(self.act_dual)
        self.act_dock_all = vm.addAction('Dock all panels back (Ctrl+Shift+D)', self.dock_all_panels)
        self.act_dock_all.setShortcut('Ctrl+Shift+D')
        vm.addAction('Dock Data groups', lambda: self.dock_panel('groups'))
        vm.addAction('Dock Parameters', lambda: self.dock_panel('params'))
        self.act_reset_layout = vm.addAction('Reset layout to default (Ctrl+Shift+0)', self.reset_layout)
        self.act_reset_layout.setShortcut('Ctrl+Shift+0')
        vm.addAction(self.act_minimal)
        for k in ('groups', 'params'):
            vm.addAction(self.act_panels[k])
        vm.addAction('Show all panels', lambda: self.set_minimal(False))
        vm.addSeparator()
        vm.addAction('Reset layout and all parameters to default…', lambda: self.reset_all_defaults())
        vm.addSeparator()
        vm.addAction('3D view options…', lambda: self.show_view3d_options())
        vm.addSeparator()
        self.act_fullscreen = vm.addAction('Full screen')
        self.act_fullscreen.setShortcut('F11')
        self.act_fullscreen.setCheckable(True)
        self.act_fullscreen.toggled.connect(self.set_fullscreen)
        h = mb.addMenu('&Help')
        h.addAction('About %s' % APP_NAME, lambda: self.show_about())
        h.addAction('Acknowledgements && citations…', lambda: self.show_about(citations=True))

    def set_language_pref(self, code):
        """언어(ko/en)를 저장한다. 이미 만든 화면의 글자는 그대로이므로 다시 시작해야 적용된다."""
        if code == i18n.language() and i18n.saved_language() == code:
            return False
        ok = i18n.save_language(code)
        W.QMessageBox.information(self, 'Language', tx('언어 설정을 저장했습니다. 프로그램을 다시 시작하면 적용됩니다.') if ok
                                  else tx('언어 설정을 저장하지 못했습니다.'))
        return ok

    # 동작 -------------------------------------------------------------
    # 설정 자동 저장·복원 --------------------------------------------------------------------
    def collect_state(self):
        """저장할 보기 설정(창·도크·그래프·Artemis·테마·메뉴 옵션). 데이터는 저장하지 않는다."""
        geo = None
        try:
            geo = bytes(self.saveGeometry().toHex()).decode('ascii')
        except Exception:
            pass
        floating = {}
        for k, d in self.docks.items():
            g = d.geometry()
            floating[k] = dict(floating=d.isFloating(), geom=[g.x(), g.y(), g.width(), g.height()])
        return dict(
            window=dict(maximized=bool(self.isMaximized() or self.isFullScreen()), geometry=geo),
            theme=theme.current()['name'],
            flags=dict(column_dialog=self.act_column_dialog.isChecked(), auto_quality=self.act_auto_quality.isChecked()),
            docks=dict(ratio=dict(self.dock_ratio), ratio_art=dict(self.dock_ratio_art), visible={k: a.isChecked() for k, a in self.act_panels.items()}, floating=floating),
            param_tab=self.param_tabs.currentIndex(), last_dir=self.last_dir,
            plots=self.plots.get_prefs(), artemis=self.artemis.get_prefs())

    def save_settings(self):
        """현재 보기 설정을 파일에 쓴다(바뀐 것이 없으면 쓰지 않는다). 설정 초기화 직후에는 쓰지 않는다."""
        if self._no_save:
            return False
        try:
            return self.prefs.save(self.collect_state())
        except Exception:
            return False

    def load_settings(self):
        """저장된 설정을 적용한다. 항목마다 따로 시도해 일부가 망가져도 나머지는 적용한다."""
        d = self.prefs.load()
        self._state_window = d.get('window', {}) if isinstance(d.get('window'), dict) else {}
        if not d:
            return False
        steps = (self._load_theme, self._load_flags, self._load_plots, self._load_artemis, self._load_docks)
        for fn in steps:
            try:
                fn(d)
            except Exception:
                pass
        if isinstance(d.get('last_dir'), str):
            self.last_dir = d['last_dir']
        try:
            if d.get('param_tab') in (0, 1):
                self.param_tabs.setCurrentIndex(d['param_tab'])
        except Exception:
            pass
        self.refresh_plot()
        return True

    def _load_theme(self, d):
        if d.get('theme') in theme.THEMES and d['theme'] != theme.current()['name']:
            self.set_theme(d['theme'])

    def _load_flags(self, d):
        f = d.get('flags') or {}
        self.act_column_dialog.setChecked(bool(f.get('column_dialog', True)))
        self.act_auto_quality.setChecked(bool(f.get('auto_quality', False)))

    def _load_plots(self, d):
        if isinstance(d.get('plots'), dict):
            self.plots.set_prefs(d['plots'])

    def _load_artemis(self, d):
        if isinstance(d.get('artemis'), dict):
            self.artemis.set_prefs(d['artemis'])

    def reset_layout(self):
        """화면 배치만 기본값으로: 두 패널을 왼쪽에 붙이고(듀얼·Minimal 해제) 패널 폭과 그래프·모델 편집 분할을 처음 비율로. 분석 설정은 그대로."""
        self.set_dual(False)
        self.set_minimal(False)
        self._dock_default()
        self.plots.reset_layout()
        self.artemis.editor_split.reset()
        QtCore.QTimer.singleShot(0, self._apply_dock_ratio)
        self.statusBar().showMessage(tx('화면 배치를 기본값으로 되돌렸습니다.'), 4000)

    def _load_docks(self, d):
        dk = d.get('docks') or {}
        # 도크 폭 비율은 시작할 때 항상 기본값(DOCK_RATIO · DOCK_RATIO_ART) — 지난번에 끌어 바꾼 폭은 그 세션에서만
        vis = dk.get('visible') or {}
        for k, a in self.act_panels.items():
            if k in vis:
                a.blockSignals(True)
                a.setChecked(bool(vis[k]))
                a.blockSignals(False)
        self._apply_panels()
        screens = QtGui.QGuiApplication.screens()
        for k, st in (dk.get('floating') or {}).items():
            if k in self.docks and isinstance(st, dict) and st.get('floating') and isinstance(st.get('geom'), list) and len(st['geom']) == 4:
                x, y, w, h = st['geom']
                if any(sc.geometry().contains(QtCore.QPoint(x + w // 2, y + 20)) for sc in screens):      # 모니터가 없어졌으면 붙여 둔다
                    self.float_panel(k)
                    self.docks[k].setGeometry(x, y, max(w, 200), max(h, 200))
                    self.dual = True
                    self.act_dual.blockSignals(True)
                    self.act_dual.setChecked(True)
                    self.act_dual.blockSignals(False)
        self._apply_dock_ratio()

    def show_restored(self, windowed=False):
        """창을 띄운다 — 저장된 크기·위치(최대화 여부)를 복원. windowed=True 면 최대화하지 않는다."""
        st = self._state_window
        geo = st.get('geometry')
        normal = bool(windowed or (geo and st.get('maximized') is False))
        self.setWindowState(self.windowState() & ~QtCore.Qt.WindowMaximized)       # 시작할 때 걸어 둔 '최대화' 표시를 먼저 푼다(저장된 일반 크기가 덮이지 않게)
        if geo:
            try:
                self.restoreGeometry(QtCore.QByteArray.fromHex(geo.encode('ascii')))
            except Exception:
                pass
        if normal:
            self.setWindowState(self.windowState() & ~QtCore.Qt.WindowMaximized)
            self.show()
        else:
            self.showMaximized()

    def reset_all_defaults(self, confirm=True):
        """레이아웃(도크·패널·그래프 배치·테마·그래프 옵션)과 모든 파라미터 값(데이터 그룹의 분석 파라미터 · Artemis 의 Fit 설정)을 기본값으로 되돌린다.
        데이터 그룹·Artemis 모델·변수 표의 내용은 지우지 않는다. 되돌렸으면 True."""
        if confirm and W.QMessageBox.question(self, 'Reset', tx('레이아웃과 모든 파라미터 값을 기본값으로 되돌립니다(데이터·모델은 그대로). 계속할까요?')) != W.QMessageBox.Yes:
            return False
        d = dict(self._default_state)
        self.set_minimal(False)
        self.set_dual(False)
        for fn in (self._load_theme, self._load_flags, self._load_plots, self._load_artemis, self._load_docks):
            try:
                fn(d)
            except Exception:
                pass
        self._dock_default()
        self.param_tabs.setCurrentIndex(0)
        n = 0
        for g in self.groups:
            if g.frozen or g.energy is None:
                continue
            try:
                g.eshift = 0.0
                analyze(g, Params())
                n += 1
            except Exception as e:
                self.statusBar().showMessage('%s: %s' % (g.name, e), 8000)
        cur = self.current()
        if cur is not None:
            self.settings.show_group(cur)
        self.refresh_plot()
        self.statusBar().showMessage(tx('레이아웃과 파라미터 %d개 그룹을 기본값으로 되돌렸습니다.') % n, 8000)
        return True

    def reset_saved_settings(self):
        """저장된 설정을 지운다 — 이 실행이 끝날 때 다시 저장하지 않으므로 다음 실행부터 기본 설정으로 시작한다."""
        self.prefs.clear()
        self._no_save = True
        self.statusBar().showMessage(tx('저장된 설정을 지웠습니다. 다음 실행부터 기본 설정으로 시작합니다.'), 8000)

    def closeEvent(self, ev):
        self.save_settings()
        super().closeEvent(ev)

    def show_view3d_options(self):
        """View ▸ 3D view options… — 3D 구조 보기/숨기기 옵션(Bonds·라벨·원소별 숨김·원자 크기 …)을 별도 창으로 띄운다.
        창은 하나만 만들어 두고 다시 열면 앞으로 가져온다. 옵션은 바꾸는 즉시 3D 그림에 적용된다."""
        win = getattr(self, 'view3d_win', None)
        if win is None:
            win = self.view3d_win = View3DOptionsWindow(self, self.artemis.view_page)
        win.show()
        if win.isMinimized():
            win.showNormal()
        win.raise_()
        win.activateWindow()
        return win

    def show_about(self, citations=False):
        """About 창(이름·부제·감사 문구·인용 정보). citations=True 면 인용 정보 위치로 이동."""
        dlg = AboutDialog(self, self._larch_ver(), focus_citations=citations)
        dlg.exec()
        return dlg

    def checked_groups(self):
        """체크 표시한 그룹들(표 순서). 병합·AI 판독·삭제·겹쳐 그리기의 대상."""
        return [self.groups[r] for r in self.listw.checked_rows() if r < len(self.groups)]

    def _on_checks_changed(self):
        self._sync_rows()
        if self.plots.chip_overlay.isChecked():
            self.refresh_plot()

    def current(self):
        i = self.listw.currentRow()
        return self.groups[i] if 0 <= i < len(self.groups) else None

    def _on_fit_view(self, show, paths):
        self.plots.fit_visible, self.plots.fit_paths = bool(show), bool(paths)
        self.refresh_plot()

    def _apply_view_options(self, d):
        """Artemis 탭의 '3D view' 옵션을 3D 보기에 적용한다(show=False 면 3D 창을 숨기고 k·R 이 전체 폭을 쓴다)."""
        self.plots.view3d.set_options(**{k: v for k, v in d.items() if k != 'show'})
        for key, chk in (('bonds', self.plots.chk_bonds), ('labels', self.plots.chk_labels)):      # Artemis 탭 → 머리줄
            if chk.isChecked() != d.get(key):
                chk.blockSignals(True)
                chk.setChecked(bool(d.get(key)))
                chk.blockSignals(False)
        self.plots.card3d.setVisible(bool(d.get('show', True)))
        self.artemis.editor_split.set_ratio(self.artemis.editor_split.ratio)       # 3D 를 숨기면 모델 편집이 세로 전체, 다시 보이면 원래 비율

    def _on_param_tab(self, i):
        """Athena ↔ Artemis: 화면 전체 배치를 바꾼다 — 그래프 영역, 왼쪽 목록(Artemis 는 Models 도 함께), 도크 폭, 모드 버튼."""
        art = self.param_tabs.widget(i) is self.artemis
        self.plots.set_artemis_mode(art)
        self.side.set_artemis(art)
        b = self.mode_buttons['Artemis' if art else 'Athena']
        if not b.isChecked():
            b.setChecked(True)
        self.docks['params'].setWindowTitle('Model' if art else 'Parameters')
        self._apply_dock_ratio()

    def _on_select(self, _row):
        grp = self.current()
        if hasattr(self, 'artemis'):
            self.artemis.show_fit_for(grp)
        self._update_title(grp)
        self.settings.show_group(grp)
        self.plots.highlight = None
        self.quality.set_result(grp.quality if grp else None)
        self.refresh_plot()

    def _update_title(self, grp):
        """그룹 이름 + (분석 중 알림이 있으면) ⚠ 표시와 설명 툴팁."""
        if grp is None:
            self.title_lab.setText('<b>&lt;untitled&gt;</b>')
            self.title_lab.setToolTip('')
            return
        warn = ' <span style="color:#d03a3a" title="%s">⚠</span>' % grp.note if grp.note else ''
        self.title_lab.setText('<b>%s</b>%s' % (grp.name, warn))
        self.title_lab.setToolTip(grp.note)

    def show_wavelet(self):
        """WT-EXAFS 창(하나만 유지) — 현재 그룹을 보여 주고, 이후 그룹을 바꾸면 따라간다."""
        from .wavelet_window import WaveletWindow
        if getattr(self, 'wavelet_win', None) is None:
            self.wavelet_win = WaveletWindow(self)
        self.wavelet_win.set_group(self.current())
        self.wavelet_win.show()
        self.wavelet_win.raise_()
        self.wavelet_win.activateWindow()

    def refresh_plot(self):
        ww = getattr(self, 'wavelet_win', None)
        if ww is not None and ww.isVisible():
            ww.set_group(self.current())
        ov = self.checked_groups() if self.plots.chip_overlay.isChecked() else None
        self.plots.draw(self.current(), overlay=ov)
        self._sync_rows()

    def _sync_group_combo(self):
        cb = self.cmb_group
        names = [g.name for g in self.groups]
        cb.blockSignals(True)
        if [cb.itemText(i) for i in range(cb.count())] != names:
            cb.clear()
            cb.addItems(names)
        cb.setCurrentIndex(self.listw.currentRow() if self.groups else -1)
        cb.blockSignals(False)

    def _sync_rows(self):
        """표의 모든 행(AI 판정·E0·edge step·모드 …)과 탭 제목의 그룹 수를 현재 상태로 맞춘다."""
        for i, g in enumerate(self.groups):
            if i < self.listw.count():
                self.listw.fill(i, g)
        n, judged = len(self.groups), sum(g.quality is not None for g in self.groups)
        nc = len(self.listw.checked_rows())
        self.group_count.setText('%d group%s · %d checked · AI checked %d' % (n, '' if n == 1 else 's', nc, judged))
        self.side.set_data_count(n)
        self._sync_group_combo()

    def show_plot_window(self):
        """그래프를 별도 창으로 띄운다(Pop out). 이미 떼어 냈으면 새로 만들지 않고 앞으로 가져온다."""
        self.plots.pop_out('E')

    def set_fullscreen(self, on):
        """F11: 제목 표시줄까지 없애는 전체 화면 ↔ 최대화(기본)."""
        if on:
            self.showFullScreen()
        else:
            self.showMaximized()

    def set_theme(self, name):
        theme.apply_theme(name)
        self.plots.apply_theme()
        self.theme_actions[name].setChecked(True)
        self.refresh_plot()
