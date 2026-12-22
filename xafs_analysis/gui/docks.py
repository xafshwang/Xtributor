# -*- coding: utf-8 -*-
"""도크 제목줄(Float/Dock 버튼)과 MainWindow 의 도크 관리 믹스인."""
from qtpy import QtCore, QtGui, QtWidgets as W
from ..i18n import tx


DOCK_RATIO = {'groups': 0.13, 'params': 0.25}              # Athena 모드: 창 너비 대비 기본 도크 폭(Data groups 13 % · Parameters 25 % → 그래프 영역 62 %)
DOCK_RATIO_ART = {'groups': 0.15, 'params': 0.33}          # Artemis 모드: 목록(데이터+모델) 15 % · 모델 편집(경로·변수 표) 33 % → Fit·그래프·결과 52 %


class DockTitleBar(W.QWidget):
    """도크 제목줄: 제목 · [Float/Dock] · [✕]. 제목줄을 끌어 옮기고, 더블클릭하거나 버튼을 눌러 떼어 내기/다시 붙이기를 한다.
    (기본 제목줄은 떼어 낸 뒤 다시 붙이기가 잘 안 돼서, 누르기만 하면 확실히 다시 붙는 버튼을 직접 둔다.)"""

    def __init__(self, dock, toggle):
        super().__init__(dock)
        self.setObjectName('dockTitle')
        self._toggle = toggle
        lay = W.QHBoxLayout(self)
        lay.setContentsMargins(10, 3, 4, 3)
        lay.setSpacing(4)
        self.lab = W.QLabel(dock.windowTitle())
        self.lab.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)      # 제목을 잡고 끌어도 도크가 움직이도록
        self.lab.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)   # 제목이 길어도 도크의 최소 폭을 키우지 않는다
        self.lab.setMinimumWidth(10)
        lay.addWidget(self.lab, 1)
        self.btn_float = W.QToolButton()
        self.btn_float.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.btn_float.clicked.connect(lambda _=False: self._toggle())
        lay.addWidget(self.btn_float)
        self.btn_close = W.QToolButton()
        self.btn_close.setText('✕')
        self.btn_close.setToolTip(tx('닫기 (View 메뉴나 Ctrl+1/2 로 다시 열 수 있습니다)'))
        self.btn_close.clicked.connect(dock.close)
        lay.addWidget(self.btn_close)
        dock.windowTitleChanged.connect(self.lab.setText)
        dock.topLevelChanged.connect(self.sync)
        self.sync(dock.isFloating())

    def minimumSizeHint(self):
        return QtCore.QSize(120, self.sizeHint().height())

    def sync(self, floating):
        self.btn_float.setText('⇱ Dock' if floating else '⇲ Float')
        self.btn_float.setToolTip(tx('메인 창에 다시 붙입니다(더블클릭도 가능)') if floating else tx('별도 창으로 떼어 냅니다(더블클릭도 가능)'))

    def mouseDoubleClickEvent(self, ev):
        self._toggle()
        ev.accept()


class DockMixin:
    """MainWindow 의 도크(Data groups · Parameters) 동작: 비율 유지, 떼기·붙이기, 듀얼 모니터, Minimal.

    필요한 속성: docks(dict), dock_groups, dock_params, act_panels, act_minimal, act_dual, dual, dock_ratio, _dock_applying,
    _dock_in_resize, _dock_last (MainWindow.__init__ 이 만든다).
    """

    def _dock_default(self):
        """기본 도킹 배치: 왼쪽에 [Groups | Parameters] 를 나란히(폭은 모드별 기본 비율)."""
        for d in (self.dock_groups, self.dock_params):
            d.setFloating(False)
            self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, d)
        self.splitDockWidget(self.dock_groups, self.dock_params, QtCore.Qt.Horizontal)
        self.dock_ratio = dict(DOCK_RATIO)
        self.dock_ratio_art = dict(DOCK_RATIO_ART)
        self._apply_dock_ratio()

    def _ratio(self):
        """지금 모드(Athena · Artemis)의 도크 폭 비율 dict."""
        plots = getattr(self, 'plots', None)
        return self.dock_ratio_art if plots is not None and plots.artemis_mode else self.dock_ratio

    def _apply_dock_ratio(self):
        """붙어 있는 도크들의 폭을 지금 모드의 비율대로 맞춘다(최소 폭 이상)."""
        docked = [(k, d) for k, d in self.docks.items() if not d.isFloating() and d.isVisible()]
        if not docked or self.width() <= 0:
            return
        ratio = self._ratio()
        widths = [max(int(self.width() * ratio[k]), d.minimumSizeHint().width(), d.widget().minimumWidth() if d.widget() else 0)
                  for k, d in docked]
        self._dock_applying = True
        try:
            self.resizeDocks([d for _, d in docked], widths, QtCore.Qt.Horizontal)
        finally:
            self._dock_applying = False
        self._dock_last = {k: d.width() for k, d in docked}

    def resizeEvent(self, ev):
        self._dock_in_resize = True
        try:
            super().resizeEvent(ev)
            self._apply_dock_ratio()
        finally:
            self._dock_in_resize = False

    def showEvent(self, ev):
        super().showEvent(ev)
        QtCore.QTimer.singleShot(0, self._apply_dock_ratio)

    def eventFilter(self, obj, ev):
        """도크 폭이 사용자가 끌어서 바뀌면(우리가 맞춘 것이 아니면) 그 비율을 새 기준으로 기억한다."""
        try:
            if ev.type() == QtCore.QEvent.Resize and not self._dock_applying and not self._dock_in_resize and not getattr(self, '_dock_settling', False):
                key = obj.property('dock_key')
                full = all(not d.isFloating() and d.isVisible() for d in self.docks.values())   # 하나를 떼거나 숨기면 남은 도크가 늘어난다 — 그건 사용자가 고른 비율이 아니다
                if key in self.docks and full and self.width() > 0:
                    w = obj.width()
                    floor = max(obj.minimumSizeHint().width(), obj.widget().minimumWidth() if obj.widget() else 0)
                    if w <= floor + 1:                      # 최소 폭에 눌린 것은 사용자가 고른 비율이 아니다(작은 창) — 기억하지 않는다
                        self._dock_last[key] = w
                    elif key not in self._dock_last:
                        self._dock_last[key] = w
                    elif abs(w - self._dock_last[key]) > 3:
                        self._ratio()[key] = w / float(self.width())
                        self._dock_last[key] = w
        except RuntimeError:
            pass
        return super().eventFilter(obj, ev)

    def _arrange_docked(self):
        """붙어 있는(floating 이 아닌) 도크들을 왼쪽에 [Data groups | Parameters] 순서로 다시 배치한다."""
        docked = [d for d in (self.dock_groups, self.dock_params) if not d.isFloating()]
        for d in docked:
            self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, d)
            d.show()
        if len(docked) == 2:
            self.splitDockWidget(self.dock_groups, self.dock_params, QtCore.Qt.Horizontal)
        # 다시 붙인 도크의 배치는 이벤트 루프에서 끝난다(Qt 가 두 도크를 반씩 나누는 등) — 그동안의 폭 변화는 기억하지 않고, 끝난 뒤 기억한 비율로 다시 맞춘다
        self._dock_settling = True
        self._apply_dock_ratio()

        def settle():
            self._apply_dock_ratio()
            self._dock_settling = False
        QtCore.QTimer.singleShot(0, self._apply_dock_ratio)
        QtCore.QTimer.singleShot(120, settle)

    def _dock_top_changed(self, floating):
        """떼기·붙이기가 Qt 의 끌어 놓기로 일어나도 같은 규칙: 뗄 때는 기준 폭을 비우고, 붙으면 기억한 비율로 다시 맞춘다."""
        if floating:
            self._dock_last = {}
        elif not getattr(self, '_dock_settling', False):
            self._dock_settling = True
            QtCore.QTimer.singleShot(0, self._arrange_docked)

    def dock_panel(self, key):
        """떼어 낸 패널을 메인 창 왼쪽에 다시 붙인다(다른 패널이 붙어 있으면 그 옆, 순서는 Data groups | Parameters)."""
        d = self.docks[key]
        self._dock_settling = True                                   # 붙는 순간 남은 도크가 줄어드는 폭 변화도 기억하지 않는다
        d.setFloating(False)
        self._arrange_docked()
        if not any(x.isFloating() for x in self.docks.values()):
            self.dual = False
            self.act_dual.blockSignals(True)
            self.act_dual.setChecked(False)
            self.act_dual.blockSignals(False)
        self.act_panels[key].blockSignals(True)
        self.act_panels[key].setChecked(True)
        self.act_panels[key].blockSignals(False)
        return not d.isFloating()

    def float_panel(self, key):
        d = self.docks[key]
        w, h = max(d.width(), 360), max(d.height(), 500)
        self._dock_last = {}                                         # 떼는 동안 남은 도크가 늘어난 폭을 기준으로 삼지 않는다
        d.setFloating(True)
        g = self.frameGeometry()
        d.setGeometry(g.left() + 90, g.top() + 110, w, h)
        d.show()
        d.raise_()

    def toggle_panel_float(self, key):
        d = self.docks[key]
        if d.isFloating():
            self.dock_panel(key)
        else:
            self.float_panel(key)

    def dock_all_panels(self):
        for k in ('groups', 'params'):
            if self.docks[k].isFloating():
                self.dock_panel(k)
        self._arrange_docked()

    def _dock_visibility(self, key, on):
        """도크를 X 로 닫거나 View 메뉴로 열면 메뉴 체크를 맞춘다(창 전체가 숨겨진 경우는 무시)."""
        try:
            if not self.isVisible() and not on:
                return
        except RuntimeError:                         # 창이 이미 지워진 뒤(종료 중)의 신호
            return
        a = self.act_panels[key]
        if a.isChecked() != on:
            a.blockSignals(True)
            a.setChecked(on)
            a.blockSignals(False)
        self.act_minimal.blockSignals(True)
        self.act_minimal.setChecked(not any(x.isChecked() for x in self.act_panels.values()))
        self.act_minimal.blockSignals(False)

    def set_dual(self, on):
        """듀얼 모니터 배치. on: 그룹·파라미터 도크를 떼어 다른 모니터(없으면 왼쪽 위)에 놓고, 메인 창은 그래프만 쓴다.
        off: 두 도크를 메인 창 왼쪽에 다시 붙인다."""
        if on == self.dual:
            return
        self.dual = on
        if on:
            self.set_minimal(False)
            mine = self.screen()
            other = next((sc for sc in QtGui.QGuiApplication.screens() if sc is not mine), None)
            av = (other or mine).availableGeometry()
            gw, pw = 300, min(620, max(450, av.width() - 360))
            h = max(600, av.height() - 80)
            x0, y0 = av.left() + 20, av.top() + 40
            for d, (x, w) in ((self.dock_groups, (x0, gw)), (self.dock_params, (x0 + gw + 12, pw))):
                d.setFloating(True)
                d.setGeometry(x, y0, w, h)
                d.show()
        else:
            self._dock_settling = True
            for d in (self.dock_groups, self.dock_params):
                d.setFloating(False)
            self._arrange_docked()                                   # 기억한 비율(떼기 전 비율) 그대로
            self.set_minimal(False)
        self.act_dual.blockSignals(True)
        self.act_dual.setChecked(on)
        self.act_dual.blockSignals(False)

    def _apply_panels(self, *_):
        """두 패널(그룹·파라미터) 각각의 표시 여부를 적용한다. 모두 숨기면 그래프가 전폭을 쓴다."""
        for k, d in self.docks.items():
            d.setVisible(self.act_panels[k].isChecked())
        self.act_minimal.blockSignals(True)
        self.act_minimal.setChecked(not any(a.isChecked() for a in self.act_panels.values()))
        self.act_minimal.blockSignals(False)

    def set_minimal(self, on):
        """Minimal 보기: 그룹·파라미터 도크를 모두 숨기고 그래프만 보여 준다. 끄면 모두 다시 보인다."""
        for a in self.act_panels.values():
            a.blockSignals(True)
            a.setChecked(not on)
            a.blockSignals(False)
        self._apply_panels()
