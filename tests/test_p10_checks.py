import glob
import os
import sys

import pytest

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
FE_ROWS = [i for i, f in enumerate(FILES) if 'Fe' in os.path.basename(f)]
pytestmark = pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')


@pytest.fixture
def win(monkeypatch):
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: warned.append(a[2:]))
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w._warned = warned
    w.show()
    w.add_files(FILES)
    return w


def check(w, rows, on=True):
    from qtpy import QtCore
    for r in rows:
        w.listw.item(r, 0).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)


def curve_names(w):
    return [it.opts.get('name') for it in w.plots.plot.plotItem.listDataItems()]


def test_every_group_has_an_unchecked_checkbox(win):
    from qtpy import QtCore
    tb = win.listw
    for r in range(tb.rowCount()):
        it = tb.item(r, 0)
        assert it.flags() & QtCore.Qt.ItemIsUserCheckable and it.checkState() == QtCore.Qt.Unchecked
    assert win.checked_groups() == [] and '0 checked' in win.group_count.text()


def test_checking_updates_count_and_survives_refresh(win):
    check(win, [1, 3])
    assert [g.name for g in win.checked_groups()] == [win.groups[1].name, win.groups[3].name]
    assert '2 checked' in win.group_count.text()
    win.run_quality_all()                                         # 표를 다시 채워도 체크 표시는 유지된다
    win.refresh_plot()
    assert win.listw.checked_rows() == [1, 3]
    win.listw.setCurrentRow(0)                                    # 현재 그룹(선택)을 바꿔도 체크와는 별개
    assert win.listw.checked_rows() == [1, 3]
    win.listw.set_all_checked(True)
    assert len(win.checked_groups()) == len(FILES) and '%d checked' % len(FILES) in win.group_count.text()
    win.listw.set_all_checked(False)
    assert win.checked_groups() == []


def test_merge_uses_checked_groups_before_selection(win):
    check(win, FE_ROWS)
    win.listw.clearSelection()
    m = win.merge_selected('mu')
    assert m is not None and m.header['merged_from'] == [win.groups[i].name for i in FE_ROWS]
    # 체크가 없으면 선택한 행을 쓴다(이전 동작 유지)
    win.listw.set_all_checked(False)
    win.listw.clearSelection()
    win.listw.item(FE_ROWS[0]).setSelected(True)
    win.listw.item(FE_ROWS[1]).setSelected(True)
    m2 = win.merge_selected('mu')
    assert m2.header['merged_from'] == [win.groups[FE_ROWS[0]].name, win.groups[FE_ROWS[1]].name]
    win.listw.set_all_checked(False)
    win.listw.clearSelection()
    assert win.merge_selected('mu') is None and win._warned                  # 아무것도 없으면 경고만


def test_ai_check_runs_only_on_checked(win):
    check(win, [0, 2])
    win.run_quality_selected()
    assert [g.quality is not None for g in win.groups][:4] == [True, False, True, False]
    assert all(g.quality is None for i, g in enumerate(win.groups) if i not in (0, 2))
    assert win.listw.item(0, 1).text() != '미판독' and win.listw.item(1, 1).text() == '미판독'


def test_remove_checked(win):
    n = len(win.groups)
    names = [g.name for g in win.groups]
    check(win, [1, 4])
    win.remove_checked()
    assert len(win.groups) == n - 2 and win.listw.rowCount() == n - 2
    assert [g.name for g in win.groups] == [x for i, x in enumerate(names) if i not in (1, 4)]
    win.remove_checked()                                          # 체크가 없으면 아무것도 지우지 않는다
    assert len(win.groups) == n - 2 and '체크한 그룹이 없습니다' in win.statusBar().currentMessage()


def test_overlay_checked_groups_on_plot(win):
    p = win.plots
    win.listw.setCurrentRow(0)
    check(win, FE_ROWS)
    assert not p.chip_overlay.isChecked() and len(curve_names(win)) >= 1
    p.chip_overlay.setChecked(True)                               # 체크한 그룹만 겹쳐 그린다
    assert curve_names(win) == [win.groups[i].name for i in FE_ROWS]
    for kind in ('k', 'R'):                                       # 세 그래프 모두에 겹쳐 그려진다
        p._set_kind(kind)
        assert curve_names(win) == [win.groups[i].name for i in FE_ROWS], kind
    p._set_kind('E')
    check(win, [FE_ROWS[0]], on=False)                            # 체크를 풀면 곧바로 그래프에서 빠진다
    assert curve_names(win) == [win.groups[i].name for i in FE_ROWS[1:]]
    p.chip_overlay.setChecked(False)                              # 끄면 현재 그룹 하나만
    assert win.groups[FE_ROWS[1]].name not in curve_names(win)


def test_left_column_is_narrow_and_check_menu_exists(win):
    from qtpy import QtWidgets
    QtWidgets.QApplication.processEvents()
    assert win.side.width() <= 300                         # 1열(파일리스트)을 좁게
    texts = [a.text() for a in win.checked_menu.actions() if a.text()]
    assert texts == ['Merge checked (μ(E))', 'Merge checked (normalized μ(E))', 'Run AI check on checked', 'Remove checked']
    assert not hasattr(win, 'btn_checked')                        # Checked 버튼은 없고 우클릭 메뉴로 이동
    names = [a.text() for a in win.menus['Merge'].actions()] if 'Merge' in win.menus else []
    assert len(names) == 2


def test_panel_has_only_all_none_and_marked_to_current(win):
    from qtpy import QtWidgets
    texts = {b.text() for b in win.side.data_section.findChildren(QtWidgets.QPushButton)}
    assert texts == {'All', 'None', 'Import'}
    assert 'Set marked values to current' in [a.text() for a in win._build_group_menu().actions()]
    src = win.groups[FE_ROWS[0]]
    other = win.groups[FE_ROWS[1]]
    win.listw.setCurrentRow(FE_ROWS[0])
    src.params.rbkg = 1.3
    check(win, [FE_ROWS[1]])
    win.set_marked_to_current()
    assert other.params.rbkg == 1.3


def test_minimal_mode_hides_panels_and_group_combo_follows(win):
    """Minimal: 그룹·파라미터·AI 패널이 모두 숨겨지고 그래프가 전폭을 쓴다. 툴바 콤보로 그룹을 고르고, 패널은 각각 다시 켤 수 있다."""
    from qtpy import QtWidgets
    win.show()
    QtWidgets.QApplication.processEvents()
    assert win.listw.isVisible() and win.settings.isVisible()      # 기본(classic)은 두 패널 모두 표시
    w0 = win.plots.width()
    win.set_minimal(True)
    QtWidgets.QApplication.processEvents()
    assert not (win.listw.isVisible() or win.settings.isVisible() or win.dock_groups.isVisible() or win.dock_params.isVisible())
    assert win.plots.width() > w0 + 300 and win.act_minimal.isChecked()
    assert win.cmb_group.count() == len(win.groups)
    win.cmb_group.activated.emit(2)                          # 콤보로 그룹 선택 → 현재 그룹이 바뀐다
    assert win.current() is win.groups[2] and win.cmb_group.currentIndex() == 2
    win.act_panels['params'].setChecked(True)                # 파라미터만 다시 켠다
    QtWidgets.QApplication.processEvents()
    assert win.settings.isVisible() and not win.listw.isVisible()
    assert not win.act_minimal.isChecked()
    win.set_minimal(False)
    QtWidgets.QApplication.processEvents()
    assert win.listw.isVisible() and win.settings.isVisible()


def test_docked_by_default_and_dual_floats_docks(win):
    """기본은 도킹(메인 창 왼쪽). 듀얼은 두 도크를 떼어 별도 창으로, 해제하면 다시 붙는다. 도크는 X 로 닫아도 메뉴로 되살린다."""
    from qtpy import QtWidgets
    win.show()
    QtWidgets.QApplication.processEvents()
    dg, dp = win.dock_groups, win.dock_params
    assert not dg.isFloating() and not dp.isFloating() and not win.dual
    assert dg.parentWidget() is win and win.listw.window() is win and win.settings.window() is win
    w0 = win.plots.width()
    win.set_dual(True)
    QtWidgets.QApplication.processEvents()
    assert dg.isFloating() and dp.isFloating() and win.dual and win.act_dual.isChecked()
    for part, d in ((win.listw, dg), (win.settings, dp)):
        assert part.window() is d and part.isVisible()
    assert win.plots.window() is win and win.plots.width() > w0 + 300
    win.listw.setCurrentRow(2)                                 # 떼어 낸 창에서 고른 그룹이 메인 창 그래프에 반영된다
    assert win.current() is win.groups[2]
    win.set_dual(False)
    QtWidgets.QApplication.processEvents()
    assert not dg.isFloating() and not dp.isFloating() and not win.dual and not win.act_dual.isChecked()
    for part in (win.listw, win.settings):
        assert part.window() is win and part.isVisible()
    dp.close()                                                 # X 로 닫으면 메뉴 체크가 꺼지고, 다시 켜면 돌아온다
    QtWidgets.QApplication.processEvents()
    assert not win.settings.isVisible() and not win.act_panels['params'].isChecked()
    win.act_panels['params'].setChecked(True)
    QtWidgets.QApplication.processEvents()
    assert win.settings.isVisible()


def test_ai_panel_is_not_shown_but_judgement_still_works(win):
    """AI 패널은 화면에서 뺐다 — 판독 기능(점·툴팁·마커)은 그대로."""
    assert not win.quality.isVisible() and 'ai' not in win.act_panels
    assert win.quality.parentWidget() is win
    g = win.groups[0]
    win.run_quality(g, force=True)
    assert g.quality is not None and win.listw.item(0, 0) is not None


def test_floating_panels_can_be_docked_back_with_button_double_click_and_menu(win):
    """떼어 낸 패널을 다시 붙일 수 있다: 제목줄 [Dock] 버튼 · 제목줄 더블클릭 · View 메뉴 · Ctrl+Shift+D."""
    from qtpy import QtCore, QtGui, QtWidgets
    from xafs_analysis.gui.main_window import DockTitleBar
    win.showNormal()
    win.resize(1500, 900)
    QtWidgets.QApplication.processEvents()
    dg, dp = win.dock_groups, win.dock_params
    pos = lambda w: w.mapTo(win, QtCore.QPoint(0, 0))
    for d in (dg, dp):
        tb = d.titleBarWidget()
        assert isinstance(tb, DockTitleBar) and tb.btn_float.text() == '⇲ Float' and not d.isFloating()
    dg.titleBarWidget().btn_float.click()                                  # [Float] → 떼어 냄
    QtWidgets.QApplication.processEvents()
    assert dg.isFloating() and dg.titleBarWidget().btn_float.text() == '⇱ Dock' and not dp.isFloating()
    dg.titleBarWidget().btn_float.click()                                  # [Dock] → 다시 붙음(Data groups 가 Parameters 왼쪽)
    QtWidgets.QApplication.processEvents()
    assert not dg.isFloating() and dg.parentWidget() is win and pos(dg).x() < pos(dp).x() < pos(win.plots).x()
    assert dg.titleBarWidget().btn_float.text() == '⇲ Float'
    dp.titleBarWidget().btn_float.click()                                  # Parameters 만 떼어 냈다가
    QtWidgets.QApplication.processEvents()
    assert dp.isFloating() and not dg.isFloating()
    dp.titleBarWidget().mouseDoubleClickEvent(QtGui.QMouseEvent(QtCore.QEvent.MouseButtonDblClick, QtCore.QPointF(5, 5), QtCore.QPointF(5, 5),
                                                                QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))   # 제목줄 더블클릭
    QtWidgets.QApplication.processEvents()
    assert not dp.isFloating() and pos(dg).x() < pos(dp).x() < pos(win.plots).x()
    win.float_panel('groups')                                              # 둘 다 떼어 낸 뒤 메뉴 항목으로 하나씩 / 한꺼번에
    win.float_panel('params')
    QtWidgets.QApplication.processEvents()
    assert dg.isFloating() and dp.isFloating()
    win.dock_panel('params')                                               # 다른 패널이 아직 떠 있어도 먼저 붙을 수 있다
    QtWidgets.QApplication.processEvents()
    assert not dp.isFloating() and dg.isFloating()
    win.dock_all_panels()
    QtWidgets.QApplication.processEvents()
    assert not dg.isFloating() and not dp.isFloating() and pos(dg).x() < pos(dp).x() < pos(win.plots).x()
    assert win.act_dock_all.shortcut().toString() == 'Ctrl+Shift+D' and win.act_dock_all in dg.actions()
    titles = [a.text() for m in win.menuBar().findChildren(QtWidgets.QMenu) for a in m.actions()]
    assert 'Dock Data groups' in titles and 'Dock Parameters' in titles


def test_dual_mode_float_then_redock_each_panel(win):
    from qtpy import QtWidgets
    win.set_dual(True)
    QtWidgets.QApplication.processEvents()
    assert win.dual and win.dock_groups.isFloating() and win.dock_params.isFloating()
    win.dock_panel('groups')
    assert win.dual and not win.dock_groups.isFloating()                  # 하나만 붙여도 나머지는 떠 있으므로 듀얼 유지
    win.dock_panel('params')
    QtWidgets.QApplication.processEvents()
    assert not win.dual and not win.act_dual.isChecked() and not win.dock_params.isFloating()
    win.dock_panel('params')                                              # 이미 붙어 있어도 오류 없이
    assert not win.dock_params.isFloating()
