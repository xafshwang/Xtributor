import glob
import os
import sys

import pytest

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
pytestmark = pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')


@pytest.fixture
def win(monkeypatch):
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    w.add_files(FILES)
    return w


def wheel(widget, delta=-120):
    from qtpy import QtCore, QtGui, QtWidgets
    ev = QtGui.QWheelEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5), QtCore.QPoint(0, 0), QtCore.QPoint(0, delta),
                           QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(widget, ev)


def test_default_theme_is_light(win):
    from qtpy import QtWidgets
    from xafs_analysis.gui import theme
    assert theme.current()['name'] == 'light'
    assert QtWidgets.QApplication.instance().property('xafs_theme') == 'light'
    assert win.theme_actions['light'].isChecked() and not win.theme_actions['dark'].isChecked()
    bg = win.plots.plot.backgroundBrush().color()
    assert bg.lightness() > 200                                             # 밝은 그래프 배경
    win.set_theme('dark')                                                   # 다크로 바꿀 수 있고 다시 돌아온다
    assert win.plots.plot.backgroundBrush().color().lightness() < 60
    win.set_theme('light')


def test_starts_maximized_and_f11_fullscreen(win):
    from qtpy import QtCore
    assert win.windowState() & QtCore.Qt.WindowMaximized                    # 기본은 전체 화면(최대화)
    assert win.act_fullscreen.shortcut().toString() == 'F11'
    win.act_fullscreen.setChecked(True)
    assert win.windowState() & QtCore.Qt.WindowFullScreen
    win.act_fullscreen.setChecked(False)
    assert not (win.windowState() & QtCore.Qt.WindowFullScreen)


def test_wheel_does_not_change_combo_values(win):
    """마우스 휠로 Mode·clamp·window 같은 설정이 바뀌지 않는다."""
    f = win.settings.f
    g = win.current()
    before = {k: f[k].currentIndex() for k in ('mode', 'clamp_lo', 'clamp_hi', 'window', 'rwindow', 'edge')}
    mode0, params0 = g.mode, g.params.as_dict()
    for k in before:
        for d in (-120, 120, -240):
            wheel(f[k], d)
    assert {k: f[k].currentIndex() for k in before} == before
    assert g.mode == mode0 and g.params.as_dict() == params0                # 분석 파라미터도 그대로


def test_wheel_does_not_switch_tabs_but_scrolls_parameters(win):
    for tabs in (win.artemis.tabs, win.artemis.fit_results, win.param_tabs):                # 탭 막대 위에서 돌려도 탭이 바뀌지 않는다
        i0 = tabs.currentIndex()
        wheel(tabs.tabBar(), -120)
        wheel(tabs.tabBar(), 120)
        assert tabs.currentIndex() == i0
    # 콤보 위에서 돌려도 바깥 스크롤 영역(Parameters)은 스크롤된다
    area = win.settings.parentWidget()
    while area is not None and not hasattr(area, 'verticalScrollBar'):
        area = area.parentWidget()
    win.resize(1200, 500)
    win.settings.setMinimumHeight(1400)
    bar = area.verticalScrollBar()
    assert bar.maximum() > 0 and bar.value() == 0
    wheel(win.settings.f['mode'], -120)
    assert bar.value() > 0 and win.settings.f['mode'].currentText() == win.current().mode


def test_wheel_blocked_in_column_dialog_too(win):
    from xafs_analysis.gui.column_dialog import ColumnDialog
    from xafs_analysis.io import read_table, suggest_specs
    from xafs_analysis.io.reader import _read_text
    t = read_table(FILES[0])
    d = ColumnDialog(None, t, suggest_specs(t), text=_read_text(FILES[0]))
    u0, ty0 = d.cmb_units.currentIndex(), d.cmb_type.currentIndex()
    wheel(d.cmb_units, -120)
    wheel(d.cmb_type, -120)
    assert (d.cmb_units.currentIndex(), d.cmb_type.currentIndex()) == (u0, ty0)
