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


def test_window_loads_and_plots(monkeypatch):
    from qtpy import QtWidgets
    warned = []        # 경고 대화상자는 모달이라 테스트가 멈추므로 가로챈다
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: warned.append(a[2:]))
    from xafs_analysis.gui.main_window import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    w.add_files(FILES)
    assert len(w.groups) == len(FILES) and w.listw.count() == len(FILES)
    assert w.settings.f['e0'].text() != '' and w.settings.f['kmax'].text() != ''
    for kind in ('E', 'k', 'R'):                                  # 세 그래프(XAFS·EXAFS in k·R)가 동시에 그려진다
        w.plots._set_kind(kind)
        assert len(w.plots.plot.plotItem.items) > 0, kind
        assert len(w.plots.canvases[kind].plot.plotItem.items) > 0, kind
    # 일체형: 세 그래프는 메인 창에 내장되어 있고, 필요하면 그래프마다 Pop out 으로 떼어 낸다(그래프마다 창은 하나만)
    from xafs_analysis.gui.main_window import PlotWindow
    E = w.plots.canvases['E']
    assert all(c.plot.window() is w for c in w.plots.canvases.values()) and w.plot_window is None and not w.plots.popped
    w.show_plot_window()                                          # = XAFS 그래프를 떼어 냄
    pw = w.plot_window
    assert pw.isWindow() and pw.parent() is w and pw.isVisible() and pw.canvas is E
    assert E.plot.window() is pw and E.popped and w.plots.popped and E.placeholder.isVisibleTo(w)
    assert w.plots.canvases['k'].plot.window() is w               # 나머지 그래프는 그대로 메인 창에
    for _ in range(3):                                            # 반복해도 새 창이 생기지 않는다
        w.show_plot_window()
        w.plots._set_kind('R')
    assert w.plot_window is pw and len(w.findChildren(PlotWindow)) == 1
    assert len(E.plot.plotItem.items) > 0                         # 떼어 낸 뒤에도 그려진다
    pw.close()                                                    # 창을 닫으면 메인 창으로 되돌아온다
    assert not pw.isVisible() and not E.popped and E.plot.window() is w
    w.show_plot_window()                                          # 다시 떼어 낼 수 있고 같은 창을 쓴다
    assert w.plot_window is pw and pw.isVisible() and len(w.findChildren(PlotWindow)) == 1
    E.btn_pop.click()                                             # Dock 버튼으로도 붙는다
    assert not E.popped and E.plot.window() is w
    w.plots.pop_out('k')
    w.plots.pop_out('R')                                          # 그래프 3개는 각각 창을 가질 수 있다(그래프당 하나)
    assert len(w.findChildren(PlotWindow)) == 3
    w.plots.dock()
    assert not w.plots.popped
    w.remove_current()
    assert len(w.groups) == len(FILES) - 1
    w.add_files([os.path.join(ROOT, 'nonexistent.dat')])          # 없는 파일 → 경고만, 그룹은 안 늘어남
    assert len(w.groups) == len(FILES) - 1 and len(warned) == 1
