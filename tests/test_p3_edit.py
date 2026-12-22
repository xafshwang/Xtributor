import glob
import os
import sys

import numpy as np
import pytest

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*Fe*.000')))
pytestmark = pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')


@pytest.fixture
def win(monkeypatch):
    from qtpy import QtWidgets
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.add_files(FILES)
    w.listw.setCurrentRow(0)
    return w


def edit(w, key, text):
    """사용자가 입력창에 값을 쓰고 Enter 를 친 것과 같다."""
    w.settings.f[key].setText(text)
    w.settings.f[key].editingFinished.emit()


def test_element_edge_guess(win):
    g = win.current()
    assert (g.element, g.edge) == ('Fe', 'K')
    assert win.settings.f['element'].text() == 'Fe'


def test_rbkg_changes_result(win):
    g = win.current()
    chi0 = np.array(g.result.chi)
    edit(win, 'rbkg', '1.8')
    assert g.params.rbkg == 1.8
    assert not np.allclose(chi0, g.result.chi)
    assert win.settings.f['rbkg'].text() == '1.8'


def test_only_edited_fields_are_manual(win):
    g = win.current()
    edit(win, 'pre1', '-150')
    assert g.params.pre1 == -150 and g.params.pre2 is None and g.params.norm1 is None   # 나머지는 자동
    edit(win, 'pre1', '')                                                               # 비우면 자동
    assert g.params.pre1 is None


def test_nnorm_and_flatten(win):
    g = win.current()
    win.settings.f['nnorm'][1].setChecked(True)
    assert g.params.nnorm == 1
    win.settings.f['flatten'].setChecked(False)
    assert g.params.flatten is False


def test_fixed_edge_step(win):
    g = win.current()
    edit(win, 'step', '1.0')
    assert g.params.step == 1.0 and win.settings.f['fixstep'].isChecked()
    assert abs(g.result.edge_step - 1.0) < 1e-6
    win.settings.f['fixstep'].setChecked(False)
    assert g.params.step is None and abs(g.result.edge_step - 1.0) > 1e-3


def test_energy_shift(win):
    g = win.current()
    e0 = g.result.e0
    edit(win, 'eshift', '5')
    assert g.eshift == 5 and abs(g.result.e0 - (e0 + 5)) < 0.5


def test_ft_window_and_range(win):
    g = win.current()
    edit(win, 'kmin', '2.5')
    edit(win, 'kmax', '12')
    win.settings.f['window'].setCurrentText('kaiser')
    assert (g.params.kmin, g.params.kmax, g.params.window) == (2.5, 12.0, 'kaiser')
    assert abs(g.kmax_used - 12) < 1e-9


def test_invalid_input_reverts(win):
    g = win.current()
    edit(win, 'rbkg', '1.4')
    before = np.array(g.result.chi)
    edit(win, 'rbkg', 'abc')                              # 숫자가 아님
    assert g.params.rbkg == 1.4 and np.allclose(before, g.result.chi)
    assert win.settings.f['rbkg'].text() == '1.4'
    assert '되돌렸' in win.statusBar().currentMessage()
    edit(win, 'kmax', '60')                               # 데이터 범위를 넘어도 창이 죽지 않는다
    assert g.result is not None


def test_freeze_blocks_edits(win):
    g = win.current()
    win.settings.f['freeze'].setChecked(True)
    assert g.frozen and not win.settings.f['rbkg'].isEnabled()
    edit(win, 'rbkg', '2.0')
    assert g.params.rbkg == 1.0
    win.settings.f['freeze'].setChecked(False)
    assert win.settings.f['rbkg'].isEnabled()


def test_plot_multiplier_and_offset(win):
    win.plots._set_kind('E')
    g = win.current()
    item = lambda: win.plots.plot.plotItem.listDataItems()[0].getData()[1]
    y0 = np.array(item())
    edit(win, 'mult', '2')
    edit(win, 'yoff', '0.5')
    assert np.allclose(item(), y0 * 2 + 0.5)
    assert g.mult == 2 and g.yoff == 0.5


def test_apply_to_all_and_reset(win):
    edit(win, 'rbkg', '1.6')
    win.apply_to_all()
    assert all(g.params.rbkg == 1.6 for g in win.groups)
    win.groups[1].frozen = True
    win.groups[1].params.rbkg = 1.0
    win.apply_to_all()
    assert win.groups[1].params.rbkg == 1.0                # 잠긴 그룹은 건너뜀
    win.reset_current()
    assert win.current().params.rbkg == 1.0
