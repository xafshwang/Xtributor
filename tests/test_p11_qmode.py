import glob
import os
import sys

import numpy as np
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
    w.listw.setCurrentRow([os.path.basename(p) for p in FILES].index('FeS2.000'))     # 글리치 후보가 있는 데이터
    return w


def items(win):
    return win.plots.canvases['k'].plot.plotItem.listDataItems()


def names(win):
    return [it.opts.get('name') for it in items(win)]


def label(win, axis):
    return win.plots.canvases['k'].plot.getAxis(axis).labelText


def test_default_is_k_and_buttons_exist(win):
    pa = win.plots
    assert pa.k_mode == 'k' and set(pa.kmode_buttons) == {'k', 'q', 'kq'} and pa.kmode_buttons['k'].isChecked()
    assert names(win) == ['χ(k)', 'k-window'] and label(win, 'bottom').startswith('k')
    assert pa.kw_box.isVisibleTo(win)                              # k-weight 는 k 보기에서만


def test_q_mode_shows_back_transform(win):
    pa, g = win.plots, win.current()
    pa.kmode_buttons['q'].click()
    assert pa.k_mode == 'q' and names(win) == ['Re[χ(q)]', '|χ(q)|']
    assert label(win, 'bottom').startswith('q') and 'χ(q)' in label(win, 'left')
    x, y = items(win)[0].getData()
    r = g.result
    m = r.q <= r.k.max()                                           # 데이터의 k 범위까지만 그린다(q 격자는 30 Å⁻¹ 까지)
    assert np.allclose(x, r.q[m]) and np.allclose(y, r.chiq_re[m]) and x.max() <= r.k.max() + 1e-9   # 그림의 데이터 = 역푸리에 결과
    assert not pa.kw_box.isVisibleTo(win)                          # k-weight 는 숨김
    assert 'χ(q)' in pa.canvases['k'].title_lab.text() and pa.canvases['k'].title.startswith('EXAFS in k')
    pa.kmode_buttons['k'].click()                                  # 되돌리면 원래대로
    assert names(win) == ['χ(k)', 'k-window'] and pa.kw_box.isVisibleTo(win)
    assert pa.canvases['k'].title_lab.text().startswith('EXAFS in k ')


def test_kq_mode_overlays_filtered_signal_with_ft_kweight(win):
    pa, g = win.plots, win.current()
    pa.kw_buttons['3'].setChecked(True)                            # 그림 k-weight 를 3 으로 골라도
    pa.set_k_mode('kq')                                            # k+q 는 FT 에 쓴 k-weight 로 그려 χ(q) 와 비교 가능하게 한다
    assert pa.kmode_buttons['kq'].isChecked() and names(win)[0] == 'χ(k)' and names(win)[1].startswith('Re[χ(q)]')
    assert 'R %g–%g' % (g.params.rmin, g.params.rmax) in names(win)[1]
    r = g.result
    assert np.allclose(items(win)[0].getData()[1], r.chi * r.k ** g.params.kweight)
    assert np.allclose(items(win)[1].getData()[1], r.chiq_re[r.q <= r.k.max()])
    assert 'k-window' not in names(win)
    with pytest.raises(ValueError):
        pa.set_k_mode('R')


def test_q_follows_r_range_changes(win):
    """χ(q) 는 R 범위로 거른 신호라, R 범위를 바꾸면 그래프가 바뀐다."""
    pa = win.plots
    pa.set_k_mode('q')
    before = np.array(items(win)[0].getData()[1])
    win.settings.f['rmax'].setText('5')
    win.settings.f['rmax'].editingFinished.emit()
    after = np.array(items(win)[0].getData()[1])
    assert len(before) == len(after) and not np.allclose(before, after)


def test_markers_only_in_k_mode(win):
    import pyqtgraph as pg
    pa = win.plots
    win.run_quality(win.current(), force=True)
    scatters = lambda: [i for i in pa.canvases['k'].plot.plotItem.items if isinstance(i, pg.ScatterPlotItem)]
    assert scatters()                                              # k 보기: 후보 마커 있음
    pa.set_k_mode('q')
    assert scatters() == []                                        # q 보기: 마커 없음(에너지 → q 대응이 달라 표시하지 않음)
    pa.set_k_mode('kq')
    assert scatters() == []
    pa.set_k_mode('k')
    assert scatters()


def test_overlay_checked_in_q_and_kq_modes(win):
    from qtpy import QtCore
    pa = win.plots
    rows = [i for i, f in enumerate(FILES) if 'Fe' in os.path.basename(f)]
    for r in rows:
        win.listw.item(r, 0).setCheckState(QtCore.Qt.Checked)
    pa.chip_overlay.setChecked(True)
    gnames = [win.groups[i].name for i in rows]
    assert names(win) == gnames                                    # k 보기: 그룹마다 χ(k) 하나
    pa.set_k_mode('q')
    assert names(win) == gnames and label(win, 'bottom').startswith('q')     # q 보기: 그룹마다 χ(q) 하나
    pa.set_k_mode('kq')
    assert sorted(names(win)) == sorted(gnames + [n + ' χ(q)' for n in gnames])   # k+q: 그룹마다 χ(k) 와 χ(q)
    pa.chip_overlay.setChecked(False)
    pa.set_k_mode('k')


def test_other_graphs_unaffected_by_k_mode(win):
    pa = win.plots
    nm = lambda c: [it.opts.get('name') for it in pa.canvases[c].plot.plotItem.listDataItems()]
    e0, r0 = nm('E'), nm('R')
    pa.set_k_mode('q')
    assert nm('E') == e0 and nm('R') == r0
