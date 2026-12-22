# -*- coding: utf-8 -*-
import numpy as np
import pytest

from xafs_analysis.core.wavelet import wt_exafs


def _two_shell():
    k = np.arange(0, 16, 0.05)
    # 2.0 Å 는 k 2~8 에서만, 3.5 Å 는 k 8~14 에서만 존재
    chi = (np.sin(2 * k * 2.0) * ((k > 2) & (k < 8)) + 1.0 * np.sin(2 * k * 3.5) * ((k > 8) & (k < 14)))
    return k, chi


def test_peak_at_true_R_and_amplitude():
    k = np.arange(0, 16, 0.05)
    kk, R, W = wt_exafs(k, 0.5 * np.sin(2 * k * 2.5), kweight=0, kmin=3, kmax=13)
    i, j = np.unravel_index(np.argmax(W), W.shape)
    assert abs(R[j] - 2.5) < 0.1
    assert 0.4 < W.max() < 0.6                      # 진폭 ≈ 0.5


def test_k_localisation_separates_shells():
    k, chi = _two_shell()
    kk, R, W = wt_exafs(k, chi, kweight=0, kmin=0, kmax=16)
    def peak_R_at(k0):
        row = W[np.argmin(abs(kk - k0))]
        return R[np.argmax(row)]
    assert abs(peak_R_at(5) - 2.0) < 0.15
    assert abs(peak_R_at(11) - 3.5) < 0.15


def test_kweight_and_shapes():
    k, chi = _two_shell()
    kk, R, W = wt_exafs(k, chi, kweight=2, kmin=2, kmax=12, rmin=0.5, rmax=5, nr=50)
    assert W.shape == (len(kk), 50) and kk[0] >= 2 and kk[-1] <= 12 and R[0] == 0.5


@pytest.mark.parametrize('kw', [dict(kmin=5, kmax=3), dict(rmin=4, rmax=2)])
def test_bad_range_rejected(kw):
    k, chi = _two_shell()
    with pytest.raises(ValueError):
        wt_exafs(k, chi, **kw)


import os, glob, sys
os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))


@pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')
def test_wavelet_window_follows_selection(monkeypatch):
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    w.add_files(FILES[:3])
    w.listw.setCurrentRow(0)
    w.show_wavelet()
    ww = w.wavelet_win
    assert ww.isVisible() and ww.group is w.current()
    assert ww.img.image is not None and np.isfinite(ww.img.image).all()
    w.show_wavelet()                                   # 중복으로 새 창이 생기지 않는다
    assert w.wavelet_win is ww
    w.listw.setCurrentRow(1)
    assert ww.group is w.current()
    ww.kmin.setValue(8)
    ww.kmax.setValue(4)                                # 잘못된 범위 → 경고 문구, 예외 없음
    assert '⚠' in ww.info.text()


@pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')
def test_wavelet_save(monkeypatch, tmp_path):
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    w.add_files(FILES[:1])
    w.listw.setCurrentRow(0)
    w.show_wavelet()
    ww = w.wavelet_win
    png, dat = str(tmp_path / 'a.png'), str(tmp_path / 'a.dat')
    ww.save_image(png)
    ww.save_data(dat)
    from qtpy import QtGui
    assert not QtGui.QImage(png).isNull()
    tab = np.loadtxt(dat)
    kk, R, Wm = ww.map
    assert tab.shape == (len(kk) + 1, len(R) + 1) and np.allclose(tab[1:, 1:], Wm, rtol=1e-4)
    ww.kmin.setValue(8)
    ww.kmax.setValue(4)                                # 지도가 없으면 저장 거부
    with pytest.raises(ValueError):
        ww.save_image(png)
