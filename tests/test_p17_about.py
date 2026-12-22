import os
import sys

import pytest

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture
def win(monkeypatch):
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    return w


def test_name_and_subtitle(win):
    from xafs_analysis.gui import about
    assert about.APP_NAME == 'X-Tributary' and about.SUBTITLE == 'a companion to Demeter and Larch'
    assert win.windowTitle() == 'X-Tributary — a companion to Demeter and Larch'
    msg = win.statusBar().currentMessage()
    assert 'X-Tributary' in msg and 'a companion to Demeter and Larch' in msg and 'About' in msg
    assert 'X-Tributary' in win.plots.canvases['E'].HINTS['E']                        # 빈 화면 안내에도 부제


def test_acknowledgements_name_the_original_authors_and_disclaim_ownership():
    from xafs_analysis.gui import about
    t = about.about_text('2026.1.2')
    for must in ('Bruce Ravel', 'Matt Newville', 'Demeter', 'Athena', 'Artemis', 'Larch', 'FEFF', 'Rehr', '감사', 'gratitude',
                 '무관한 별개의 프로그램', 'not affiliated with or endorsed', 'xraylarch 2026.1.2'):
        assert must in t, must
    c = about.citations_text()
    for must in ('J. Synchrotron Rad. 12, 537', 'J. Phys.: Conf. Ser. 430, 012007', 'Phys. Rev. B 52, 2995', 'Rev. Mod. Phys. 72, 621',
                 'Comput. Mater. Sci. 68, 314'):
        assert must in c, must


def test_help_menu_has_about_and_citations_and_dialog_content(win, monkeypatch):
    from qtpy import QtWidgets
    from xafs_analysis.gui import about
    helps = [m for m in win.menuBar().findChildren(QtWidgets.QMenu) if m.title() == '&Help'][0]
    texts = [a.text() for a in helps.actions()]
    assert [t for t in texts if t] == ['About X-Tributary']                             # Help 에는 About 하나 — 감사·인용은 About 창 안에
    monkeypatch.setattr(about.AboutDialog, 'exec', lambda self: 0)                    # 모달 창은 열지 않고 내용만 확인
    dlg = win.show_about(citations=True)
    plain = dlg.browser.toPlainText()
    assert 'Bruce Ravel' in plain and 'Matt Newville' in plain and 'J. Synchrotron Rad. 12, 537' in plain and '보증이나 검수' in plain
    dlg.copy_citations()
    assert 'ATHENA, ARTEMIS, HEPHAESTUS' in QtWidgets.QApplication.clipboard().text()
    assert dlg.windowTitle() == 'About X-Tributary'


def test_exports_reports_and_plot_windows_carry_the_new_name(tmp_path):
    import glob
    FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
    if not FILES:
        pytest.skip('Examples/rawdata 없음')
    from xafs_analysis.core import analyze, Params
    from xafs_analysis.io import read_group
    from xafs_analysis.io.export import write_columns
    from xafs_analysis.quality import report
    g = read_group(FILES[0])
    analyze(g, Params())
    out = str(tmp_path / 'a.nor')
    write_columns(g, out, kind='norm')
    assert 'X-Tributary export' in open(out, encoding='utf-8').read()
    import inspect
    assert "X-Tributary" in inspect.signature(report.write_html).parameters['title'].default
