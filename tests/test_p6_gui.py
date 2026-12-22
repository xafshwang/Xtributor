import csv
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


@pytest.fixture(scope='module')
def qapp():
    from qtpy import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    from qtpy import QtWidgets
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: warned.append(a[2:]))
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w._warned = warned
    w.add_files(FILES)
    return w


def select_rows(w, rows):
    w.listw.clearSelection()
    for r in rows:
        w.listw.item(r).setSelected(True)


def test_merge_selected_adds_group(win):
    n = len(win.groups)
    fe_rows = list(range(len(win.groups)))                              # 예제는 모두 Fe K
    before = [np.array(win.groups[i].result.mu) for i in fe_rows]
    select_rows(win, fe_rows)
    m = win.merge_selected('mu')
    assert m is not None and len(win.groups) == n + 1 and win.current() is m
    assert win.listw.item(n).text() == 'merge_1' and m.quality is None and m.result is not None
    assert all(np.allclose(win.groups[i].result.mu, b) for i, b in zip(fe_rows, before))   # 원본 유지
    assert win._warned == []                                            # 정상 병합은 경고 없음
    assert win.settings.f['mode'].currentText() == 'mu'                 # 병합 그룹은 μ(E) 직접 입력 모드로 표시
    select_rows(win, fe_rows)
    mn = win.merge_selected('norm')
    assert mn is not None and abs(mn.result.edge_step - 1.0) < 0.15 and mn.name == 'merge_2'


def test_merge_errors_are_reported_not_raised(win, tmp_path):
    from _examples import shifted_copy
    select_rows(win, [0])
    assert win.merge_selected() is None and '2개' in str(win._warned[-1])
    win.add_files([shifted_copy(FILES[0], tmp_path)])                    # 다른 흡수단(에너지만 옮긴 사본)
    select_rows(win, [0, len(win.groups) - 1])
    assert win.merge_selected() is None and 'E0' in str(win._warned[-1])
    assert len(win.groups) == len(FILES) + 1


def test_export_current_and_cancel(win, tmp_path):
    for kind in ('norm', 'chi', 'chir'):
        p = win.export_current(kind, str(tmp_path / ('x.%s' % kind)))
        assert p and os.path.getsize(p) > 100
    win._ask_save = lambda *a, **k: ''                                  # 대화상자에서 취소
    assert win.export_current('norm') is None and win.export_prj() is None and win.export_report('csv') is None


def test_prj_export_then_open(win, tmp_path):
    p = win.export_prj(str(tmp_path / 'all.prj'))
    n = len(win.groups)
    win.add_files([p])
    assert len(win.groups) == 2 * n
    back = win.groups[n:]
    assert all(g.fmt == 'athena' and g.result is not None for g in back)
    assert sorted(g.name for g in back) == sorted(g.name for g in win.groups[:n])


def test_report_before_and_after_ai_check(win, tmp_path):
    """AI 판독을 안 돌렸으면 '미판정', 돌린 뒤에는 판정이 보고서에 들어간다 — 보고서가 판독을 자동 실행하지 않는다."""
    p = win.export_report('csv', str(tmp_path / 'a.csv'))
    rows = list(csv.reader(open(p, encoding='utf-8-sig')))
    assert len(rows) == len(FILES) + 1 and all(r[7] == '미판정' for r in rows[1:])
    assert all(g.quality is None for g in win.groups)                   # 보고서 내보내기가 판독을 돌리지 않았다
    assert '0/%d' % len(FILES) in win.statusBar().currentMessage()
    win.run_quality_all()
    p = win.export_report('html', str(tmp_path / 'b.html'))
    h = open(p, encoding='utf-8').read()
    assert '글리치 의심' in h and '이상 없음' in h and '미판정' not in h
    assert '%d/%d' % (len(FILES), len(FILES)) in win.statusBar().currentMessage()


def test_menus_present(win):
    titles = [a.text().replace('&', '') for a in win.menuBar().actions()]
    assert 'Merge' in titles and 'Quality' in titles
    acts = win.menus['Merge'].actions()
    assert len(acts) == 2 and all(a.isEnabled() for a in acts)
