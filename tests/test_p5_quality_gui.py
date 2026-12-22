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
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.add_files(FILES)
    w.run_quality_all()                       # AI 판독은 선택 기능이라 명시적으로 실행한다
    return w


def test_ai_check_is_off_by_default(qapp, monkeypatch):
    """열기만 해서는 AI 판독이 돌지 않는다(느리므로 선택 기능). 버튼·메뉴로 실행할 때만 돈다."""
    import xafs_analysis.quality as Q
    from xafs_analysis.gui.main_window import MainWindow
    calls = []
    monkeypatch.setattr(Q, 'assess', lambda g, *a, **k: calls.append(g.name) or {'predicted_category': 'clean'})
    w = MainWindow()
    assert not w.act_auto_quality.isChecked()
    w.add_files(FILES[:2])
    assert calls == [] and all(g.quality is None for g in w.groups)
    assert w.quality.verdict.text() == '판정 전' and '선택 기능' in w.quality.note.text()
    assert w.quality.btn.text() == 'Run AI check'
    w.quality.btn.click()                                             # 현재 그룹만 실행
    assert len(calls) == 1 and w.current().quality is not None and w.quality.btn.text() == 'Re-run'
    w.listw.selectAll()
    w.run_quality_selected()                                          # 선택한 그룹 실행
    assert len(calls) == 3
    w2 = MainWindow()
    w2.act_auto_quality.setChecked(True)                              # 원하면 로딩 시 자동 실행도 가능
    w2.add_files(FILES[:1])
    assert len(calls) == 4


def scatters(w):
    import pyqtgraph as pg
    return [i for i in w.plots.plot.plotItem.items if isinstance(i, pg.ScatterPlotItem)]


def select(w, name):
    i = [g.name for g in w.groups].index(name)
    w.listw.setCurrentRow(i)
    return w.groups[i]


def test_all_groups_judged_with_badges(win):
    from xafs_analysis.gui.quality_panel import category_of
    assert all(g.quality is not None for g in win.groups)
    cats = {g.name: category_of(g.quality) for g in win.groups}
    assert cats == {'Fe2O3': 'clean', 'Fe3O4': 'glitch', 'FeS2': 'glitch'}                # P4 에서 BL8C 와 대조한 값(v18)
    for i, g in enumerate(win.groups):
        it = win.listw.item(i)
        assert not it.icon().isNull() and 'PALADIN' in it.toolTip()


def test_panel_shows_verdict_and_candidates(win):
    from xafs_analysis.gui.quality_panel import candidates
    g = select(win, 'FeS2')                                           # v18: 글리치 1점(7711.8 eV), BL8C 와 같은 판정
    assert win.quality.verdict.text() == '글리치 의심'
    rows = candidates(g.quality)
    assert win.quality.table.rowCount() == len(rows) >= 1
    assert [round(r['energy'], 1) for r in rows if r['type'] == 'glitch' and r['candidate']] == [7711.8]
    assert win.quality.vals['glitch'].text().startswith('1')
    assert '참고용' in win.quality.foot.text()                       # 힌트 고지
    select(win, 'Fe2O3')
    assert win.quality.verdict.text() == '이상 없음'
    assert not any(r['candidate'] for r in candidates(win.current().quality))   # 약한 점(p<임계)만 흐리게 나열될 수 있음


def test_markers_on_E_only(win):
    g = select(win, 'FeS2')
    n_cand = sum(1 for r in __import__('xafs_analysis.gui.quality_panel', fromlist=['x']).candidates(g.quality)
                 if r['candidate'])
    win.plots._set_kind('E')
    assert len(scatters(win)) >= 1                                    # 후보(글리치) — 약한 점이 있으면 그것도
    win.plots._set_kind('k')                                          # k 에도 표시(선택·제거는 μ(E) 에서만)
    assert len(scatters(win)) >= 1
    win.plots._set_kind('R')
    assert scatters(win) == []
    # 후보 마커의 x 위치는 후보 에너지(E0 기준)와 일치
    win.plots._set_kind('E')
    xs = np.concatenate([s.getData()[0] for s in scatters(win)])
    r = g.result
    want = [row['energy'] - r.e0 for row in __import__('xafs_analysis.gui.quality_panel', fromlist=['x']).candidates(g.quality) if row['type'] == 'glitch']   # 이종 엣지는 표시하지 않음
    assert all(np.isclose(w, xs).any() for w in want) and n_cand >= 1


def test_marker_toggle_and_clean_group(win):
    select(win, 'FeS2')
    win.plots._set_kind('E')
    assert scatters(win)
    win.quality.show_markers.setChecked(False)
    assert scatters(win) == []
    win.quality.show_markers.setChecked(True)
    assert scatters(win)
    select(win, 'Fe2O3')                                   # 후보 없는 그룹: 큰 후보 마커 없음(약한 점만)
    assert all(s.opts['size'] < 10 for s in scatters(win))


def test_markers_follow_energy_shift(win):
    g = select(win, 'FeS2')
    win.plots._set_kind('E')
    before = np.sort(np.concatenate([s.getData()[0] for s in scatters(win)]))
    win.settings.f['eshift'].setText('4')
    win.settings.f['eshift'].editingFinished.emit()
    after = np.sort(np.concatenate([s.getData()[0] for s in scatters(win)]))
    # E0 도 같이 4 eV 이동하므로 E0 기준 좌표는 그대로여야 한다(마커가 곡선에서 어긋나지 않음)
    assert g.eshift == 4 and np.allclose(before, after, atol=0.6)


def test_row_selection_highlights(win):
    g = select(win, 'FeS2')
    win.plots._set_kind('E')
    n0 = len(scatters(win))
    win.quality.table.selectRow(0)
    assert win.plots.highlight == win.quality._rows[0]['energy']
    assert len(scatters(win)) == n0 + 1
    select(win, 'Fe3O4')
    assert win.plots.highlight is None                                # 그룹을 바꾸면 강조 해제


def test_non_8c_group_is_excluded(win, tmp_path):
    e = np.linspace(7000, 7600, 60)
    f = tmp_path / 'plain.dat'
    f.write_text('# e i0 it if ir\n' + '\n'.join('%f 1000 %f 10 900' % (x, 900 - 0.1 * (x - 7000)) for x in e))
    win.add_files([str(f)])
    g = win.current()
    win.run_quality(g, force=True)
    assert g.name == 'plain' and g.quality['predicted_category'] == 'excluded'
    assert win.quality.verdict.text() == '판정 대상 아님' and win.quality.note.text()


def test_auto_check_toggle_and_rerun(win, tmp_path):
    win.add_files([FILES[0]])
    g = win.groups[-1]
    assert g.quality is None                                          # 기본값: 자동 판정 꺼짐
    assert win.quality.verdict.text() == '판정 전'
    win.run_quality(g, force=True)
    assert g.quality is not None and win.quality.verdict.text() != '판정 전'
    win.run_quality_all()
    assert all(x.quality is not None for x in win.groups)


def test_quality_does_not_change_analysis(win):
    """판정은 힌트일 뿐 분석 결과·파라미터를 바꾸지 않는다."""
    g = select(win, 'FeS2')
    chi, params = np.array(g.result.chi), g.params.as_dict()
    win.run_quality(g, force=True)
    assert np.allclose(chi, g.result.chi) and params == g.params.as_dict()
