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
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    w.add_files(FILES[:6])
    return w


def scatters(c):
    import pyqtgraph as pg
    return [i for i in c.plot.plotItem.items if isinstance(i, pg.ScatterPlotItem)]


def test_plot_expansion_removed(win):
    pa = win.plots
    assert len(pa.panels) == 3 and [c.kind for c in pa.panels] == ['E', 'k', 'R']
    for name in ('btn_add', 'cmb_cols', 'btn_layouts', 'add_panel', 'set_layout', 'register_layout'):
        assert not hasattr(pa, name), name
    assert not hasattr(pa.panels[0], 'btn_menu')
    pm = [m for m in win.menuBar().findChildren(type(win.menuBar().addMenu('x'))) if m.title() == '&Plot'][0]
    assert not {'Add plot', 'Plot layouts (1–12 plots)'} & {a.text() for a in pm.actions()}


def test_point_or_line_style_except_r(win):
    pa = win.plots
    E, K, R = pa.canvases['E'], pa.canvases['k'], pa.canvases['R']
    assert not hasattr(R, 'style_buttons')
    with pytest.raises(ValueError):
        R.set_style('points')
    first = lambda c: c.plot.plotItem.listDataItems()[0]
    assert first(K).opts['pen'] is not None and first(K).opts.get('symbol') is None
    K.style_buttons['points'].click()
    assert K.style == 'points' and first(K).opts['symbol'] == 'o' and first(K).opts['pen'] is None
    assert first(E).opts['pen'] is not None
    E.set_style('both')
    assert first(E).opts['symbol'] == 'o' and first(E).opts['pen'] is not None
    assert first(R).opts.get('symbol') is None
    with pytest.raises(ValueError):
        K.set_style('zzz')
    win.listw.set_all_checked(True)
    pa.chip_overlay.setChecked(True)
    assert first(K).opts['symbol'] == 'o'


def _E(win):
    return win.plots.canvases['E']


def test_tabulate_edges_draws_other_elements_only_on_E(win):
    import pyqtgraph as pg
    E = _E(win)
    lines = lambda: [i for i in E.plot.plotItem.items if isinstance(i, pg.InfiniteLine) and hasattr(i, 'table_label')]
    assert not E.chip_tab.isChecked() and lines() == []
    E.emin.setText('-1500')
    E.emax.setText('3000')
    E.emax.editingFinished.emit()
    E.chip_tab.setChecked(True)
    ls = lines()
    r = win.current().result
    assert ls and all(abs(l.value()) > 40 for l in ls)                       # 자기 흡수단(±40 eV)은 뺀다
    assert all(r.energy.min() <= l.value() + r.e0 <= r.energy.max() for l in ls)
    assert all(isinstance(l.table_label, str) and (' K' in l.table_label or ' L' in l.table_label) for l in ls)
    E.chip_tab.setChecked(False)
    assert lines() == []
    assert not hasattr(win.plots.canvases['k'], 'chip_tab') and not hasattr(win.plots.canvases['R'], 'chip_tab')


def test_pick_mark_and_remove_glitch_points_on_E(win):
    import numpy as np
    E = _E(win)
    g = win.current()
    n0 = len(g.energy)
    i = n0 // 2
    e_i = float(g.energy[i])
    x = e_i + g.eshift - g.result.e0
    y = float(np.interp(e_i + g.eshift, g.result.energy, g.result.mu))
    assert E.toggle_nearest(x, y, tol=1e-3) == (e_i, True) and g.marked_e == [e_i]
    assert E.toggle_nearest(x, y, tol=1e-3) == (e_i, False) and g.marked_e == []         # 다시 누르면 해제
    assert E.toggle_nearest(x, y + 1e6, tol=1e-3) is None                                 # 멀면 무시
    E.toggle_nearest(x, y, tol=1e-3)
    assert 'Remove marked (1)' == E.btn_remove.text() and E.btn_remove.isEnabled()
    marks = [i for i in E.plot.plotItem.items if getattr(i, 'opts', {}).get('name') == 'Marked glitch']
    assert marks
    E.btn_remove.click()                                                                  # 제거 + 재분석
    assert len(g.energy) == n0 - 1 and e_i not in set(g.energy) and g.marked_e == [] and g.removed_e == [e_i]
    assert g.result is not None and len(E.plot.plotItem.listDataItems()) > 0
    assert E.btn_restore.text() == 'Restore removed (1)' and E.btn_restore.isEnabled()
    g.set_mode(g.mode)                                                                    # 모드를 다시 만들어도 같은 점이 빠진다
    assert len(g.energy) == n0 - 1
    E.btn_restore.click()
    assert len(g.energy) == n0 and e_i in set(g.energy) and g.removed_e == []


def test_glitch_tools_not_on_k_or_r_and_pick_needs_toggle(win):
    pa = win.plots
    for k in ('k', 'R'):
        c = pa.canvases[k]
        assert not any(hasattr(c, a) for a in ('btn_pick', 'btn_remove', 'btn_mark_cand', 'chip_tab'))
        assert c.toggle_nearest(0, 0, tol=1e9) is None                                        # 점 선택은 μ(E) 에서만
    E = _E(win)
    g = win.current()
    assert not E.btn_pick.isChecked()
    E.btn_pick.setChecked(True)
    assert E.plot.cursor().shape() == __import__('qtpy.QtCore', fromlist=['Qt']).Qt.CrossCursor


def test_mark_paladin_candidates_then_remove(win):
    from xafs_analysis.gui.quality_panel import candidates
    g = win.current()
    E = _E(win)
    E.btn_mark_cand.click()                                                               # 판독 전이면 판독부터
    assert g.quality is not None
    cands = [r for r in candidates(g.quality) if r['type'] == 'glitch' and r['candidate']]
    assert len(g.marked_e) == len({round(float(__import__('numpy').asarray(g.energy)[abs(g.energy - r['energy']).argmin()]), 6)
                                   for r in cands}) or not cands
    n0 = len(g.energy)
    k = len(g.marked_e)
    if k:
        E.btn_remove.click()
        assert len(g.energy) == n0 - k and g.marked_e == []
        win.glitch_action('restore')
        assert len(g.energy) == n0


def test_remove_blocked_when_frozen_or_too_few_points(win):
    g = win.current()
    g.marked_e = [float(g.energy[3])]
    g.frozen = True
    win.glitch_action('remove')
    assert len(g.removed_e) == 0
    g.frozen = False
    with pytest.raises(ValueError):
        g.remove_points(list(g.energy[: len(g.energy) - 5]))                              # 20점 아래로는 못 줄인다
    assert len(g.removed_e) == 0


def test_k_and_r_plots_have_equal_width(win):
    from qtpy import QtWidgets
    win.resize(1500, 900)
    QtWidgets.QApplication.processEvents()
    K, R = win.plots.canvases['k'], win.plots.canvases['R']
    assert abs(K.width() - R.width()) <= 2 and K.width() > 100
    assert win.plots.hsplit.sizes()[0] == win.plots.hsplit.sizes()[1] or abs(K.width() - R.width()) <= 2


def test_double_click_renames_group(win):
    from qtpy import QtCore
    lw = win.listw
    assert bool(lw.editTriggers() & lw.EditTrigger.DoubleClicked)
    old = win.groups[2].name
    item = lw.item(2, 0)
    assert item.flags() & QtCore.Qt.ItemIsEditable
    item.setText('my renamed scan')                            # 편집기에서 확정하면 itemChanged 가 나온다
    assert win.groups[2].name == 'my renamed scan' and lw.item(2, 0).text() == 'my renamed scan'
    assert win.groups[2].filename and old not in [g.name for g in win.groups]
    win.listw.setCurrentRow(2)
    assert 'my renamed scan' in win.title_lab.text() and win.cmb_group.itemText(2) == 'my renamed scan'
    names = [it.opts.get('name') for it in win.plots.canvases['k'].plot.plotItem.listDataItems()]
    lw.item(2, 0).setText('   ')                               # 빈 이름은 원래대로
    assert win.groups[2].name == 'my renamed scan' and lw.item(2, 0).text() == 'my renamed scan'
    checked = []
    lw.checksChanged.connect(lambda: checked.append(1))
    lw.item(2, 0).setCheckState(QtCore.Qt.Checked)             # 체크 변경은 이름 변경으로 오인하지 않는다
    assert checked and win.groups[2].name == 'my renamed scan' and 2 in lw.checked_rows()


def test_aux_lines_stay_lines_in_points_style(win):
    E = win.plots.canvases['E']
    for k in ('pre', 'post'):
        E.opt[k].setChecked(True)
    E.set_style('points')
    by = {it.opts.get('name'): it for it in E.plot.plotItem.listDataItems()}
    assert by['μ(E)'].opts['pen'] is None and by['μ(E)'].opts['symbol'] == 'o'          # 데이터는 점
    for n in ('Background', 'pre-edge', 'post-edge'):
        assert by[n].opts['pen'] is not None and by[n].opts.get('symbol') is None, n     # 보조선은 선만
    E.set_style('both')
    by = {it.opts.get('name'): it for it in E.plot.plotItem.listDataItems()}
    assert by['Background'].opts.get('symbol') is None and by['μ(E)'].opts['symbol'] == 'o'


def test_pick_e0_with_click_stays_active(win):
    E = _E(win)
    g = win.current()
    e0_old = g.result.e0
    E.pick_btns['e0'].setChecked(True)
    assert E.pick_mode() == 'e0' and not E.btn_pick.isChecked()
    d = E.pick_x(3.0)                                              # 화면 x(E−E0) = 3 eV 를 클릭
    assert d == {'e0': round(e0_old + 3.0, 2)}
    assert abs(g.params.e0 - (e0_old + 3.0)) < 0.01 and win.settings.f['e0_mode'].currentData() == 'manual'
    assert E.pick_mode() == 'e0'                                   # 모드는 계속 켜져 있다(반복 조정)
    E.pick_btns['pre'].setChecked(True)
    assert E.pick_x(1.0) is None                                   # 범위 모드에서 클릭은 지정하지 않는다(끌기만)


def test_only_active_item_is_shown_and_draggable(win):
    import pyqtgraph as pg
    from qtpy import QtWidgets
    E = _E(win)
    g = win.current()
    assert not hasattr(E, 'btn_ranges')                            # 'Edit ranges' 버튼은 없다
    items = lambda cls: [i for i in E.plot.plotItem.items if isinstance(i, cls)]
    movable_lines = lambda: [l for l in items(pg.InfiniteLine) if l.movable]
    assert items(pg.LinearRegionItem) == [] and movable_lines() == []          # 아무것도 켜지 않으면 안 보인다
    E.pick_btns['e0'].setChecked(True)                             # E0 → E0 선만
    assert len(movable_lines()) == 1 and items(pg.LinearRegionItem) == []
    ln = movable_lines()[0]
    e0_old = g.result.e0
    ln.setValue(2.0)
    ln.sigPositionChangeFinished.emit(ln)                          # 끌어 놓은 것과 같은 신호
    QtWidgets.QApplication.processEvents()
    assert abs(g.params.e0 - (e0_old + 2.0)) < 0.01 and len(movable_lines()) == 1
    E.pick_btns['pre'].setChecked(True)                            # Pre-edge → 파란 영역만(E0 선·주황 영역 없음)
    regs = items(pg.LinearRegionItem)
    assert len(regs) == 1 and movable_lines() == []
    assert abs(regs[0].getRegion()[0] - g.result.pre_edge_details.pre1) < 1e-6
    regs[0].setRegion((-180.0, -70.0))
    regs[0].sigRegionChangeFinished.emit(regs[0])
    QtWidgets.QApplication.processEvents()
    assert (g.params.pre1, g.params.pre2) == (-180.0, -70.0)
    E.pick_btns['norm'].setChecked(True)                           # Normalization → 주황 영역만
    regs = items(pg.LinearRegionItem)
    assert len(regs) == 1 and abs(regs[0].getRegion()[0] - g.result.pre_edge_details.norm1) < 1e-6
    regs[0].setRegion((500.0, 120.0))
    regs[0].sigRegionChangeFinished.emit(regs[0])
    QtWidgets.QApplication.processEvents()
    assert (g.params.norm1, g.params.norm2) == (120.0, 500.0)      # 순서가 거꾸로여도 정렬
    assert win.settings.f['pre1'].text() == '-180' and win.settings.f['norm2'].text() == '500'
    E.pick_btns['norm'].setChecked(False)                          # 끄면 모두 사라진다
    assert items(pg.LinearRegionItem) == [] and movable_lines() == []
    E.btn_pick.setChecked(True)                                    # 글리치 선택 모드에서도 범위 표시는 없다
    assert items(pg.LinearRegionItem) == [] and movable_lines() == []


def test_pick_modes_are_exclusive_and_glitch_still_works(win):
    E = _E(win)
    E.btn_pick.setChecked(True)
    E.pick_btns['pre'].setChecked(True)
    assert E.pick_mode() == 'pre' and not E.btn_pick.isChecked()
    E.pick_btns['pre'].setChecked(False)
    assert E.pick_mode() is None and E.pick_x(0.0) is None
    for k in ('k', 'R'):
        assert not hasattr(win.plots.canvases[k], 'pick_btns')


def test_pick_blocked_when_frozen_and_bad_range_reverts(win):
    E = _E(win)
    g = win.current()
    g.frozen = True
    win.apply_picked({'e0': 123.0})
    assert g.params.e0 is None
    g.frozen = False
    r0 = g.result.e0
    win.apply_picked({'pre1': 5000.0, 'pre2': 6000.0})             # 말이 안 되는 범위 → 되돌린다
    assert g.result is not None and g.params.pre1 != 5000.0 or abs(g.result.e0 - r0) < 50


def test_e0_detection_modes(win):
    from xafs_analysis.core.analysis import E0_MODES, detect_e0
    f = win.settings.f
    codes = [f['e0_mode'].itemData(i) for i in range(f['e0_mode'].count())]
    assert codes == [c for c, _ in E0_MODES] + ['manual'] and f['e0_mode'].currentData() == 'deriv1'
    g = win.current()
    e0_d1 = g.result.e0
    found = {}
    for code in ('deriv2', 'half', 'header'):
        i = f['e0_mode'].findData(code)
        f['e0_mode'].setCurrentIndex(i)                            # 드롭다운 선택 → 재분석
        assert g.params.e0_mode == code and g.params.e0 is None
        found[code] = g.result.e0
        assert abs(g.result.e0 - e0_d1) < 60, code
    assert found['half'] != e0_d1                                  # 반 높이 방식은 미분 최대와 다른 값을 낸다
    assert detect_e0(g.energy, g.mu, 'deriv1') is None            # 기본은 Larch 에 맡김
    e = detect_e0(g.energy, g.mu, 'half')
    assert e is not None and abs(e - found['half']) < 0.5
    f['e0'].setText('%.2f' % (e0_d1 + 1))                          # 직접 입력하면 Manual 로 표시
    f['e0'].editingFinished.emit()
    assert f['e0_mode'].currentData() == 'manual' and abs(g.result.e0 - (e0_d1 + 1)) < 0.5
    f['e0_mode'].setCurrentIndex(f['e0_mode'].findData('deriv1'))  # 방식을 다시 고르면 직접 지정이 풀린다
    assert g.params.e0 is None and abs(g.result.e0 - e0_d1) < 1e-6


def test_ai_detection_row_and_noisy_edge_removed(win):
    from qtpy import QtWidgets
    pa = win.plots
    for k in ('E', 'k', 'R'):
        c = pa.canvases[k]
        assert not any(hasattr(c, a) for a in ('pal', 'btn_detect', 'bar_ai', 'note_lab')), k
        assert 'AI Detection' not in [l.text() for l in c.findChildren(QtWidgets.QLabel)], k
    labs = [l.text() for l in pa.canvases['E'].findChildren(QtWidgets.QLabel)]
    assert 'Glitch edit' in labs and 'E0 / ranges' in labs and 'Display' in labs
    assert 'AI Detection' not in labs


def test_glitch_search_button_in_glitch_row_runs_detection(win):
    from xafs_analysis.gui.quality_panel import candidates
    E = _E(win)
    g = win.current()
    assert g.quality is None and E.btn_search.text() == 'Glitch Search'
    assert E.bar2.itemAt(1).widget() is E.btn_search                # Glitch edit 행의 첫 버튼(라벨 다음)
    assert scatters(E) == []                                        # 탐색 전에는 후보 표시 없음
    E.btn_search.click()
    assert g.quality is not None
    n = len([r for r in candidates(g.quality) if r['candidate'] and r['type'] == 'glitch'])
    assert n >= 1 and len(scatters(E)) >= 1                         # 후보가 μ(E) 에 표시된다
    names = [s.opts.get('name') for s in scatters(E)]
    assert 'Edge candidate' not in names                            # 이종 엣지 후보는 더 이상 표시하지 않는다
    assert 'Glitch candidate' in names
    K = win.plots.canvases['k']
    assert len(scatters(K)) >= 1 and 'Edge candidate' not in [s.opts.get('name') for s in scatters(K)]
    assert not hasattr(K, 'btn_search')


def test_tabulate_moved_to_ranges_row(win):
    E = _E(win)
    assert E.bar3.indexOf(E.chip_tab) >= 0 and E.bar2.indexOf(E.chip_tab) < 0
    assert E.chip_tab.text() == 'Tabulate edges'


def test_removed_candidates_disappear_and_return_on_restore(win):
    import numpy as np
    from xafs_analysis.gui.quality_panel import candidates
    pa = win.plots
    E, K = pa.canvases['E'], pa.canvases['k']
    g = win.current()
    E.btn_search.click()
    n_all = len(E._visible_candidates(g))
    cands = [r for r in candidates(g.quality) if r['type'] == 'glitch' and r['candidate']]
    if not cands:
        pytest.skip('후보 없음')
    E.btn_mark_cand.click()
    n_marked = len(g.marked_e)
    assert n_marked > 0
    E.btn_remove.click()
    assert len(g.removed_e) == n_marked and g.marked_e == []
    vis = E._visible_candidates(g)
    assert len(vis) < n_all
    for e in g.removed_e:
        assert all(abs(r['energy'] - e) > 1e-3 for r in vis)
    win.glitch_action('mark_candidates')
    assert all(min(abs(np.asarray(g.removed_e) - m)) > 1e-3 for m in g.marked_e)
    win.glitch_action('restore')
    assert len(E._visible_candidates(g)) == n_all


def test_r_space_weight_buttons(win):
    import numpy as np
    from larch import Group
    from larch.xafs import xftf
    pa = win.plots
    R = pa.canvases['R']
    g = win.current()
    assert set(R.rkw_buttons) == {'0', '1', '2', '3', 'kw'} and R.rkw_buttons['kw'].isChecked()
    assert not any(pa.canvases[k].rkw_buttons for k in ('E', 'k'))
    first = lambda: R.plot.plotItem.listDataItems()[0].getData()
    x0, y0 = first()
    assert np.allclose(y0, g.result.chir_mag[g.result.r <= 6])           # 기본: 분석 결과 그대로
    w_other = 3 if g.params.kweight != 3 else 1
    R.rkw_buttons[str(w_other)].setChecked(True)
    x1, y1 = first()
    r = g.result
    g2 = Group(k=np.asarray(r.k), chi=np.asarray(r.chi))
    xftf(g2, kmin=g.params.kmin, kmax=g.kmax_used, dk=g.params.dk, window=g.params.window, kweight=w_other)
    assert np.allclose(y1, g2.chir_mag[g2.r <= 6]) and not np.allclose(len(y0) and y0[:len(y1)], y1[:len(y0)])
    assert 'k<sup>%d</sup>' % w_other in R.plot.getAxis('left').labelText
    assert np.allclose(g.result.chir_mag, r.chir_mag) and g.params.kweight == 2.0      # 분석 값은 바뀌지 않는다
    R.rkw_buttons['2'].setChecked(True)                                    # 분석과 같은 weight 면 재계산 없이 같은 곡선
    assert np.allclose(first()[1], g.result.chir_mag[g.result.r <= 6]) if g.params.kweight == 2 else True
    win.listw.set_all_checked(True)
    win.plots.chip_overlay.setChecked(True)                                # 겹쳐 그리기에도 적용
    R.rkw_buttons['1'].setChecked(True)
    assert len(R.plot.plotItem.listDataItems()) == len(win.checked_groups())


def test_mu_black_background_red_and_marks_distinct(win):
    from xafs_analysis.gui import theme
    from xafs_analysis.gui.main_window import MARK_COLOR, E0_COLOR
    C = theme.LIGHT['curves']
    assert C['mu'].lower() == '#000000' and C['bkg'].lower() == '#d62728'
    assert theme.DARK['curves']['mu'].lower() == '#ffffff'                # 어두운 배경에서는 검정이 안 보여 흰색
    assert MARK_COLOR.lower() not in {C['mu'].lower(), C['bkg'].lower(), C['norm'].lower(), '#2ca02c'}
    assert E0_COLOR.lower() != C['bkg'].lower()
    E = _E(win)
    by = {it.opts.get('name'): it for it in E.plot.plotItem.listDataItems()}
    assert by['μ(E)'].opts['pen'].color().name().lower() == '#000000'
    assert by['Background'].opts['pen'].color().name().lower() == '#d62728'


def test_duplicate_energies_are_merged_before_analysis():
    import numpy as np
    from xafs_analysis.core.analysis import merge_duplicate_energies
    e = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0])
    mu = np.array([1.0, 2.0, 4.0, 3.0, 6.0, 9.0, 4.0])
    e2, mu2, n = merge_duplicate_energies(e, mu)
    assert n == 3 and list(e2) == [1.0, 2.0, 3.0, 4.0] and list(mu2) == [1.0, 3.0, 6.0, 4.0]
    e3, mu3, n3 = merge_duplicate_energies(e[[0, 1, 3, 6]], mu[[0, 1, 3, 6]])        # 중복이 없으면 그대로
    assert n3 == 0 and len(e3) == 4


def test_step_scan_with_repeated_energy_readings_has_no_spurious_chi(win):
    """RuMgO(ME-4 k-step 스캔)처럼 같은 에너지가 반복되고 μ 가 조금씩 다른 데이터 → χ(k) 에 가짜 진동이 생기지 않아야 한다."""
    import numpy as np
    from xafs_analysis.core import analyze
    g = win.current()
    e, mu = np.array(g.energy), np.array(g.mu)
    e0 = g.result.e0
    sel = (e > e0 + 30) & (e < e0 + 90)                           # k≈3~5 구간 점을 한 개씩 한 번 더 반복(읽기값이 같은 점)
    rng = np.random.default_rng(0)
    dup_e = e[sel][::2]
    e2 = np.concatenate([e, dup_e])
    mu2 = np.concatenate([mu, mu[sel][::2] * (1 + 0.003 * rng.standard_normal(len(dup_e)))])
    o = np.argsort(e2, kind='stable')
    base = float(np.std(g.result.chi[(g.result.k > 3) & (g.result.k < 5)]))
    g.energy, g.mu = e2[o], mu2[o]
    analyze(g, g.params)
    k, chi = g.result.k, g.result.chi
    assert np.std(chi[(k > 3) & (k < 5)]) < max(0.1, 4 * base)      # 합치지 않으면 수 배로 커진다
    assert '합쳤' in g.note


def test_picking_glitch_points_keeps_the_zoomed_view(win):
    import numpy as np
    E = _E(win)
    g = win.current()
    i = len(g.energy) // 2
    e_i = float(g.energy[i])
    x = e_i + g.eshift - g.result.e0
    y = float(np.interp(e_i + g.eshift, g.result.energy, g.result.mu))
    vb = E.plot.plotItem.vb
    vb.setXRange(x - 20, x + 20, padding=0)                                   # 사용자가 확대
    vb.setYRange(y - 0.3, y + 0.3, padding=0)
    before = [list(r) for r in vb.viewRange()]
    assert E.toggle_nearest(x, y, tol=0.2) is not None
    after = [list(r) for r in E.plot.plotItem.vb.viewRange()]
    assert np.allclose(before, after, atol=1e-6)                              # 점을 골라도 줌아웃되지 않는다
    win.glitch_action('clear')
    assert np.allclose(before, [list(r) for r in E.plot.plotItem.vb.viewRange()], atol=1e-6)
