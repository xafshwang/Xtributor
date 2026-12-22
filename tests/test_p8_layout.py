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
    w.add_files(FILES)
    return w


def test_integrated_layout_single_window(win):
    """일체형: 파라미터·그래프·하단 탭(그룹 목록·AI 패널)이 모두 메인 창 안에 있고, 상단 헤더 줄은 없다."""
    for part in (win.listw, win.settings, win.plots, win.plots.plot, win.side):
        assert part.window() is win
    assert win.plot_window is None                              # 별도 창은 Pop out 할 때만 생긴다
    assert not hasattr(win, 'header')                           # 헤더(Open/Run AI/Auto/그룹 카드/AI 배지) 제거


def test_wireframe_layout_three_columns_and_three_plots(win):
    """배치(와이어프레임): 1열 파일리스트(이름만) | 2열 Athena/Artemis | 오른쪽 XAFS 위 + EXAFS in k·R 아래(동시 표시)."""
    from qtpy import QtCore, QtWidgets
    win.show()
    QtWidgets.QApplication.processEvents()
    pos = lambda w: w.mapTo(win, QtCore.QPoint(0, 0))
    t, pt, pa = win.side, win.param_tabs, win.plots
    assert pos(t).x() < pos(pt).x() < pos(pa).x()                       # 왼쪽부터 파일리스트 → Athena/Artemis → 그래프
    assert t.width() <= 300 and pt.width() <= 520                       # 1·2열은 좁게(Athena 모드: 그래프 영역이 넓다)
    E, K, R = (pa.canvases[k] for k in ('E', 'k', 'R'))
    assert pos(E).y() < pos(K).y() and pos(K).y() == pos(R).y()         # XAFS 위, k·R 은 같은 줄
    assert pos(K).x() < pos(R).x() and E.width() >= K.width() + R.width() - 20     # XAFS 는 폭 전체
    assert all(c.plot.isVisibleTo(win) for c in (E, K, R))              # 세 그래프가 동시에 보인다
    assert (E.title.split()[0], K.title.split()[:3], R.title.split()[:3]) == ('XAFS', ['EXAFS', 'in', 'k'], ['EXAFS', 'in', 'R'])
    assert t.data_title.text() == 'Data groups (%d)' % len(FILES) and not t.model_section.isVisible()      # Athena: Models 목록은 숨김
    assert not win.quality.isVisible()                                  # AI 패널은 화면에서 제거(판독 기능은 유지)
    assert 'mult' in win.settings.f and not win.settings.f['mult'].isVisible()


def test_file_list_shows_names_only(win):
    tb = win.listw
    assert all(tb.isColumnHidden(c) for c in range(1, tb.columnCount())) and not tb.isColumnHidden(0)
    assert not tb.horizontalHeader().isVisible()
    assert [tb.item(r, 0).text() for r in range(tb.rowCount())] == [g.name for g in win.groups]
    tip = tb.item(0, 0).toolTip()                                       # 세부 정보는 툴팁으로
    assert win.groups[0].name in tip and 'E0' in tip and win.groups[0].filename in tip


def test_three_plots_draw_simultaneously_and_follow_selection(win):
    import numpy as np
    pa = win.plots
    items = lambda c: pa.canvases[c].plot.plotItem.listDataItems()
    names = lambda c: [it.opts.get('name') for it in items(c)]
    assert 'μ(E)' in names('E') and 'χ(k)' in names('k') and '|χ(R)|' in names('R')      # 한 번에 세 그래프
    win.listw.setCurrentRow(2)
    g = win.current()
    assert np.allclose(items('k')[0].getData()[1], g.result.chi * g.result.k ** 2)       # k 그래프는 현재 그룹의 χ(k)
    assert np.allclose(items('R')[0].getData()[1], g.result.chir_mag[g.result.r <= 6])
    pa.kw_buttons['3'].setChecked(True)                                                  # k-weight 는 EXAFS in k 에만 영향
    assert np.allclose(items('k')[0].getData()[1], g.result.chi * g.result.k ** 3)
    n_e = len(items('E'))
    pa.opt['bkg'].setChecked(False)                                                      # 칩은 XAFS 에만 영향
    assert len(items('E')) == n_e - 1 and 'Background' not in names('E')
    assert names('k') == ['χ(k)', 'k-window']


def test_parameters_has_athena_and_artemis_tabs(win):
    """Parameters 는 프로그램별 탭: Athena(현재 기능) | Artemis(EXAFS 피팅, 추후 구현 — 지금은 안내만)."""
    from xafs_analysis.gui.artemis_panel import ArtemisPanel
    pt = win.param_tabs
    assert [pt.tabText(i) for i in range(pt.count())] == ['Athena', 'Artemis'] and not pt.tabBar().isVisible()      # 전환은 메뉴 막대의 모드 버튼
    assert win.settings.window() is win and pt.currentIndex() == 0
    assert isinstance(pt.widget(1), ArtemisPanel) and win.artemis is pt.widget(1)
    texts = ' '.join(l.text() for l in (win.artemis.findChildren(__import__('qtpy.QtWidgets', fromlist=['x']).QLabel) + win.artemis.feff_body.findChildren(__import__('qtpy.QtWidgets', fromlist=['x']).QLabel)))
    assert 'Artemis' in texts and 'FEFF' in texts and 'feffit' in texts and '아직 없습니다' in texts        # 아직 없는 기능(Fit background 등)을 숨기지 않는다
    pt.setCurrentIndex(1)                                                       # 탭을 오가도 Athena 설정은 그대로
    pt.setCurrentIndex(0)
    assert win.settings.f['e0'].text() != '' and win.current() is not None
    assert win.title_lab.parentWidget() is win.mode_corner and win.menuBar().cornerWidget() is win.mode_corner   # 현재 그룹 이름 · 모드 버튼은 메뉴 막대 오른쪽
    win.mode_buttons['Artemis'].click()
    assert pt.currentIndex() == 1 and win.plots.artemis_mode
    pt.setCurrentIndex(0)
    assert win.mode_buttons['Athena'].isChecked() and not win.plots.artemis_mode


def test_parameters_are_one_tall_column(win):
    """Athena/Artemis 열은 좁고 긴 한 열(구역을 세로로 쌓음)이다."""
    from qtpy import QtWidgets
    assert len(win.settings.columns) == 1
    assert isinstance(win.settings.layout(), QtWidgets.QHBoxLayout)
    for k in ('file', 'e0', 'kmin', 'rmin', 'mult'):
        assert win.settings.isAncestorOf(win.settings.f[k])


def test_default_mode_keeps_named_mode_after_dialog(win):
    """열 선택 대화상자를 거쳐도 기본 조합이면 Mode 가 'custom' 이 아니라 이름 있는 모드(transmission 등)로 남는다."""
    for g in win.groups:
        assert g.mode == 'transmission' and g.spec is None
    assert win.settings.f['mode'].currentText() == 'transmission'


def test_group_table_keeps_all_values_behind_the_names(win):
    from xafs_analysis.gui.quality_panel import CATEGORY
    tb = win.listw
    assert tb.rowCount() == len(win.groups) == len(FILES) and tb.count() == len(FILES)
    assert [tb.horizontalHeaderItem(c).text() for c in range(tb.columnCount())] == list(type(tb).COLS)
    cell = lambda r, c: tb.item(r, c).text()
    for r, g in enumerate(win.groups):                          # 화면에는 이름만 보이지만 값은 숨은 열에 채워져 있다
        assert cell(r, 0) == g.name and cell(r, 2) == '%s %s' % (g.element, g.edge)
        assert float(cell(r, 3)) == pytest.approx(g.result.e0, abs=0.01) and cell(r, 5).startswith(g.mode)
        assert cell(r, 6) == str(len(g.energy)) and cell(r, 7) == g.filename
        assert cell(r, 1) == '미판독'                            # AI 판독은 선택 기능 — 아직 안 돌았다
    assert win.group_count.text().endswith('AI checked 0')
    win.run_quality_all()
    for r, g in enumerate(win.groups):                          # 판독 후 AI 열이 갱신된다
        assert cell(r, 1) == CATEGORY[g.quality['predicted_category']][0]
    assert win.group_count.text().endswith('AI checked %d' % len(FILES))
    # 행 선택 → 현재 그룹, 여러 행 선택 → 병합·선택 판독에 사용
    tb.selectRow(2)
    assert win.current() is win.groups[2] and win.settings.f['file'].text() == win.groups[2].filename
    tb.clearSelection()
    tb.item(0).setSelected(True)
    tb.item(1).setSelected(True)
    assert [tb.row(i) for i in tb.selectedItems()] == [0, 1]
    win.groups[0].mode_note = None
    win.remove_current()
    assert tb.rowCount() == len(win.groups) == len(FILES) - 1
    assert win.side.data_title.text() == 'Data groups (%d)' % (len(FILES) - 1)


def test_auto_checkbox_in_ai_tab_and_menu_stay_in_sync(win):
    assert not win.quality.chk_auto.isChecked() and not win.act_auto_quality.isChecked()   # 기본 꺼짐
    win.quality.chk_auto.setChecked(True)
    assert win.act_auto_quality.isChecked()
    win.act_auto_quality.setChecked(False)
    assert not win.quality.chk_auto.isChecked()


def test_theme_switch_light_dark(win):
    from qtpy import QtWidgets
    from xafs_analysis.gui import theme
    app = QtWidgets.QApplication.instance()
    assert theme.current()['name'] == 'light' and app.property('xafs_theme') == 'light'       # 밝은 톤이 기본
    light_bg = win.plots.plot.backgroundBrush().color().name()
    win.set_theme('dark')
    assert theme.current()['name'] == 'dark' and app.property('xafs_theme') == 'dark'
    assert win.plots.plot.backgroundBrush().color().name() != light_bg
    assert win.theme_actions['dark'].isChecked()
    assert len(win.plots.plot.plotItem.items) > 0                 # 테마를 바꿔도 다시 그려진다
    win.set_theme('light')
    assert win.plots.plot.backgroundBrush().color().name() == light_bg


def test_dark_curves_are_visible_on_dark_background(win):
    """다크 배경에서 검은 곡선이 안 보이는 문제 방지: 곡선 색은 테마에서 온다."""
    from xafs_analysis.gui import theme
    win.set_theme('dark')
    try:
        win.plots.opt['norm'].setChecked(True)
        win.plots._set_kind('E')
        colors = [it.opts['pen'].color().name() for it in win.plots.plot.plotItem.items
                  if hasattr(it, 'opts') and 'pen' in it.opts and hasattr(it.opts['pen'], 'color')]
        assert colors and '#000000' not in colors
        assert theme.current()['curves']['norm'].lower() in [c.lower() for c in colors]
    finally:
        win.set_theme('light')
