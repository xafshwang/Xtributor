import json
import os
import sys

import pytest

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture
def mk(monkeypatch, tmp_path):
    """같은 설정 파일을 쓰는 창을 여러 번 만드는 도우미."""
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    from xafs_analysis.gui.main_window import MainWindow
    path = str(tmp_path / 'prefs' / 'settings.ini')
    made = []

    def make(show=True):
        w = MainWindow(settings_path=path)
        if show:
            w.showNormal()
            w.resize(1700, 950)
            QtWidgets.QApplication.processEvents()
        made.append(w)
        return w
    make.path = path
    yield make
    for w in made:
        w._no_save = True                                            # 시험 정리 중 다시 쓰지 않는다


def test_default_path_and_isolation(tmp_path, monkeypatch):
    from xafs_analysis.gui import prefs
    assert prefs.default_path() == os.environ['XTRIB_SETTINGS'] and 'xtrib_settings.ini' in prefs.default_path()    # 시험은 임시 파일
    monkeypatch.delenv('XTRIB_SETTINGS')
    assert prefs.default_path().endswith(os.path.join('.x_tributary', 'settings.ini'))                              # 실제 기본 위치


def test_prefs_store_roundtrip_corruption_and_version(tmp_path):
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from xafs_analysis.gui.prefs import Prefs, KEY, VERSION
    p = Prefs(str(tmp_path / 'a' / 's.ini'))
    assert p.load() == {}
    assert p.save({'x': [1, 2], 'y': {'z': 'ㄱ'}}) is True and p.save({'x': [1, 2], 'y': {'z': 'ㄱ'}}) is False    # 같은 내용은 다시 쓰지 않는다
    assert Prefs(p.path).load() == {'x': [1, 2], 'y': {'z': 'ㄱ'}, 'version': VERSION}
    q = Prefs(p.path)
    q.q.setValue(KEY, '{not json')                                                  # 깨진 파일 → 빈 설정(오류 없음)
    q.q.sync()
    assert Prefs(p.path).load() == {}
    q.q.setValue(KEY, json.dumps({'version': 999, 'x': 1}))                          # 다른 버전 → 무시
    q.q.sync()
    assert Prefs(p.path).load() == {}
    p.clear()
    assert Prefs(p.path).load() == {}


def test_settings_survive_restart_without_explicit_save(mk):
    """창을 닫기만 해도(closeEvent) 보기 설정이 저장되고, 다음에 열면 그대로 이어진다."""
    from qtpy import QtWidgets
    w = mk()
    E, K, R = w.plots.panels
    E.opt['pre'].setChecked(True)
    E.opt['bkg'].setChecked(False)
    E.emin.setText('-150')
    E.emax.setText('600')
    E.set_style('both')
    E.chip_tab.setChecked(True)
    K.kw_buttons['3'].setChecked(True)
    K.set_k_mode('kq')
    K.set_style('points')
    R.rplot_min.setText('0.5')
    R.rplot_max.setText('5')
    R.rkw_buttons['2'].setChecked(True)
    w.plots.chip_overlay.setChecked(True)
    w.act_auto_quality.setChecked(True)
    w.act_column_dialog.setChecked(False)
    w.set_theme('dark')
    w.resizeDocks([w.dock_groups, w.dock_params], [300, 640], __import__('qtpy.QtCore', fromlist=['Qt']).Qt.Horizontal)
    QtWidgets.QApplication.processEvents()
    ratios = dict(w.dock_ratio)
    ar = w.artemis
    ar.spin_r.setValue(5.5)
    ar.cmb_edge.setCurrentText('L3')
    ar.chk_ms.setChecked(False)
    ar.chk_auto.setChecked(False)
    ar.fit_kmin.setText('2.5')
    ar.fit_kmax.setText('13')
    ar.fit_rmin.setText('1.2')
    ar.fit_rmax.setText('3.5')
    ar.fit_window.setCurrentText('kaiser')
    ar.fit_space.setCurrentText('k')
    for k, c in ar.fit_kw.items():
        c.setChecked(k == 3)
    ar.fit_kw_other.setChecked(True)
    ar.fit_kw_val.setText('1.5')
    ar.chk_chain.setChecked(True)
    ar.chk_fit_paths.setChecked(True)
    ar.view_chk['labels'].setChecked(True)
    ar.view_chk['bonds'].setChecked(False)
    ar.sld_size.setValue(140)
    ar.spin_bond.setValue(1.4)
    ar.start_dir = os.path.dirname(mk.path)
    w.last_dir = os.path.dirname(mk.path)
    w.param_tabs.setCurrentIndex(1)                                                  # Artemis 탭에서 종료
    w.artemis.editor_split.ratio = [2.0, 3.0]
    w.dock_ratio_art['params'] = 0.36
    w.plots.art_bottom.ratio = [3.0, 2.0]
    w.plots.art_split.ratio = [4.0, 3.0]
    w.close()                                                                        # ← 별도 저장 없이 닫기만
    assert os.path.isfile(mk.path)

    w2 = mk()                                                                        # 다시 열기
    E2, K2, R2 = w2.plots.panels
    assert [k for k, b in E2.opt.items() if b.isChecked()] == [k for k, b in E.opt.items() if b.isChecked()] and E2.opt['pre'].isChecked() and not E2.opt['bkg'].isChecked()
    assert (E2.emin.text(), E2.emax.text(), E2.style, E2.chip_tab.isChecked()) == ('-150', '600', 'both', True)
    assert K2.kw_buttons['3'].isChecked() and K2.k_mode == 'kq'
    assert (R2.rplot_min.text(), R2.rplot_max.text()) == ('0.5', '5') and R2.rkw_buttons['2'].isChecked()
    assert w2.plots.chip_overlay.isChecked() and w2.act_auto_quality.isChecked() and not w2.act_column_dialog.isChecked()
    from xafs_analysis.gui import theme
    assert theme.current()['name'] == 'dark' and w2.theme_actions['dark'].isChecked()
    from xafs_analysis.gui.docks import DOCK_RATIO, DOCK_RATIO_ART
    assert ratios != DOCK_RATIO and w2.dock_ratio == DOCK_RATIO and w2.dock_ratio_art == DOCK_RATIO_ART    # 화면 배치(폭 비율)는 다시 켜면 기본값
    a2 = w2.artemis
    assert a2.spin_r.value() == 5.5 and a2.cmb_edge.currentText() == 'L3' and not a2.chk_ms.isChecked() and not a2.chk_auto.isChecked()
    assert (a2.fit_kmin.text(), a2.fit_kmax.text(), a2.fit_rmin.text(), a2.fit_rmax.text()) == ('2.5', '13', '1.2', '3.5')
    assert a2.fit_window.currentText() == 'kaiser' and a2.fit_space.currentText() == 'k'
    assert [k for k, c in a2.fit_kw.items() if c.isChecked()] == [3] and a2.fit_kw_other.isChecked() and a2.fit_kw_val.text() == '1.5'
    assert a2.chk_chain.isChecked() and a2.chk_fit_paths.isChecked() and a2.chk_fit_plot.isChecked()
    assert a2.view_chk['labels'].isChecked() and not a2.view_chk['bonds'].isChecked() and a2.sld_size.value() == 140 and a2.spin_bond.value() == 1.4
    v = w2.plots.view3d
    assert v.show_labels and not v.show_bonds and abs(v.size_scale - 1.4) < 1e-9 and v.bond_factor == 1.4          # 3D 그림에도 적용됨
    assert w2.plots.fit_paths is True
    assert a2.start_dir == os.path.dirname(mk.path) and w2.last_dir == os.path.dirname(mk.path)
    assert w2.param_tabs.currentIndex() == 1 and w2.plots.artemis_mode                                              # Artemis 탭 그대로
    assert w2.artemis.editor_split.ratio == [3, 2] and w2.plots.art_bottom.ratio == [1, 1] and w2.plots.art_split.ratio == [3, 2]    # 분할 비율도 기본값
    w2.param_tabs.setCurrentIndex(0)                                                                               # Artemis 에서 숨겨 둔 k Style 도 복원
    assert K2.style == 'points' and not w2.plots.artemis_mode
    assert w2.groups == [] and w2.artemis.models == []                                                             # 데이터·모델은 저장하지 않는다


def test_first_run_uses_defaults_and_corrupt_state_is_ignored(mk):
    w = mk()
    from xafs_analysis.gui.docks import DOCK_RATIO, DOCK_RATIO_ART
    assert w.dock_ratio == DOCK_RATIO and w.dock_ratio_art == DOCK_RATIO_ART and w.param_tabs.currentIndex() == 0 and not w.plots.chip_overlay.isChecked()
    assert w.plots.canvases['k'].kw_buttons['2'].isChecked() and w.artemis.spin_r.value() == 4.0
    w._no_save = False
    w.save_settings()
    w._no_save = True
    raw = json.loads(str(w.prefs.q.value('state')))
    raw['plots'] = 'garbage'                                                                                       # 일부가 망가져도 나머지는 적용
    raw['artemis'] = {'radius': 'x', 'fit': 'bad', 'view': [1]}
    raw['docks'] = {'ratio': {'groups': 99}, 'floating': {'groups': {'floating': True, 'geom': [1]}}}
    raw['theme'] = 'dark'
    w.prefs.q.setValue('state', json.dumps(raw))
    w.prefs.q.sync()
    w2 = mk()
    from xafs_analysis.gui import theme
    assert theme.current()['name'] == 'dark'                                                                       # 멀쩡한 항목은 적용
    assert w2.dock_ratio['groups'] == DOCK_RATIO['groups'] and w2.artemis.spin_r.value() == 4.0                                    # 망가진 값은 무시
    w2.set_theme('light')


def test_save_only_when_changed_and_autosave_timer(mk):
    w = mk()
    w._no_save = False
    assert w._prefs_timer.isActive() and w._prefs_timer.interval() == 15000
    assert w.save_settings() is True                                                                                # 처음엔 쓴다
    assert w.save_settings() is False                                                                               # 바뀐 게 없으면 쓰지 않는다
    w.plots.canvases['k'].kw_buttons['1'].setChecked(True)
    assert w.save_settings() is True


def test_reset_saved_settings_starts_next_time_with_defaults(mk):
    w = mk()
    w._no_save = False
    w.plots.canvases['R'].rplot_max.setText('4')
    w.save_settings()
    assert 'rplot' not in w.prefs.q.value('state') and json.loads(w.prefs.q.value('state'))['plots']['canvases']['R']['rmax'] == '4'
    w.reset_saved_settings()                                                                                        # File ▸ Reset saved settings
    assert w._no_save and w.save_settings() is False
    w.close()                                                                                                       # 닫아도 다시 저장하지 않는다
    w2 = mk()
    assert w2.plots.canvases['R'].rplot_max.text() == '6'
    files = [a.text() for m in w2.menuBar().findChildren(type(w2.menuBar().addMenu('x'))) for a in m.actions()]
    assert 'Reset saved settings' in files


def test_floating_docks_and_visibility_are_restored_and_offscreen_ones_are_docked(mk):
    from qtpy import QtGui, QtWidgets
    w = mk()
    w._no_save = False
    scr = QtGui.QGuiApplication.primaryScreen().geometry()
    w.float_panel('groups')
    w.dock_groups.setGeometry(scr.x() + 40, scr.y() + 60, 320, 420)
    w.act_panels['params'].setChecked(False)
    QtWidgets.QApplication.processEvents()
    assert w.save_settings()
    st = json.loads(w.prefs.q.value('state'))
    assert st['docks']['floating']['groups']['floating'] is True and st['docks']['visible']['params'] is False
    w._no_save = True
    w2 = mk()
    assert w2.dock_groups.isFloating() and not w2.act_panels['params'].isChecked() and w2.dual
    g = w2.dock_groups.geometry()
    assert (g.width(), g.height()) == (320, 420)
    w2._no_save = False
    w2.dock_panel('groups')
    w2.act_panels['params'].setChecked(True)
    w2.float_panel('groups')
    w2.dock_groups.setGeometry(scr.right() + 5000, 50, 300, 400)                                                    # 없어진 모니터 위치
    w2.save_settings()
    w2._no_save = True
    w3 = mk()
    assert not w3.dock_groups.isFloating()                                                                          # 화면 밖이면 붙여서 연다


def test_show_restored_uses_saved_window_state(mk):
    from qtpy import QtWidgets
    w = mk(show=False)
    w.show_restored()                                                                                               # 처음엔 최대화
    QtWidgets.QApplication.processEvents()
    assert w.isMaximized()
    w.showNormal()
    w.resize(1234, 876)
    QtWidgets.QApplication.processEvents()
    wid, hei = w.width(), w.height()                                                                                # (offscreen 화면 크기에 맞춰질 수 있어 실제 값을 쓴다)
    w._no_save = False
    assert w.save_settings()
    w._no_save = True
    w.hide()
    w2 = mk(show=False)
    w2.show_restored()                                                                                              # 일반 창으로 저장했으면 그 크기로
    QtWidgets.QApplication.processEvents()
    # offscreen 화면(800×800)은 창을 화면 안으로 줄이고 최소 크기가 있어 정확한 크기는 비교할 수 없다 — 일반 창으로 열렸고 저장된 값이 쓰였는지만 본다
    assert not w2.isMaximized() and w2.width() >= w2.minimumSizeHint().width()
    assert w2._state_window.get('maximized') is False and w2._state_window.get('geometry')
    w3 = mk(show=False)
    w3.show_restored(windowed=True)
    assert not w3.isMaximized()


def test_last_open_directory_is_used_by_dialogs(mk, monkeypatch, tmp_path):
    from qtpy import QtWidgets
    w = mk()
    seen = []
    d = tmp_path / 'data'
    d.mkdir()
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileNames', lambda *a, **k: (seen.append(a[2]) or ([str(d / 'x.000')], '')))
    monkeypatch.setattr(type(w), 'add_files', lambda self, paths: None)
    w.open_files()
    assert w.last_dir == str(d)
    w.open_files()
    assert seen[1] == str(d)                                                                                        # 두 번째는 마지막 폴더에서 시작
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *a, **k: (seen.append(a[2]) or ('', '')))
    w.artemis.start_dir = str(d)
    w.artemis.import_cif()
    assert seen[2] == str(d)
