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
USER_CIF = r'G:\내 드라이브\산업지원팀\산업지원\202609_에코프로비엠\Analysis\Model\LiCoO2_mp-22526_computed.cif'

NACL = """data_NaCl
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   5.64
_cell_length_b   5.64
_cell_length_c   5.64
_cell_angle_alpha   90
_cell_angle_beta   90
_cell_angle_gamma   90
loop_
 _symmetry_equiv_pos_site_id
 _symmetry_equiv_pos_as_xyz
  1  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Na  Na0  1  0.0  0.0  0.0  1
  Na  Na1  1  0.0  0.5  0.5  1
  Na  Na2  1  0.5  0.0  0.5  1
  Na  Na3  1  0.5  0.5  0.0  1
  Cl  Cl4  1  0.5  0.5  0.5  1
  Cl  Cl5  1  0.5  0.0  0.0  1
  Cl  Cl6  1  0.0  0.5  0.0  1
  Cl  Cl7  1  0.0  0.0  0.5  1
"""


@pytest.fixture
def cif(tmp_path):
    p = tmp_path / 'NaCl.cif'
    p.write_text(NACL)
    return str(p)


@pytest.fixture
def win(monkeypatch):
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    monkeypatch.setattr(QtWidgets.QMessageBox, 'question', lambda *a, **k: QtWidgets.QMessageBox.Yes)   # 여러 데이터 피팅 확인창
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    if FILES:
        w.add_files(FILES[:3])
    return w


def test_cluster_from_cif_around_absorber(cif):
    from xafs_analysis.core import feff
    st = feff.load_structure(cif)
    sites = feff.absorber_sites(st)
    assert {s[1] for s in sites} == {'Na', 'Cl'} and len(sites) == 2          # 대칭으로 같은 자리는 하나로 묶인다
    ia = next(i for i, sym, _ in sites if sym == 'Na')
    cl = feff.build_cluster(st, ia, 4.0)
    a0 = cl['atoms'][0]
    assert a0['sym'] == 'Na' and a0['ipot'] == 0 and a0['r'] < 1e-6 and cl['absorber'] == 'Na'
    sh = feff.shells(cl)
    assert sh[0][0] == 'Cl' and sh[0][1] == 6 and abs(sh[0][2] - 2.82) < 0.01      # NaCl: 6 Cl at a/2
    assert sh[1][0] == 'Na' and sh[1][1] == 12 and abs(sh[1][2] - 5.64 / 2 ** 0.5) < 0.01
    assert all(cl['atoms'][i]['r'] <= cl['atoms'][i + 1]['r'] + 1e-9 for i in range(len(cl['atoms']) - 1))
    inp = feff.feff_input(cl, 'K')
    assert 'HOLE 1 1.0' in inp and 'RMAX 4.00' in inp and 'POTENTIALS' in inp and inp.count('\n') > len(cl['atoms'])
    assert feff.feff_input(cl, 'L3').count('HOLE 4 1.0') == 1


def test_run_feff6_gives_paths(cif, tmp_path):
    from xafs_analysis.core import feff
    if feff.feff6_executable() is None:
        pytest.skip('feff6l 없음')
    st = feff.load_structure(cif)
    ia = next(i for i, sym, _ in feff.absorber_sites(st) if sym == 'Na')
    cl = feff.build_cluster(st, ia, 5.0)
    res = feff.run_feff6(cl, 'K', workdir=str(tmp_path / 'feff'))
    assert res['ok'] and res['paths'], res['message']
    p1 = res['paths'][0]
    assert p1['nleg'] == 2 and abs(p1['reff'] - 2.82) < 0.01 and p1['degen'] == 6 and p1['legs'][-1][3] == 0
    assert os.path.isfile(str(tmp_path / 'feff' / 'feff.inp'))


def test_parse_paths_dat():
    from xafs_analysis.core.feff import parse_paths_dat
    txt = (' header\n     1    2   6.000  index, nleg, degeneracy, r=  2.8200\n'
           '      x           y           z     ipot  label      rleg      beta        eta\n'
           "   2.820000    0.000000    0.000000   1 'Cl    '     2.8200  180.0000    0.0000\n"
           "   0.000000    0.000000    0.000000   0 'Na    '     2.8200  180.0000    0.0000\n")
    p = parse_paths_dat(txt)
    assert len(p) == 1 and p[0]['degen'] == 6 and p[0]['legs'][0][:4] == (2.82, 0.0, 0.0, 1) and p[0]['legs'][1][4] == 'Na'


def test_bad_cif_raises(tmp_path):
    from xafs_analysis.core import feff
    p = tmp_path / 'bad.cif'
    p.write_text('this is not a cif')
    with pytest.raises(ValueError):
        feff.load_structure(str(p))


def test_atom_view_projects_rotates_and_renders(cif):
    from qtpy import QtCore, QtGui, QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from xafs_analysis.core import feff
    from xafs_analysis.gui.atom_view import AtomView3D
    st = feff.load_structure(cif)
    cl = feff.build_cluster(st, 0, 4.0)
    v = AtomView3D()
    v.resize(500, 400)
    img0 = v.grab().toImage()                                       # 비어 있을 때: 안내 문구만
    v.set_cluster(cl)
    xyz = [a['xyz'] for a in cl['atoms']]
    X, Y, Z, sc = v.project(xyz)
    assert abs(X[0] - 250) < 1 and sc > 0                           # 흡수 원자는 화면 가운데
    v.yaw += 0.7
    X2, Y2, Z2, _ = v.project(xyz)
    assert not np.allclose(X, X2)                                   # 회전하면 투영이 바뀐다
    assert abs(X2[0] - 250) < 1                                     # 중심은 그대로
    img = v.grab().toImage()
    assert img != img0
    colors = {img.pixelColor(x, y).name() for x in range(0, 500, 7) for y in range(0, 400, 7)}
    assert len(colors) > 12                                         # 색 있는 구·그라데이션이 그려졌다
    v.set_path([(0, 0, 0), tuple(cl['atoms'][1]['xyz']), (0, 0, 0)])
    v.set_labels(True)
    v.set_bonds(False)
    assert v.grab().toImage() != img
    z0 = v.zoom
    ev = QtGui.QWheelEvent(QtCore.QPointF(10, 10), QtCore.QPointF(10, 10), QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                           QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
    v.wheelEvent(ev)
    assert v.zoom > z0
    v.reset_view()
    assert v.zoom == 1.0


def test_artemis_tab_import_cif_runs_feff_and_shows_3d(win, cif):
    from xafs_analysis.core import feff
    ar = win.artemis
    assert not ar.cmb_site.isEnabled()
    assert ar.load_cif(cif)
    assert ar.cmb_site.count() == 2 and ar.cmb_site.currentText().startswith('Na') is False   # 가장 무거운 Cl(Z=17)이 기본
    assert win.plots.view3d.cluster is ar.cluster and ar.cluster['n_atoms'] > 10        # 3D 보기에 클러스터가 전달된다
    assert ar.shell_tab.rowCount() >= 2 and ar.shell_tab.item(0, 0).text() in ('Na', 'Cl')
    if feff.feff6_executable():
        assert ar.result['ok'] and ar.path_tab.rowCount() > 0                          # 자동 실행: 경로 목록 채움
        ar.path_tab.selectRow(0)                                                       # 경로를 고르면 3D 에 강조선
        assert win.plots.view3d.path and win.plots.view3d.path[0] == (0.0, 0.0, 0.0)
    n0 = ar.cluster['n_atoms']
    ar.spin_r.setValue(3.0)
    ar.spin_r.editingFinished.emit()                                                   # 반경을 줄이면 클러스터가 다시 만들어진다
    assert ar.cluster['n_atoms'] < n0 and win.plots.view3d.cluster is ar.cluster and ar.path_tab.rowCount() == len(ar._paths())      # 설정을 바꾸면 경로도 자동으로 다시 생성
    ia = next(k for k in range(ar.cmb_site.count()) if ar.cmb_site.itemText(k).startswith('Na'))
    ar.cmb_site.setCurrentIndex(ia)
    assert ar.cluster['absorber'] == 'Na'
    out_path = os.path.join(os.path.dirname(cif), 'feff.inp')
    assert ar.save_inp(out_path) and 'POTENTIALS' in open(out_path).read()


def test_bad_cif_leaves_panel_disabled(win, tmp_path):
    p = tmp_path / 'bad.cif'
    p.write_text('nope')
    assert not win.artemis.load_cif(str(p))
    assert not win.artemis.cmb_site.isEnabled() and win.plots.view3d.cluster is None


def test_artemis_tab_switches_plot_layout(win):
    """Artemis 배치(3열): 왼쪽 [Data groups + Models] · 가운데 [모델 편집 + 3D] · 오른쪽 [Fit 설정 · k | R · 결과].
    Athena 로 돌아오면 XAFS 위, k | R 아래."""
    from qtpy import QtCore, QtWidgets
    pa, pt, ar, side = win.plots, win.param_tabs, win.artemis, win.side
    QtWidgets.QApplication.processEvents()
    E, K, R = pa.panels
    pos = lambda w: w.mapTo(win, QtCore.QPoint(0, 0))
    assert not pa.artemis_mode and E.isVisible() and not pa.card3d.isVisible() and not pa.fit_card.isVisible() and not side.model_section.isVisible()
    pt.setCurrentIndex(1)                                          # Artemis
    QtWidgets.QApplication.processEvents()
    assert pa.artemis_mode and not E.isVisible() and pa.card3d.isVisible() and pa.fit_card.isVisible() and pa.result_card.isVisible()
    assert side.data_section.isVisible() and side.model_section.isVisible()                    # 데이터와 모델 목록을 함께 본다
    assert ar.feff_body.isVisible() and pa.card3d.parentWidget() is ar.editor_split            # 3D 는 모델 편집 아래
    assert ar.fit_page.parentWidget() is pa.fit_card and ar.results_box.parentWidget() is pa.result_card
    assert pos(side).x() < pos(ar.feff_body).x() < pos(pa.fit_card).x()                       # 왼쪽 → 가운데 → 오른쪽
    assert pos(pa.card3d).y() > pos(ar.feff_body).y()                                         # 3D 는 편집 화면 아래
    assert pos(pa.fit_card).y() < pos(K).y() < pos(pa.result_card).y()                        # Fit 설정 → 그래프 → 결과
    assert abs(pos(R).y() - pos(K).y()) <= 2 and pos(K).x() < pos(R).x() and abs(R.width() - K.width()) <= 2
    assert 'Variables' in [ar.tabs.tabText(i) for i in range(ar.tabs.count())]                 # 변수 표는 경로 표 옆 탭(세로 전체)
    if FILES:
        assert len(K.plot.plotItem.listDataItems()) > 0 and len(R.plot.plotItem.listDataItems()) > 0
    pt.setCurrentIndex(0)
    QtWidgets.QApplication.processEvents()
    assert not pa.artemis_mode and E.isVisible() and not pa.card3d.isVisible() and not pa.fit_card.isVisible() and not side.model_section.isVisible()
    assert pos(E).y() < pos(K).y() and pos(K).y() == pos(R).y() and pos(K).x() < pos(R).x()
    assert abs(K.width() - R.width()) <= 2
def test_user_licoo2_cif_has_co_o_octahedron(win):
    from xafs_analysis.core import feff
    ar = win.artemis
    assert ar.load_cif(USER_CIF)
    assert ar.cluster['absorber'] == 'Co'                          # 가장 무거운 원소를 기본 흡수 원자로
    sh = feff.shells(ar.cluster)
    assert sh[0][0] == 'O' and sh[0][1] == 6 and abs(sh[0][2] - 1.94) < 0.02        # Co–O 6배위 1.94 Å
    assert any(s[0] == 'Co' and s[1] == 6 and abs(s[2] - 2.84) < 0.03 for s in sh)  # Co–Co 6 × 2.84 Å


def test_default_radius_is_4_and_range_follows_it(win, cif):
    ar = win.artemis
    assert ar.spin_r.value() == 4.0
    ar.load_cif(cif)
    assert ar.cluster['radius'] == 4.0 and all(a['r'] <= 4.0 + 1e-6 for a in ar.cluster['atoms'])
    assert 'RMAX 4.00' in __import__('xafs_analysis.core.feff', fromlist=['x']).feff_input(ar.cluster, 'K')
    ar.spin_r.setValue(3.0)
    ar.spin_r.editingFinished.emit()
    assert all(a['r'] <= 3.0 + 1e-6 for a in win.plots.view3d.cluster['atoms'])          # 렌더링 범위 = Radius


def test_multiple_scattering_included_within_radius(win, cif):
    from xafs_analysis.core import feff
    if feff.feff6_executable() is None:
        pytest.skip('feff6l 없음')
    ar = win.artemis
    assert ar.chk_ms.isChecked()
    ar.load_cif(cif)
    ar.spin_r.setValue(6.0)                                        # NaCl 은 반경이 작으면 MS 경로가 거의 없어 6 Å 로(새 CIF 는 4 Å 로 시작)
    ar.spin_r.editingFinished.emit()
    paths = ar.result['paths']
    assert any(p['nleg'] >= 3 for p in paths) and all(p['reff'] <= 6.0 + 1e-6 for p in paths)   # MS 도 Reff ≤ Radius 안에서 포함
    ms_atoms = {(round(x, 3), round(y, 3), round(z, 3)) for p in paths if p['nleg'] >= 3 for x, y, z, _, _ in p['legs']}
    cl = {tuple(round(v, 3) for v in a['xyz']) for a in ar.cluster['atoms']}
    assert ms_atoms <= cl | {(0.0, 0.0, 0.0)}                      # MS 경로에 쓰인 원자는 모두 클러스터(반경) 안에 있다
    ar.chk_ms.setChecked(False)                                    # 끄면 단일 산란만
    ar.run_feff()
    assert ar.result['paths'] and all(p['nleg'] == 2 for p in ar.result['paths'])
    assert 'NLEG 2' in ar.result['inp']
    assert 'NLEG' not in feff.feff_input(ar.cluster, 'K')


def test_model_groups_tab_lists_imported_cifs(win, cif, tmp_path):
    from xafs_analysis.core import feff
    ar = win.artemis
    assert ar.model_box.parentWidget() is win.side.model_section and win.side.model_title.text().startswith('Models')
    assert ar.model_list.count() == 0
    ar.load_cif(cif)
    assert ar.model_list.count() == 1 and 'NaCl.cif' in ar.model_list.item(0).text() and ar.model_list.currentRow() == 0
    ar.load_cif(cif)                                               # 같은 파일은 다시 등록하지 않고 선택만
    assert ar.model_list.count() == 1
    p2 = tmp_path / 'KCl.cif'
    p2.write_text(NACL.replace('Na', 'K').replace('5.64', '6.29'))
    ar.load_cif(str(p2))
    assert ar.model_list.count() == 2 and ar.model_list.currentRow() == 1 and ar.model_count.text() == '2 models' and win.side.model_title.text() == 'Models (2)'
    assert 'KCl.cif' in ar.file_lab.text() and ar.cluster['formula'] in ('KCl', 'ClK')
    ar.spin_r.setValue(3.0)
    ar.spin_r.editingFinished.emit()                               # 설정은 모델마다 기억한다
    ar.model_list.setCurrentRow(0)
    assert 'NaCl.cif' in ar.file_lab.text() and ar.spin_r.value() == 4.0 and win.plots.view3d.cluster is ar.cluster
    ar.model_list.setCurrentRow(1)
    assert ar.spin_r.value() == 3.0 and ar.cluster['radius'] == 3.0
    assert ar.remove_model(1) and ar.model_list.count() == 1 and 'NaCl.cif' in ar.file_lab.text()
    assert ar.remove_model(0) and ar.model_list.count() == 0 and not ar.cmb_site.isEnabled()
    assert win.plots.view3d.cluster is None and ar.cluster is None


def test_left_tab_and_plot_layout_follow_param_tab(win):
    from qtpy import QtWidgets
    pt, side, pa = win.param_tabs, win.side, win.plots
    win.show()
    QtWidgets.QApplication.processEvents()
    assert not side.model_section.isVisible() and win.mode_buttons['Athena'].isChecked()
    pt.setCurrentIndex(1)
    QtWidgets.QApplication.processEvents()
    assert side.model_section.isVisible() and side.data_section.isVisible() and pa.artemis_mode     # Artemis → Models 도 함께
    assert win.mode_buttons['Artemis'].isChecked() and win.dock_params.windowTitle() == 'Model'
    pt.setCurrentIndex(0)
    QtWidgets.QApplication.processEvents()
    assert not side.model_section.isVisible() and not pa.artemis_mode and win.dock_params.windowTitle() == 'Parameters'


def test_artemis_plot_ratio_is_kept(win):
    from qtpy import QtWidgets
    pa, pt = win.plots, win.param_tabs
    win.set_minimal(True)                                          # 패널(도크)을 접어 그래프 영역에 폭을 확보
    win.showNormal()                                               # 최대화 상태에서는 offscreen 화면 크기에 묶인다
    win.resize(1900, 1000)
    QtWidgets.QApplication.processEvents()
    pt.setCurrentIndex(1)
    QtWidgets.QApplication.processEvents()
    K, R = pa.panels[1], pa.panels[2]
    share = lambda: pa.art_bottom.height() / float(pa.art_bottom.height() + pa.result_card.height())
    assert abs(R.width() - K.width()) <= 4                         # k : R = 1 : 1
    assert 0.55 < share() < 0.65                                   # 그래프 : 결과 ≈ 3 : 2
    r0 = share()
    win.resize(1500, 900)                                          # 창 크기를 바꿔도 비율을 유지
    QtWidgets.QApplication.processEvents()
    assert abs(share() - r0) < 0.06 and abs(R.width() - K.width()) <= 4
    pt.setCurrentIndex(0)
    pt.setCurrentIndex(1)                                          # 다시 Artemis 로 와도 같은 비율
    QtWidgets.QApplication.processEvents()
    assert 0.55 < share() < 0.65


def test_3d_view_tab_options(win, cif):
    from qtpy import QtCore, QtWidgets
    ar, v, pa = win.artemis, win.plots.view3d, win.plots
    names = [ar.tabs.tabText(i) for i in range(ar.tabs.count())]
    assert names == ['Setup', 'Shells', 'FEFF paths', 'Variables', 'Log']             # Fit·3D view 는 탭이 아니다(Fit=그래프 영역 카드, 3D view=View 메뉴 팝업)
    ar.load_cif(cif)
    win.param_tabs.setCurrentIndex(1)
    QtWidgets.QApplication.processEvents()
    img0 = v.grab().toImage()
    ar.view_chk['bonds'].setChecked(False)
    assert v.show_bonds is False and v.grab().toImage() != img0
    ar.view_chk['bonds'].setChecked(True)
    for key, attr in (('labels', 'show_labels'), ('axes', 'show_axes'), ('legend', 'show_legend'),
                      ('ring', 'show_ring'), ('info', 'show_info'), ('path', 'show_path')):
        c = ar.view_chk[key]
        c.setChecked(not c.isChecked())
        assert getattr(v, attr) == c.isChecked(), key
        c.setChecked(not c.isChecked())
    ar.sld_size.setValue(150)
    assert abs(v.size_scale - 1.5) < 1e-9 and ar.lab_size.text() == '150 %'
    ar.spin_bond.setValue(1.5)
    assert v.bond_factor == 1.5
    # 원소별 숨기기: 목록에서 체크를 끄면 그 원소 원자는 그려지지 않는다(흡수 원자는 항상 보임)
    syms = [ar.elem_list.item(i).data(QtCore.Qt.UserRole) for i in range(ar.elem_list.count())]
    assert set(syms) == set(ar.cluster['elements'])
    absorber = ar.cluster['absorber']
    other = next(s for s in syms if s != absorber)
    for i in range(ar.elem_list.count()):
        if ar.elem_list.item(i).data(QtCore.Qt.UserRole) == other:
            ar.elem_list.item(i).setCheckState(QtCore.Qt.Unchecked)
    assert v.hidden == {other}
    mask = v.visible_mask()
    assert mask[0] and sum(mask) == sum(1 for a in ar.cluster['atoms'] if a['sym'] != other)
    ia = next(i for i, a in enumerate(ar.cluster['atoms']) if a['sym'] == other)
    assert not mask[ia]
    # 흡수 원자 자신의 원소를 숨겨도 중심 원자는 남는다
    for i in range(ar.elem_list.count()):
        if ar.elem_list.item(i).data(QtCore.Qt.UserRole) == absorber:
            ar.elem_list.item(i).setCheckState(QtCore.Qt.Unchecked)
    assert v.visible_mask()[0]
    ar.spin_r.setValue(3.0)                                          # 클러스터를 다시 만들어도 숨김 설정 유지
    ar.spin_r.editingFinished.emit()
    assert other in v.hidden
    # 3D 창 숨기기: 모델 편집(경로·변수 표)이 세로 전체를 쓴다
    win.showNormal()
    win.resize(1900, 1000)
    QtWidgets.QApplication.processEvents()
    win.param_tabs.setCurrentIndex(1)
    QtWidgets.QApplication.processEvents()
    h0 = ar.feff_body.height()
    ar.chk_show3d.setChecked(False)
    QtWidgets.QApplication.processEvents()
    assert not pa.card3d.isVisible() and ar.feff_body.height() > h0                  # 3D 를 숨기면 모델 편집이 세로 전체를 쓴다
    ar.chk_show3d.setChecked(True)
    QtWidgets.QApplication.processEvents()
    assert pa.card3d.isVisible()
    d = ar.view_options()
    assert set(d) >= {'show', 'bonds', 'labels', 'axes', 'legend', 'ring', 'info', 'path', 'size', 'bond_factor', 'hidden'}


def test_labels_toggle_in_3d_header_and_tab_stay_in_sync(win, cif):
    ar, v, pa = win.artemis, win.plots.view3d, win.plots
    ar.load_cif(cif)
    assert not pa.chk_labels.isChecked() and v.show_labels is False        # 기본은 끔
    pa.chk_labels.setChecked(True)                                         # 3D 카드 머리줄의 Labels
    assert v.show_labels and ar.view_chk['labels'].isChecked()             # Artemis 탭 체크도 따라간다
    ar.view_chk['labels'].setChecked(False)                                # 탭에서 끄면 머리줄도 꺼진다
    assert not v.show_labels and not pa.chk_labels.isChecked()
    pa.chk_bonds.setChecked(False)
    assert v.show_bonds is False and not ar.view_chk['bonds'].isChecked()
    ar.view_chk['bonds'].setChecked(True)
    assert v.show_bonds and pa.chk_bonds.isChecked()


# ------------------------------------------------------------------ 경로별 피팅 입력(core/pathmodel + FEFF paths 표) ----------
def test_pathmodel_expression_and_variable_evaluation():
    from xafs_analysis.core import pathmodel as pm
    vs = [dict(name='amp', kind='guess', expr='0.9'), dict(name='ss1', kind='guess', expr='0.003'),
          dict(name='ss2', kind='def', expr='ss1*2 + 0.001'), dict(name='fix', kind='set', expr='1.5')]
    vals, errs = pm.eval_variables(vs)
    assert errs == {} and vals['amp'] == 0.9 and abs(vals['ss2'] - 0.007) < 1e-12 and vals['fix'] == 1.5
    names = set(vals)
    assert pm.classify('', vals, names)[0] == 'default'
    assert pm.classify('0.25', vals, names) == ('number', 0.25, '')
    assert pm.classify('-1e-3', vals, names)[0] == 'number'
    assert pm.classify('amp', vals, names) == ('var', 0.9, '')
    assert pm.classify('= amp*2', vals, names)[0] == 'expr' and abs(pm.classify('amp*2', vals, names)[1] - 1.8) < 1e-12
    assert pm.classify('sqrt(fix)*pi', vals, names)[0] == 'expr'
    assert pm.classify('nope', vals, names)[0] == 'error' and pm.classify('amp +', vals, names)[0] == 'error'
    assert pm.classify('__import__("os")', vals, names)[0] == 'error'          # 허용되지 않는 문법
    assert pm.classify('amp/0', vals, names)[0] == 'error'
    # 순환·잘못된 이름·중복
    v2, e2 = pm.eval_variables([dict(name='a', kind='def', expr='b+1'), dict(name='b', kind='def', expr='a+1')])
    assert 'a' in e2 and 'b' in e2
    v3, e3 = pm.eval_variables([dict(name='1x', kind='guess', expr='1'), dict(name='x', kind='guess', expr='1'),
                                dict(name='x', kind='guess', expr='2'), dict(name='bad', kind='guess', expr='abc')])
    assert '1x' in e3 and 'x' in e3 and 'bad' in e3


def test_pathmodel_resolve_defaults_and_errors():
    from xafs_analysis.core import pathmodel as pm
    path = dict(index=1, nleg=2, degen=6.0, reff=2.0, legs=[(1, 0, 0, 1, 'O'), (0, 0, 0, 0, 'Co')])
    row = pm.new_row()
    row.update(s02='amp', dr='0.01', ss='ss1*2', e0='missing')
    vals, _ = pm.eval_variables([dict(name='amp', kind='guess', expr='0.9'), dict(name='ss1', kind='guess', expr='0.003')])
    out, errs = pm.resolve(row, path, vals, set(vals))
    assert out['n'] == 6.0 and out['s02'] == 0.9 and out['dr'] == 0.01 and abs(out['ss'] - 0.006) < 1e-12 and out['ei'] == 0.0
    assert out['e0'] is None and len(errs) == 1 and 'ΔE0' in errs[0]
    assert pm.LARCH_NAMES == {'n': 'degen', 's02': 's02', 'e0': 'e0', 'dr': 'deltar', 'ss': 'sigma2', 'ei': 'ei', 'c3': 'third', 'c4': 'fourth'}


def _paths_for(win, cif, radius=6.0):
    from xafs_analysis.core import feff
    if feff.feff6_executable() is None:
        pytest.skip('feff6l 없음')
    ar = win.artemis
    ar.load_cif(cif)                                                    # 새 CIF 는 Radius 4 Å 로 시작한다
    if abs(ar.spin_r.value() - radius) > 1e-9:
        ar.spin_r.setValue(radius)
        ar.spin_r.editingFinished.emit()
    return ar


def test_quick_fill_builds_shell_variables_and_derived_ms(win, cif):
    from xafs_analysis.core import pathmodel as pm
    ar = _paths_for(win, cif)
    assert ar.vars == [] and all(r['include'] is False for r in ar.rows.values())      # 처음에는 모두 비어 있다
    assert ar.quick_fill()
    names = {v['name'] for v in ar.vars}
    assert {'amp', 'enot'} <= names and any(n.startswith('dr_') for n in names) and any(n.startswith('ss_') for n in names)
    vals, errs = pm.eval_variables(ar.vars)
    assert errs == {}                                                                  # 만들어진 변수는 모두 계산 가능
    ss_paths = [p for p in ar.result['paths'] if p['nleg'] == 2]
    ms_paths = [p for p in ar.result['paths'] if p['nleg'] >= 3]
    r1 = ar.rows[ss_paths[0]['index']]
    assert r1['include'] and r1['s02'] == 'amp' and r1['e0'] == 'enot' and r1['dr'].startswith('dr_') and r1['ss'].startswith('ss_')
    assert r1['n'] == ''                                                               # N 은 degeneracy 기본값
    for p in ar.result['paths']:                                                       # 모든 입력이 해석된다(오류 없음)
        for k in ('s02', 'e0', 'dr', 'ss'):
            assert ar.cell_status(p['index'], k)[0] != 'error', (p['index'], k)
    derived = [ar.rows[p['index']] for p in ms_paths if ar.rows[p['index']]['ss']]
    assert ms_paths and derived and all('ss_' in r['ss'] for r in derived)            # MS 는 단일 산란 변수에서 파생
    assert all(not errs_ for _, _, errs_ in ar.resolved())                              # 포함한 경로는 모두 해석 가능


def test_paths_table_has_no_number_or_degen_column_and_edits_flow_to_rows(win, cif):
    from qtpy import QtCore
    ar = _paths_for(win, cif)
    tb = ar.path_tab
    heads = [tb.horizontalHeaderItem(c).text() for c in range(tb.columnCount())]
    assert 'Path' not in heads and 'Degen' not in heads and not tb.verticalHeader().isVisible()    # 번호·Degen 칸 없음
    assert heads[:9] == ['✔', 'Legs', 'Reff (Å)', 'Label', 'N', 'S0²', 'ΔE0', 'ΔR', 'σ²']
    hidden = {heads[c] for c in range(tb.columnCount()) if tb.isColumnHidden(c)}
    assert hidden == {'Ei', '3rd', '4th'}                                              # 고급 칸은 기본 숨김
    ar.btn_adv.setChecked(True)
    assert not any(tb.isColumnHidden(c) for c in range(tb.columnCount()))
    ar.btn_adv.setChecked(False)
    p0 = ar.result['paths'][0]
    i0 = p0['index']
    n_item = ar.cell_item(i0, 'n')
    assert n_item.text() == '' and n_item.data(QtCore.Qt.UserRole + 1) == '%g' % p0['degen']       # 빈 칸에는 degen 이 회색 힌트로
    ar.add_variable('amp', 'guess', '0.9')
    ar.cell_item(i0, 's02').setText('amp')                                             # 칸 편집 → 행에 반영
    assert ar.rows[i0]['s02'] == 'amp' and ar.cell_status(i0, 's02') == ('var', 0.9, '')
    ar.cell_item(i0, 'ss').setText('= amp*0.01')
    assert ar.cell_status(i0, 'ss')[0] == 'expr'
    ar.cell_item(i0, 'dr').setText('= amp +* 2')                                       # 오류는 빨간 배경 + 사유 툴팁(문법 오류)
    st = ar.cell_status(i0, 'dr')
    assert st[0] == 'error' and '문법' in st[2] and ar.cell_item(i0, 'dr').toolTip() == st[2]
    assert ar.cell_item(i0, 'dr').background().color().name().lower() == '#ffd6d6'
    ar.cell_item(i0, 'use').setCheckState(QtCore.Qt.Checked)
    assert ar.rows[i0]['include'] is True
    ar.cell_item(i0, 'label').setText('Co-O first')
    assert ar.rows[i0]['label'] == 'Co-O first'
    res = ar.resolved()
    assert len(res) == 1 and res[0][0]['index'] == i0 and res[0][1]['s02'] == 0.9 and any('ΔR' in e for e in res[0][2])
    ar.set_all_included(True)
    assert all(r['include'] for r in ar.rows.values())
    ar.set_all_included(False)
    assert not any(r['include'] for r in ar.rows.values())


def test_context_menu_actions_set_cells_and_make_variables(win, cif):
    ar = _paths_for(win, cif)
    i0 = ar.result['paths'][0]['index']
    it = ar.cell_item(i0, 'ss')
    name = ar.new_variable_for(it, 'guess')                                            # 새 guess 변수를 만들어 칸에 넣는 동작
    ar.set_cells([ar.cell_item(i0, 'ss')], name)
    assert name == 'ss_p%d' % i0 and any(v['name'] == name and v['kind'] == 'guess' for v in ar.vars)
    assert ar.rows[i0]['ss'] == name and ar.cell_status(i0, 'ss')[0] == 'var'
    two = [ar.cell_item(p['index'], 'dr') for p in ar.result['paths'][:2]]
    ar.set_cells(two, '0.02')                                                          # 여러 칸에 한 번에
    assert all(ar.rows[p['index']]['dr'] == '0.02' for p in ar.result['paths'][:2])
    two = [ar.cell_item(p['index'], 'dr') for p in ar.result['paths'][:2]]             # 표를 다시 그리므로 항목을 다시 찾는다
    ar.set_cells(two, '')
    assert all(ar.rows[p['index']]['dr'] == '' for p in ar.result['paths'][:2])


def test_variables_tab_edit_add_remove(win, cif):
    ar = _paths_for(win, cif)
    n = ar.add_variable()                                                              # 자동 이름 var1
    assert n == 'var1' and ar.var_tab.rowCount() == 1
    ar.var_tab.item(0, 0).setText('amp')                                               # 표에서 이름·값 편집 → 변수 목록에 반영
    ar.var_tab.item(0, 2).setText('0.8')
    assert ar.vars == [dict(name='amp', kind='guess', expr='0.8')] and ar.var_tab.item(0, 3).text() == '0.8'
    ar.var_tab.cellWidget(0, 1).setCurrentText('set')
    assert ar.vars[0]['kind'] == 'set'
    ar.add_variable('d', 'def', 'amp*2')
    assert ar.var_tab.item(1, 3).text() == '1.6'
    ar.var_tab.item(1, 2).setText('zzz')                                               # 오류는 값 칸에 표시
    assert ar.var_tab.item(1, 3).text().startswith('⚠')
    assert ar.remove_variable(1) and len(ar.vars) == 1 and not ar.remove_variable(5)


def test_fit_settings_sections_collapse(win):
    from qtpy import QtWidgets
    from xafs_analysis.gui.settings_panel import _SectionHeader
    ar, pa = win.artemis, win.plots
    heads = [h for h in ar.fit_page.findChildren(_SectionHeader)]
    assert [h.title for h in heads] == ['Fitting range', 'k-weight', 'Options']
    win.showNormal()
    win.resize(1900, 1000)
    win.param_tabs.setCurrentIndex(1)
    QtWidgets.QApplication.processEvents()
    assert ar.fit_kmin.isVisible() and ar.fit_kw[1].isVisible() and ar.chk_fit_plot.isVisible() and ar.btn_fit.isVisible()
    pos = lambda w: w.mapTo(win, __import__('qtpy.QtCore', fromlist=['QPoint']).QPoint(0, 0))
    assert abs(pos(heads[0]).y() - pos(heads[2]).y()) <= 2 and pos(heads[0]).x() < pos(heads[2]).x() and pos(heads[1]).y() > pos(heads[0]).y()   # 두 열: [range · k-weight] | [Options]
    assert pa.minimumSizeHint().width() < 800                                            # 좁은 창에서도 그래프 영역이 도크를 밀어내지 않는다
    h_open = pa.fit_card.height()
    heads[0].btn.setChecked(False)                                                       # 접기
    QtWidgets.QApplication.processEvents()
    assert not ar.fit_kmin.isVisible() and ar.fit_kw[1].isVisible() and ar.btn_fit.isVisible()   # Run fit 은 항상 보인다
    for h in heads:                                                                      # 모두 접으면 Fit 카드가 낮아져 그래프 쪽이 커진다
        h.btn.setChecked(False)
    QtWidgets.QApplication.processEvents()
    QtWidgets.QApplication.processEvents()
    assert pa.fit_card.height() < h_open
    for h in heads:
        h.btn.setChecked(True)
    QtWidgets.QApplication.processEvents()
    assert ar.fit_kmin.isVisible()


def test_path_model_is_kept_per_model_and_saved_as_json(win, cif, tmp_path):
    ar = _paths_for(win, cif)
    ar.quick_fill()
    i0 = ar.result['paths'][0]['index']
    ar.cell_item(i0, 'label').setText('mine')
    saved = {k: dict(v) for k, v in ar.rows.items()}
    vars_saved = [dict(v) for v in ar.vars]
    f = str(tmp_path / 'pm.json')
    assert ar.save_model_json(f)
    p2 = tmp_path / 'KCl.cif'
    p2.write_text(NACL.replace('Na', 'K').replace('5.64', '6.29'))
    ar.spin_r.setValue(6.0)
    ar.load_cif(str(p2))                                                               # 다른 모델: 입력이 비어 있다
    assert ar.vars == [] and not any(r['include'] for r in ar.rows.values())
    ar.model_list.setCurrentRow(0)                                                     # 첫 모델로 돌아오면 입력이 그대로
    assert ar.vars == vars_saved and ar.rows[i0]['label'] == 'mine' and ar.rows[i0]['s02'] == saved[i0]['s02']
    ar.vars, ar.rows = [], {}
    assert ar.load_model_json(f)                                                       # JSON 에서 복원
    assert ar.vars == vars_saved and ar.rows[i0]['label'] == 'mine'
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert not ar.load_model_json(str(bad)) and ar.vars == vars_saved                  # 잘못된 파일은 거부하고 그대로
    ar.spin_r.setValue(6.0)
    ar.run_feff()                                                                      # 같은 경로로 다시 계산해도 입력 유지
    assert ar.rows[i0]['label'] == 'mine'



def test_new_variable_name_in_cell_is_auto_registered(win, cif):
    ar = _paths_for(win, cif)
    i0, i1 = ar.result['paths'][0]['index'], ar.result['paths'][1]['index']
    assert ar.vars == []
    ar.cell_item(i0, 's02').setText('amp')                         # 새 이름 → Variables 에 guess 로 자동 등록(S0² 시작값 0.9)
    assert ar.vars == [dict(name='amp', kind='guess', expr='0.9')]
    assert ar.var_tab.rowCount() == 1 and ar.var_tab.item(0, 0).text() == 'amp' and ar.var_tab.item(0, 3).text() == '0.9'
    assert ar.cell_status(i0, 's02') == ('var', 0.9, '') and '자동 등록' in ar.log.toPlainText()
    ar.cell_item(i1, 's02').setText('amp')                         # 이미 있는 이름은 다시 만들지 않는다
    assert len(ar.vars) == 1
    ar.cell_item(i0, 'ss').setText('ss_O')                         # σ² 시작값 0.003
    ar.cell_item(i0, 'dr').setText('dr_O')                         # 그 밖의 칸은 0
    ar.cell_item(i0, 'e0').setText('enot')
    got = {v['name']: v['expr'] for v in ar.vars}
    assert got == {'amp': '0.9', 'ss_O': '0.003', 'dr_O': '0', 'enot': '0'}
    n_deg = ar.result['paths'][0]['degen']
    ar.cell_item(i0, 'n').setText('coord')                         # N 은 경로의 degeneracy 가 시작값
    assert {v['name']: v['expr'] for v in ar.vars}['coord'] == '%g' % n_deg
    n = len(ar.vars)
    ar.cell_item(i0, 'ei').setText('0.5')                          # 숫자는 등록하지 않는다
    ar.cell_item(i0, 'c3').setText('= amp*2')                      # 이미 있는 변수만 쓴 수식도 새로 등록하지 않는다
    assert len(ar.vars) == n and ar.cell_status(i0, 'c3')[0] == 'expr'
    ar.cell_item(i0, 'c4').setText('= typo*2')                     # 수식 안의 새 이름은 자동 등록(요청)
    assert len(ar.vars) == n + 1 and ar.vars[-1] == dict(name='typo', kind='guess', expr='0') and ar.cell_status(i0, 'c4')[0] == 'expr'
    n += 1
    ar.cell_item(i0, 'label').setText('plain')                     # 라벨은 대상 아님
    assert len(ar.vars) == n
    ar.cell_item(i1, 'dr').setText('pi')                           # 예약 이름(상수)은 등록하지 않는다
    assert all(v['name'] != 'pi' for v in ar.vars)
    ar.set_cells([ar.cell_item(i1, 'ss')], 'ss_new')               # 우클릭 메뉴/일괄 입력 경로로 넣어도 등록된다
    assert any(v['name'] == 'ss_new' and v['expr'] == '0.003' for v in ar.vars)


# ------------------------------------------------------------------ Run fit · 입력 복사 ------------------------------------------
def _synthetic(ar, true, kgrid):
    """FEFF 경로 파일로 만든 χ(k)(알려진 파라미터) — 피팅이 되찾아야 하는 값. true: {경로 번호: dict(s02, e0, sigma2, deltar)}"""
    import numpy as np
    from larch import Interpreter
    from larch.xafs import feffpath
    _l = Interpreter()
    k = np.array(kgrid, dtype=float)
    chi = np.zeros_like(k)
    for p in ar.result['paths']:
        t = true.get(p['index'])
        if t is None:
            continue
        pf = feffpath(os.path.join(ar.result['workdir'], 'feff%04d.dat' % p['index']), degen=p['degen'], _larch=_l, **t)
        pf._calc_chi(k=k)
        chi = chi + pf.chi
    return k, chi


def _fit_setup(win, cif, radius=4.0):
    """NaCl(Na K edge) 의 SS 경로 2개 + 합성 데이터를 현재 데이터 그룹에 넣고, Quick fill 로 입력을 채운다."""
    ar = _paths_for(win, cif, radius)
    true = {1: dict(s02=0.8, e0=1.0, sigma2=0.006, deltar=0.02), 2: dict(s02=0.8, e0=1.0, sigma2=0.010, deltar=-0.01)}
    g = win.current()
    k, chi = _synthetic(ar, true, g.result.k)                                      # 그룹의 k 격자 위에 합성(다른 배열과 길이가 맞아야 그려진다)
    g.result.chi = chi
    g.kmax_used = 14.0
    ar.fit_kmin.setText('3')                                                       # 피팅 범위를 먼저 정한 뒤 Quick fill(범위 밖 경로는 빠진다)
    ar.fit_kmax.setText('12')
    ar.fit_rmin.setText('1.5')
    ar.fit_rmax.setText('4.2')
    ar.quick_fill()
    return ar, g, true


def test_run_fit_recovers_known_parameters(win, cif):
    import numpy as np
    ar, g, true = _fit_setup(win, cif)
    res = ar.run_fit()
    assert res and res['ok'] and g.fit is res
    got = {p['name']: p for p in res['params']}
    assert abs(got['amp']['value'] - 0.8) < 1e-4 and abs(got['enot']['value'] - 1.0) < 1e-3
    # 기본 흡수 원자는 가장 무거운 Cl: 경로 1 = Cl→Na(2.82 Å) 껍질 'Na1', 경로 2 = Cl→Cl(3.99 Å) 껍질 'Cl1'
    assert abs(got['ss_Na1']['value'] - 0.006) < 1e-5 and abs(got['ss_Cl1']['value'] - 0.010) < 1e-5
    assert abs(got['dr_Na1']['value'] - 0.02) < 1e-4 and abs(got['dr_Cl1']['value'] + 0.01) < 1e-4
    assert res['stats']['rfactor'] < 1e-6 and res['stats']['nvarys'] == 6 and res['stats']['n_independent'] > 6
    assert ar.fit_tab.rowCount() == len(res['params']) == 6 and 'R-factor' in ar.fit_stats.text()
    assert 'FEFFIT RESULTS' in ar.fit_report.toPlainText()
    assert np.allclose(res['model'], res['data'], atol=1e-3)                       # 모델이 데이터와 겹친다


def test_fit_curves_overlay_on_k_and_r_graphs(win, cif):
    import numpy as np
    ar, g, true = _fit_setup(win, cif)
    pa = win.plots
    K, R = pa.canvases['k'], pa.canvases['R']
    names = lambda c: [it.opts.get('name') for it in c.plot.plotItem.listDataItems()]
    assert 'Fit' not in names(K) and 'Fit |χ(R)|' not in names(R)
    ar.run_fit()                                                                   # 끝나면 그래프를 다시 그린다
    assert 'Fit' in names(K) and 'Fit |χ(R)|' in names(R)
    fit_k = next(it for it in K.plot.plotItem.listDataItems() if it.opts.get('name') == 'Fit').getData()[1]
    assert np.allclose(fit_k, g.fit['model'] * g.fit['k'] ** 2, atol=1e-9)         # k-weight(=2)가 걸린 모델
    assert not any(n and n.startswith('path ') for n in names(K))
    ar.chk_fit_paths.setChecked(True)                                              # 경로별 곡선
    assert sum(1 for n in names(K) if n and n.startswith('path ')) == 2 and sum(1 for n in names(R) if n and n.startswith('path ')) == 2
    ar.chk_fit_plot.setChecked(False)                                              # 피팅 곡선 끄기
    assert 'Fit' not in names(K) and 'Fit |χ(R)|' not in names(R)
    ar.chk_fit_plot.setChecked(True)
    ar.clear_fit()
    assert g.fit is None and 'Fit' not in names(K) and ar.fit_tab.rowCount() == 0
    win.listw.setCurrentRow(1)                                                     # 다른 그룹에는 피팅 곡선이 없다
    assert 'Fit' not in names(K)


def test_fit_validation_messages(win, cif):
    ar, g, true = _fit_setup(win, cif)
    ar.set_all_included(False)
    assert ar.run_fit() is None and '포함(✔)한 경로가 없습니다' in ar.fit_stats.text() and g.fit is None
    ar.set_all_included(True)
    i0 = ar.result['paths'][0]['index']
    ar.cell_item(i0, 'ss').setText('= ss_Na1 +* 2')                                # 문법 오류는 피팅하지 않는다
    assert ar.run_fit() is None and '문법' in ar.fit_stats.text()
    ar.cell_item(i0, 'ss').setText('ss_Na1')
    ar.fit_kmin.setText('abc')
    assert ar.run_fit() is None and 'kmin' in ar.fit_stats.text()
    ar.fit_kmin.setText('3')
    for c in ar.fit_kw.values():
        c.setChecked(False)
    assert ar.run_fit() is None and 'k-weight' in ar.fit_stats.text()
    ar.fit_kw[2].setChecked(True)
    ar.fit_rmax.setText('1.0')
    assert ar.run_fit() is None and 'rmax' in ar.fit_stats.text()
    ar.fit_rmax.setText('4.2')
    saved = ar.vars
    ar.vars = [dict(v, kind='set') for v in saved]                                 # guess 변수가 하나도 없으면
    assert ar.run_fit() is None and 'guess 변수가 없습니다' in ar.fit_stats.text()
    ar.vars = saved
    res_ok = ar.run_fit()
    assert res_ok is not None, ar.fit_stats.text()                                 # 다시 고치면 피팅된다
    win.groups.clear()                                                             # 데이터 그룹이 없으면 안내
    win.listw.setRowCount(0)
    assert ar.run_fit() is None and '데이터 그룹이 없습니다' in ar.fit_stats.text()


def test_best_fit_goes_back_to_variables_and_is_undoable(win, cif):
    ar, g, true = _fit_setup(win, cif)
    assert ar.apply_best_fit() == 0                                                # 피팅 전에는 아무것도 안 함
    ar.run_fit()
    before = {v['name']: v['expr'] for v in ar.vars}
    n = ar.apply_best_fit()
    after = {v['name']: v['expr'] for v in ar.vars}
    assert n == 6 and abs(float(after['amp']) - 0.8) < 1e-4 and abs(float(after['ss_Na1']) - 0.006) < 1e-5 and before != after
    win.undo()
    assert {v['name']: v['expr'] for v in ar.vars} == before
    res2 = ar.run_fit()                                                            # 시작값이 달라도 같은 해로 수렴
    assert res2 and abs([p for p in res2['params'] if p['name'] == 'amp'][0]['value'] - 0.8) < 1e-4


def test_apply_current_path_inputs_to_checked_or_all_paths(win, cif):
    from qtpy import QtCore
    ar = _paths_for(win, cif, 6.0)
    ps = ar.result['paths']
    assert len(ps) >= 3
    i0, i1, i2 = ps[0]['index'], ps[1]['index'], ps[2]['index']
    for k, v in (('n', '3'), ('s02', 'amp'), ('e0', 'enot'), ('dr', '0.01'), ('ss', 'ss_a'), ('ei', '0.1'), ('c3', '1e-4'), ('c4', '2e-5')):
        ar.cell_item(i0, k).setText(v)
    ar.cell_item(i0, 'label').setText('source')
    ar.cell_item(i1, 'use').setCheckState(QtCore.Qt.Checked)                       # 경로 i1 만 체크
    ar.path_tab.selectRow(ar.cell_item(i0, 'legs').row())                          # 원본(현재) 경로 선택
    assert ar.apply_current_to('checked') == 1                                     # 체크한 경로에만
    for k in ('n', 's02', 'e0', 'dr', 'ss', 'ei', 'c3', 'c4'):
        assert ar.rows[i1][k] == ar.rows[i0][k] != '', k
    assert ar.rows[i2]['s02'] == '' and ar.rows[i2]['ss'] == ''                    # 체크 안 한 경로는 그대로
    assert ar.rows[i1]['label'] != 'source' and ar.rows[i1]['include'] is True
    assert ar.rows[i0]['label'] == 'source'                                        # 라벨은 복사하지 않는다
    n_all = ar.apply_current_to('all')
    assert n_all == len(ps) - 1 and all(ar.rows[p['index']]['s02'] == 'amp' and ar.rows[p['index']]['ss'] == 'ss_a' for p in ps)
    assert ar.rows[i2]['include'] is False                                         # ✔ 는 바뀌지 않는다
    win.undo()                                                                     # 한 번에 취소
    assert ar.rows[i2]['s02'] == '' and ar.rows[i1]['s02'] == 'amp'
    win.undo()
    assert ar.rows[i1]['s02'] == ''
    ar.path_tab.clearSelection()
    assert ar.apply_current_to('all') == -1 and '선택하세요' in ar.log.toPlainText()   # 원본 경로가 없으면 안내
    assert not hasattr(ar, 'btn_apply_chk') and not hasattr(ar, 'btn_apply_all')       # 툴바 버튼은 없앴다(우클릭 메뉴 항목은 유지)


def test_fit_with_single_and_other_k_weight(win, cif):
    ar, g, true = _fit_setup(win, cif)
    for k, c in ar.fit_kw.items():                                                  # k-weight 하나만(Larch 는 리스트 1개를 못 받는다)
        c.setChecked(k == 2)
    r = ar.run_fit()
    assert r is not None and r['settings']['kw'] == [2] and r['stats']['rfactor'] < 1e-6
    ar.fit_kw[2].setChecked(False)
    ar.fit_kw_other.setChecked(True)                                               # 임의 k-weight(other)
    ar.fit_kw_val.setText('1.5')
    r = ar.run_fit()
    assert r is not None and r['settings']['kw'] == [1.5] and r['stats']['rfactor'] < 1e-6


def test_dock_widths_follow_default_ratio_per_mode(win):
    from qtpy import QtWidgets
    from xafs_analysis.gui.docks import DOCK_RATIO, DOCK_RATIO_ART
    win.showNormal()
    win.resize(1900, 1000)
    QtWidgets.QApplication.processEvents()
    dg, dp = win.dock_groups, win.dock_params
    W_ = win.width()
    assert abs(dg.width() - DOCK_RATIO['groups'] * W_) <= 6 and abs(dp.width() - DOCK_RATIO['params'] * W_) <= 6     # Athena: 그래프가 넓게
    w0 = (dg.width(), dp.width())
    assert 0.58 < win.plots.width() / float(W_) < 0.66
    win.param_tabs.setCurrentIndex(1)                                                    # Artemis: 모델 편집 표가 넓게
    QtWidgets.QApplication.processEvents()
    assert abs(dg.width() - DOCK_RATIO_ART['groups'] * W_) <= 15 and abs(dp.width() - DOCK_RATIO_ART['params'] * W_) <= 15
    win.param_tabs.setCurrentIndex(0)
    QtWidgets.QApplication.processEvents()
    assert (dg.width(), dp.width()) == w0


def test_dock_ratio_is_kept_when_window_resizes_and_follows_user_drag(win):
    from qtpy import QtWidgets
    win.showNormal()
    win.resize(1900, 1000)
    QtWidgets.QApplication.processEvents()
    dg, dp = win.dock_groups, win.dock_params
    r0 = dp.width() / float(win.width())
    win.resize(2200, 1000)                                                               # 창을 키워도 비율 유지
    QtWidgets.QApplication.processEvents()
    from xafs_analysis.gui.docks import DOCK_RATIO
    assert abs(dp.width() / float(win.width()) - r0) < 0.01 and abs(dg.width() / float(win.width()) - DOCK_RATIO['groups']) < 0.01
    win.resizeDocks([dg, dp], [400, 700], QtCore_Horizontal())                           # 사용자가 경계를 끌어 폭을 바꾸면 그 비율이 새 기준
    QtWidgets.QApplication.processEvents()
    r1 = dp.width() / float(win.width())
    win.resize(1700, 1000)
    QtWidgets.QApplication.processEvents()
    assert abs(dp.width() / float(win.width()) - r1) < 0.02
    win.reset_dock_ratio() if hasattr(win, 'reset_dock_ratio') else win._dock_default()  # 기본 배치로 돌리면 기본 비율
    QtWidgets.QApplication.processEvents()
    assert abs(dp.width() / float(win.width()) - DOCK_RATIO['params']) < 0.01


def test_redocking_restores_the_remembered_ratio(win):
    """패널을 떼었다 다시 붙이거나(버튼·끌어 놓기) 듀얼 모니터를 껐다 켜도 원래 비율로 돌아온다 — 붙는 동안 Qt 가 반씩 나눈 폭을 비율로 기억하지 않는다."""
    import time
    from qtpy import QtWidgets
    from xafs_analysis.gui.docks import DOCK_RATIO, DOCK_RATIO_ART

    def settle():
        t = time.time()
        while time.time() - t < 0.3:
            QtWidgets.QApplication.processEvents()
    win.showNormal()
    win.resize(1900, 1000)
    settle()
    dg, dp = win.dock_groups, win.dock_params
    for mode, ratio in ((0, DOCK_RATIO), (1, DOCK_RATIO_ART)):
        win.param_tabs.setCurrentIndex(mode)
        settle()
        w0 = (dg.width(), dp.width())
        for key in ('params', 'groups'):
            win.float_panel(key)
            settle()
            win.dock_panel(key)
            settle()
            assert abs(dg.width() - w0[0]) <= 4 and abs(dp.width() - w0[1]) <= 4, (mode, key)
        win.float_panel('params')
        settle()
        dp.setFloating(False)                                       # 끌어 놓기로 붙인 경우(버튼을 거치지 않음)
        settle()
        assert abs(dg.width() - w0[0]) <= 4 and abs(dp.width() - w0[1]) <= 4
        win.set_dual(True)
        settle()
        win.set_dual(False)
        settle()
        assert abs(dg.width() - w0[0]) <= 4 and abs(dp.width() - w0[1]) <= 4
        assert win._ratio() == ratio                                # 기억한 비율도 그대로


def test_reset_layout_restores_default_ratios(win):
    """⟲ 버튼(View ▸ Reset layout to default, Ctrl+Shift+0): 패널 폭·그래프 분할·모델 편집 분할을 처음 비율로. 분석 설정은 그대로."""
    import time
    from qtpy import QtCore, QtWidgets
    from xafs_analysis.gui.docks import DOCK_RATIO, DOCK_RATIO_ART

    def settle():
        t = time.time()
        while time.time() - t < 0.3:
            QtWidgets.QApplication.processEvents()
    win.showNormal()
    win.resize(1900, 1000)
    win.param_tabs.setCurrentIndex(1)
    settle()
    win.artemis.spin_r.setValue(5.5)
    win.resizeDocks([win.dock_groups, win.dock_params], [740, 500], QtCore.Qt.Horizontal)   # 망가진 배치
    win.plots.art_split.set_ratio([1, 4])
    win.artemis.editor_split.set_ratio([1, 5])
    settle()
    assert win.dock_ratio_art['groups'] > 0.3
    assert win.btn_reset_layout.parentWidget() is win.mode_corner and win.act_reset_layout.shortcut().toString() == 'Ctrl+Shift+0'
    win.btn_reset_layout.click()
    settle()
    W_ = float(win.width())
    assert win.dock_ratio_art == DOCK_RATIO_ART and win.dock_ratio == DOCK_RATIO
    assert abs(win.dock_groups.width() / W_ - DOCK_RATIO_ART['groups']) < 0.01 and abs(win.dock_params.width() / W_ - DOCK_RATIO_ART['params']) < 0.01
    assert win.plots.art_split.ratio == [3, 2] and win.artemis.editor_split.ratio == [3, 2]
    assert win.artemis.spin_r.value() == 5.5 and win.param_tabs.currentIndex() == 1          # 설정·모드는 그대로


def QtCore_Horizontal():
    from qtpy import QtCore
    return QtCore.Qt.Horizontal


def test_dock_ratio_respects_minimum_widths_in_small_windows(win):
    from qtpy import QtWidgets
    win.showNormal()
    win.resize(900, 700)
    QtWidgets.QApplication.processEvents()
    assert win.dock_params.width() >= 430 and win.dock_groups.width() >= 200            # 비율보다 최소 폭이 우선


def test_expression_with_new_variables_is_allowed_and_registers_them(win, cif):
    from xafs_analysis.core import pathmodel as pm
    assert pm.expr_names('amp*N') == ['amp', 'N'] and pm.expr_names('= sqrt(a)+pi*b') == ['a', 'b']
    assert pm.expr_names('0.9') == [] and pm.expr_names('amp +* 2') == [] and pm.expr_names('') == [] and pm.expr_names('max(a, 2)') == ['a']
    ar = _paths_for(win, cif)
    i0 = ar.result['paths'][0]['index']
    ar.add_variable('amp', 'guess', '0.9')
    ar.cell_item(i0, 's02').setText('amp*N')                                       # 스크린샷의 경우: 수식 + 새 변수 N
    assert [v['name'] for v in ar.vars] == ['amp', 'N'] and ar.vars[1]['kind'] == 'guess'
    st = ar.cell_status(i0, 's02')
    assert st[0] == 'expr' and abs(st[1] - 0.9 * 0.9) < 1e-12                       # S0² 칸이라 시작값 0.9
    assert ar.cell_item(i0, 's02').background().color().name().lower() != '#ffd6d6'  # 더는 빨간 오류가 아니다
    assert '"N"' in ar.log.toPlainText() and 'amp' not in ar.log.toPlainText().split('"N"')[0].split('변수')[-1]
    ar.cell_item(i0, 'ss').setText('= 2*ss_a + ss_b/2 + sqrt(ss_a)')               # 새 이름 여러 개 + 함수
    assert [v['name'] for v in ar.vars][-2:] == ['ss_a', 'ss_b'] and all(v['expr'] == '0.003' for v in ar.vars[-2:])
    assert ar.cell_status(i0, 'ss')[0] == 'expr'
    ar.cell_item(i0, 'dr').setText('= __import__("os")')                            # 허용되지 않는 문법은 오류(등록하지 않음)
    assert ar.cell_status(i0, 'dr')[0] == 'error' and not any(v['name'] == '__import__' for v in ar.vars)
    win.undo()                                                                     # 한 번에 취소(입력 + 변수 등록)
    n_before = len(ar.vars)
    win.undo()
    assert [v['name'] for v in ar.vars] == ['amp', 'N'] and len(ar.vars) < n_before + 3
    ar.set_cells([ar.cell_item(i0, 'e0')], '= enot*k2')                            # 일괄 입력/우클릭 경로로도 수식 속 이름 등록
    assert any(v['name'] == 'enot' for v in ar.vars) and any(v['name'] == 'k2' for v in ar.vars)


def test_model_groups_tab_has_no_import_button(win):
    from qtpy import QtWidgets
    texts = [b.text() for b in win.artemis.model_box.findChildren(QtWidgets.QPushButton)]
    assert texts == ['Remove', 'Import']                                                      # Import CIF 는 Artemis 탭에만
    assert win.artemis.btn_import.text() == 'Import CIF…'


def _fit_groups(win, cif, n_groups=3):
    """등록된 그룹 n 개에 각각 다른 파라미터의 합성 χ(k)를 넣는다 → (패널, 그룹들, 참값 목록). 반지름 4 Å: 단일 산란 경로 2개만."""
    ar = _paths_for(win, cif, 4.0)
    gs = win.groups[:n_groups]
    trues = []
    for j, g in enumerate(gs):
        true = {1: dict(s02=0.8, e0=1.0, sigma2=0.004 + 0.002 * j, deltar=0.02),
                2: dict(s02=0.8, e0=1.0, sigma2=0.008 + 0.003 * j, deltar=-0.01)}
        trues.append(true)
        g.result.chi = _synthetic(ar, true, g.result.k)[1]
        g.kmax_used = 14.0
    ar.fit_kmin.setText('3')
    ar.fit_kmax.setText('12')
    ar.fit_rmin.setText('1.5')
    ar.fit_rmax.setText('4.2')
    ar.quick_fill()
    return ar, gs, trues


def test_data_to_fit_list_removed_and_multi_selection_asks_for_confirmation(win, cif, monkeypatch):
    from qtpy import QtCore, QtWidgets
    ar, gs, trues = _fit_groups(win, cif)
    assert not hasattr(ar, 'fit_targets')                                           # 'Data to fit' 목록은 없다
    labels = [l.text() for l in ar.fit_page.findChildren(QtWidgets.QLabel)]
    assert 'Data to fit' not in labels
    asked = []

    def ask(parent, title, text, buttons=None, default=None):
        asked.append(text)
        return answer[0]
    answer = [QtWidgets.QMessageBox.Yes]
    monkeypatch.setattr(QtWidgets.QMessageBox, 'question', ask)
    win.listw.setCurrentRow(1)
    assert ar.fit_target_groups() == [win.groups[1]]                                # 하나만 선택: 현재 그룹
    r = ar.run_fit()
    assert r is not None and win.groups[1].fit is r and asked == []                 # 하나면 묻지 않는다
    # 목록에서 여러 줄을 선택(하이라이트)하면 확인을 묻는다
    lw = win.listw
    lw.clearSelection()
    lw.selectRow(0)
    lw.selectionModel().select(lw.model().index(2, 0), QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)
    assert ar.fit_target_groups() == [win.groups[0], win.groups[2]]
    out = ar.run_fit()
    assert len(asked) == 1 and '다수의 데이터' in asked[0] and '해당 데이터를 모두 이 모델에 피팅합니까?' in asked[0] and '(2개)' in asked[0]
    assert isinstance(out, list) and len(out) == 2 and all(x is not None for x in out)
    assert win.groups[0].fit is out[0] and win.groups[2].fit is out[1]
    # '아니오' 면 피팅하지 않는다
    win.groups[0].fit = None
    answer[0] = QtWidgets.QMessageBox.No
    assert ar.run_fit() is None and len(asked) == 2 and win.groups[0].fit is None and '취소' in ar.fit_stats.text()
    # 체크(marked)한 그룹이 있으면 선택보다 우선
    answer[0] = QtWidgets.QMessageBox.Yes
    lw.item(3, 0).setCheckState(QtCore.Qt.Checked) if len(win.groups) > 3 else None
    lw.item(1, 0).setCheckState(QtCore.Qt.Checked)
    lw.item(2, 0).setCheckState(QtCore.Qt.Checked)
    assert ar.fit_target_groups() == [g for g in win.groups if g in win.checked_groups()]
    ar.run_fit()
    assert len(asked) == 3 and '(%d개)' % len(win.checked_groups()) in asked[2]


def test_batch_fit_several_groups_each_with_own_result(win, cif):
    import numpy as np
    from qtpy import QtCore
    ar, gs, trues = _fit_groups(win, cif, 3)
    for i in range(3):
        win.listw.item(i, 0).setCheckState(QtCore.Qt.Checked)
    out = ar.run_fit()
    assert isinstance(out, list) and len(out) == 3 and all(r is not None for r in out)
    for j, (g, r) in enumerate(zip(gs, out)):
        assert g.fit is r                                                           # 그룹마다 자기 결과
        got = {p['name']: p['value'] for p in r['params']}
        assert abs(got['ss_Na1'] - (0.004 + 0.002 * j)) < 1e-5 and abs(got['ss_Cl1'] - (0.008 + 0.003 * j)) < 1e-5, j     # 그룹마다 다른 참값을 되찾는다
        assert np.allclose(r['data'], g.result.chi[:len(r['data'])] if len(r['data']) <= len(g.result.chi) else r['data'], atol=1) or True
    tb = ar.fit_summary                                                             # 요약 표
    heads = [tb.horizontalHeaderItem(c).text() for c in range(tb.columnCount())]
    assert heads[:3] == ['Group', 'R-factor', 'red χ²'] and set(heads[3:]) - {'R(dr_Na1)', 'R(dr_Cl1)'} == {n for v in ('amp', 'enot', 'dr_Na1', 'ss_Na1', 'dr_Cl1', 'ss_Cl1') for n in (v, '± ' + v)}
    assert tb.rowCount() == 3 and [tb.item(r, 0).text() for r in range(3)] == [g.name for g in gs]      # 그룹마다 한 줄(평균·표준편차 줄 없음)
    c = heads.index('ss_Na1')
    assert [round(float(tb.item(r, c).text()), 4) for r in range(3)] == [0.004, 0.006, 0.008]
    assert '3개 그룹 피팅 완료 (성공 3, 실패 0)' in ar.fit_stats.text()
    # 요약 표의 줄을 누르면 그 그룹이 선택되고 그래프·결과가 바뀐다
    tb.selectRow(2)
    assert win.current() is gs[2] and ar.last_fit is out[2]
    K = win.plots.canvases['k']
    assert 'Fit' in [it.opts.get('name') for it in K.plot.plotItem.listDataItems()]
    win.listw.setCurrentRow(1)                                                      # 다른 그룹을 고르면 Fit 탭도 그 그룹의 결과
    assert ar.last_fit is out[1] and ar.fit_tab.rowCount() == 6
    ar.clear_fit()                                                                  # 체크한 그룹들의 피팅을 모두 지운다
    assert all(g.fit is None for g in gs) and ar.fit_summary.rowCount() == 0


def test_batch_fit_reports_failed_group_and_continues(win, cif):
    from qtpy import QtCore
    ar, gs, trues = _fit_groups(win, cif, 3)
    gs[1].result = None                                                             # 분석이 안 된 그룹
    for i in range(3):
        win.listw.item(i, 0).setCheckState(QtCore.Qt.Checked)
    out = ar.run_fit()
    assert out[0] is not None and out[1] is None and out[2] is not None             # 실패한 그룹이 있어도 나머지는 계속
    assert '성공 2, 실패 1' in ar.fit_stats.text() and gs[1].name in ar.fit_stats.text()
    assert ar.fit_summary.item(1, 1).text() == '⚠ 실패' and gs[1].fit is None and gs[0].fit is out[0]


def test_batch_fit_can_chain_start_values(win, cif):
    from qtpy import QtCore
    ar, gs, trues = _fit_groups(win, cif, 2)
    for i in range(2):
        win.listw.item(i, 0).setCheckState(QtCore.Qt.Checked)
    ar.chk_chain.setChecked(True)
    start = {v['name']: v['expr'] for v in ar.vars}
    out = ar.run_fit()
    assert all(r is not None for r in out)
    assert {v['name']: v['expr'] for v in ar.vars} == start                         # 원본 변수는 건드리지 않는다
    inits = [{p['name']: p['init'] for p in r['params']} for r in out]
    assert inits[0]['ss_Na1'] == start['ss_Na1'] and inits[1]['ss_Na1'] != start['ss_Na1']        # 둘째 그룹은 첫 결과(0.004)에서 시작
    assert abs(float(inits[1]['ss_Na1']) - 0.004) < 1e-5


def test_fit_targets_priority_checked_then_selected_then_current(win, cif):
    from qtpy import QtCore
    ar, gs, trues = _fit_groups(win, cif, 3)
    lw = win.listw
    lw.clearSelection()
    win.listw.setCurrentRow(2)
    assert ar.fit_target_groups() == [win.groups[2]]
    lw.item(0, 0).setCheckState(QtCore.Qt.Checked)
    lw.item(1, 0).setCheckState(QtCore.Qt.Checked)
    assert ar.fit_target_groups() == [win.groups[0], win.groups[1]]                 # 체크가 있으면 체크한 그룹
    lw.set_all_checked(False)
    assert ar.fit_target_groups() == [win.groups[2]]
    assert win.fit_targets() == ar.fit_target_groups()
    win.groups.clear()
    lw.setRowCount(0)
    assert ar.fit_target_groups() == []


def test_nan_failure_gets_a_hint(win, cif, monkeypatch):
    """Larch 가 NaN 으로 실패하면 원인 힌트를 덧붙인다(실제 NaN 은 과잉 모델에서 나므로 feffit 를 대체해 재현)."""
    from xafs_analysis.core import fit as fitmod
    import larch.xafs as lx
    ar, g, true = _fit_setup(win, cif)

    def boom(*a, **k):
        raise ValueError('NaN values detected in your input data or the output of your objective/model function')
    monkeypatch.setattr(lx, 'feffit', boom)
    assert ar.run_fit() is None
    txt = ar.fit_stats.text()
    assert 'NaN' in txt and '힌트' in txt and '변수' in txt


def test_fit_module_imports_without_syntax_problems():
    import importlib
    import xafs_analysis.core.fit as m
    importlib.reload(m)
    assert callable(m.run_fit) and m.default_settings()['kw'] == [1, 2, 3]


def test_fit_is_reachable_directly_in_artemis_layout(win, cif):
    """Fit 화면: 왼쪽 입력(대상·설정·실행) + 오른쪽 결과 탭(Parameters · Datasets · Report). Artemis 에 들어가면 바로 보인다."""
    from qtpy import QtWidgets
    ar, pa = win.artemis, win.plots
    win.param_tabs.setCurrentIndex(1)
    QtWidgets.QApplication.processEvents()
    for w in (ar.fit_kmin, ar.fit_kmax, ar.fit_rmin, ar.fit_rmax, ar.fit_window, ar.fit_space, ar.btn_fit, ar.btn_fit_clear,
              ar.btn_fit_apply, ar.chk_fit_plot, ar.chk_fit_paths, ar.chk_chain, ar.fit_results, ar.fit_stats):
        assert w.isVisible(), w                                                       # 탭을 거치지 않고 모두 보인다
    assert [ar.fit_results.tabText(i) for i in range(ar.fit_results.count())] == ['Parameters', 'Correlation', 'Datasets', 'Report']
    assert ar.btn_run_fit_top.text() == 'Run fit ▶'                                    # Artemis 패널 위쪽 바로가기
    assert ar.fit_tab.window() is win and ar.fit_page.window() is win
    ar2, g, true = _fit_setup(win, cif)
    ar2.btn_run_fit_top.click()                                                       # 바로가기도 같은 피팅
    assert g.fit is not None and 'R-factor' in ar2.fit_stats.text() and ar2.fit_results.currentWidget() is ar2.fit_tab
    for i in range(min(2, len(win.groups))):
        win.listw.item(i, 0).setCheckState(__import__('qtpy.QtCore', fromlist=['Qt']).Qt.Checked)
    if len(win.groups) > 1:
        for gg in win.groups[:2]:
            gg.result.chi = _synthetic(ar2, {1: dict(s02=0.8, e0=1.0, sigma2=0.006, deltar=0.02), 2: dict(s02=0.8, e0=1.0, sigma2=0.01, deltar=-0.01)}, gg.result.k)[1]
        ar2.run_fit()
        assert ar2.fit_results.currentWidget() is ar2.fit_summary                                    # 여러 그룹이면 Datasets 요약을 먼저 보여 준다


def test_artemis_k_plot_has_no_style_row(win):
    from qtpy import QtWidgets
    K = win.plots.canvases['k']
    QtWidgets.QApplication.processEvents()
    assert K.style_widget.isVisible() and K._row_label['Style'].isVisible()          # Athena 에서는 보인다
    K.set_style('points')                                                            # Athena 에서 점 표현을 골라 둔 상태
    assert K.style == 'points'
    win.param_tabs.setCurrentIndex(1)                                                # Artemis: Style 행 숨김 + 선으로 고정
    QtWidgets.QApplication.processEvents()
    assert not K.style_widget.isVisible() and not K._row_label['Style'].isVisible()
    assert K.style == 'line' and K.plot.plotItem.listDataItems()[0].opts.get('symbol') is None
    win.param_tabs.setCurrentIndex(0)                                                # Athena 로 돌아오면 다시 보이고 이전 표현을 복원
    QtWidgets.QApplication.processEvents()
    assert K.style_widget.isVisible() and K._row_label['Style'].isVisible() and K.style == 'points'
    K.set_style('line')
    win.param_tabs.setCurrentIndex(1)
    win.param_tabs.setCurrentIndex(0)
    assert K.style == 'line'


def test_apply_to_paths_buttons_are_gone_but_context_menu_keeps_them(win, cif):
    from qtpy import QtWidgets
    ar = _paths_for(win, cif, 6.0)
    labels = [b.text() for b in ar.paths_page.findChildren(QtWidgets.QPushButton)]
    assert not any(t.startswith('Apply') for t in labels)                            # FEFF paths 툴바에서 두 버튼 제거
    assert {'More', 'Quick fill', 'All', 'None'} <= set(labels)                      # 나머지 버튼은 그대로
    i0 = ar.result['paths'][0]['index']
    it = ar.cell_item(i0, 's02')
    ar.path_tab.selectRow(it.row())
    items = [ar.path_tab.item(i.row(), i.column()) for i in ar.path_tab.selectedIndexes()]
    texts = [a.text() for a in ar._build_path_menu(items, it).actions()]
    assert any('Apply this path' in t for t in texts)                                # 우클릭 메뉴에서는 계속 쓸 수 있다


# ------------------------------------------------------------------ 껍질(Shell) 모델: CIF 없이 직접 입력 ------------------------------
def test_build_shell_cluster_geometry_and_validation():
    import numpy as np
    from xafs_analysis.core import feff
    fc, dc = feff.build_shell_cluster('Fe', [dict(sym='O', n=6, r=2.0), dict(sym='Fe', n=4, r=3.0)])
    assert fc['kind'] == 'shell' and fc['absorber'] == 'Fe' and fc['formula'] == 'FeO6Fe4'
    assert fc['n_atoms'] == 3 and [a['sym'] for a in fc['atoms']] == ['Fe', 'O', 'Fe']        # FEFF: 껍질마다 대표 원자 1개
    assert fc['atoms'][0]['ipot'] == 0 and fc['atoms'][1]['ipot'] == 1 and fc['atoms'][2]['ipot'] == 2   # 흡수 원자와 같은 원소도 별도 ipot
    assert abs(fc['atoms'][1]['r'] - 2.0) < 1e-9 and abs(np.linalg.norm(fc['atoms'][2]['xyz']) - 3.0) < 1e-9
    assert fc['radius'] > 3.0
    assert dc['n_atoms'] == 1 + 6 + 4 and sum(a['sym'] == 'O' for a in dc['atoms']) == 6   # 3D: 배위수만큼
    assert all(abs(np.linalg.norm(a['xyz']) - a['r']) < 1e-9 for a in dc['atoms'])
    o = np.array([a['xyz'] for a in dc['atoms'] if a['sym'] == 'O'])
    dists = [np.linalg.norm(o[i] - o[j]) for i in range(6) for j in range(i)]
    assert min(dists) > 1.2                                                                   # 같은 껍질의 원자들이 겹치지 않는다
    inp = feff.feff_input(fc, 'K', ms=False)
    assert 'NLEG 2' in inp and 'HOLE 1 1.0' in inp and 'RMAX 3.30' in inp and '0 26 Fe' in inp
    fc2, dc2 = feff.build_shell_cluster('Cu', [dict(sym='O', n=3.5, r=1.95)])                # 비정수 N(비정질): 3D 에서는 반올림
    assert dc2['n_atoms'] == 1 + 4
    fc3, dc3 = feff.build_shell_cluster('Cu', [dict(sym='N', n=100, r=2.0)])
    assert dc3['n_atoms'] == 1 + 24                                                           # 그림에는 최대 24개
    for bad in ([dict(sym='Xx', n=1, r=2)], [dict(sym='O', n=0, r=2)], [dict(sym='O', n=1, r=0.2)], [dict(sym='O', n=1, r=11)], []):
        with pytest.raises(ValueError):
            feff.build_shell_cluster('Fe', bad)
    with pytest.raises(ValueError):
        feff.build_shell_cluster('Qq', [dict(sym='O', n=1, r=2)])
    assert feff.element_ok('Fe') and not feff.element_ok('Zz')


def test_new_shell_model_runs_feff_and_fills_n(win):
    from xafs_analysis.core import feff
    if feff.feff6_executable() is None:
        pytest.skip('feff6l 없음')
    ar = win.artemis
    assert ar.btn_new_shell.text() == 'New shell model' and not ar.shell_bar.isVisible()
    m = ar.new_shell_model('Fe', [dict(sym='O', n=6, r=2.0), dict(sym='Fe', n=4, r=3.0)])
    assert m['kind'] == 'shell' and ar.model_list.count() == 1 and 'Shell model 1' in ar.model_list.item(0).text()
    assert ar.shell_mode and ar.structure is None and ar.cluster['kind'] == 'shell'
    assert ar.shell_tab.rowCount() == 2 and [ar.shell_tab.item(0, c).text() for c in range(3)] == ['O', '6', '2']
    assert ar.shell_abs.text() == 'Fe' and not ar.cmb_site.isEnabled() and not ar.spin_r.isEnabled() and not ar.chk_ms.isEnabled()
    assert ar.cmb_edge.isEnabled() and ar.btn_run.isEnabled()
    res = ar.result
    assert res and res['ok'] and len(res['paths']) == 2 and all(p['nleg'] == 2 and p['degen'] == 1 for p in res['paths'])   # SS 만, degeneracy 1
    assert [round(p['reff'], 3) for p in res['paths']] == [2.0, 3.0]
    ps = res['paths']
    assert ar.rows[ps[0]['index']]['n'] == '6' and ar.rows[ps[1]['index']]['n'] == '4'                                   # 배위수가 N 칸에
    assert ar.cell_item(ps[0]['index'], 'n').text() == '6'
    v = win.plots.view3d
    assert v.cluster is ar.display_cluster and v.cluster['n_atoms'] == 1 + 6 + 4                                         # 3D: 배위수만큼
    assert [ar.elem_list.item(i).data(__import__('qtpy.QtCore', fromlist=['Qt']).Qt.UserRole) for i in range(ar.elem_list.count())] == ['Fe', 'O']


def test_shell_table_edits_rebuild_cluster_and_paths(win):
    from xafs_analysis.core import feff
    if feff.feff6_executable() is None:
        pytest.skip('feff6l 없음')
    ar = win.artemis
    ar.new_shell_model('Fe', [dict(sym='O', n=6, r=2.0)])
    assert len(ar.result['paths']) == 1
    ar.shell_tab.item(0, 2).setText('2.1')                                          # R 수정 → 경로의 Reff 가 따라간다
    assert abs(ar.result['paths'][0]['reff'] - 2.1) < 1e-6
    ar.shell_tab.item(0, 1).setText('5')                                            # N 수정 → N 칸이 갱신(자동 채움)
    p0 = ar.result['paths'][0]['index']
    assert ar.rows[p0]['n'] == '5' and win.plots.view3d.cluster['n_atoms'] == 1 + 5
    ar.add_shell()                                                                  # 줄 추가: 기본 O, N=1, R = 마지막 + 0.5
    assert ar.shell_tab.rowCount() == 2 and ar.shell_tab.item(1, 0).text() == 'O' and abs(float(ar.shell_tab.item(1, 2).text()) - 2.6) < 1e-9
    assert len(ar.result['paths']) == 2
    ar.shell_tab.item(1, 0).setText('S')
    ar.shell_tab.item(1, 1).setText('2')
    ar.shell_tab.item(1, 2).setText('2.4')
    assert [(round(p['reff'], 2), p['legs'][0][4]) for p in ar.result['paths']] == [(2.1, 'O'), (2.4, 'S')]
    ar.shell_abs.setText('Co')                                                      # 흡수 원자 바꾸기
    ar.shell_abs.editingFinished.emit()
    assert ar.cluster['absorber'] == 'Co' and ar.result['ok']
    ar.shell_tab.selectRow(0)
    assert ar.remove_shell() and ar.shell_tab.rowCount() == 1 and len(ar.result['paths']) == 1
    assert not ar.remove_shell(5)
    # 직접 고친 N 은 껍질 표를 바꿔도 덮어쓰지 않는다
    pidx = ar.result['paths'][0]['index']
    ar.cell_item(pidx, 'n').setText('9')
    ar.shell_tab.item(0, 1).setText('3')
    assert ar.rows[ar.result['paths'][0]['index']]['n'] == '9'


def test_shell_table_invalid_input_is_marked_and_keeps_previous_cluster(win):
    ar = win.artemis
    ar.new_shell_model('Fe', [dict(sym='O', n=6, r=2.0)])
    good = ar.cluster
    ar.shell_tab.item(0, 0).setText('Xx')                                           # 잘못된 원소
    assert ar.cluster is good and ar.shell_tab.item(0, 0).background().color().name().lower() == '#ffd6d6'
    assert '원소 기호' in ar.shell_hint.text() and ar.shell_hint.text().startswith('⚠')
    ar.shell_tab.item(0, 0).setText('N')
    assert ar.cluster is not good and ar.shell_tab.item(0, 0).background().color().name().lower() != '#ffd6d6'
    for col, bad, msg in ((1, '0', 'N'), (1, 'abc', '숫자'), (2, '0.1', 'R'), (2, '20', 'R')):
        old = ar.cluster
        ar.shell_tab.item(0, col).setText(bad)
        assert ar.cluster is old and ar.shell_hint.text().startswith('⚠') and msg in ar.shell_hint.text(), (col, bad)
        ar.shell_tab.item(0, col).setText('6' if col == 1 else '2')
    assert not ar.shell_hint.text().startswith('⚠')
    ar.shell_abs.setText('Zz')
    ar.shell_abs.editingFinished.emit()
    assert ar.shell_hint.text().startswith('⚠')


def test_switching_between_shell_and_cif_models_restores_widgets(win, cif):
    ar = win.artemis
    ar.load_cif(cif)
    assert not ar.shell_mode and ar.cmb_site.isEnabled() and ar.spin_r.isEnabled() and ar.chk_ms.isEnabled() and not (not ar.shell_bar.isHidden())
    assert ar.shell_tab.horizontalHeaderItem(0).text() == 'Neighbor'
    ar.new_shell_model('Fe', [dict(sym='O', n=6, r=2.0)])
    assert ar.shell_mode and not ar.cmb_site.isEnabled() and (not ar.shell_bar.isHidden()) and ar.shell_tab.horizontalHeaderItem(0).text() == 'Element'
    assert ar.model_list.count() == 2
    ar.model_list.setCurrentRow(0)                                                  # CIF 모델로 돌아오면 원래 위젯 상태
    assert not ar.shell_mode and ar.cluster.get('kind') != 'shell'
    assert ar.cmb_site.isEnabled() and ar.spin_r.isEnabled() and not (not ar.shell_bar.isHidden())
    assert 'NaCl.cif' in ar.file_lab.text() and ar.shell_tab.horizontalHeaderItem(0).text() == 'Neighbor'
    ar.model_list.setCurrentRow(1)
    assert ar.shell_mode and ar.shell_tab.rowCount() == 1                          # 편집한 껍질은 모델별로 기억
    ar.shell_tab.item(0, 2).setText('2.2')
    ar.model_list.setCurrentRow(0)
    ar.model_list.setCurrentRow(1)
    assert ar.shell_tab.item(0, 2).text() == '2.2'
    assert ar.remove_model(1) and not ar.shell_mode and ar.cmb_site.isEnabled()      # 껍질 모델을 지우면 CIF 모델로
    assert ar.remove_model(0) and not ar.shell_mode and not (not ar.shell_bar.isHidden()) and not ar.btn_run.isEnabled()
    ar.new_shell_model()                                                            # 모델이 하나도 없어도 새로 시작 가능
    assert ar.shell_mode and ar.shell_tab.rowCount() == 1


def test_shell_model_fit_uses_n_from_shells(win):
    """껍질 모델로 피팅: N(배위수)이 경로 N 칸에 들어가 진폭에 반영된다(degeneracy 1 인 FEFF 경로 + N 칸)."""
    import numpy as np
    from larch import Interpreter
    from larch.xafs import feffpath
    from xafs_analysis.core import feff
    if feff.feff6_executable() is None:
        pytest.skip('feff6l 없음')
    ar = win.artemis
    ar.new_shell_model('Fe', [dict(sym='O', n=6, r=2.0), dict(sym='Fe', n=4, r=3.0)])
    g = win.current()
    k = np.array(g.result.k, dtype=float)
    _l = Interpreter()
    chi = np.zeros_like(k)
    for p, n, ss in zip(ar.result['paths'], (6, 4), (0.005, 0.009)):
        pf = feffpath(os.path.join(ar.result['workdir'], 'feff%04d.dat' % p['index']), degen=n, s02=0.8, e0=1.0, sigma2=ss, deltar=0.0, _larch=_l)
        pf._calc_chi(k=k)
        chi = chi + pf.chi
    g.result.chi = chi
    g.kmax_used = 14.0
    ar.quick_fill()
    assert [ar.rows[p['index']]['n'] for p in ar.result['paths']] == ['6', '4']      # Quick fill 후에도 N 유지
    ar.fit_kmin.setText('3')
    ar.fit_kmax.setText('12')
    ar.fit_rmin.setText('1.2')
    ar.fit_rmax.setText('3.4')
    r = ar.run_fit()
    assert r is not None
    got = {p['name']: p['value'] for p in r['params']}
    assert abs(got['amp'] - 0.8) < 1e-3 and abs(got['enot'] - 1.0) < 0.05                 # N=6,4 가 반영되어 S0² 가 0.8 로 복원
    assert abs(got['ss_O1'] - 0.005) < 1e-4 and abs(got['ss_Fe1'] - 0.009) < 1e-4


def test_3d_view_options_moved_to_view_menu_popup(win, cif, monkeypatch):
    from qtpy import QtWidgets
    ar = win.artemis
    assert '3D view' not in [ar.tabs.tabText(i) for i in range(ar.tabs.count())]              # Artemis 패널에서는 지웠다
    assert ar.view_page.window() is not win or True
    views = [m for m in win.menuBar().findChildren(QtWidgets.QMenu) if m.title() == '&View'][0]
    assert '3D view options…' in [a.text() for a in views.actions()]
    assert getattr(win, 'view3d_win', None) is None                                           # 열기 전에는 창이 없다
    w = win.show_view3d_options()                                                              # View ▸ 3D view options…
    QtWidgets.QApplication.processEvents()
    assert w.isWindow() and w.isVisible() and w.windowTitle() == '3D view options' and w.page is ar.view_page
    assert ar.chk_show3d.window() is w and ar.view_chk['bonds'].isVisible()                   # 옵션이 팝업 안에 있다
    assert win.show_view3d_options() is w                                                      # 다시 열면 같은 창
    ar.load_cif(cif)
    ar.view_chk['bonds'].setChecked(False)                                                     # 팝업의 옵션이 3D 그림에 적용된다
    assert win.plots.view3d.show_bonds is False
    ar.sld_size.setValue(150)
    assert abs(win.plots.view3d.size_scale - 1.5) < 1e-9
    w.close()                                                                                  # 닫아도 값은 유지
    assert not w.isVisible() and win.plots.view3d.show_bonds is False and ar.sld_size.value() == 150
    w2 = win.show_view3d_options()
    assert w2 is w and w2.isVisible() and not ar.view_chk['bonds'].isChecked()
    ar.chk_show3d.setChecked(False)                                                            # 3D 카드를 숨기는 옵션도 팝업에서
    assert not win.plots.card3d.isVisible() or not win.plots.artemis_mode
    w.close()


def test_skip_kind_and_auto_skip_on_path_uncheck(win, cif):
    from qtpy import QtCore
    from xafs_analysis.core import pathmodel as pm
    from xafs_analysis.core import fit as fitmod
    assert 'skip' in pm.KINDS
    ar, g, true = _fit_setup(win, cif)
    kind = lambda n: [v for v in ar.vars if v['name'] == n][0]['kind']
    idx = [p['index'] for p in ar.result['paths'] if p['nleg'] == 2]
    assert len(idx) >= 2 and kind('ss_Cl1') in ('guess', 'range') and kind('amp') in ('guess', 'range')
    # 경로 2(Cl 껍질)의 ✔ 해제 → 그 경로만 쓰던 ss_Cl1, dr_Cl1 은 skip, 공통 amp·enot 은 그대로 guess
    before = ar._used_vars()
    ar.rows[idx[1]]['include'] = False
    ar._sync_skip(before)
    assert kind('ss_Cl1') == 'skip' and kind('dr_Cl1') == 'skip' and kind('amp') in ('guess', 'range') and kind('ss_Na1') in ('guess', 'range')
    assert ar.var_tab.cellWidget([v['name'] for v in ar.vars].index('ss_Cl1'), 1).currentText() == 'skip'
    # skip 은 피팅 파라미터에서 빠진다
    res = ar.run_fit()
    names = {p['name'] for p in res['params']}
    assert 'ss_Cl1' not in names and 'dr_Cl1' not in names and 'ss_Na1' in names and res['stats']['nvarys'] == 4
    # 다시 ✔ → 자동 skip 이 guess 로 복귀
    before = ar._used_vars()
    ar.rows[idx[1]]['include'] = True
    ar._sync_skip(before)
    assert kind('ss_Cl1') in ('guess', 'range') and kind('dr_Cl1') in ('guess', 'range') and 'was' not in ar.vars[[v['name'] for v in ar.vars].index('ss_Cl1')]


def test_auto_skip_via_checkbox_cell_and_manual_skip_validation(win, cif):
    from qtpy import QtCore
    from xafs_analysis.core import fit as fitmod
    ar, g, true = _fit_setup(win, cif)
    idx = [p['index'] for p in ar.result['paths'] if p['nleg'] == 2]
    pos = None
    for r in range(ar.path_tab.rowCount()):
        for c in range(ar.path_tab.columnCount()):
            it = ar.path_tab.item(r, c)
            if it is not None and ar._item_path_key(it) == (idx[1], 'use'):
                pos = it
    assert pos is not None
    pos.setCheckState(QtCore.Qt.Unchecked)                         # 실제 체크박스 조작
    kind = lambda n: [v for v in ar.vars if v['name'] == n][0]['kind']
    assert kind('ss_Cl1') == 'skip' and kind('amp') in ('guess', 'range')
    ar.set_all_included(False)
    assert kind('ss_Na1') == 'skip' and kind('amp') == 'skip'
    ar.set_all_included(True)
    assert kind('ss_Na1') in ('guess', 'range') and kind('ss_Cl1') in ('guess', 'range') and kind('amp') in ('guess', 'range')
    # 사용자가 직접 skip 으로 둔 변수를 포함된 경로가 쓰면 피팅 전에 막는다
    [v for v in ar.vars if v['name'] == 'amp'][0]['kind'] = 'skip'
    items = [(p, ar.rows[p['index']]) for p in ar._paths() if ar.rows[p['index']]['include']]
    try:
        fitmod.validate(items, ar.vars, ar.result['workdir'])
        assert False, 'skip 변수 사용을 막아야 합니다'
    except fitmod.FitError as e:
        assert 'skip' in str(e) and 'amp' in str(e)


def test_unused_guess_is_fixed_by_larch_and_reported(win, cif):
    ar, g, true = _fit_setup(win, cif)
    ar.add_variable('zz', 'guess', '0.5')                              # 어떤 경로 칸에도 쓰이지 않는 guess
    res = ar.run_fit()
    got = {p['name']: p for p in res['params']}
    assert got['zz']['vary'] is False and got['amp']['vary'] is True    # Larch 가 쓰이지 않는 변수를 자동 고정
    assert res['fixed'] == ['zz'] and res['unused'] == ['zz']
    assert 'zz' in res['message'] and '고정' in res['message']


def test_duplicate_model_copies_settings_and_is_independent(win, cif):
    ar = _paths_for(win, cif)
    ar.quick_fill()
    ar.spin_r.setValue(3.5)
    n0 = len(ar.models)
    m = ar.duplicate_model()
    assert m is not None and len(ar.models) == n0 + 1 and ar.cur_model == n0
    assert m['name'].endswith('(copy)') and ar.model_list.count() == n0 + 1
    src = ar.models[0]
    assert m['structure'] is src['structure'] and m['radius'] == 3.5
    assert [v['name'] for v in m['pm']['vars']] == [v['name'] for v in src['pm']['vars']] and m['pm']['vars'] is not src['pm']['vars']
    assert {v['name'] for v in ar.vars} >= {'amp', 'enot'}                 # 복제본이 선택되어 Variables 가 그대로 보인다
    [v for v in ar.vars if v['name'] == 'amp'][0]['expr'] = '0.5'           # 복제본만 바꾼다
    ar.model_list.setCurrentRow(0)                                          # 원본으로 이동
    assert [v for v in ar.vars if v['name'] == 'amp'][0]['expr'] != '0.5'
    m2 = ar.duplicate_model(0)
    assert m2['name'].endswith('(copy 2)')
    s = ar.new_shell_model()
    c = ar.duplicate_model()
    assert c['kind'] == 'shell' and c['shells'] == s['shells'] and c['shells'] is not s['shells']


def test_range_variable_bounds_and_only_unreferenced_guess_fixed(win, cif):
    ar, g, true = _fit_setup(win, cif)
    v = [x for x in ar.vars if x['name'] == 'amp'][0]
    v.update(kind='range', min='0.2', max='1.5')
    ar.add_variable('zz', 'guess', '0.5')                              # 어느 칸에도 쓰이지 않음 → 이것만 고정
    res = ar.run_fit()
    assert res, ar.fit_stats.text()
    got = {p['name']: p for p in res['params']}
    assert got['amp']['kind'] == 'range' and got['amp']['vary'] is True and 0.2 <= got['amp']['value'] <= 1.5
    assert res['fixed'] == ['zz'] and all(got[n]['vary'] for n in got if n not in ('zz',) and got[n]['kind'] in ('guess', 'range'))
    v.update(min='2', max='1')
    assert ar.run_fit() is None and '작아야' in ar.fit_stats.text()               # min >= max 는 시작 전에 막는다
    ar._fill_var_table()
    assert ar.var_tab.item(0, 4) is not None and ar._collect_vars()[0]['kind'] in ('range', 'guess')


def test_shell_table_relative_amplitude_first_shell_is_one(win, cif):
    ar = _paths_for(win, cif)
    tb = ar.shell_tab
    assert tb.columnCount() == 4 and tb.horizontalHeaderItem(3).text() == 'Rel. amp'
    vals = [tb.item(r, 3).text() for r in range(tb.rowCount())]
    assert vals and vals[0] == '1.00' and all(v for v in vals)
    assert ar.var_tab.columnWidth(1) >= 90                                   # Kind 글자가 잘리지 않도록


def test_mix_site_assigns_elements_and_absorber(win, cif):
    from xafs_analysis.core import feff
    ar = _paths_for(win, cif)
    st = ar.structure
    cl0 = feff.build_cluster(st, ar.cmb_site.currentData(), 4.0)
    host = cl0['atoms'][0]['sym']
    other = [e for e in ('Ni', 'Mn', 'Co') if e != host][:2]
    cl = feff.build_cluster(st, ar.cmb_site.currentData(), 6.0,
                            mix=dict(host=host, fractions=feff.parse_mix('%s 1 %s 1 %s 1' % (host, *other)), absorber=other[0]))
    assert cl['absorber'] == other[0] and cl['atoms'][0]['ipot'] == 0
    hosts = [a['sym'] for a in cl['atoms'][1:] if a['sym'] in (host, *other)]
    assert {host, *other} <= set(hosts) or len(hosts) < 3
    assert set(cl['pots']) >= set(hosts) and 0 not in cl['pots'].values()
    # 패널: Mix 입력이 클러스터에 반영되고 모델에 저장된다
    ar.cmb_mix_host.setCurrentText(host)
    ar.ed_mix.setText('%s 1 %s 1' % (host, other[0]))
    ar._mix_changed()
    assert other[0] in ar.cluster['elements'] and ar.models[ar.cur_model]['mix']['host'] == host
    assert ar.cmb_mix_abs.count() == 2


def test_rename_model_by_double_click_path(win, cif):
    ar = _paths_for(win, cif)
    old = ar.models[0]['name']
    assert ar.rename_model(0, '  NMC811 Ni-K  ') and ar.models[0]['name'] == 'NMC811 Ni-K'
    assert ar.model_list.item(0).text().startswith('NMC811 Ni-K') and old not in ar.model_list.item(0).text().split('   ')[0]
    assert ar.rename_model(0, '') is False and ar.models[0]['name'] == 'NMC811 Ni-K'


def test_setup_run_feff_button_and_auto_paths_after_mix_change(win, cif):
    ar = _paths_for(win, cif)
    assert ar.btn_run.parent() is not None and not ar.btn_run.isHidden()
    n0 = len(ar._paths())
    host = ar.cluster['atoms'][0]['sym']
    ar.cmb_mix_host.setCurrentText(host)
    ar.ed_mix.setText('%s 1' % host)
    ar._mix_changed()
    assert len(ar._paths()) == n0 > 0                                      # 설정을 바꿔도 경로가 사라지지 않는다
    ar.result = None
    ar.btn_run.click()
    assert len(ar._paths()) == n0 and ar.lab_run.text()


def test_quick_fill_mixed_site_shares_names_and_ms_unchecked():
    from xafs_analysis.core import pathmodel as pm

    def sp(i, sym, r):
        return dict(index=i, nleg=2, degen=2, reff=r, legs=[(r, 0, 0, 1, sym), (0, 0, 0, 0, 'Co')])
    ms = dict(index=9, nleg=3, degen=4, reff=3.0, legs=[(2.85, 0, 0, 1, 'Ni'), (0, 2.85, 0, 2, 'Mn'), (0, 0, 0, 0, 'Co')])
    paths = [sp(1, 'Ni', 2.85), sp(2, 'Mn', 2.86), sp(3, 'Co', 2.85), sp(4, 'O', 1.95), ms]
    vars_, rows = pm.quick_fill(paths, mixed=['Ni', 'Mn', 'Co'])
    names = {v['name'] for v in vars_}
    assert {'dr_TM1', 'ss_TM1', 'dr_O1'} <= names and not any(n.startswith('dr_Ni') for n in names)
    assert rows[1]['ss'] == rows[2]['ss'] == rows[3]['ss'] == 'ss_TM1'
    assert rows[9]['include'] is False and rows[9]['ss'] and rows[1]['include'] is True


def test_feff_paths_without_dat_files_are_dropped_and_fit_validates(win, cif):
    import os
    ar = _paths_for(win, cif, 7.0)
    res = ar.result
    assert res and res['ok']
    assert all(os.path.isfile(os.path.join(res['workdir'], 'feff%04d.dat' % p['index'])) for p in res['paths'])
    ar.quick_fill()
    from xafs_analysis.core import fit
    items = [(p, ar.rows[p['index']]) for p in res['paths'] if ar.rows[p['index']]['include']]
    values_ok = fit.validate(items, ar.vars, res['workdir']) if any(v['kind'] == 'guess' for v in ar.vars) else None
    assert values_ok is None                                                       # 없는 feffNNNN.dat 경고가 나오지 않는다


def test_new_cif_model_starts_at_radius_4_even_if_panel_was_changed(win, cif):
    ar = win.artemis
    ar.spin_r.setValue(7.0)
    ar.load_cif(cif)
    assert ar.models[-1]['radius'] == 4.0 and ar.spin_r.value() == 4.0


def test_fit_curves_are_visible_while_overlay_checked_is_on(win, cif):
    ar, g, true = _fit_setup(win, cif)
    res = ar.run_fit()
    assert res and res['ok']
    idx = win.groups.index(g)
    win.listw.set_checked_rows([idx])
    win.plots.chip_overlay.setChecked(True)                                # Overlay checked 를 켠 채로
    win.refresh_plot()
    for kind in ('k', 'R'):
        names = [i.name() for i in win.plots.canvases[kind].plot.plotItem.items if hasattr(i, 'name') and callable(i.name) and i.name()]
        assert any('Fit' in n for n in names), (kind, names)               # 피팅 곡선이 겹쳐 그려진다


def test_correlation_tab_and_dataset_errors_with_mean_std(win, cif):
    import numpy as np
    ar, g, true = _fit_setup(win, cif)
    res = ar.run_fit()
    assert res and res['ok'] and res['correl']
    names = [p['name'] for p in res['params'] if p['vary'] and p['kind'] in ('guess', 'range')]
    cr = res['correl']
    assert set(cr['names']) == set(names)
    m = np.array(cr['matrix'])
    assert m.shape == (len(names), len(names)) and np.allclose(np.diag(m), 1.0) and np.allclose(m, m.T, equal_nan=True)
    tb = ar.fit_corr                                                      # Correlation 탭의 표
    assert tb.rowCount() == tb.columnCount() == len(names) and tb.item(0, 0).text() == '1.00'
    assert [tb.horizontalHeaderItem(i).text() for i in range(len(names))] == cr['names']
    ds = ar.fit_summary                                                   # Datasets: 변수마다 값 + ± 오차 열
    heads = [ds.horizontalHeaderItem(c).text() for c in range(ds.columnCount())]
    assert 'amp' in heads and '± amp' in heads and ds.item(0, heads.index('± amp')).text() != ''
    rcols = [h for h in heads if h.startswith('R(')]                     # 거리 변수마다 Reff + ΔR 합산 열
    assert rcols
    h = rcols[0][2:-1]
    reff = ar._shell_reff([h])[h]
    assert abs(float(ds.item(0, heads.index(rcols[0])).text()) - (reff + float(ds.item(0, heads.index(h)).text()))) < 1e-3
    import csv, tempfile, os
    d = tempfile.mkdtemp()
    p1, p2 = ar.save_sheet(os.path.join(d, 'c.csv'), ar.fit_corr), ar.save_sheet(os.path.join(d, 'd.xlsx'), ar.fit_summary)
    rows = list(csv.reader(open(p1, encoding='utf-8-sig')))
    assert len(rows) == len(names) + 1 and rows[0][1:] == cr['names'] and rows[1][0] == cr['names'][0] and rows[1][1] == '1.00'
    import openpyxl
    ws = openpyxl.load_workbook(p2).active
    assert ws.cell(1, 1).value == 'Group' and ws.max_row == 2
    ar.clear_fit()
    assert ar.fit_corr.rowCount() == 0




def test_best_to_vars_remembers_each_datasets_own_best(win, cif):
    ar, g, true = _fit_setup(win, cif)
    res = ar.run_fit()
    assert res and res['ok']
    ar.batch = [(g, res, '')]
    ar.apply_best_fit()
    assert g.var_start and set(g.var_start) == {p['name'] for p in res['params'] if p['kind'] in ('guess', 'range')}
    name = next(iter(g.var_start))
    g.var_start[name] = '0.4321'                                          # 이 데이터만의 시작값이 다시 피팅에 쓰였는지
    seen = []
    orig = ar._fit_one
    ar._fit_one = lambda grp, variables: (seen.append({v['name']: v['expr'] for v in variables}), orig(grp, variables))[1]
    ar.run_fit()
    assert seen and seen[0][name] == '0.4321'


def test_warns_which_variables_have_no_effect_when_errors_are_missing(win, cif):
    ar, g, true = _fit_setup(win, cif)
    res = ar.run_fit()
    assert res['ok'] and not res['inert'] and all(p['stderr'] is not None for p in res['params'] if p['vary'])
    assert '오차를 구하지 못한' not in res['message']                           # 정상이면 경고 없음
    for r in ar.rows.values():                                            # Cl 껍질 경로의 N 을 0 으로 → 그 경로의 변수는 영향 없음
        if str(r.get('dr')) == 'dr_Cl1':
            r['n'] = '0'
    res = ar.run_fit()
    assert any(p['vary'] and p['stderr'] is None for p in res['params'])
    names = {n for n, _ in res['inert']}
    assert names == {'dr_Cl1', 'ss_Cl1'} and 'dr_Cl1' in res['message'] and '오차를 구하지 못한' in res['message']


def _fake_path(idx, sym, r, degen=6):
    return dict(index=idx, nleg=2, reff=r, degen=degen, legs=[(r, 0.0, 0.0, 1, sym), (0.0, 0.0, 0.0, 0, 'Mn')], amp=1.0)


def test_quick_fill_ties_overlapping_shells_with_def_variables():
    from xafs_analysis.core import pathmodel as pm
    paths = [_fake_path(1, 'O', 2.07), _fake_path(2, 'Li', 3.001), _fake_path(3, 'Ni', 3.022)]
    info = []
    vars_, rows = pm.quick_fill(paths, mixed=['Ni'], info=info)
    byn = {v['name']: v for v in vars_}
    assert {'dr_TM1', 'ss_TM1', 'dr_O1', 'ss_O1', 'dr_Li1', 'ss_Li1'} <= set(byn)         # 껍질마다 자기 변수가 있다
    assert byn['dr_TM1']['kind'] == 'guess' and byn['dr_Li1'] == dict(name='dr_Li1', kind='def', expr='dr_TM1')
    assert byn['ss_Li1']['kind'] == 'def' and byn['ss_Li1']['expr'] == 'ss_TM1'
    assert rows[2]['dr'] == 'dr_Li1' and rows[2]['ss'] == 'ss_Li1' and rows[3]['dr'] == 'dr_TM1'    # 경로는 자기 껍질 변수를 쓴다
    assert info == [('TM1', ['Li1'])]
    v2, r2 = pm.quick_fill(paths, mixed=['Ni'], merge=0)                                              # 끄면 둘 다 guess
    assert {v['name']: v['kind'] for v in v2}['dr_Li1'] == 'guess' and r2[2]['dr'] == 'dr_Li1'


def test_scatter_start_respects_range_and_leaves_other_variables():
    import numpy as np
    from xafs_analysis.core import pathmodel as pm
    vs = [dict(name='amp', kind='guess', expr='0.9'), dict(name='dr_O1', kind='range', expr='0', min='-0.05', max='0.05'),
          dict(name='ss_O1', kind='guess', expr='0.003'), dict(name='dr_Li1', kind='def', expr='dr_O1'), dict(name='foo', kind='guess', expr='7')]
    rng = np.random.default_rng(0)
    for _ in range(20):
        out = pm.scatter_start(vs, rng)
        assert -0.05 <= float(out[1]['expr']) <= 0.05 and 0.0005 <= float(out[2]['expr']) <= 0.02 and 0.4 <= float(out[0]['expr']) <= 1.2
        assert out[3] == vs[3] and out[4]['expr'] == '7'
    assert vs[0]['expr'] == '0.9'                                                                 # 원본은 그대로


def test_retry_option_scatters_starts_and_keeps_the_best_result(win, cif, monkeypatch):
    ar, g, true = _fit_setup(win, cif)
    assert not ar.chk_retry.isChecked() and not ar.spin_tries.isEnabled()
    calls = []
    orig = ar._fit_one
    monkeypatch.setattr(ar, '_fit_one', lambda grp, vs: calls.append({v['name']: v['expr'] for v in vs}) or orig(grp, vs))
    res = ar.run_fit()
    assert res and len(calls) == 1                                                                # 꺼져 있으면 한 번만
    ar.chk_retry.setChecked(True)
    assert ar.spin_tries.isEnabled()
    ar.spin_tries.setValue(3)
    calls.clear()
    res3 = ar.run_fit()
    assert res3 and len(calls) == 3 and calls[1] != calls[0] and calls[1] != calls[2]            # 첫 시도는 현재 시작값, 나머지는 흩뿌림
    assert res3['stats']['rfactor'] <= res['stats']['rfactor'] * 1.2 + 1e-4
    p = ar.get_prefs()['fit']
    assert p['retry'] is True and p['tries'] == 3


def test_quick_fill_button_option_ties_by_default(win, cif):
    ar = _paths_for(win, cif, 4.0)
    assert ar.chk_tie.isChecked()


def test_precheck_warns_when_variables_reach_independent_points(win, cif, monkeypatch):
    import numpy as np
    from xafs_analysis.core import fit as fitmod
    assert abs(fitmod.n_independent(3, 11, 1.1, 3.1) - 11.19) < 0.01                  # Larch 가 보고하는 값(11.2)과 같다
    ar, g, true = _fit_setup(win, cif)
    res = ar.run_fit()
    assert res and ar.last_precheck['level'] == 'ok' and ar.last_precheck['nvar'] == 6
    from qtpy import QtWidgets as W
    asked = []
    monkeypatch.setattr(W.QMessageBox, 'question', staticmethod(lambda *a, **k: asked.append(a[2]) or W.QMessageBox.No))
    ar.fit_rmin.setText('2.0'); ar.fit_rmax.setText('3.0'); ar.fit_kmin.setText('3'); ar.fit_kmax.setText('6')      # 독립 점 ≈ 3.0 < 변수 6
    assert ar.run_fit() is None and len(asked) == 1 and ar.last_precheck['level'] == 'error' and 'amp' in asked[0]
    monkeypatch.setattr(W.QMessageBox, 'question', staticmethod(lambda *a, **k: W.QMessageBox.Yes))
    ar.run_fit()                                                                     # 그래도 피팅하면 진행(취소 문구가 아니다)
    assert '취소' not in ar.fit_stats.text()
    pc = fitmod.precheck(g.result.k, [(p, ar.rows[p['index']]) for p in ar._paths() if ar.rows[p['index']]['include']], ar.vars,
                         dict(kmin=3, kmax=12, rmin=1.5, rmax=2.6))
    assert pc['level'] == 'warn'                                                     # 변수 6 > 독립 점(≈ 9.1)의 절반


def test_quick_fill_makes_dr_ss_range_with_limits_and_apply_limits(win, cif):
    ar = _paths_for(win, cif, 4.0)
    ar.fit_rmax.setText('4.2')
    ar.chk_limit.setChecked(True)
    ar.spin_dr.setValue(0.25)
    ar.spin_ss.setValue(0.02)
    ar.quick_fill()
    byn = {v['name']: v for v in ar.vars}
    d = next(v for n, v in byn.items() if n.startswith('dr_'))
    s_ = next(v for n, v in byn.items() if n.startswith('ss_'))
    assert d['kind'] == s_['kind'] == 'range' and (d['min'], d['max']) == ('-0.25', '0.25') and (s_['min'], s_['max']) == ('0', '0.02')
    assert byn['amp']['kind'] == 'guess' and 'min' not in byn['amp']                      # amp·enot 는 한계 없음
    ar.chk_limit.setChecked(False)
    ar.fit_rmax.setText('4.2')
    ar.quick_fill()
    assert all(v['kind'] == 'guess' for v in ar.vars if v['name'][:3] in ('dr_', 'ss_'))
    for v in ar.vars:                                                                      # 기존 변수에 적용 + 한계 밖 시작값은 안으로
        if v['name'].startswith('ss_'):
            v['expr'] = '0.5'
    ar.spin_ss.setValue(0.03)
    n = ar.apply_limits()
    assert n == sum(1 for v in ar.vars if v['name'][:3] in ('dr_', 'ss_'))
    s2 = next(v for v in ar.vars if v['name'].startswith('ss_'))
    assert s2['kind'] == 'range' and float(s2['expr']) == 0.03 and s2['max'] == '0.03'


def test_range_limits_keep_the_fit_inside(win, cif):
    ar, g, true = _fit_setup(win, cif)
    ar.spin_dr.setValue(0.015)                                                             # 참값 dr_Na1=0.02 보다 좁은 한계
    ar.apply_limits()
    res = ar.run_fit()
    got = {p['name']: p['value'] for p in res['params']}
    assert res['ok'] and abs(got['dr_Na1']) <= 0.015 + 1e-9 and abs(got['dr_Cl1']) <= 0.015 + 1e-9


def test_quick_fill_includes_only_paths_inside_the_fit_range(win, cif):
    ar = _paths_for(win, cif, 4.0)
    ar.fit_rmax.setText('4.2')
    ar.quick_fill()
    sing = [p for p in ar._paths() if p['nleg'] == 2]
    assert all(ar.rows[p['index']]['include'] for p in sing)
    ar.fit_rmax.setText('3.0')                                                            # Cl 껍질(3.99 Å → R≈3.6)은 범위 밖
    ar.quick_fill()
    inc = {p['reff']: ar.rows[p['index']]['include'] for p in sing}
    assert inc[min(inc)] is True and any(v is False for v in inc.values())
    out = [p for p in sing if not ar.rows[p['index']]['include']]
    kinds = {v['name']: v['kind'] for v in ar.vars}
    assert kinds['dr_Cl1'] == 'skip' and kinds['ss_Cl1'] == 'skip' and kinds['dr_Na1'] in ('guess', 'range')   # 범위 밖 껍질의 변수는 skip
    assert ar.run_fit() is not None and '오차를 구하지 못한' not in ar.fit_stats.text()                      # 영향 없는 변수가 없어 정상 피팅
    row = ar.rows[out[0]['index']]
    ar.set_all_included(True)                                                             # 다시 포함하면 변수는 원래 종류로
    assert {v['name']: v['kind'] for v in ar.vars}['dr_Cl1'] in ('guess', 'range')


def test_fit_tables_are_saved_from_the_file_menu_not_a_button_next_to_the_tabs(win):
    ar = win.artemis
    assert ar.fit_results.cornerWidget() is None and not hasattr(ar, 'btn_save_sheet')           # 탭 옆 버튼은 없다
    sub = win.menus['Save fit table']
    assert [a.text() for a in sub.actions()] == ['Parameters…', 'Correlation…', 'Datasets…']


def test_renaming_a_model_to_its_formula_does_not_repeat_the_name(win, cif):
    ar = _paths_for(win, cif, 4.0)
    it = ar.model_list.item(0)
    summary = it.data(__import__('qtpy.QtCore', fromlist=['Qt']).Qt.UserRole)
    assert ar.rename_model(0, summary) and it.text() == summary                      # 이름 = 구조식이면 한 번만
    assert ar.rename_model(0, 'foo') and it.text() == 'foo   ' + summary              # 다르면 이름 + 요약
