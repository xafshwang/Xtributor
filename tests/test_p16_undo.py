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
    w.add_files(FILES[:4])
    w.undo_stack.clear()                                         # 불러오기 자체는 테스트 대상이 아니다
    w._update_undo_actions()
    return w


def edit(win, key, text):
    win.settings.f[key].setText(text)
    win.settings.f[key].editingFinished.emit()


def test_ctrl_z_shortcut_and_edit_menu(win):
    from qtpy import QtGui
    assert win.act_undo.shortcut().toString() == 'Ctrl+Z'
    assert {s.toString() for s in win.act_redo.shortcuts()} == {'Ctrl+Y', 'Ctrl+Shift+Z'}
    titles = [a.text() for a in win.menuBar().actions()]
    assert '&Edit' in titles
    assert not win.act_undo.isEnabled() and not win.act_redo.isEnabled() and win.act_undo.text() == 'Undo'
    assert win.undo() is None and win.redo() is None             # 비어 있어도 오류 없이
    for d in (win.dock_groups, win.dock_params):                 # 떼어 낸 도크에서도 단축키가 동작
        assert win.act_undo in d.actions() and win.act_redo in d.actions()


def test_parameter_edit_undo_redo(win):
    g = win.current()
    r0 = g.params.rbkg
    edit(win, 'rbkg', '1.7')
    assert g.params.rbkg == 1.7 and win.act_undo.isEnabled() and 'rbkg' in win.act_undo.text()
    edit(win, 'kmin', '2.5')
    assert g.params.kmin == 2.5
    assert win.undo() and g.params.kmin == 3.0 and g.params.rbkg == 1.7 and win.settings.f['kmin'].text() == '3'
    assert win.act_redo.isEnabled()
    assert win.undo() and g.params.rbkg == r0 and abs(g.result.rbkg - r0) < 1e-9 if hasattr(g.result, 'rbkg') else g.params.rbkg == r0
    assert win.settings.f['rbkg'].text() == win.settings._fmt(r0)                  # 화면 입력칸도 되돌아간다
    assert not win.act_undo.isEnabled()
    assert win.redo() and g.params.rbkg == 1.7
    assert win.redo() and g.params.kmin == 2.5 and not win.act_redo.isEnabled()
    win.undo()
    edit(win, 'dk', '2')                                                           # 새 동작을 하면 다시 실행 목록은 비워진다
    assert not win.act_redo.isEnabled()


def test_undo_restores_analysis_result(win):
    g = win.current()
    chi0 = np.array(g.result.chi)
    edit(win, 'kmax', '10')
    assert not np.allclose(len(g.result.chi), 0) and g.params.kmax == 10.0
    win.undo()
    assert np.allclose(g.result.chi, chi0)                                         # 분석 결과도 원래대로


def test_e0_pick_and_energy_shift_undo(win):
    g = win.current()
    e0 = g.result.e0
    win.apply_picked({'e0': e0 + 3.0})
    assert g.params.e0 is not None
    win.undo()
    assert g.params.e0 is None and abs(g.result.e0 - e0) < 1e-6
    edit(win, 'eshift', '2')
    assert g.eshift == 2.0
    win.undo()
    assert g.eshift == 0.0 and win.settings.f['eshift'].text() == '0'


def test_glitch_mark_remove_restore_undo(win):
    E = win.plots.canvases['E']
    g = win.current()
    n0 = len(g.energy)
    i = n0 // 2
    e_i = float(g.energy[i])
    x = e_i + g.eshift - g.result.e0
    y = float(np.interp(e_i + g.eshift, g.result.energy, g.result.mu))
    E.toggle_nearest(x, y, tol=1e-3)                                               # 점 표시
    assert g.marked_e == [e_i] and 'Mark glitch point' in win.act_undo.text()
    win.undo()
    assert g.marked_e == []
    win.redo()
    assert g.marked_e == [e_i]
    win.glitch_action('remove')
    assert len(g.energy) == n0 - 1 and g.removed_e == [e_i]
    win.undo()                                                                     # 제거 취소 → 점과 표시가 되돌아온다
    assert len(g.energy) == n0 and e_i in set(g.energy) and g.marked_e == [e_i] and g.removed_e == []
    assert g.result is not None and len(g.result.energy) == n0
    win.redo()
    assert len(g.energy) == n0 - 1 and g.marked_e == []
    win.glitch_action('restore')
    assert len(g.energy) == n0
    win.undo()
    assert len(g.energy) == n0 - 1 and g.removed_e == [e_i]


def test_rename_undo(win):
    old = win.groups[2].name
    win.listw.item(2, 0).setText('renamed once')
    assert win.groups[2].name == 'renamed once'
    win.undo()
    assert win.groups[2].name == old and win.listw.item(2, 0).text() == old
    win.redo()
    assert win.groups[2].name == 'renamed once' and win.listw.item(2, 0).text() == 'renamed once'


def test_remove_group_undo_keeps_position_and_selection(win):
    gs = list(win.groups)
    win.listw.setCurrentRow(1)
    win.remove_current()
    assert win.groups == [gs[0], gs[2], gs[3]]
    win.undo()
    assert win.groups == gs and win.listw.count() == 4 and win.current() is gs[1]    # 같은 자리에 되돌아온다
    assert [win.listw.item(r, 0).text() for r in range(4)] == [g.name for g in gs]
    win.redo()
    assert win.groups == [gs[0], gs[2], gs[3]]
    win.undo()
    win.listw.set_all_checked(False)
    win.listw.item(0, 0).setCheckState(__import__('qtpy.QtCore', fromlist=['Qt']).Qt.Checked)
    win.listw.item(2, 0).setCheckState(__import__('qtpy.QtCore', fromlist=['Qt']).Qt.Checked)
    win.remove_checked()
    assert win.groups == [gs[1], gs[3]]
    win.undo()
    assert win.groups == gs
    assert win.listw.checked_rows() == [0, 2]                                        # 체크 표시도 복원


def test_merge_and_add_files_undo(win):
    n = len(win.groups)
    win.listw.set_all_checked(False)
    for r in (0, 1, 2):                                          # 같은 원소(Ga)의 세 그룹만 병합할 수 있다
        win.listw.item(r, 0).setCheckState(__import__('qtpy.QtCore', fromlist=['Qt']).Qt.Checked)
    m = win.merge_selected('mu')
    assert m is not None and len(win.groups) == n + 1
    win.undo()
    assert len(win.groups) == n and m not in win.groups
    win.redo()
    assert len(win.groups) == n + 1 and win.groups[-1] is m
    win.undo()
    win.add_files(FILES[4:5] if len(FILES) > 4 else FILES[:1])                      # 파일 열기도 한 번에 취소
    assert len(win.groups) == n + 1
    win.undo()
    assert len(win.groups) == n and win.listw.count() == n


def test_apply_to_all_and_set_marked_undo(win):
    src = win.groups[0]
    win.listw.setCurrentRow(0)
    src.params.rbkg = 1.4
    old = [g.params.rbkg for g in win.groups]
    win.apply_to_all()
    assert all(g.params.rbkg == 1.4 for g in win.groups)
    win.undo()
    assert [g.params.rbkg for g in win.groups] == old
    win.listw.set_all_checked(False)
    win.listw.item(2, 0).setCheckState(__import__('qtpy.QtCore', fromlist=['Qt']).Qt.Checked)
    win.set_marked_to_current()
    assert win.groups[2].params.rbkg == 1.4 and win.groups[1].params.rbkg == old[1]
    win.undo()
    assert win.groups[2].params.rbkg == old[2]


def test_reset_and_freeze_undo(win):
    g = win.current()
    edit(win, 'rbkg', '1.9')
    win.reset_current()
    assert g.params.rbkg != 1.9
    win.undo()
    assert g.params.rbkg == 1.9
    win.settings.f['freeze'].setChecked(True)
    assert g.frozen
    win.undo()
    assert not g.frozen and win.settings.f['rbkg'].isEnabled()


def test_undo_limit_and_no_op_not_recorded(win):
    from xafs_analysis.gui.undo import UndoStack
    st = UndoStack(limit=3)
    seen = []
    for k in range(5):
        st.push('a%d' % k, lambda k=k: seen.append(('u', k)), lambda k=k: seen.append(('r', k)))
    assert st.undo_text() == 'a4'
    for _ in range(5):
        st.undo()
    assert [k for _, k in seen] == [4, 3, 2]                                       # 한도(3)를 넘은 오래된 것은 버려진다
    n = len(win.undo_stack._undo)
    edit(win, 'rbkg', win.settings.f['rbkg'].text())                               # 같은 값을 다시 입력해도 기록하지 않는다
    assert len(win.undo_stack._undo) == n


def test_artemis_edits_are_undoable(win, tmp_path):
    from xafs_analysis.core import feff
    if feff.feff6_executable() is None:
        pytest.skip('feff6l 없음')
    cif = tmp_path / 'NaCl.cif'
    from tests.test_p15_artemis import NACL
    cif.write_text(NACL)
    ar = win.artemis
    ar.spin_r.setValue(5.0)
    ar.load_cif(str(cif))
    win.undo_stack.clear()
    i0 = ar.result['paths'][0]['index']
    ar.cell_item(i0, 's02').setText('amp')                                         # 칸 입력 + 변수 자동 등록 = 한 번의 취소
    assert ar.rows[i0]['s02'] == 'amp' and [v['name'] for v in ar.vars] == ['amp']
    assert len(win.undo_stack._undo) == 1
    win.undo()
    assert ar.rows[i0]['s02'] == '' and ar.vars == [] and ar.var_tab.rowCount() == 0
    assert ar.cell_item(i0, 's02').text() == ''
    win.redo()
    assert ar.rows[i0]['s02'] == 'amp' and [v['name'] for v in ar.vars] == ['amp'] and ar.var_tab.rowCount() == 1
    ar.quick_fill()
    assert len(ar.vars) > 1
    win.undo()
    assert [v['name'] for v in ar.vars] == ['amp'] and ar.rows[i0]['e0'] == ''
    ar.add_variable('x', 'set', '2')
    ar.remove_variable(0)
    win.undo()
    assert [v['name'] for v in ar.vars] == ['amp', 'x']
    win.undo()
    assert [v['name'] for v in ar.vars] == ['amp']
    ar.set_all_included(True)
    assert all(r['include'] for r in ar.rows.values())
    win.undo()
    assert not any(r['include'] for r in ar.rows.values())


def test_state_compare_handles_arrays_inside_tuples(win):
    import numpy as np
    same = win._same
    a = (np.arange(5.0), np.arange(5.0) * 2)
    assert same(a, (np.arange(5.0), np.arange(5.0) * 2)) and not same(a, (np.arange(5.0), np.arange(5.0)))
    assert same(None, None) and not same(None, a) and same([1.0, 2.0], [1.0, 2.0]) and not same([1.0], [1.0, 2.0])
    g = win.current()
    E = win.plots.canvases['E']
    win.undo_stack.clear()
    g.marked_e = [float(g.energy[5])]
    win.glitch_action('remove')                                                    # 제거 뒤에는 _pre_removal(배열 튜플)이 생긴다
    assert g._pre_removal is not None
    win.glitch_action('restore')                                                   # 이때도 비교가 오류 없이 되어야 한다
    assert g._pre_removal is None and len(win.undo_stack._undo) >= 2
