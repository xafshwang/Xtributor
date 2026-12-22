import glob
import os
import sys

import numpy as np
import pytest

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xafs_analysis.core.columns import (ColumnSpec, compute, infer_specs, is_confident, name_role,   # noqa: E402
                                        find_energy_column)
from xafs_analysis.io import read_table, build_group, build_reference, suggest_specs, ReadError  # noqa: E402

EX = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
needs_ex = pytest.mark.skipif(not EX, reason='Examples/rawdata 없음')
REAL = r'G:\내 드라이브\XAFS\RawData\2025\10_ISKwon\N06_MNCZ_1mmThick_SDD_CoK.000'
REAL20BM = r'G:\내 드라이브\XAFS\RawData\Co\Standard_CoO.0003'


# ---------------------------------------------------------------- ColumnSpec 계산
def _data():
    e = np.linspace(7000, 7800, 100)
    i0 = np.full(100, 1000.0)
    it = 900.0 * np.exp(-0.1 - 0.9 / (1 + np.exp(-(e - 7400) / 5)))
    return np.vstack([e, i0, it, it * 0 + 50.0, i0 * 0.5]), e, i0, it


def test_compute_log_ratio_sum_invert_const_units():
    d, e, i0, it = _data()
    en, mu = compute(ColumnSpec(energy=0, numer=[1], denom=[2], ln=True), d)
    assert np.allclose(mu, np.log(i0 / it)) and np.allclose(en, e)
    _, mu2 = compute(ColumnSpec(energy=0, numer=[1], denom=[2], ln=True, invert=True), d)
    assert np.allclose(mu2, -mu)                                       # Invert = 분자·분모 뒤집기
    _, mu3 = compute(ColumnSpec(energy=0, numer=[1, 4], denom=[2], ln=True), d)
    assert np.allclose(mu3, np.log((i0 + i0 * 0.5) / it))              # 여러 열은 합산(Athena 와 같은 동작)
    _, mu4 = compute(ColumnSpec(energy=0, numer=[3], denom=[1], ln=False, const=2.0), d)
    assert np.allclose(mu4, 2.0 * 50.0 / i0)
    dk = d.copy(); dk[0] = e / 1000.0
    en5, _ = compute(ColumnSpec(energy=0, numer=[1], denom=[2], units='keV'), dk)
    assert np.allclose(en5, e)                                         # keV → eV


def test_compute_errors_are_readable():
    d, *_ = _data()
    with pytest.raises(ValueError, match='분자'):
        compute(ColumnSpec(energy=0, numer=[], denom=[2]), d)
    bad = d.copy(); bad[2] = -1.0                                      # 음수 → log NaN
    with pytest.raises(ValueError, match='유효한 점'):
        compute(ColumnSpec(energy=0, numer=[1], denom=[2], ln=True), bad)


def test_expression_text():
    names = ['Energy', 'I0', 'IT']
    assert ColumnSpec(numer=[1], denom=[2], ln=True).expression(names) == 'ln( (I0) / (IT) )'
    assert ColumnSpec(numer=[1], denom=[2], ln=True, invert=True).expression(names) == 'ln( (IT) / (I0) )'
    assert ColumnSpec(numer=[1, 2], denom=[], ln=False, const=2).expression(names) == '2 × (I0 + IT)'


def test_name_roles_and_energy_column():
    assert name_role('Ch1 (I0)') == 'i0' and name_role('Ch3 (IF)') == 'if' and name_role('All Ch (ME-4)') == 'if'
    assert name_role('mono_energy') == 'energy' and name_role('xmu') == 'mu' and name_role('foo') is None
    d, *_ = _data()
    assert find_energy_column(d)[0][1:] == (0, 'eV')
    dk = d.copy(); dk[0] = dk[0] / 1000.0
    assert find_energy_column(dk)[0][1:] == (0, 'keV')
    assert find_energy_column(np.vstack([np.random.rand(50), np.random.rand(50)])) == []     # 에너지 열 없음


# ---------------------------------------------------------------- 실제 형식 읽기·추론
@needs_ex
def test_8c_default_matches_header_and_infer_agrees():
    for p in EX:
        t = read_table(p)
        sug = suggest_specs(t)
        assert sug[0][2].startswith('이름·헤더 규칙')                    # 기본 규칙이 맨 앞
        auto = infer_specs(t.data, list(t.columns), t.header)
        assert auto, p
        sp = auto[0][1]
        assert [t.columns[i] for i in sp.numer] == ['i0'] and [t.columns[i] for i in sp.denom] == ['it'] and sp.ln


@needs_ex
def test_build_group_spec_overrides_mode_and_reference():
    t = read_table(EX[0])
    idx = {c: i for i, c in enumerate(t.columns)}
    spec = ColumnSpec(energy=idx['energy'], numer=[idx['it']], denom=[idx['ir']], ln=True,
                      use_ref=True, ref_numer=[idx['it']], ref_denom=[idx['ir']])
    g = build_group(t, spec=spec)
    assert g.mode == 'reference' and g.spec is None            # it/ir ln 은 이름 있는 모드(reference)와 같은 계산
    from xafs_analysis.io import match_mode, apply_spec
    odd = ColumnSpec(energy=idx['energy'], numer=[idx['i0']], denom=[idx['ir']], ln=True)   # ln(i0/ir): 이름 있는 모드 없음
    assert match_mode(t, odd) is None
    apply_spec(t, odd)
    assert t.mode == 'custom' and t.spec.denom == [idx['ir']]
    assert match_mode(t, ColumnSpec(energy=idx['energy'], numer=[idx['i0']], denom=[idx['it']], ln=True, const=2.0)) is None
    assert match_mode(t, ColumnSpec(energy=idx['energy'], numer=[idx['i0']], denom=[idx['it']], ln=True)) == 'transmission'
    g = build_group(read_table(EX[0]), spec=spec)
    ref = build_reference(g, spec)
    assert ref.name.endswith('_ref') and ref.mode == 'custom' and len(ref.energy) == len(g.energy)
    assert build_reference(g, ColumnSpec()) is None                    # use_ref 가 꺼져 있으면 만들지 않음


@pytest.mark.skipif(not os.path.isfile(REAL), reason='실제 데이터(ME-4 스캔) 없음')
def test_real_me4_scan_prefers_me4_sum_over_if_column():
    """실제 데이터: ME-4 스캔에서 IF 열은 ROI 가 맞지 않아(점프 0.25) 다채널 합(me_4)이 진짜 신호다."""
    t = read_table(REAL)
    top = infer_specs(t.data, list(t.columns), t.header)
    names = [t.columns[i] for i in top[0][1].numer]
    assert names == ['me_4'] and [t.columns[i] for i in top[0][1].denom] == ['i0'] and not top[0][1].ln
    assert is_confident(top)


@pytest.mark.skipif(not os.path.isfile(REAL20BM), reason='실제 데이터(20BM) 없음')
def test_real_other_facility_format_infers_transmission():
    """다른 시설(LabVIEW 1-D scan) 형식: 헤더에 모드 표기가 없어도 이름·데이터로 ln(I0/IT) 를 제안한다."""
    t = read_table(REAL20BM)
    assert 'mono_energy' in [c.lower() for c in t.columns] or t.columns[0] == 'energy'
    top = infer_specs(t.data, list(t.columns), t.header)
    sp = top[0][1]
    assert [t.columns[i] for i in sp.numer] == ['i0'] and [t.columns[i] for i in sp.denom] == ['it'] and sp.ln
    assert not any('time' in str(t.columns[i]).lower() for i in sp.numer + sp.denom)      # 타이머 열은 제외


def test_unrecognisable_columns_give_clear_error(tmp_path):
    f = tmp_path / 'c.dat'
    f.write_text('# x y z a b\n' + '\n'.join('%d 1 2 3 4' % i for i in range(30)))
    with pytest.raises(ReadError, match='열'):
        build_group(read_table(str(f)))


def test_unlabelled_columns_are_inferred_from_data(tmp_path):
    """열 이름이 전혀 없는 숫자 파일: 에너지 열은 단조 증가·범위로, μ(E) 는 흡수단 모양으로 찾는다(제안 수준)."""
    e = np.linspace(8200, 8800, 150)
    sig = 1000 * np.exp(-0.2 - 0.8 / (1 + np.exp(-(e - 8333) / 3))) + np.random.default_rng(0).normal(0, 0.2, 150)
    f = tmp_path / 'raw.txt'
    f.write_text('\n'.join('%f %f %f %f' % (a, 1000.0 + 0.01 * i, s, 5.0 + 0.001 * i) for i, (a, s) in enumerate(zip(e, sig))))
    t = read_table(str(f))
    top = infer_specs(t.data, list(t.columns), t.header)
    assert top and top[0][1].energy == 0
    assert top[0][1].numer and top[0][1].numer[0] in (1, 2, 3)         # 어떤 열이든 제안은 하되 확정 아님


# ---------------------------------------------------------------- 대화상자
@pytest.fixture(scope='module')
def qapp():
    from qtpy import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dialog(qapp, path, **kw):
    from xafs_analysis.gui.column_dialog import ColumnDialog
    from xafs_analysis.io.reader import _read_text
    t = read_table(path)
    return ColumnDialog(None, t, suggest_specs(t), text=_read_text(path), **kw), t


@pytest.mark.real_dialog
@needs_ex
def test_dialog_prefills_from_suggestion_and_edits(qapp):
    dlg, t = _dialog(qapp, EX[0], n_remaining=3)
    idx = {c: i for i, c in enumerate(t.columns)}
    sp = dlg.spec()
    assert sp.energy == idx['energy'] and sp.numer == [idx['i0']] and sp.denom == [idx['it']] and sp.ln
    assert 'ln( (i0) / (it) )' in dlg.expr.text() and dlg.ok_btn.isEnabled() and dlg.err.text() == ''
    assert 'Energy(eV)' in dlg.txt.toPlainText() and dlg.apply_to_rest                    # 원본 미리보기·나머지 적용 기본 켜짐
    dlg.den[idx['it']].setChecked(False)
    dlg.den[idx['ir']].setChecked(True)                                                   # 분모를 IR 로
    assert dlg.spec().denom == [idx['ir']] and 'ir' in dlg.expr.text() and dlg.ok_btn.isEnabled()
    dlg.cb_inv.setChecked(True)
    assert dlg.expr.text().startswith('ln( (ir) / (i0) )')
    dlg._clear(dlg.num)                                                                   # 분자 비우면 OK 불가
    assert not dlg.ok_btn.isEnabled() and '분자' in dlg.err.text()
    dlg.num[idx['i0']].setChecked(True)
    dlg.ed_const.setText('abc')
    assert not dlg.ok_btn.isEnabled()                                                     # 숫자가 아닌 상수
    dlg.ed_const.setText('2')
    assert dlg.ok_btn.isEnabled() and dlg.spec().const == 2.0
    dlg.sug_combo.setCurrentIndex(0)
    dlg._apply_suggestion(0)                                                              # 제안으로 되돌리기
    assert dlg.spec().denom == [idx['it']] and not dlg.spec().invert


@pytest.mark.real_dialog
@needs_ex
def test_dialog_reference_tab_and_units(qapp):
    dlg, t = _dialog(qapp, EX[0])
    idx = {c: i for i, c in enumerate(t.columns)}
    dlg.cb_ref.setChecked(True)
    dlg.rnum[idx['it']].setChecked(True)
    dlg.rden[idx['ir']].setChecked(True)
    sp = dlg.spec()
    assert sp.use_ref and sp.ref_numer == [idx['it']] and sp.ref_denom == [idx['ir']] and sp.ref_ln
    dlg.cmb_units.setCurrentText('keV')                                                   # eV 데이터를 keV 로 오지정하면 에너지가 1000배
    assert dlg.ok_btn.isEnabled()
    assert dlg.spec().units == 'keV'


@pytest.mark.real_dialog
@needs_ex
def test_gui_flow_with_dialog_apply_to_rest_and_cancel(qapp, monkeypatch):
    """열 선택 대화상자가 파일 열 때 뜬다. 첫 파일에서 고른 설정을 같은 열 구성의 나머지에 적용하고, 취소하면 그 파일은 건너뛴다."""
    from qtpy import QtWidgets
    from xafs_analysis.gui import column_dialog
    from xafs_analysis.gui.main_window import MainWindow
    shown = []

    def fake_exec(self):
        shown.append(self.table.name)
        idx = {c: i for i, c in enumerate(self.table.columns)}
        self.den[idx['it']].setChecked(False)
        self.den[idx['ir']].setChecked(True)                                              # 사용자가 분모를 IR 로 바꿈
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(column_dialog.ColumnDialog, 'exec', fake_exec)
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    w = MainWindow()
    assert w.act_column_dialog.isChecked()                                                # 기본 켜짐
    w.add_files(EX[:2])
    assert len(shown) == 1 and len(w.groups) == 2                                         # 대화상자는 한 번, 나머지엔 적용
    idx = {c: i for i, c in enumerate(w.groups[0].columns)}
    assert all(g.mode == 'custom' and g.spec.denom == [idx['ir']] for g in w.groups)
    assert w.settings.f['mode'].currentText() == 'custom'
    # 취소 → 그룹 추가 없음
    monkeypatch.setattr(column_dialog.ColumnDialog, 'exec', lambda self: QtWidgets.QDialog.Rejected)
    w.add_files([EX[2]])
    assert len(w.groups) == 2
    # 대화상자를 끄면 묻지 않고 기본 규칙으로 연다
    w.act_column_dialog.setChecked(False)
    w.add_files([EX[2]])
    assert len(w.groups) == 3 and w.groups[-1].mode == 'transmission'


@pytest.mark.real_dialog
@needs_ex
def test_columns_button_reopens_for_current_group(qapp, monkeypatch):
    from qtpy import QtWidgets
    from xafs_analysis.gui import column_dialog
    from xafs_analysis.gui.main_window import MainWindow
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)
    monkeypatch.setattr(column_dialog.ColumnDialog, 'exec', lambda self: QtWidgets.QDialog.Accepted)
    w = MainWindow()
    w.add_files(EX[:1])
    g = w.groups[0]
    mu0 = np.array(g.mu)

    def pick_ir(self):                                                                    # 분모를 IR 로 바꾸고 기준시료 그룹도 추가
        idx = {c: i for i, c in enumerate(self.table.columns)}
        self.den[idx['it']].setChecked(False)
        self.den[idx['ir']].setChecked(True)
        self.cb_ref.setChecked(True)
        self.rnum[idx['it']].setChecked(True)
        self.rden[idx['ir']].setChecked(True)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(column_dialog.ColumnDialog, 'exec', pick_ir)
    w._on_edit('columns')
    assert g.mode == 'custom' and not np.allclose(g.mu, mu0) and g.result is not None
    assert len(w.groups) == 2 and w.groups[1].name.endswith('_ref') and w.groups[1].result is not None
    # 병합 그룹에는 열 지정이 없다
    w.listw.selectAll()
    m = w.merge_selected('mu')
    w._on_edit('columns')
    assert 'Columns' in w.statusBar().currentMessage() or m is None
