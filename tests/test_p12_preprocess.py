import glob
import os
import sys

import numpy as np
import pytest

os.environ.setdefault('QT_API', 'pyside6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xafs_analysis.core import analyze                                       # noqa: E402
from xafs_analysis.core.columns import (ColumnSpec, compute, compute_with_info, compute_reference,   # noqa: E402
                                        find_spikes)
from xafs_analysis.io import read_table, build_group, apply_spec, match_mode  # noqa: E402

EX = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
FE2O3 = next((f for f in EX if 'Fe2O3' in f), None)
needs_ex = pytest.mark.skipif(not EX, reason='Examples/rawdata 없음')


def synthetic(n=300, spikes=()):
    e = np.linspace(7000, 7800, n)
    mu = 0.1 + 0.9 / (1 + np.exp(-(e - 7400) / 3.0)) + 0.05 * np.sin((e - 7400) / 8.0) * (e > 7400)
    rng = np.random.default_rng(1)
    i0 = np.full(n, 1000.0)
    it = i0 * np.exp(-mu) * (1 + rng.normal(0, 2e-4, n))
    for idx, f in spikes:
        it[idx] *= f
    return np.vstack([e, i0, it])


SPEC = dict(energy=0, numer=[1], denom=[2], ln=True)


# ---------------------------------------------------------------- Preprocess
def test_no_processing_is_identity():
    d = synthetic()
    e, mu, info = compute_with_info(ColumnSpec(**SPEC), d)
    assert len(e) == 300 and info['n_in'] == info['n_out'] == 300 and not ColumnSpec(**SPEC).has_processing()


def test_skip_first_and_last_points():
    d = synthetic()
    e, mu, info = compute_with_info(ColumnSpec(**SPEC, skip_first=10, skip_last=5), d)
    assert len(e) == 285 and info['skipped'] == 15 and np.isclose(e[0], d[0][10]) and np.isclose(e[-1], d[0][-6])


def test_truncate_energy_range_absolute_ev():
    d = synthetic()
    e, mu, info = compute_with_info(ColumnSpec(**SPEC, trunc=True, trunc_min=7100, trunc_max=7600), d)
    assert e.min() >= 7100 and e.max() <= 7600 and info['truncated'] == 300 - len(e) > 0
    e2, _, i2 = compute_with_info(ColumnSpec(**SPEC, trunc=True, trunc_min=7500), d)       # 한쪽만 지정해도 된다
    assert e2.min() >= 7500 and e2.max() == pytest.approx(7800)
    e3, _, _ = compute_with_info(ColumnSpec(**SPEC, trunc=False, trunc_min=7500), d)       # 체크가 꺼져 있으면 무시
    assert len(e3) == 300


def test_despike_removes_spikes_but_keeps_the_edge():
    d = synthetic(spikes=[(100, 0.7), (230, 1.4)])
    plain, _, _ = compute_with_info(ColumnSpec(**SPEC), d)
    e, mu, info = compute_with_info(ColumnSpec(**SPEC, despike=True), d)
    assert info['spikes'] == 2 and len(e) == len(plain) - 2
    assert 7000 + 800 * 100 / 299 not in e                                   # 스파이크 점은 사라지고
    edge = (e > 7390) & (e < 7410)
    clean = compute_with_info(ColumnSpec(**SPEC), synthetic())[0]
    assert edge.sum() == ((clean > 7390) & (clean < 7410)).sum()             # 계단형 흡수단 점은 하나도 지워지지 않았다
    assert find_spikes(compute(ColumnSpec(**SPEC), synthetic())[1]).sum() == 0     # 깨끗한 데이터에서는 아무것도 안 찾음


def test_too_aggressive_preprocessing_raises_readable_error():
    d = synthetic()
    with pytest.raises(ValueError, match='전처리 후 남은 점'):
        compute(ColumnSpec(**SPEC, skip_first=290, skip_last=5), d)
    with pytest.raises(ValueError, match='전처리 후 남은 점'):
        compute(ColumnSpec(**SPEC, trunc=True, trunc_min=7790, trunc_max=7791), d)


# ---------------------------------------------------------------- Rebin
@needs_ex
def test_rebin_makes_standard_three_region_grid_and_preserves_signal():
    t = read_table(FE2O3)
    idx = {c: i for i, c in enumerate(t.columns)}
    base = dict(energy=idx['energy'], numer=[idx['i0']], denom=[idx['it']], ln=True)
    e0, mu0, _ = compute_with_info(ColumnSpec(**base), t.data)
    sp = ColumnSpec(**base, rebin=True)
    e, mu, info = compute_with_info(sp, t.data)
    assert info['rebinned'] and info['e0'] == pytest.approx(7126.8, abs=1.0) and len(e) < len(e0)
    rel = e - info['e0']
    d = np.diff(e)
    pre, xanes = (rel[:-1] < -35), ((rel[:-1] > -25) & (rel[:-1] < 45))
    assert np.allclose(d[pre], 10.0, atol=0.6)                                # 프리엣지 간격 10 eV
    assert np.allclose(d[xanes], 0.5, atol=0.06)                              # XANES 간격 0.5 eV
    k = 0.512316 * np.sqrt(np.clip(rel[rel > 55], 0, None))
    assert np.allclose(np.diff(k), 0.05, atol=0.004)                          # EXAFS 는 k 간격 0.05 Å⁻¹
    ref = np.interp(e, e0, mu0)                                               # 원 신호를 새 격자에서 본 값과 가깝다
    assert np.max(np.abs(mu - ref)) < 0.05 * np.ptp(mu0)
    sp2 = ColumnSpec(**base, rebin=True, rebin_e0=7110.0, rebin_pre_step=5.0, rebin_xanes_step=1.0, rebin_method='centroid')
    e2, _, i2 = compute_with_info(sp2, t.data)
    assert i2['e0'] == 7110.0 and len(e2) != len(e)                           # 사용자가 준 E0·간격·방법이 반영된다


@needs_ex
def test_rebinned_data_analyses_like_the_original():
    t = read_table(FE2O3)
    idx = {c: i for i, c in enumerate(t.columns)}
    base = dict(energy=idx['energy'], numer=[idx['i0']], denom=[idx['it']], ln=True)
    g0 = build_group(read_table(FE2O3), spec=ColumnSpec(**base))
    g1 = build_group(read_table(FE2O3), spec=ColumnSpec(**base, rebin=True))
    r0, r1 = analyze(g0), analyze(g1)
    assert abs(r1.e0 - r0.e0) < 1.5 and abs(r1.edge_step - r0.edge_step) / r0.edge_step < 0.04


# ---------------------------------------------------------------- 그룹·모드·기준시료
@needs_ex
def test_processing_forces_custom_mode_and_records_info():
    t = read_table(EX[0])
    idx = {c: i for i, c in enumerate(t.columns)}
    base = dict(energy=idx['energy'], numer=[idx['i0']], denom=[idx['it']], ln=True)
    assert match_mode(t, ColumnSpec(**base)) == 'transmission'               # 처리가 없으면 이름 있는 모드
    sp = ColumnSpec(**base, skip_first=3)
    assert match_mode(t, sp) is None                                         # 처리가 있으면 이름 있는 모드로 대체 불가
    g = build_group(read_table(EX[0]), spec=sp)
    assert g.mode == 'custom' and g.spec.skip_first == 3 and g.process_info['skipped'] == 3
    assert g.process_info['n_out'] == g.process_info['n_in'] - 3 == len(g.energy)
    assert '[skip]' in sp.expression(t.columns)


@needs_ex
def test_reference_channel_gets_the_same_processing():
    t = read_table(EX[0])
    idx = {c: i for i, c in enumerate(t.columns)}
    sp = ColumnSpec(energy=idx['energy'], numer=[idx['i0']], denom=[idx['it']], ln=True, use_ref=True,
                    ref_numer=[idx['it']], ref_denom=[idx['ir']], trunc=True, trunc_min=7000, skip_last=4)
    e, _ = compute(sp, t.data)
    er, _ = compute_reference(sp, t.data)
    assert len(er) == len(e) and np.allclose(er, e)                          # 기준시료도 같은 에너지 격자


# ---------------------------------------------------------------- 대화상자
@pytest.fixture(scope='module')
def qapp():
    from qtpy import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dialog(path, **kw):
    from xafs_analysis.gui.column_dialog import ColumnDialog
    from xafs_analysis.io import suggest_specs
    from xafs_analysis.io.reader import _read_text
    t = read_table(path)
    return ColumnDialog(None, t, suggest_specs(t), text=_read_text(path), **kw), t


@pytest.mark.real_dialog
@needs_ex
def test_dialog_has_preprocess_rebin_reference_tabs_in_athena_order(qapp):
    dlg, t = _dialog(FE2O3)
    assert [dlg.tabs.tabText(i) for i in range(dlg.tabs.count())] == ['Reference', 'Preprocess', 'Rebin']
    assert dlg.tabs.currentIndex() == 0                 # Reference 가 가장 먼저 보인다
    sp = dlg.spec()
    assert not sp.has_processing() and sp.rebin_pre2 == -30 and sp.rebin_xanes_step == 0.5 and sp.rebin_kstep == 0.05
    assert dlg.lbl_proc_pre.text() == '' and dlg.ok_btn.isEnabled()          # 처리가 없으면 안내도 없다


@pytest.mark.real_dialog
@needs_ex
def test_dialog_preprocess_controls_drive_spec_and_preview(qapp):
    dlg, t = _dialog(FE2O3)
    n = len(compute(dlg.spec(), t.data)[0])
    dlg.sp_skip1.setValue(4)
    dlg.sp_skip2.setValue(6)
    sp = dlg.spec()
    assert (sp.skip_first, sp.skip_last) == (4, 6) and f'{n} → {n - 10} points' in dlg.lbl_proc_pre.text()
    assert '앞/뒤 제거 10' in dlg.lbl_proc_pre.text() and len(dlg.pw.listDataItems()) == 2    # 원 신호(회색)와 처리 결과
    dlg.cb_trunc.setChecked(True)
    dlg.ed_tmin.setText('7000')
    dlg.ed_tmax.setText('7500')
    sp = dlg.spec()
    assert sp.trunc and (sp.trunc_min, sp.trunc_max) == (7000.0, 7500.0)
    assert '범위 밖' in dlg.lbl_proc_pre.text()
    dlg.cb_despike.setChecked(True)
    dlg.ed_sigma.setText('4')
    assert dlg.spec().despike and dlg.spec().despike_sigma == 4.0
    assert 'skip' in dlg.expr.text() and 'truncate' in dlg.expr.text() and 'despike' in dlg.expr.text()
    assert dlg.ok_btn.isEnabled()


@pytest.mark.real_dialog
@needs_ex
def test_dialog_rebin_controls_and_validation(qapp):
    dlg, t = _dialog(FE2O3)
    dlg.cb_rebin.setChecked(True)
    sp = dlg.spec()
    assert sp.rebin and sp.rebin_e0 is None and 'Rebin(E0' in dlg.lbl_proc_rb.text() and dlg.ok_btn.isEnabled()
    dlg.ed_rb_e0.setText('7110')
    dlg.ed_rb_kstep.setText('0.1')
    dlg.cmb_rb_method.setCurrentText('centroid')
    sp = dlg.spec()
    assert (sp.rebin_e0, sp.rebin_kstep, sp.rebin_method) == (7110.0, 0.1, 'centroid')
    assert 'Rebin(E0 7110.00' in dlg.lbl_proc_rb.text()
    for text, msg in (('abc', '숫자가 아닙니다'), ('0', '0보다 커야'), ('', '입력하세요')):   # 잘못된 값 → OK 비활성 + 이유
        dlg.ed_rb_xanes_step.setText(text)
        assert not dlg.ok_btn.isEnabled() and msg in dlg.err.text(), text
    dlg.ed_rb_xanes_step.setText('0.5')
    assert dlg.ok_btn.isEnabled() and dlg.err.text() == ''
    dlg.ed_rb_pre2.setText('-300')                                           # 프리엣지 끝 ≤ 시작
    assert not dlg.ok_btn.isEnabled() and 'Pre-edge' in dlg.err.text()
    dlg.ed_rb_pre2.setText('-30')
    dlg.ed_rb_exafs1.setText('-40')                                          # XANES 끝 ≤ 프리엣지 끝
    assert not dlg.ok_btn.isEnabled() and 'XANES' in dlg.err.text()


@pytest.mark.real_dialog
@needs_ex
def test_dialog_set_spec_round_trip_and_suggestion_keeps_processing(qapp):
    dlg, t = _dialog(FE2O3)
    want = ColumnSpec(**dlg.spec().__dict__)
    want.skip_first, want.trunc, want.trunc_min, want.despike, want.despike_sigma = 2, True, 7050.0, True, 5.0
    want.rebin, want.rebin_e0, want.rebin_pre_step, want.rebin_exafs2, want.rebin_method = True, 7120.0, 8.0, 600.0, 'spline'
    dlg.set_spec(want)
    got = dlg.spec()
    from xafs_analysis.gui.column_dialog import PROC_FIELDS
    assert {k: getattr(got, k) for k in PROC_FIELDS} == {k: getattr(want, k) for k in PROC_FIELDS}
    dlg._apply_suggestion(0)                                                 # 다른 열 제안을 골라도 사용자가 켠 처리는 유지
    assert dlg.spec().rebin and dlg.spec().skip_first == 2 and dlg.spec().trunc_min == 7050.0


@pytest.mark.real_dialog
@needs_ex
def test_wheel_is_blocked_on_new_spinboxes(qapp):
    from qtpy import QtCore, QtGui, QtWidgets
    from xafs_analysis.gui import nowheel
    nowheel.install()
    dlg, _ = _dialog(FE2O3)
    ev = QtGui.QWheelEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5), QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                           QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
    for w in (dlg.sp_skip1, dlg.sp_skip2, dlg.cmb_rb_method):
        v0 = dlg.sp_skip1.value() if w is dlg.sp_skip1 else None
        QtWidgets.QApplication.sendEvent(w, ev)
    assert dlg.sp_skip1.value() == 0 and dlg.sp_skip2.value() == 0           # 휠로 값이 바뀌지 않는다


# ---------------------------------------------------------------- GUI 흐름
@pytest.mark.real_dialog
@needs_ex
def test_gui_flow_preprocess_rebin_through_dialog_and_columns_button(qapp, monkeypatch):
    from qtpy import QtWidgets
    from xafs_analysis.gui import column_dialog
    from xafs_analysis.gui.main_window import MainWindow
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *a, **k: None)

    def fake_exec(self):
        self.cb_rebin.setChecked(True)
        self.sp_skip1.setValue(2)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(column_dialog.ColumnDialog, 'exec', fake_exec)
    w = MainWindow()
    w.add_files(EX[:2])                                                      # 첫 파일에서 고른 설정이 나머지에도 적용
    assert len(w.groups) == 2
    for g in w.groups:
        assert g.mode == 'custom' and g.spec.rebin and g.spec.skip_first == 2 and g.result is not None
        assert g.process_info['rebinned'] and g.process_info['n_out'] < g.process_info['n_in']
    tip = w.listw.item(0, 0).toolTip()
    assert '전처리/Rebin' in tip and '→' in tip                              # 목록 툴팁에 점 수 변화
    # Columns… 로 다시 열면 현재 처리 설정이 그대로 들어 있고, 끄면 원 신호로 돌아간다
    seen = {}

    def reopen(self):
        seen['rebin'], seen['skip'] = self.cb_rebin.isChecked(), self.sp_skip1.value()
        self.cb_rebin.setChecked(False)
        self.sp_skip1.setValue(0)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(column_dialog.ColumnDialog, 'exec', reopen)
    w.listw.setCurrentRow(0)
    w._on_edit('columns')
    g = w.groups[0]
    assert seen == {'rebin': True, 'skip': 2}
    assert g.mode == 'transmission' and g.spec is None and len(g.energy) == g.process_info['n_in']   # 처리를 끄면 이름 있는 모드로 복귀


def test_mode_and_columns_button_removed_from_panel_and_context_menu(monkeypatch):
    """Mode 콤보·Columns… 버튼은 패널에 보이지 않고, 열 지정은 목록 우클릭 메뉴로 부른다."""
    from qtpy import QtWidgets, QtCore
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from xafs_analysis.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    w.add_files(EX[:1])
    assert not w.settings.f['mode'].isVisible()
    assert 'columns' not in w.settings.f
    texts = [a.text() for a in w._build_group_menu().actions()]
    assert any(t.startswith('Columns') for t in texts)
