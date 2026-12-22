# -*- coding: utf-8 -*-
"""프로젝트 저장: 통합(.xtrib) · Athena 단독(.prj) · Artemis 단독(.xart)."""
import os
import sys
import zipfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_p15_artemis import cif, win, _paths_for  # noqa: E402,F401


def _quiet(win):
    win.artemis.chk_auto.setChecked(False)               # 시험 속도: FEFF 자동 실행 끄기(복원·저장 경로만 확인)
    return win


def test_full_project_roundtrip_groups_and_artemis(win, cif, tmp_path):
    from xafs_analysis.core import pathmodel as pm
    ar = _quiet(win).artemis
    ar.load_cif(cif)
    ar.new_shell_model('Fe', [dict(sym='O', n=6, r=2.0), dict(sym='Fe', n=8, r=2.9)])
    ar.add_variable('zz', 'guess', '0.25')
    ng = len(win.groups)
    assert ng >= 1
    g0 = win.groups[0]
    g0.eshift, g0.mult, g0.name = 1.5, 2.0, 'renamed'
    win.listw.set_checked_rows([0])
    win.listw.setCurrentRow(0)
    nm = len(ar.models)
    path = str(tmp_path / 'p.xtrib')
    assert win.save_project(path) == path and zipfile.is_zipfile(path)
    # 다른 상태로 만든 뒤 복원
    ar.remove_model(0)
    win.remove_checked()
    assert len(win.groups) == ng - 1
    assert win.open_project(path)
    assert len(win.groups) == ng and len(ar.models) == nm
    g = win.groups[0]
    assert g.name == 'renamed' and g.eshift == 1.5 and g.mult == 2.0 and g.result is not None
    assert win.listw.checked_rows() == [0] and win.listw.currentRow() == 0
    kinds = [m.get('kind') for m in ar.models]
    assert 'shell' in kinds and ar.models[0].get('structure') is not None
    shell = next(m for m in ar.models if m.get('kind') == 'shell')
    assert shell['shells'][1]['sym'] == 'Fe' and shell['shells'][1]['n'] == 8
    ar.model_list.setCurrentRow(kinds.index('shell'))
    assert any(v['name'] == 'zz' and v['expr'] == '0.25' for v in ar.vars) or any(
        v['name'] == 'zz' for m in ar.models for v in m['pm']['vars'])


def test_project_preserves_params_marks_and_data(win, tmp_path):
    ar = _quiet(win).artemis
    g = win.groups[0]
    g.params.kmin = 4.0
    g.marked_e = [float(g.energy[10])]
    n0 = len(g.energy)
    e_removed = float(g.energy[20])
    g.remove_points([e_removed])
    path = str(tmp_path / 'q.xtrib')
    win.save_project(path)
    win.open_project(path)
    h = win.groups[0]
    assert h.params.kmin == 4.0 and len(h.energy) == n0 - 1 and h.removed_e == [e_removed]
    assert np.allclose(h.data, g.data) and h._pre_removal is not None


def test_artemis_only_project_and_extras(win, cif, tmp_path):
    from xafs_analysis.core import feff
    ar = _quiet(win).artemis
    ar.load_cif(cif)
    ar.new_shell_model('Fe', [dict(sym='O', n=6, r=2.0)])
    ar.add_variable('zz', 'guess', '0.25')
    path = str(tmp_path / 'a.xart')
    assert win.save_artemis_project(path) == path
    names = zipfile.ZipFile(path).namelist()
    assert any(n.endswith('structure.cif') for n in names) and sum(n.endswith('feff.inp') for n in names) == 2
    assert any(n.endswith('variables.txt') for n in names) and 'arrays.npz' not in names
    txt = zipfile.ZipFile(path).read([n for n in names if n.endswith('variables.txt')][-1]).decode('utf-8')
    assert 'zz' in txt
    ng = len(win.groups)
    nm = len(ar.models)
    assert win.open_artemis_project(path)                       # 덧붙인다
    assert len(ar.models) == 2 * nm and len(win.groups) == ng     # 데이터 그룹은 그대로
    full = str(tmp_path / 'f.xtrib')
    win.save_project(full)
    n_before = len(ar.models)
    assert win.open_artemis_project(full)                          # 통합 파일에서 Artemis 모델만 가져올 수도 있다(그룹은 그대로)
    assert len(ar.models) == n_before + nm * 2 and len(win.groups) == ng
    assert win.open_project(path) is False                        # 반대로 .xart 는 통합으로 못 연다


def test_athena_only_export_still_works_and_rejects_bad_files(win, tmp_path):
    from xafs_analysis.core.project import read_project
    p = str(tmp_path / 'a.prj')
    assert win.export_prj(p) == p and os.path.getsize(p) > 0
    bad = tmp_path / 'bad.xtrib'
    bad.write_text('nope')
    with pytest.raises(ValueError):
        read_project(str(bad))
    assert win.open_project(str(bad)) is False


def test_norm_range_clamped_to_data_end():
    import numpy as np
    from xafs_analysis.core.analysis import analyze, Params
    from xafs_analysis.core.group import XafsGroup
    e = np.linspace(7000, 7600, 300)
    g = XafsGroup(name='t')
    g.energy, g.mu = e, 1 / (1 + np.exp(-(e - 7112) / 2)) + 1e-4 * (e - 7000)
    analyze(g, Params(norm2=1000))
    assert g.result.pre_edge_details.norm2 <= e.max() - g.result.e0 + 1e-6


def test_ctrl_s_saves_to_known_project_file_without_dialog(tmp_path, monkeypatch):
    from xafs_analysis.gui.main_window import MainWindow
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    asked = []
    monkeypatch.setattr(MainWindow, '_ask_save', lambda self, *a, **k: asked.append(a) or str(tmp_path / 'p.xtrib'))
    assert win.save_project() and len(asked) == 1                      # 처음에는 이름을 묻는다
    assert win.save_project() and len(asked) == 1                      # 그 뒤 Ctrl+S 는 묻지 않고 같은 파일에 저장
    assert win.save_project(ask=True) and len(asked) == 2              # 다른 이름으로 저장은 다시 묻는다
    assert win.project_path.endswith('p.xtrib')
