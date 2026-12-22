# -*- coding: utf-8 -*-
"""한/영 지원 점검 — 새 기능을 추가할 때도 한국어 문구는 tx() 로 감싸고 xafs_analysis/i18n_en.py 에 영어를 함께 넣어야 한다."""
import ast
import glob
import os
import re

import pytest

os.environ.setdefault("QT_API", "pyside6")

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'xafs_analysis')
HANGUL = re.compile('[가-힣]')
NATIVE = {'한국어'}                                   # 언어 이름은 어느 언어 화면에서도 자기 언어로 표시한다
FMT = re.compile(r'%(?:\([^)]*\))?[#0\- +]*\d*(?:\.\d+)?[sdifgGeExXr%]')


def _sources():
    for f in sorted(glob.glob(os.path.join(ROOT, '**', '*.py'), recursive=True)):
        if os.path.basename(f) in ('i18n.py', 'i18n_en.py') or '_vendor' in f.split(os.sep):      # 외부(PALADIN) 코드는 원본 그대로 둔다
            continue
        yield f, ast.parse(open(f, encoding='utf-8').read())


def _tx_strings():
    out = []
    for f, t in _sources():
        for n in ast.walk(t):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'tx' and n.args \
                    and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                out.append((f, n.lineno, n.args[0].value))
    return out


def test_every_tx_string_has_english():
    from xafs_analysis.i18n_en import EN
    missing = sorted({s for f, ln, s in _tx_strings() if HANGUL.search(s) and s not in EN})
    assert not missing, 'i18n_en.py 에 영어가 없는 문구:\n' + '\n'.join(missing)


def test_no_unwrapped_korean_literals():
    bad = []
    for f, t in _sources():
        par = {}
        for n in ast.walk(t):
            for c in ast.iter_child_nodes(n):
                par[c] = n
        for n in ast.walk(t):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and HANGUL.search(n.value):
                p = par[n]
                if isinstance(p, ast.Expr) or n.value in NATIVE:                      # 독스트링 · 언어 이름
                    continue
                if isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id == 'tx':
                    continue
                bad.append('%s:%d %r' % (os.path.relpath(f, ROOT), n.lineno, n.value[:40]))
    assert not bad, 'tx() 로 감싸지 않은 한국어 문구:\n' + '\n'.join(bad)


def test_english_keeps_format_specifiers_and_has_no_korean():
    from xafs_analysis.i18n_en import EN
    for ko, en in EN.items():
        assert not HANGUL.search(en), (ko, en)
        assert sorted(FMT.findall(ko)) == sorted(FMT.findall(en)), (ko, en)


def test_tx_switches_language_and_falls_back():
    from xafs_analysis import i18n
    old = i18n.language()
    try:
        i18n.set_language('en')
        assert i18n.tx('피팅 전') == 'Before fit'
        assert i18n.tx('사전에 없는 문구') == '사전에 없는 문구'
        i18n.set_language('ko')
        assert i18n.tx('피팅 전') == '피팅 전'
    finally:
        i18n.set_language(old)


def test_language_is_saved_next_to_settings(tmp_path, monkeypatch):
    from xafs_analysis import i18n
    monkeypatch.setenv('XTRIB_SETTINGS', str(tmp_path / 'settings.ini'))
    assert i18n.saved_language() is None
    assert i18n.save_language('en') and i18n.saved_language() == 'en'
    assert i18n.save_language('fr') is False and i18n.saved_language() == 'en'


def test_language_menu_saves_choice(tmp_path, monkeypatch):
    from xafs_analysis.gui.main_window import MainWindow          # qtpy 보다 먼저(Qt 바인딩 선택)
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    win.show()
    from xafs_analysis import i18n
    monkeypatch.setenv('XTRIB_SETTINGS', str(tmp_path / 'settings.ini'))
    monkeypatch.setattr(QtWidgets.QMessageBox, 'information', lambda *a, **k: None)
    assert set(win.lang_actions) == {'ko', 'en'}
    assert win.set_language_pref('en') and i18n.saved_language() == 'en'
    win.set_language_pref('ko')
    assert i18n.saved_language() == 'ko'


def test_app_icon_assets_exist_and_load():
    from xafs_analysis.gui import appicon
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert os.path.isfile(os.path.join(appicon.ASSETS, 'x_tributary.ico'))
    ic = appicon.app_icon()
    assert not ic.isNull() and len(ic.availableSizes()) >= 5


def test_reset_all_defaults_and_no_placeholder_menus():
    from xafs_analysis.gui.main_window import MainWindow
    from qtpy import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    win.show()
    titles = [a.text().replace('&', '') for a in win.menuBar().actions()]
    assert titles == ['File', 'Edit', 'Group', 'Plot', 'Quality', 'Merge', 'View', 'Help']      # 미구현 메뉴 없음
    win.act_column_dialog.setChecked(False)
    win.param_tabs.setCurrentIndex(1)
    win.dock_ratio['groups'] = 0.3
    assert win.reset_all_defaults(confirm=False)
    assert win.act_column_dialog.isChecked() and win.param_tabs.currentIndex() == 0
    assert win.dock_ratio['groups'] == pytest.approx(win._default_state['docks']['ratio']['groups'], abs=0.02)


def test_about_states_no_copyright_and_asks_for_larch_citation():
    from xafs_analysis import i18n
    from xafs_analysis.gui import about
    assert '저작권을 주장하지 않습니다' in about.COPYRIGHT and 'Larch' in about.COPYRIGHT
    assert about.COPYRIGHT in about.about_text()
    i18n.set_language('en')
    try:
        import importlib
        en = importlib.reload(about)
        assert 'no copyright is claimed' in en.COPYRIGHT.lower() and 'cite the Larch' in en.COPYRIGHT
    finally:
        i18n.set_language('ko')
        importlib.reload(about)


def _synthetic_group(name, e0, shift=0.0):
    import numpy as np
    from xafs_analysis.core import Params, analyze
    from xafs_analysis.core.group import XafsGroup
    e = np.linspace(e0 - 150, e0 + 600, 500)
    g = XafsGroup(name=name)
    g.energy, g.mu = e, 1 / (1 + np.exp(-(e - e0) / 1.5)) + 1e-4 * (e - e0)
    g.element, g.edge = 'Fe', 'K'
    g.eshift = shift
    analyze(g, Params())
    return g


def test_align_core_shifts_reference_e0_to_standard():
    from xafs_analysis.core import align
    sample, ref = _synthetic_group('s', 7118.0), _synthetic_group('s_ref', 7118.0)
    assert align.default_reference(sample, [sample, ref]) is ref
    std, label = align.edge_energy(ref)
    assert label == 'Fe K' and abs(std - 7112.0) < 1.0
    sh = align.compute_shifts([(sample, ref)], 7112.0)
    assert abs(sh[sample] - (7112.0 - align.raw_e0(ref))) < 1e-9 and abs(sh[sample] + 6.0) < 1.0


def test_align_dialog_and_apply_with_undo():
    from xafs_analysis.gui.main_window import MainWindow
    from qtpy import QtWidgets
    from xafs_analysis.core import align
    from xafs_analysis.gui.align_dialog import AlignDialog
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    win.show()
    a, b = _synthetic_group('a', 7116.0), _synthetic_group('b', 7110.0)
    ar_, br_ = _synthetic_group('a_ref', 7116.0), _synthetic_group('b_ref', 7110.0)
    win.groups = [a, ar_, b, br_]
    dlg = AlignDialog([a, b], win.groups)
    assert dlg.combos[0].currentData() is ar_ and dlg.combos[1].currentData() is br_        # '<이름>_ref' 가 기본 기준시료
    dlg.spin.setValue(7112.0)
    sh = dlg.shifts()
    assert set(sh) == {a, b, ar_, br_}                                                      # 기준시료 그룹에도 같은 shift
    assert abs(sh[a] + 4.0) < 1.0 and abs(sh[b] - 2.0) < 1.0 and sh[a] == sh[ar_]
    dlg.rb_first.setChecked(True)
    assert abs(dlg.shifts()[a]) < 1e-9 and abs(dlg.shifts()[b] - 6.0) < 1.0                 # 첫 줄 기준에 맞춤
    assert win.apply_energy_shifts(sh) == 4
    assert abs(align.raw_e0(a) - 7116.0) < 1.0 and abs(a.result.e0 - 7112.0) < 1.0         # 측정 E0 는 그대로, 분석 E0 는 표준 에너지


def test_3d_structure_image_can_be_saved(tmp_path):
    from xafs_analysis.gui.atom_view import AtomView3D
    from qtpy import QtWidgets, QtGui
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    v = AtomView3D()
    v.resize(300, 260)
    v.set_cluster(dict(atoms=[dict(sym='Fe', xyz=(0, 0, 0), r=0.0, rad=1.2), dict(sym='O', xyz=(2, 0, 0), r=2.0, rad=0.7)],
                       elements=['Fe', 'O'], absorber='Fe', radius=3.0))
    a, b = str(tmp_path / 'a.png'), str(tmp_path / 'b.png')
    assert v.save_image(a, 2.0) and v.save_image(b, 2.0, transparent=True)
    ia, ib = QtGui.QImage(a), QtGui.QImage(b)
    assert ia.width() == 600 and ia.height() == 520
    assert ia.pixelColor(2, 2).alpha() == 255 and ib.pixelColor(2, 2).alpha() == 0
