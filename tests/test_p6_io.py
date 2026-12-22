import csv
import glob
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xafs_analysis.io import read_group                         # noqa: E402
from xafs_analysis.io.export import write_columns, write_prj, read_prj   # noqa: E402
from xafs_analysis.core import analyze, Params                  # noqa: E402
from xafs_analysis.core.merge import merge_xafs                 # noqa: E402
from xafs_analysis.quality import assess                        # noqa: E402
from xafs_analysis.quality.report import report_rows, write_csv, write_html   # noqa: E402

FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
FE = [f for f in FILES if 'Fe' in os.path.basename(f)]
pytestmark = pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')


@pytest.fixture(scope='module')
def groups():
    gs = [read_group(p) for p in FILES]
    for g in gs:
        analyze(g)
    return gs


def test_merge_averages_and_keeps_inputs(groups):
    fe = list(groups)                                             # 예제는 모두 Fe K
    before = [np.array(g.result.mu) for g in fe]
    m = merge_xafs(fe)
    assert m.fmt == 'merged' and m.mode == 'mu' and m.header['merged_from'] == [g.name for g in fe]
    assert len(m.energy) > 400 and np.all(np.diff(m.energy) > 0)
    analyze(m)                                                    # 병합 그룹도 같은 방식으로 분석된다
    assert 0.5 < m.result.edge_step < 1.2
    for g, b in zip(fe, before):                                  # 입력은 바뀌지 않는다
        assert np.allclose(g.result.mu, b)
    mn = merge_xafs(fe, kind='norm')
    analyze(mn)
    assert abs(mn.result.edge_step - 1.0) < 0.15                  # 정규화본 병합 → step ≈ 1


def test_merge_rejects_bad_input(groups, tmp_path):
    from _examples import shifted_copy
    other = read_group(shifted_copy(FILES[0], tmp_path))          # 다른 흡수단(에너지만 3700 eV 옮긴 사본)
    analyze(other)
    fe = groups[-1]
    with pytest.raises(ValueError, match='2개'):
        merge_xafs([fe])
    with pytest.raises(ValueError, match='E0'):                    # 흡수단이 다르면 병합 불가
        merge_xafs([other, fe])
    with pytest.raises(ValueError):
        merge_xafs([fe, groups[-2]], kind='chi')


def test_write_columns(groups, tmp_path):
    g = groups[-1]
    for kind, first in (('norm', 'energy'), ('chi', 'k'), ('chir', 'r')):
        p = write_columns(g, str(tmp_path / ('%s.dat' % kind)), kind=kind)
        txt = open(p, encoding='utf-8').read()
        comment_lines = [ln for ln in txt.splitlines() if ln.startswith('#')]
        assert 'X-Tributary export' in txt and 'E0:' in txt and comment_lines[-1].split()[1] == first
        arr = np.loadtxt(p, encoding='utf-8')
        assert arr.ndim == 2 and np.all(np.isfinite(arr))
    with pytest.raises(ValueError):
        write_columns(g, str(tmp_path / 'x'), kind='bogus')


def test_prj_round_trip(groups, tmp_path):
    fe = groups[-3:]
    p = write_prj(fe, str(tmp_path / 'p.prj'))
    back = read_prj(p)
    assert sorted(g.name for g in back) == sorted(g.name for g in fe)
    for g in back:
        analyze(g, Params())
        src = next(x for x in fe if x.name == g.name)
        assert abs(g.result.e0 - src.result.e0) < 0.5 and abs(g.result.edge_step - src.result.edge_step) < 0.02
    with pytest.raises(ValueError):
        write_prj([], str(tmp_path / 'e.prj'))


def test_report_marks_unjudged_and_judged(groups, tmp_path):
    for g in groups:
        g.quality = None
    rows = report_rows(groups)
    assert all(r['ai_label'] == '미판정' for r in rows)           # 판독은 선택 — 안 돌렸으면 미판정
    groups[1].quality = assess(groups[1])                          # Fe3O4: 글리치 후보 1개(7711.8 eV)
    groups[2].quality = {'predicted_category': 'excluded', 'exclude_reason': '형식 아님'}
    rows = report_rows(groups)
    assert rows[1]['ai_label'] == '글리치 의심' and rows[1]['n_glitch_candidates'] == 1
    assert len(rows[1]['glitch_energies_eV'].split()) == 1 and 'pipeline_v18' in rows[1]['model']
    assert rows[2]['note'] == '형식 아님' and rows[0]['ai_label'] == '미판정'
    c = write_csv(groups, str(tmp_path / 'r.csv'))
    assert open(c, 'rb').read(3) == b'\xef\xbb\xbf'               # 엑셀용 BOM
    data = list(csv.reader(open(c, encoding='utf-8-sig')))
    assert len(data) == len(groups) + 1 and data[0][0] == '그룹' and data[2][7] == '글리치 의심'
    h = open(write_html(groups, str(tmp_path / 'r.html')), encoding='utf-8').read()
    assert '참고용 힌트' in h and '글리치 의심' in h and '미판정' in h and '<script' not in h
    groups[1].name = '<b>x</b>'                                    # HTML 이스케이프
    h = open(write_html(groups, str(tmp_path / 'r2.html')), encoding='utf-8').read()
    assert '<b>x</b>' not in h and '&lt;b&gt;x&lt;/b&gt;' in h
    groups[1].name = 'Fe3O4'
