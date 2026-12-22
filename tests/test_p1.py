import glob
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xafs_analysis.io import read_group          # noqa: E402
from xafs_analysis.core import analyze, Params   # noqa: E402

FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
pytestmark = pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')


@pytest.mark.parametrize('path', FILES, ids=os.path.basename)
def test_read_and_analyze(path):
    g = read_group(path)
    assert g.fmt == '8c'
    assert g.columns[:5] == ['energy', 'i0', 'it', 'iff', 'ir']      # 열 이름이 바로잡힘
    assert g.mode == 'transmission' and len(g.energy) > 400
    r = analyze(g)
    assert abs(r.e0 - g.e0_header) < 20                                # 헤더 Eo 와 근접
    assert 0.3 < r.edge_step < 3
    assert np.all(np.isfinite(r.flat)) and len(r.chi) > 100
    assert r.chir_mag.max() > 0


def test_modes_and_params():
    g = read_group(FILES[0])
    g.set_mode('fluorescence')
    assert g.mode == 'fluorescence'
    g.set_mode('transmission')
    analyze(g, Params(nnorm=2, rbkg=1.2, kweight=3, window='kaiser'))
    assert g.params.nnorm == 2


def _write(tmp_path, name, header, rows):
    f = tmp_path / name
    f.write_text(header + '\n' + '\n'.join(rows))
    return str(f)


def test_generic_text_columns_are_recognised(tmp_path):
    """8C 가 아닌 텍스트 파일도 열 이름(energy/i0/it/if/ir/mu)을 인식해 μ(E)를 만든다."""
    e = np.linspace(7000, 7800, 80)
    p = _write(tmp_path, 'a.dat', '# energy i0 it if ir',
               ['%f 1000 %f 10 900' % (x, 900 - 0.1 * (x - 7000)) for x in e])
    g = read_group(p)
    assert g.fmt != '8c' and g.mode == 'transmission' and len(g.energy) == 80
    p = _write(tmp_path, 'b.xmu', '# e mu', ['%f %f' % (x, 0.001 * (x - 7000)) for x in e])
    g = read_group(p)
    assert g.mode == 'mu' and np.isclose(g.mu[-1], 0.8)


def test_unrecognised_columns_raise_readable_error(tmp_path):
    from xafs_analysis.io import ReadError
    p = _write(tmp_path, 'c.dat', '# x y z a b', ['%d 1 2 3 4' % i for i in range(30)])
    with pytest.raises(ReadError, match='열'):
        read_group(p)
