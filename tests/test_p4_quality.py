import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xafs_analysis.io import read_group              # noqa: E402
from xafs_analysis.quality import assess, model_store  # noqa: E402

FILES = sorted(glob.glob(os.path.join(ROOT, 'Examples', 'rawdata', '*.000')))
BL8C = os.environ.get('PALADIN_BL8C_DIR', r'C:\xafsfit\BL8C')
needs_files = pytest.mark.skipif(not FILES, reason='Examples/rawdata 없음')


def test_vendored_files_unchanged():
    """`_vendor` 가 BL8C 원본·기록과 같은지(손으로 고치거나 원본이 바뀌면 실패)."""
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'sync_from_bl8c.py'), '--check'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_model_store_is_confined_to_models_dir():
    assert model_store.DEFAULT_MODEL in model_store.list_models()
    slot = model_store.load_model()
    assert slot['stage1'] is not None and slot['stage3'] is not None
    # 폴더 밖/없는 파일은 거부 — 경로가 들어와도 파일명만 쓴다
    with pytest.raises(KeyError):
        model_store.load_model('nonexistent.joblib')
    with pytest.raises(KeyError):
        model_store.load_model(os.path.join('..', '..', 'README.md'))


def test_feature_count_matches_model():
    """features.py 의 feature 수와 모델의 n_features_in_ 이 같아야 한다(CLAUDE.md 의 경고)."""
    from xafs_analysis.quality._vendor.features import SPECTRUM_FEATURES, POINT_FEATURES
    slot = model_store.load_model()
    assert slot['stage1'].n_features_in_ == len(slot['spectrum_features']) == len(SPECTRUM_FEATURES)
    assert slot['stage3'].n_features_in_ == len(slot['point_features']) == len(POINT_FEATURES)


@needs_files
@pytest.mark.parametrize('path', FILES, ids=os.path.basename)
def test_assess_examples(path):
    r = assess(read_group(path))
    assert r['predicted_category'] in ('clean', 'glitch', 'noisy', 'test', 'bkg_anomaly', 'edge'), r
    assert r['item_name'] == 'transmission' and r['n_points'] > 400
    assert 0 <= r['prob_test'] <= 1 and 0 <= r['prob_noisy'] <= 1
    assert 'mu_norm' in r['curves']
    for p in r['glitch_points']:                          # 후보마다 에너지·확률이 있어 P5 에서 마커로 쓴다
        assert {'energy', 'p'} <= set(p)


@needs_files
def test_non_8c_is_excluded_not_error(tmp_path):
    e = np.linspace(7000, 7600, 60)
    f = tmp_path / 'plain.dat'
    f.write_text('# e i0 it if ir\n' + '\n'.join('%f 1000 %f 10 900' % (x, 900 - 0.1 * (x - 7000)) for x in e))
    g = read_group(str(f))
    assert g.fmt != '8c'
    r = assess(g)
    assert r['predicted_category'] == 'excluded' and 'exclude_reason' in r


@needs_files
@pytest.mark.skipif(not os.path.isdir(BL8C), reason='BL8C 폴더 없음')
def test_decisions_match_bl8c():
    """같은 모델·같은 파일을 BL8C 원본 구현과 이식본에 넣어 판정이 같은지 대조한다."""
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'tests', '_bl8c_reference.py'),
                        model_store.default_model()] + FILES, capture_output=True, text=True, timeout=240)
    assert '@@JSON@@' in r.stdout, r.stdout[-800:] + r.stderr[-1500:]
    ref = json.loads(r.stdout.split('@@JSON@@', 1)[1])
    assert len(ref) == len(FILES)
    for p in FILES:
        name = os.path.basename(p)
        want, got = ref[name], assess(read_group(p), include_curves=False)
        assert 'error' not in want, (name, want)
        for k in ('item_name', 'predicted_category', 'n_points', 'glitch_candidates', 'edge_candidates',
                  'n_glitch_in_range', 'n_glitch_candidates', 'n_edge_candidates', 'bkg_status'):
            assert want[k] == got[k], (name, k, want[k], got[k])
        for k in ('item_confidence', 'prob_test', 'prob_noisy', 'prob_bkg_anomaly'):
            a, b = want[k], got[k]
            assert (a is None) == (b is None) and (a is None or abs(a - b) < 2e-6), (name, k, a, b)
