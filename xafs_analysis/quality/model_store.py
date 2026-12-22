# -*- coding: utf-8 -*-
"""로컬 모델 저장소 — `quality/models/*.joblib` 만 읽는다(DB·네트워크 없음).

* joblib/pickle 해제는 코드 실행과 같으므로 **이 폴더(또는 XAFS_PALADIN_MODEL_DIR)의 파일만** 읽고,
  사용자가 고른 임의 경로의 파일은 받지 않는다. 파일명만 허용하고 폴더 밖으로 나가는지 다시 확인한다.
* 슬롯 구성은 PALADIN_Web `registry._build_slot` / BL8C `analysis_window._load_pipeline_models` 와 같은 키다
  (`review.analyze` 가 이 키를 그대로 읽는다).
* 기본 모델: 환경변수 XAFS_PALADIN_MODEL(파일명) → 없으면 `DEFAULT_MODEL`.
"""
import glob
import hashlib
import io
import os
import threading

import joblib

from ._vendor.features import SPECTRUM_FEATURES, POINT_FEATURES
from ._vendor.model_meta import stage_is_reliable
from ..i18n import tx

DEFAULT_MODEL = 'pipeline_v18.joblib'
_LOCK = threading.Lock()
_CACHE = {}


def models_dir():
    return os.path.realpath(os.environ.get('XAFS_PALADIN_MODEL_DIR')
                            or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'))


def list_models():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(models_dir(), '*.joblib')))


def default_model():
    return os.environ.get('XAFS_PALADIN_MODEL') or DEFAULT_MODEL


def _build_slot(bundle, name, raw):
    b2 = bundle.get('stage2b_background_anomaly')
    b2_unreliable = b2 is not None and not stage_is_reliable(bundle.get('stage2b_meta'))
    return {
        'loaded': True,
        'stage0': bundle.get('stage0_item_selection'),
        'stage1': bundle.get('stage1_analyzable'),
        'stage2': bundle.get('stage2_noisy'),
        'stage2b_bkg_anomaly': None if b2_unreliable else b2,
        'stage2b_unreliable': b2_unreliable,
        'spectrum_features': bundle.get('spectrum_features', SPECTRUM_FEATURES),
        'point_features': bundle.get('point_features', POINT_FEATURES),
        'stage3': bundle.get('stage3_glitch'),
        'stage3_edge': bundle.get('stage3_edge'),
        'stage3_threshold': bundle.get('stage3_glitch_threshold', 0.98),
        'stage3_novel': bundle.get('stage3_glitch_novel'),
        'stage3_novel_threshold': bundle.get('stage3_glitch_novel_threshold', 0.99),
        'stage3_novel_cnn': bundle.get('stage3_glitch_novel_cnn'),          # 처음 보는 에너지 구역의 글리치 CNN(numpy 가중치, 없으면 HGB 가 맡는다)
        'stage3_energy_recurrence': bundle.get('stage3_glitch_energy_recurrence', {}),
        'stage3_edge_energy_recurrence': bundle.get('stage3_edge_energy_recurrence', {}),
        'model_file': name,
        'model_trained_at': bundle.get('trained_at'),
        'model_mtime': None,
        'model_id': 'file:%s' % name,
        'model_sha256': hashlib.sha256(raw).hexdigest(),
        'model_trained_on_spectra': bundle.get('trained_on_spectra'),
    }


def load_model(name=None):
    """파일명 → 슬롯(캐시). 폴더 밖 경로·없는 파일은 KeyError."""
    name = os.path.basename(name or default_model())
    root = models_dir()
    path = os.path.realpath(os.path.join(root, name))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        raise KeyError(tx('모델 파일이 없습니다: %s (폴더: %s)') % (name, root))
    with _LOCK:
        if name in _CACHE:
            return _CACHE[name]
    with open(path, 'rb') as f:
        raw = f.read()
    slot = _build_slot(joblib.load(io.BytesIO(raw)), name, raw)
    with _LOCK:
        _CACHE[name] = slot
    return slot


def model_info(slot):
    t = slot.get('model_trained_at')
    return {
        'id': slot['model_id'], 'file': slot['model_file'], 'sha256_16': slot['model_sha256'][:16],
        'trained_at': str(t) if t else None, 'n_spectra': slot.get('model_trained_on_spectra'),
        'glitch_threshold': slot.get('stage3_threshold'),
        'stages': {'stage0_item': slot['stage0'] is not None, 'stage1_test': slot['stage1'] is not None,
                   'stage2_noisy': slot['stage2'] is not None,
                   'stage2b_background': slot['stage2b_bkg_anomaly'] is not None,
                   'stage3_glitch': slot['stage3'] is not None, 'stage3_glitch_cnn': slot.get('stage3_novel_cnn') is not None,
                   'stage3_edge': slot['stage3_edge'] is not None},
        'n_spectrum_features': len(slot['spectrum_features'] or []),
        'n_point_features': len(slot['point_features'] or []),
    }
