# -*- coding: utf-8 -*-
"""그룹 하나의 데이터 품질을 PALADIN 0~3단계로 판정한다(힌트 전용 — 어떤 곳에도 저장·확정하지 않는다).

입력은 PAL 8C 원본(`Energy(eV)` 머리글)만 가능하다. 그 외 형식은 모델이 8C 데이터로만 학습되어
`predicted_category='excluded'` 로 돌려준다(오류가 아님). 예외는 밖으로 던지지 않고 결과 dict 로 접는다.
"""
import traceback

from . import model_store, parse, review
from ..i18n import tx


def _excluded(name, reason):
    return {'file_name': name, 'predicted_category': 'excluded', 'exclude_reason': reason}


def assess(group, model=None, include_curves=True):
    """XafsGroup → 판정 결과 dict.

    predicted_category: clean / glitch / noisy / test / bkg_anomaly / edge / excluded / error
    (그 밖의 키: prob_test, prob_noisy, prob_bkg_anomaly, glitch_candidates, edge_candidates, item_name … → review.analyze)
    """
    name = group.name
    if group.fmt != '8c':
        return _excluded(name, tx('PAL 8C 원본 형식이 아니라 판정 대상이 아닙니다(모델이 8C 데이터로만 학습됨).'))
    out = {'file_name': name}
    try:
        slot = model_store.load_model(model)
    except Exception as e:
        return dict(out, predicted_category='error', user_error=False,
                    error=tx('모델을 불러오지 못했습니다(%s: %s).') % (type(e).__name__, e))
    out['model'] = model_store.model_info(slot)
    try:
        with open(group.filename, 'rb') as f:
            meta = parse.parse_upload(name, f.read())
    except parse.ParseError as e:
        return dict(out, predicted_category='error', user_error=True, error=str(e))
    except Exception as e:
        return dict(out, predicted_category='error', user_error=False,
                    error=tx('파일을 읽지 못했습니다(%s: %s).') % (type(e).__name__, e))
    try:
        res = review.analyze(meta, slot, include_curves=include_curves)
    except review.Excluded as e:
        return dict(out, predicted_category='excluded', exclude_reason=str(e))
    except ValueError as e:
        return dict(out, predicted_category='error', user_error=True, error=str(e))
    except Exception:
        traceback.print_exc()
        return dict(out, predicted_category='error', user_error=False, error=tx('분석 중 내부 오류가 발생했습니다.'))
    out.update(res)
    return out
