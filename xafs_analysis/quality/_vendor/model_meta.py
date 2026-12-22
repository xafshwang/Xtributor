# -*- coding: utf-8 -*-
"""모델 번들의 단계별 "믿을 만한가" 판단 — 앱·자동 리뷰·웹이 같은 기준을 쓴다.

배경(2026-11-12): 정식 코퍼스의 배경 이상(2b) 양성은 13건뿐이라 교차검증 F1 이 0.10 인데도 확률 힌트("🌊 N%")가 그대로
모든 PC 화면에 떴다. 근거(양성 수·교차검증 지표)를 학습 때 번들에 `stage2b_meta` 로 저장하고(ml/train_pipeline.py),
기준 미달이면 그 단계 예측을 **숨긴다**("미평가"로 처리). 메타가 없는 옛 번들은 판단 근거가 없으므로 지금까지처럼 쓴다.
"""
MIN_POSITIVES_FOR_HINT = 50     # 양성이 이보다 적으면 지표가 의미 없다(한두 건이 F1 을 좌우)
MIN_CV_F1_FOR_HINT = 0.40       # 교차검증 F1 이 이보다 낮으면 힌트가 오히려 혼란을 준다


def stage_is_reliable(meta):
    """meta: 학습 때 저장한 {'n_pos','f1',...} 또는 None. 메타가 없으면 True(옛 번들 — 근거 없이 숨기지 않는다)."""
    if not meta:
        return True
    try:
        return (meta.get('n_pos') or 0) >= MIN_POSITIVES_FOR_HINT and (meta.get('f1') or 0.0) >= MIN_CV_F1_FOR_HINT
    except Exception:
        return True
