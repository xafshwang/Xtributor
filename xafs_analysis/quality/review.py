# -*- coding: utf-8 -*-
"""한 파일에 0~3단계 예측을 돌려 결과 dict 를 만든다 — BL8C `ml/auto_review.run_auto_review` 의 Qt 없는 이식.

**재현 원칙(BL8C 와 동일)**: 입력을 가볍게 줄이지 않는다. 0단계는 μ(E)+k/R-space+Transmission
edge-step 을, 1·2·2b 는 정규화 μ(E) 를, 3단계는 진짜 k-space feature 를 쓴다. 판정에 쓰는 함수와
인자는 BL8C 와 같고, `tests/test_parity.py` 가 같은 파일·같은 모델에서 BL8C 구현과 결과가
일치하는지 대조한다.

BL8C 와 다른 점(결과를 풍부하게 하기 위한 것일 뿐 판정은 바꾸지 않는다)
  * 후보 포인트마다 확률을 함께 돌려준다(화면의 임계값 슬라이더가 재계산 없이 움직이도록).
  * 그림용 곡선(μ(E)·I0·k-space·R-space)을 함께 돌려준다.
  * Item 을 사용자가 지정할 수 있다(`item=`), 정규화 파라미터를 덮어쓸 수 있다(`norm=`).

⚠️ 결과는 **힌트**다. 어떤 DB 에도 쓰지 않고, 라벨을 확정하지 않는다.
"""
import copy
import math
import time

import numpy as np

from ._vendor.xafs_engine import process_xafs_data, extract_raw_channel, DEFAULT_KMAX_UNSPECIFIED
from ._vendor.features import (compute_spectrum_features, compute_point_features,
                               get_valid_item_candidates, compute_item_candidate_features, ITEM_FEATURES, item_features_for_model,
                               compute_true_kspace_point_features, hybrid_glitch_probs, GLITCH_NOVEL_THRESHOLD)
from ._vendor.edge_evidence import if_step_profile, edge_suspects, filter_model_edge_candidates
from . import settings as S
from ..i18n import tx

CATEGORY_LABELS = {
    'test': tx('Test/미측정 의심'), 'glitch': tx('글리치 의심'), 'bkg_anomaly': tx('배경 이상 의심'),
    'noisy': tx('Noisy 의심'), 'edge': tx('이종 엣지 의심'), 'clean': tx('이상 없음'),
    'excluded': tx('예측 제외'), 'error': tx('예측 실패'),
}


class Excluded(Exception):
    """예측 대상이 아님(고쳐야 할 오류가 아니라 데이터의 성격)."""


# ---------------------------------------------------------------- 제외 규칙 (auto_review.exclusion_reason 이식)
def exclusion_reason(meta_doc, excluded_modes=None):
    modes = set(S.EXCLUDED_SCAN_MODES if excluded_modes is None else excluded_modes)
    mode = meta_doc.get('Scanning Mode')
    if mode in modes:
        return tx("스캐닝 모드 제외(%s)") % (mode or tx('모드 없음'))
    cols = meta_doc.get('Column Names')
    if cols:
        if S.LEGACY_FORMAT_COLUMN_MARKER in cols:
            return tx("구포맷 제외(컬럼 밀림)")
        return None
    year = str(meta_doc.get('Year') or '').strip()
    if year in (tx('연도미상'), ''):
        return tx("구포맷 의심(컬럼·연도 정보 없음)")
    try:
        if int(year) <= S.LEGACY_FORMAT_MAX_YEAR:
            return tx("구포맷 제외(%s년)") % year
    except ValueError:
        return tx("구포맷 의심(연도 해석 불가: %s)") % year
    return None


# ---------------------------------------------------------------- 0단계
def choose_item(data, slot):
    """auto_review.choose_item 이식. 반환: (candidate, 확신도|None, low_conf, {후보: 확률}, note)"""
    scan = data.get('scan_data') or []
    col_names = data.get('Column Names') or (list(scan[0].keys()) if scan else [])
    valid = get_valid_item_candidates(col_names)
    if not valid:
        return None, None, True, {}, tx("계산 가능한 Item 후보가 없습니다.")
    stage0 = slot.get('stage0')
    if len(valid) == 1 or stage0 is None:
        pick = next((c for c in valid if c['name'] == 'transmission'), valid[0])
        note = tx("0단계 모델이 없습니다.") if stage0 is None else tx("Item 후보가 1개뿐입니다.")
        return pick, None, True, {}, note

    kr_norm = {'kmax': DEFAULT_KMAX_UNSPECIFIED}
    kr_ok, t0 = True, time.monotonic()
    cand_xy, cand_k, cand_r = [], [], []
    for cand in valid:
        x, y, _ = process_xafs_data(data, cand, {}, tab_idx=0)
        cand_xy.append((cand, x, y))
        if not kr_ok:
            continue
        k_x, k_y, _ = process_xafs_data(dict(data), cand, kr_norm, tab_idx=2)
        r_x, r_y, _ = process_xafs_data(dict(data), cand, kr_norm, tab_idx=3)
        if time.monotonic() - t0 > S.KR_SPACE_TIMEOUT_SEC:
            kr_ok, cand_k, cand_r = False, [], []     # 전부 아니면 전무 — 반쪽 데이터는 상대 feature 를 왜곡
        else:
            cand_k.append((cand['name'], k_x, k_y))
            cand_r.append((cand['name'], r_x, r_y))

    t_step = None
    t_cand = next((c for c in valid if c['name'] == 'transmission'), None)
    if t_cand is not None:
        dc = copy.copy(data)
        process_xafs_data(dc, t_cand, {}, tab_idx=1)
        t_step = dc.get('edge_step')

    rows = compute_item_candidate_features([(c['name'], x, y) for c, x, y in cand_xy],
                                           cand_k, cand_r, transmission_edge_step=t_step)
    if not rows:
        return valid[0], None, True, {}, tx("Item feature를 계산하지 못했습니다.")
    names = [n for n, _ in rows]
    _ifeat = item_features_for_model(stage0)
    probs = stage0.predict_proba([[f[k] for k in _ifeat] for _, f in rows])[:, 1]
    prob_by_name = {n: float(p) for n, p in zip(names, probs)}
    best = names[int(np.argmax(probs))]
    conf = float(probs.max())
    pick = next(c for c in valid if c['name'] == best)
    note = "" if kr_ok else tx("k/R-space 계산이 느려(3초 초과) 생략하고 μ(E) feature만으로 추천했습니다.")
    return pick, conf, conf < S.STAGE0_LOW_CONFIDENCE, prob_by_name, note


def _item_main(cand):
    return {'Energy': cand['Energy'], 'Numerator': cand['Numerator'],
            'Denominator': cand['Denominator'], 'Log': cand['Log']}


def classify(prob_test, prob_noisy, prob_bkg, n_glitch_in_range, n_edge):
    """목록 색 구분용 카테고리 하나로 접는다(auto_review.classify 와 동일 우선순위).
    Noisy 로 예측되면 글리치 후보는 세지 않는다(3단계 글리치 모델은 비Noisy 로만 학습됨)."""
    if prob_test is not None and prob_test >= S.STAGE12_THRESHOLD:
        return 'test'
    noisy = prob_noisy is not None and prob_noisy >= S.STAGE12_THRESHOLD
    if n_glitch_in_range > 0 and not noisy:
        return 'glitch'
    if prob_bkg is not None and prob_bkg >= S.STAGE12_THRESHOLD:
        return 'bkg_anomaly'
    if noisy:
        return 'noisy'
    if n_edge > 0:
        return 'edge'
    return 'clean'


# ---------------------------------------------------------------- JSON 안전 변환
def _f(v, nd=6):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _curve(x, y, nd=5):
    return {'x': [_f(v, nd) for v in x], 'y': [_f(v, nd) for v in y]}


def _k_of(e, e0):
    if e0 is None:
        return None
    de = float(e) - float(e0)
    return S.K_FROM_EV * math.sqrt(de) if de > 0 else 0.0


# ---------------------------------------------------------------- 본체
def analyze(data, slot, item=None, norm=None, include_curves=True):
    """한 문서(data)를 분석한다.

    data  : parse_upload() 결과 — {'FileName','Column Names','scan_data','Scanning Mode',...}
    slot  : registry.load_model() 결과
    item  : None(0단계 모델이 고름) 또는 'transmission'|'fluorescence_if'|'fluorescence_me4sum'
    norm  : 정규화 파라미터 덮어쓰기(문자열 값) — 지정하지 않은 키는 리뷰 화면 기본값
    예외는 호출부가 'error' 결과로 바꾼다. 제외 대상은 predicted_category='excluded' 로 돌려준다.
    """
    t0 = time.monotonic()
    row = {'file_name': data.get('FileName'), 'scanning_mode': data.get('Scanning Mode'),
           'warnings': []}

    reason = exclusion_reason(data)
    if reason:
        row.update(predicted_category='excluded', exclude_reason=reason,
                   elapsed_sec=round(time.monotonic() - t0, 2))
        return row

    # ---- 0단계
    if item:
        scan = data.get('scan_data') or []
        cols = data.get('Column Names') or (list(scan[0].keys()) if scan else [])
        valid = get_valid_item_candidates(cols)
        pick = next((c for c in valid if c['name'] == item), None)
        if pick is None:
            raise ValueError(tx("이 파일에서 계산할 수 없는 Item 입니다: %s (가능: %s)")
                             % (item, ", ".join(c['name'] for c in valid)))
        conf, low, probs, note, src = None, False, {}, tx("사용자가 지정한 Item"), 'user'
    else:
        pick, conf, low, probs, note = choose_item(data, slot)
        if pick is None:
            raise ValueError(note)
        src = 'stage0' if slot.get('stage0') is not None else 'default'
    main = _item_main(pick)
    row.update(item_name=pick['name'], item_source=src, item_confidence=_f(conf),
               item_low_confidence=bool(low), stage0_probs={k: _f(v) for k, v in probs.items()},
               stage0_note=note, item_main=main,
               valid_items=[c['name'] for c in get_valid_item_candidates(
                   data.get('Column Names') or [])])
    if low:
        row['warnings'].append(tx("Item 확신도가 낮습니다 — 직접 확인하세요."))

    # ---- 리뷰 화면과 같은 곡선: 정규화 μ(E)
    norm_settings = dict(S.DEFAULT_NORM_SETTINGS)
    norm_settings.update({k: str(v) for k, v in (norm or {}).items() if v is not None})
    d1 = dict(data)       # e0/edge_step 부작용이 원본에 남지 않게
    x, y, err = process_xafs_data(d1, main, norm_settings, tab_idx=1)
    if not len(x) or len(x) < S.MIN_POINTS:
        if err:
            raise ValueError(err)
        raise Excluded(tx("포인트 부족(%d < %d)") % (len(x), S.MIN_POINTS))
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    e0 = d1.get('e0')
    row.update(n_points=int(len(x)), e0=_f(e0, 3), edge_step=_f(d1.get('edge_step')),
               norm_settings=norm_settings)

    i0_x, i0_vals = extract_raw_channel(data, main, channel='Numerator')
    i0_for_feat = i0_vals if len(i0_x) == len(x) else None

    # ---- 1·2·2b단계 (스펙트럼 단위)
    prob_test = prob_noisy = prob_bkg = None
    feat = compute_spectrum_features(x, y, i0_for_feat, data.get('Scanning Mode'))
    if feat is not None:
        names = slot.get('spectrum_features') or []
        X = [[feat.get(n, np.nan) for n in names]]
        if slot.get('stage1') is not None:
            prob_test = float(slot['stage1'].predict_proba(X)[0][1])
        if slot.get('stage2') is not None:
            prob_noisy = float(slot['stage2'].predict_proba(X)[0][1])
        if slot.get('stage2b_bkg_anomaly') is not None:      # 다른 모델로 채우지 않는다
            prob_bkg = float(slot['stage2b_bkg_anomaly'].predict_proba(X)[0][1])
    row.update(prob_test=_f(prob_test), prob_noisy=_f(prob_noisy), prob_bkg_anomaly=_f(prob_bkg),
               bkg_status='evaluated' if prob_bkg is not None else 'unevaluated')
    if prob_bkg is None:
        row['warnings'].append(tx("이 모델의 배경 이상(2b)은 학습 사례가 너무 적어(양성 부족) 평가하지 않았습니다.")
                               if slot.get('stage2b_unreliable') else tx("이 모델에는 배경 이상(2b) 단계가 없어 평가하지 않았습니다."))

    # ---- 3단계 (포인트 단위) — 진짜 k-space feature 는 두 모델이 공유해 한 번만 계산
    threshold = slot.get('stage3_threshold', 0.98)
    glitch_all, glitch_idx, edge_pts, edge_idx, in_range = [], [], [], [], []
    if slot.get('stage3') is not None or slot.get('stage3_edge') is not None:
        kfeats = compute_true_kspace_point_features(x, y)
        pt_names = slot.get('point_features') or []
        if slot.get('stage3') is not None:
            rows_g = compute_point_features(x, y, i0_for_feat,
                                            energy_recurrence=slot.get('stage3_energy_recurrence'),
                                            kspace_feats=kfeats)
            if rows_g:
                Xg = [[f.get(n, np.nan) for n in pt_names] for _, f in rows_g]
                probs_g = hybrid_glitch_probs(slot['stage3'], slot.get('stage3_novel'), Xg, pt_names, threshold,
                                              slot.get('stage3_novel_threshold', GLITCH_NOVEL_THRESHOLD),   # 혼합 설계(2026-11-16)
                                              cnn=slot.get('stage3_novel_cnn'), mu=y, point_idx=[i for i, _ in rows_g])   # 새 에너지 구역은 CNN(v17~)
                for (i, _), p in zip(rows_g, probs_g):
                    if p >= S.CANDIDATE_MIN_PROB:
                        glitch_all.append((int(i), float(p)))
                    if p >= threshold:
                        glitch_idx.append(int(i))
        if slot.get('stage3_edge') is not None:
            rows_e = compute_point_features(
                x, y, i0_for_feat,
                energy_recurrence=slot.get('stage3_edge_energy_recurrence'), kspace_feats=kfeats)
            if rows_e:
                Xe = [[f.get(n, np.nan) for n in pt_names] for _, f in rows_e]
                pred = slot['stage3_edge'].predict(Xe)
                try:
                    pe = slot['stage3_edge'].predict_proba(Xe)[:, 1]
                except Exception:
                    pe = [None] * len(pred)
                for (i, _), flag, p in zip(rows_e, pred, pe):
                    if flag:
                        edge_idx.append(int(i))
                        edge_pts.append((int(i), p))
                if edge_idx:                     # 형광(PIPS) 채널에 계단 증거가 없는 엣지 모델 후보는 뺀다(BL8C auto_review 와 같은 규칙)
                    try:
                        _kept = filter_model_edge_candidates(if_step_profile(data.get('scan_data'), data.get('Column Names')),
                                                             {i: float(x[i]) for i in edge_idx})
                        edge_idx = [i for i in edge_idx if i in _kept]
                        edge_pts = [(i, p) for i, p in edge_pts if i in _kept]
                    except Exception:
                        pass

    # 형광(PIPS, Ch3 IF) 채널에서 계단이 확인된 글리치 후보는 이종 엣지 후보로 옮긴다(BL8C 리뷰 화면·자동 리뷰와 같은 규칙).
    suspect_map = {}
    if glitch_all:
        try:
            _prof = if_step_profile(data.get('scan_data'), data.get('Column Names'))
            suspect_map = edge_suspects(_prof, {i: float(x[i]) for i, _ in glitch_all})
        except Exception:
            suspect_map = {}
    moved = [i for i in glitch_idx if i in suspect_map]
    if moved:
        glitch_idx = [i for i in glitch_idx if i not in suspect_map]
        edge_idx = sorted(set(edge_idx) | set(moved))

    # 글리치 리뷰 구간(k ≤ 14) 밖 후보는 카테고리 집계에서 뺀다
    if glitch_idx and e0 is not None:
        for i in glitch_idx:
            k = _k_of(x[i], e0)
            if k is not None and k <= S.GLITCH_KSPACE_REVIEW_MAX:
                in_range.append(i)
    else:
        in_range = list(glitch_idx)

    row.update(glitch_threshold=_f(threshold), glitch_candidates=glitch_idx,
               n_glitch_candidates=len(glitch_idx), n_glitch_in_range=len(in_range),
               edge_candidates=edge_idx, n_edge_candidates=len(edge_idx))
    row['glitch_points'] = [{'i': i, 'energy': _f(x[i], 3), 'k': _f(_k_of(x[i], e0), 3), 'p': _f(p, 5),
                             'edge_suspect': i in suspect_map, 'if_step': _f(suspect_map.get(i), 1)}
                            for i, p in glitch_all]
    row['n_edge_from_glitch'] = len(moved)
    row['edge_points'] = [{'i': i, 'energy': _f(x[i], 3), 'k': _f(_k_of(x[i], e0), 3), 'p': _f(p, 5)}
                          for i, p in edge_pts]

    row['predicted_category'] = classify(prob_test, prob_noisy, prob_bkg, len(in_range), len(edge_idx))

    # ---- 그림용 곡선 (판정에는 쓰이지 않는다)
    if include_curves:
        row['curves'] = _curves(data, main, norm_settings, x, y, i0_x, i0_vals)
    row['elapsed_sec'] = round(time.monotonic() - t0, 2)
    return row


def _curves(data, main, norm_settings, x_norm, y_norm, i0_x, i0_vals):
    out = {'mu_norm': _curve(x_norm, y_norm)}
    try:
        rx, ry, _ = process_xafs_data(dict(data), main, {}, tab_idx=0)
        out['mu_raw'] = _curve(rx, ry)
    except Exception:
        out['mu_raw'] = None
    out['i0'] = _curve(i0_x, i0_vals) if len(i0_x) else None
    for key, tab in (('k', 2), ('r', 3)):
        try:
            cx, cy, err = process_xafs_data(dict(data), main, norm_settings, tab_idx=tab)
            out[key] = _curve(cx, cy) if len(cx) else None
            if not len(cx) and err:
                out[key + '_error'] = str(err)[:200]
        except Exception as e:           # 곡선 실패가 판정을 막으면 안 된다
            out[key] = None
            out[key + '_error'] = str(e)[:200]
    return out
