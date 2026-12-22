# -*- coding: utf-8 -*-
"""형광(PIPS) 채널로 "글리치 후보"가 실은 **이종 엣지**인지 가려내는 증거 — 읽기 전용 순수 계산.

배경(2026-11-12, 사용자: Ch3 (IF)는 PIPS 검출기)
  글리치는 한 점(또는 몇 점)이 튀었다 돌아오는 스파이크이고, 다른 원소의 흡수단은 그 점을 경계로
  **신호 수준이 계속 바뀌는 계단**이다. 정규화 μ(E) 한 곡선만 보는 3단계 모델은 둘을 자주 혼동한다
  (Mn K-edge 파일에서 Fe K 엣지 위 후보를 글리치로 올린 사례). 형광 IF/I0 채널의 계단 지속성은
  정식 코퍼스에서 이종 엣지 마킹 145점 대 글리치 마킹 2,660점을 **AUC 0.952**로 갈랐다(투과 ln(I0/It)는 0.783).
  - 마킹 점 기준: IF 계단 ≥ 40 이면 진짜 글리치의 1.2% 가 걸리고 이종 엣지의 68% 를 덮는다.
  - **후보 단위 검증(차수 hold-out, 글리치 모델 후보 p ≥ 0.98 의 2,222점)이 임계값을 정한다**: ≥ 40 에서 "엣지로 옮겨지는"
    31점 중 61%(19점)가 **진짜 글리치**였다 — 후보 중 엣지 혼동은 18점(0.8%)뿐이라 마킹 점 기준의 낮은 오인율(1.2%)이 곧 후보에서도
    안전하다는 뜻이 아니었다. ≥ 60 에서는 옮겨지는 8점 중 진짜 글리치 0점(엣지 근처 5, 그 밖 3), ≥ 80 에서는 4점 중 0점.
    그래서 60 을 쓴다(엣지 근처 후보 18점 중 5점을 잡는다 — 재현율은 낮지만 진짜 글리치를 엣지로 오인하지 않는 쪽을 택함).
  - 표 엣지(xraydb) 근접만으로는 쓸 수 없다 — 진짜 글리치의 41.9% 가 같은 창에 걸린다. 계단 조건이 핵심.

용도: 글리치 후보가 이 증거를 만족하면 후보를 글리치 대신 **"이종 엣지 후보"**로 보여 준다(숨기지 않는다).
라벨을 자동으로 확정하지 않고, 학습 데이터에도 쓰지 않는다 — 리뷰어 화면의 힌트일 뿐이다.
"""
import numpy as np

IF_STEP_THRESHOLD = 60.0     # 이 이상이면 "그 점을 경계로 IF/I0 수준이 계속 바뀐다"고 본다(후보 단위 검증으로 40 → 60, 아래 참고)
STEP_WINDOW = 8              # 점 앞뒤로 중앙값을 재는 점 수
NEIGHBOR_PTS = 3             # 후보 점 주변 ±N 점 중 최대 계단을 쓴다(마킹이 엣지 계단 위로 몇 점 어긋나는 것 흡수)
MATCH_EV = 2.0               # 후보 에너지를 원시 행에 대응시킬 때 허용하는 거리
MIN_JUMP_FRAC = 0.01         # 수준 변화가 IF/I0 전체 범위의 1% 미만이면 잡음/연결 안 된 채널로 본다


def _find_col(col_names, token):
    for i, c in enumerate(col_names):
        if token in str(c):
            return i
    return None


def _signal_step_profile(en, y):
    """(에너지 오름차순 en, 신호 y) → (en, 점별 계단 지속성 z). 점 수가 모자라거나 신호 변화가 없으면 None."""
    n = len(en)
    if n < 40:
        return None
    y_range = float(np.max(y) - np.min(y))
    if not np.isfinite(y_range) or y_range <= 0:
        return None
    d1 = np.diff(y)
    noise = float(np.median(np.abs(d1 - np.median(d1))) * 1.4826 / np.sqrt(2.0)) + 1e-12
    z = np.zeros(n)
    for i in range(n):
        a, b = y[max(0, i - STEP_WINDOW):i], y[i + 1:i + 1 + STEP_WINDOW]
        if len(a) >= 3 and len(b) >= 3:
            jump = abs(np.median(b) - np.median(a))
            z[i] = jump / noise if jump >= MIN_JUMP_FRAC * y_range else 0.0
    # 주변 ±NEIGHBOR_PTS 점의 최대(후보가 계단 위에서 몇 점 어긋나도 잡도록)
    zmax = np.array([z[max(0, i - NEIGHBOR_PTS):min(n, i + NEIGHBOR_PTS + 1)].max() for i in range(n)])
    return en, zmax


def _raw_channels(scan_data, col_names):
    """(에너지, I0, IT, IF) — 에너지 오름차순, I0>0 인 유효 점만. 필요한 열이 없으면 None."""
    if not scan_data or not col_names:
        return None
    ci0, cit, cif = _find_col(col_names, '(I0)'), _find_col(col_names, '(IT)'), _find_col(col_names, '(IF)')
    if ci0 is None:
        return None
    try:
        en = np.array([r.get(col_names[0]) for r in scan_data], dtype=float)
        i0 = np.array([r.get(col_names[ci0]) for r in scan_data], dtype=float)
        it = (np.array([r.get(col_names[cit]) for r in scan_data], dtype=float) if cit is not None
              else np.full(len(en), np.nan))
        iff = (np.array([r.get(col_names[cif]) for r in scan_data], dtype=float) if cif is not None
               else np.full(len(en), np.nan))
    except Exception:
        return None
    o = np.argsort(en, kind='stable')
    return en[o], i0[o], it[o], iff[o]


def if_step_profile(scan_data, col_names):
    """원시 scan_data 에서 (에너지, 점별 형광 IF/I0 계단 지속성 z) 를 만든다. IF 또는 I0 열이 없으면 None.
    계단 z = |중앙값(뒤 8점) − 중앙값(앞 8점)| / 강건 점간 잡음 — 스파이크는 되돌아와 작고 계단은 크다."""
    ch = _raw_channels(scan_data, col_names)
    if ch is None:
        return None
    en, i0, _, iff = ch
    ok = np.isfinite(en) & np.isfinite(i0) & np.isfinite(iff) & (i0 > 0)
    if ok.sum() < 40:
        return None
    return _signal_step_profile(en[ok], iff[ok] / i0[ok])


def t_step_profile(scan_data, col_names):
    """투과 ln(I0/It) 계단 지속성 프로파일(위와 같은 형식). 투과 열이 없으면 None."""
    ch = _raw_channels(scan_data, col_names)
    if ch is None:
        return None
    en, i0, it, _ = ch
    ok = np.isfinite(en) & np.isfinite(i0) & np.isfinite(it) & (i0 > 0) & (it > 0)
    if ok.sum() < 40:
        return None
    return _signal_step_profile(en[ok], np.log(i0[ok] / it[ok]))


def aligned_steps(profile, energies):
    """점 에너지 배열에 프로파일을 대응시킨 z 배열(대응하는 원시 점이 없으면 NaN) — 모델 feature 용."""
    energies = np.asarray(energies, dtype=float)
    out = np.full(len(energies), np.nan)
    if profile is None:
        return out
    en, z = profile
    j = np.clip(np.searchsorted(en, energies), 0, len(en) - 1)
    jl = np.clip(j - 1, 0, len(en) - 1)
    pick = np.where(np.abs(en[jl] - energies) < np.abs(en[j] - energies), jl, j)
    ok = np.abs(en[pick] - energies) <= MATCH_EV
    out[ok] = z[pick[ok]]
    return out


def step_at(profile, energy):
    """후보 에너지에서의 IF 계단 z. 대응하는 원시 점이 없으면 None."""
    if profile is None:
        return None
    en, z = profile
    j = int(np.searchsorted(en, energy))
    j = min(max(j, 0), len(en) - 1)
    if j > 0 and abs(en[j - 1] - energy) < abs(en[j] - energy):
        j -= 1
    if abs(en[j] - energy) > MATCH_EV:
        return None
    return float(z[j])


# 🟢 [추가, 2026-11-24] 이종 엣지 **모델 후보**의 오탐 후처리 — 후보 점에서 PIPS(IF/I0) 계단 z 가 이 값 미만이면 후보에서 뺀다(증거가 없는 파일은 그대로).
# 정식 코퍼스 5-fold out-of-fold(예측 507점: TP 223 / FP 284, Job list J-12): 점의 계단 z 중앙값이 진짜 엣지 94.6 · 오탐 20.8 · 무작위 음성 11.5 였고,
# z≥20 만 인정하면 P 0.440→0.575, R 0.829→0.766, F1 0.575→0.657(z≥10 0.594, ≥15 0.615, ≥30 0.615, ≥40 0.602 — 곡선이 매끄럽다).
# 임계값을 같은 데이터에서 골랐으므로 새 리뷰가 쌓이면 다시 확인할 것. 글리치→엣지 옮김 규칙(IF_STEP_THRESHOLD=60)과는 별개다 — 이건 모델이 이미 엣지로 본 점을 거른다.
EDGE_MODEL_MIN_STEP = 20.0


def filter_model_edge_candidates(profile, energies, min_step=EDGE_MODEL_MIN_STEP):
    """이종 엣지 모델 후보(energies: {점 인덱스: 에너지}) 중 PIPS 계단 증거가 있는 것만 남긴 인덱스 집합.
    profile 이 없거나(IF/I0 채널 없음) 그 에너지에 대응하는 원시 점이 없으면 **걸러내지 않고 그대로 둔다**(증거가 없는 것은 근거 없이 버리지 않는다)."""
    kept = set()
    for i, e in energies.items():
        z = step_at(profile, e) if profile is not None else None
        if z is None or z >= min_step:
            kept.add(i)
    return kept


def edge_suspects(profile, energies, threshold=IF_STEP_THRESHOLD):
    """energies: {키: 에너지(eV)} → {키: IF 계단 z} 중 threshold 이상인 것만."""
    out = {}
    if profile is None:
        return out
    for k, e in energies.items():
        s = step_at(profile, e)
        if s is not None and s >= threshold:
            out[k] = s
    return out
