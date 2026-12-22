# -*- coding: utf-8 -*-
"""Athena 설정 패널과 같은 파라미터로 Larch pre_edge / autobk / xftf / xftr 를 돌린다."""
from dataclasses import dataclass, asdict

import numpy as np
from larch import Group
from larch.xafs import pre_edge, autobk, xftf, xftr
from ..i18n import tx


@dataclass
class Params:
    # Normalization
    e0: float = None                 # None = 자동(e0_mode 로 찾음), 값이 있으면 직접 지정(입력·마우스 지정)
    e0_mode: str = 'deriv1'          # 자동 E0 검출 방식: deriv1 · deriv2 · half · header
    pre1: float = None               # pre-edge range, E0 기준 eV (None = 자동)
    pre2: float = None
    norm1: float = None              # normalization range, E0 기준 eV
    norm2: float = None
    nnorm: int = 3                   # Normalization order 1/2/3
    step: float = None               # Edge step 고정값 (None = 자동, Athena 의 "fix")
    flatten: bool = True
    # Background removal
    rbkg: float = 1.0
    bkg_kw: float = 1.0              # autobk k-weight
    bkg_kmin: float = 0.0
    bkg_kmax: float = None
    clamp_lo: str = 'none'           # none/weak/medium/strong/rigid
    clamp_hi: str = 'strong'
    # Forward FT
    kmin: float = 3.0
    kmax: float = None               # None = 데이터 끝 - 1
    dk: float = 1.0
    window: str = 'hanning'
    kweight: float = 2.0
    # Backward FT
    rmin: float = 1.0
    rmax: float = 3.0
    dr: float = 0.0
    rwindow: str = 'hanning'

    def as_dict(self):
        return asdict(self)


E0_MODES = (('deriv1', 'Max of 1st derivative (default)'),
            ('deriv2', 'Zero crossing of 2nd derivative'),
            ('half', 'Half of the edge step'),
            ('header', 'Nominal Eo (file header)'))


def merge_duplicate_energies(e, mu, tol=1e-3):
    """에너지가 같은(차이 tol eV 미만) 연속 점들을 한 점(평균)으로 합친다. 단계 스캔에서 모노크로메이터 읽기값이 같은 점이 반복되면
    (예: k-step 구간) 스플라인·보간이 0 간격 때문에 튀어 χ(k) 에 가짜 진동이 생기므로 분석 전에 합친다. (e, mu, 합친 점 수)"""
    e = np.asarray(e, dtype=float)
    if len(e) < 2 or np.all(np.diff(e) >= tol):
        return e, np.asarray(mu, dtype=float), 0
    order = np.argsort(e, kind='stable')
    e, mu = e[order], np.asarray(mu, dtype=float)[order]
    grp = np.concatenate([[0], np.cumsum(np.diff(e) >= tol)])
    n = np.bincount(grp)
    return np.bincount(grp, e) / n, np.bincount(grp, mu) / n, int(len(e) - len(n))


def detect_e0(energy, mu, mode='deriv1', header_e0=None):
    """자동 E0 검출. deriv1: Larch 기본(1차 미분 최대) · deriv2: 평활한 정규화 곡선의 2차 미분이 + → − 로 0 을 지나는 점(미분 최대 근처) ·
    half: 정규화 μ 가 0.5 를 처음 넘는 에너지 · header: 파일 머리말의 공칭 Eo. 실패하면 None(= Larch 기본값을 쓴다)."""
    mode = mode or 'deriv1'
    if mode == 'header':
        return float(header_e0) if header_e0 else None
    if mode not in ('deriv2', 'half'):
        return None
    e = np.asarray(energy, dtype=float)
    tmp = Group(energy=e.copy(), mu=np.asarray(mu, dtype=float).copy())
    pre_edge(tmp)                                           # Larch 기본 E0 와 정규화 곡선
    norm, e0 = np.asarray(tmp.norm), float(tmp.e0)
    try:
        if mode == 'half':
            idx = np.where((norm >= 0.5) & (e >= e0 - 30.0))[0]
            if len(idx) == 0 or idx[0] == 0:
                return None
            i = idx[0]
            return float(np.interp(0.5, [norm[i - 1], norm[i]], [e[i - 1], e[i]]))
        n = 5                                               # deriv2: 이동평균으로 평활한 뒤 2차 미분
        sm = np.convolve(norm, np.ones(n) / n, mode='same')
        d2 = np.gradient(np.gradient(sm, e), e)
        win = np.where(np.abs(e - e0) <= 30.0)[0]
        best = None
        for i in win[:-1]:
            if d2[i] > 0 >= d2[i + 1]:                      # + → − 교차
                x = e[i] + (e[i + 1] - e[i]) * d2[i] / (d2[i] - d2[i + 1])
                if best is None or abs(x - e0) < abs(best - e0):
                    best = float(x)
        return best
    except Exception:
        return None


_CLAMP = {'none': 0, 'slight': 1, 'weak': 5, 'medium': 20, 'strong': 100, 'rigid': 1000}


def _drop_none(d):
    return {k: v for k, v in d.items() if v is not None}


def analyze(group, params=None):
    """group.energy/mu 로부터 정규화·배경제거·FT 를 계산해 group.result 에 넣고 돌려준다."""
    p = params or group.params or Params()
    if group.energy is None or len(group.energy) < 20:
        raise ValueError(tx('분석할 점이 너무 적습니다.'))
    e_arr, mu_arr, n_merged = merge_duplicate_energies(np.array(group.energy, dtype=float) + float(group.eshift or 0.0),
                                                       np.array(group.mu, dtype=float))
    g = Group(energy=e_arr, mu=mu_arr, filename=group.name)

    e0_use = p.e0 if p.e0 is not None else detect_e0(g.energy, g.mu, p.e0_mode, group.e0_header)
    pre_kw = dict(e0=e0_use, pre1=p.pre1, pre2=p.pre2, norm1=p.norm1, norm2=p.norm2, nnorm=p.nnorm, step=p.step)
    pre_edge(g, **_drop_none(pre_kw))
    span = float(g.energy.max() - g.e0)                      # 정규화 범위는 데이터의 마지막 점(E0 기준)을 넘지 못한다
    d = g.pre_edge_details
    if span > 0 and d is not None and (d.norm2 is not None and d.norm2 > span or d.norm1 is not None and d.norm1 >= span):
        pre_kw['e0'] = g.e0
        pre_kw['norm2'] = min(p.norm2, span) if p.norm2 is not None else span
        if p.norm1 is not None and p.norm1 >= pre_kw['norm2']:
            pre_kw['norm1'] = None
        pre_edge(g, **_drop_none(pre_kw))
    if not p.flatten:
        g.flat = g.norm

    kmax_data = float(np.sqrt(0.262468 * max(g.energy.max() - g.e0, 1.0)))
    group.note = ''
    last_err = None
    # 요청한 high clamp 로 먼저 시도하고, 수렴하지 않으면(Larch 가 공분산을 못 구해 TypeError 등으로 끝남)
    # 'slight'(Larch 기본값) → 'none' 순으로 낮춰 재시도한다. 실제 데이터(ME-4 스캔)에서 'strong' 이상이 실패했고,
    # 실패한 시도는 한 번에 ~3초가 걸리므로 중간 단계(weak·medium)는 건너뛴다(같은 데이터에서 함께 실패했다).
    chain = [p.clamp_hi] + [c for c in ('slight', 'none') if _CLAMP[c] < _CLAMP[p.clamp_hi]]
    hint = group.clamp_hint                                   # 이전에 알아낸 (요청값, 성공값) — 값을 고칠 때마다 3초를 낭비하지 않는다
    if hint and hint[0] == p.clamp_hi and hint[1] != p.clamp_hi:
        chain = [hint[1]] + [c for c in chain[1:] if _CLAMP[c] < _CLAMP[hint[1]]]
    for hi in chain:
        try:
            autobk(g, **_drop_none(dict(rbkg=p.rbkg, kweight=p.bkg_kw, kmin=p.bkg_kmin, kmax=p.bkg_kmax,
                                        clamp_lo=_CLAMP[p.clamp_lo], clamp_hi=_CLAMP[hi])))
            if hi != p.clamp_hi:
                group.note = (tx("high clamp '%s' 에서 배경 제거가 수렴하지 않아 '%s' 로 낮춰 계산했습니다.") % (p.clamp_hi, hi))
                group.clamp_hint = (p.clamp_hi, hi)
            else:
                group.clamp_hint = None
            last_err = None
            break
        except (TypeError, ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            last_err = e
    if last_err is not None:
        raise ValueError(tx('배경 제거(autobk)가 수렴하지 않았습니다(%s). 흡수단 점프가 너무 작거나 선택한 모드(%s)의 '
                         '신호가 맞지 않을 수 있습니다. Mode 를 바꿔 보세요.') % (type(last_err).__name__, group.mode))

    if n_merged:
        group.note = (group.note + ' ' if group.note else '') + tx('같은 에너지의 점 %d개를 평균해 합쳤습니다(단계 스캔의 반복 읽기값).') % n_merged
    kmax = p.kmax if p.kmax is not None else max(p.kmin + 1.0, kmax_data - 1.0)
    xftf(g, kmin=p.kmin, kmax=kmax, dk=p.dk, window=p.window, kweight=p.kweight)
    xftr(g, rmin=p.rmin, rmax=p.rmax, dr=p.dr, window=p.rwindow, kweight=p.kweight)

    group.params, group.result, group.kmax_used = p, g, kmax
    if not group.element:                    # 한 번 정하면 E0 가 변해도(예: Energy shift) 유지
        # 산화물은 흡수단이 수~십수 eV 이동해 E0 만으로는 이웃 원소와 헷갈린다(Fe2O3 7126.8 → Nd L1).
        # 8C 헤더의 공칭 Eo 가 있으면 그것으로 추정한다.
        group.element, group.edge = guess_element_edge(group.e0_header or g.e0)
    return g


def guess_element_edge(e0):
    """에너지(eV)에서 원소·흡수단을 추정한다(xraydb). 실패하면 빈 문자열."""
    try:
        from xraydb import guess_edge
        el, edge = guess_edge(float(e0), edges=('K', 'L3'))
        return el or '', edge or ''
    except Exception:
        return '', ''
