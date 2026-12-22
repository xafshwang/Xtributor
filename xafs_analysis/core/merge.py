# -*- coding: utf-8 -*-
"""그룹 병합 — Larch `merge_groups` 로 공통 에너지축에 올려 평균한다(Athena 의 Merge 와 같은 개념)."""
import numpy as np
from larch import Group
from larch.io import merge_groups

from .group import XafsGroup
from ..i18n import tx

KINDS = ('mu', 'norm')          # 병합 대상: 원 μ(E) / 정규화된 μ(E)
MAX_E0_SPREAD = 30.0            # eV — 이보다 E0 가 벌어지면 서로 다른 원소·흡수단으로 보고 거부


def merge_xafs(groups, kind='mu', name=None):
    """분석이 끝난 그룹 2개 이상 → 병합된 새 XafsGroup(mode='mu').

    kind='norm' 이면 각 그룹의 정규화 μ(E)를 평균한다(두께·농도가 다른 스펙트럼을 합칠 때).
    입력 그룹은 바꾸지 않는다. 병합 그룹의 header 에 출처·표준편차가 남는다.
    """
    groups = list(groups)
    if kind not in KINDS:
        raise ValueError(tx('kind 는 %s 중 하나') % (KINDS,))
    if len(groups) < 2:
        raise ValueError(tx('병합하려면 그룹을 2개 이상 선택하세요.'))
    if any(g.result is None for g in groups):
        raise ValueError(tx('분석이 끝나지 않은 그룹이 있습니다.'))
    e0s = [float(g.result.e0) for g in groups]
    if max(e0s) - min(e0s) > MAX_E0_SPREAD:
        raise ValueError(tx('E0 가 %.0f eV 이상 차이 납니다(%s). 같은 원소·흡수단의 스펙트럼만 병합할 수 있습니다.')
                         % (MAX_E0_SPREAD, ', '.join('%s %.1f' % (g.name, e) for g, e in zip(groups, e0s))))
    lg = [Group(energy=np.array(g.result.energy), **{kind: np.array(getattr(g.result, kind))}, filename=g.name)
          for g in groups]
    m = merge_groups(lg, xarray='energy', yarray=kind)
    y = np.asarray(getattr(m, kind), dtype=float)
    e = np.asarray(m.energy, dtype=float)
    out = XafsGroup(name=name or 'merge_%d' % len(groups), filename='', fmt='merged',
                    header={'merged_from': [g.name for g in groups], 'merge_kind': kind},
                    columns=['energy', 'mu'], data=np.vstack([e, y]))
    out.set_mode('mu')
    out.element, out.edge = groups[0].element, groups[0].edge
    std = getattr(m, '%s_std' % kind, None)
    out.header['std_max'] = float(np.nanmax(std)) if std is not None else None
    return out
