# -*- coding: utf-8 -*-
"""에너지 정렬(alignment) · 보정(calibration) — 기준시료(reference) 스펙트럼의 E0 로 데이터 그룹의 Energy shift 를 정한다.

Athena 의 Align data / Calibrate 와 같은 개념: 시료와 같이 잰 기준시료(금속 박막 등)의 흡수단(E0)을 표준 에너지에 맞추도록
시료 그룹의 eshift(분석 때 energy + eshift)를 정한다. 기준시료가 따로 없으면 그룹 자신의 E0 를 쓴다.
"""


def raw_e0(group):
    """shift 를 적용하기 전(측정한 에너지축)의 E0. 분석 결과가 없으면 None."""
    r = getattr(group, 'result', None)
    if r is None or getattr(r, 'e0', None) is None:
        return None
    return float(r.e0) - float(group.eshift or 0.0)


def edge_energy(group):
    """그룹의 원소·흡수단에 해당하는 표준(표 값) 흡수단 에너지(eV) — (에너지, '원소 흡수단') 또는 (None, '')."""
    try:
        from xraydb import xray_edge
        from .analysis import guess_element_edge
        el, ed = group.element, group.edge
        if not el or not ed:
            e0 = raw_e0(group)
            el, ed = guess_element_edge(e0) if e0 is not None else ('', '')
        if el and ed:
            return float(xray_edge(el, ed).energy), '%s %s' % (el, ed)
    except Exception:
        pass
    return None, ''


def default_reference(group, groups):
    """시료 그룹과 같이 읽힌 기준시료 그룹('<이름>_ref')이 있으면 그것, 없으면 그룹 자신."""
    for g in groups:
        if g.name == group.name + '_ref':
            return g
    return group


def compute_shifts(rows, target):
    """rows: [(그룹, 기준 그룹)] → {그룹: 새 eshift}. shift = target − (기준의 측정 E0). 기준 E0 를 모르면 그 그룹은 뺀다."""
    out = {}
    for g, ref in rows:
        e0 = raw_e0(ref)
        if e0 is not None:
            out[g] = float(target) - e0
    return out
