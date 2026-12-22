# -*- coding: utf-8 -*-
"""내보내기·Athena 프로젝트(.prj) 입출력 — 가능한 한 Larch(`create_athena`/`read_athena`)를 그대로 쓴다."""
import os

import numpy as np
from larch.io import create_athena, read_athena

from ..core.group import XafsGroup
from ..i18n import tx

_SKIP = {'filename', 'groups', 'header', 'journal'}


def _need_result(group):
    if group is None or group.result is None:
        raise ValueError(tx('분석 결과가 없는 그룹은 내보낼 수 없습니다.'))
    return group.result


def _header(group, extra=()):
    r, p = group.result, group.params
    lines = ['X-Tributary export (a companion to Demeter and Larch)', 'group: %s' % group.name, 'source: %s' % (group.filename or '(merged/imported)'),
             'mode: %s   E0: %.4f eV   edge_step: %.6g   energy_shift: %g eV' % (
                 group.mode, r.e0, r.edge_step, group.eshift or 0.0)]
    if p is not None:
        d = p.as_dict()
        lines.append('params: ' + ', '.join('%s=%s' % (k, d[k]) for k in d))
    lines.extend(extra)
    return '\n'.join(lines)


def write_columns(group, path, kind='norm', kweight=2):
    """ASCII 로 저장. kind: 'norm'(E 공간) / 'chi'(k 공간) / 'chir'(R 공간)."""
    r = _need_result(group)
    if kind == 'norm':
        cols = [('energy', r.energy), ('mu', r.mu), ('norm', r.norm), ('flat', r.flat), ('bkg', r.bkg),
                ('pre_edge', r.pre_edge), ('post_edge', r.post_edge)]
    elif kind == 'chi':
        k = np.asarray(r.k)
        cols = [('k', k), ('chi', r.chi), ('k%g*chi' % kweight, r.chi * k ** kweight), ('window', r.kwin)]
    elif kind == 'chir':
        cols = [('r', r.r), ('chir_mag', r.chir_mag), ('chir_re', r.chir_re), ('chir_im', r.chir_im)]
    else:
        raise ValueError(tx("kind 는 'norm' / 'chi' / 'chir' 중 하나"))
    arr = np.column_stack([np.asarray(v, dtype=float) for _, v in cols])
    np.savetxt(path, arr, header=_header(group) + '\n' + ' '.join(n for n, _ in cols), fmt='%.8g', encoding='utf-8')
    return path


def write_prj(groups, path):
    """Athena 프로젝트(.prj)로 저장 — Demeter Athena 에서 열 수 있다. 분석 결과가 있는 그룹만 담는다."""
    groups = [g for g in groups if g.result is not None]
    if not groups:
        raise ValueError(tx('저장할 분석 그룹이 없습니다.'))
    ap = create_athena(str(path))
    for g in groups:
        g.result.filename = g.name                # Athena 의 그룹 이름
        ap.add_group(g.result)
    ap.save()
    return path


def read_prj(path):
    """Athena 프로젝트(.prj) → [XafsGroup]. 원 μ(E)를 읽어 현재 기본 파라미터로 다시 분석하게 한다
    (프로젝트에 저장된 정규화 범위 등은 가져오지 않는다)."""
    a = read_athena(str(path), do_preedge=False, do_bkg=False, do_fft=False)
    out = []
    for name in dir(a):
        if name.startswith('_') or name in _SKIP:
            continue
        x = getattr(a, name)
        if hasattr(x, 'energy') and hasattr(x, 'mu'):
            e, mu = np.asarray(x.energy, dtype=float), np.asarray(x.mu, dtype=float)
            g = XafsGroup(name=name, filename=str(path), fmt='athena',
                          header={'athena_project': os.path.basename(str(path))},
                          columns=['energy', 'mu'], data=np.vstack([e, mu]))
            g.set_mode('mu')
            out.append(g)
    if not out:
        raise ValueError(tx('프로젝트에서 μ(E) 그룹을 찾지 못했습니다: %s') % os.path.basename(str(path)))
    return out
