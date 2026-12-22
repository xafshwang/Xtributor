# -*- coding: utf-8 -*-
"""X-Tributary 프로젝트 파일 — Athena(데이터 그룹)와 Artemis(모델·변수·경로 입력)를 한 파일에 담거나 따로 저장한다.

· 통합 프로젝트 `.xtrib`  : zip(project.json + arrays.npz). 데이터 그룹(원자료·열 지정·분석 파라미터·글리치 표시·체크/현재 행)과
                              Artemis 상태(모델 목록: CIF 텍스트·껍질·Variables·경로 입력·Fit 설정)를 모두 담는다.
· Artemis 단독 `.xart`    : 같은 zip 에서 그룹 없이 Artemis 만. 사람이 읽거나 다른 도구(Demeter·FEFF)에 가져갈 수 있는 보조 파일
                              (모델마다 CIF · feff.inp · variables.txt)을 함께 넣는다.
· Athena 호환            : 기존 `write_prj`(Athena `.prj`) 를 쓴다 — Demeter Athena 에서 열린다.
피팅 결과(Fit)와 AI 판독 결과는 저장하지 않는다(불러온 뒤 다시 돌리면 된다).
"""
import io
import json
import zipfile
from dataclasses import asdict, fields

import numpy as np

from .analysis import Params
from .columns import ColumnSpec
from .group import XafsGroup
from ..i18n import tx

VERSION = 1
KIND_FULL, KIND_ARTEMIS = 'x-tributary-project', 'x-tributary-artemis'

_SCALARS = ('name', 'filename', 'fmt', 'columns', 'mode', 'e0_header', 'kmax_used', 'eshift', 'mult', 'yoff', 'frozen',
            'element', 'edge', 'note', 'marked_e', 'removed_e')


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1, default=_jsonable)


def _fieldnames(cls):
    return {f.name for f in fields(cls)}


def group_to_state(g, i, arrays):
    """XafsGroup → JSON 가능한 dict (배열은 arrays 에 g{i}_… 로 담는다)."""
    d = {k: getattr(g, k) for k in _SCALARS}
    d['header'] = dict(g.header or {})
    d['params'] = asdict(g.params) if g.params is not None else None
    d['spec'] = asdict(g.spec) if g.spec is not None else None
    for key, arr in (('data', g.data), ('energy', g.energy), ('mu', g.mu)):
        if arr is not None:
            arrays['g%d_%s' % (i, key)] = np.asarray(arr, dtype=float)
    if g._pre_removal is not None:
        arrays['g%d_pre_e' % i], arrays['g%d_pre_mu' % i] = (np.asarray(a, dtype=float) for a in g._pre_removal)
    return d


def state_to_group(d, i, arrays):
    g = XafsGroup(name=d.get('name', 'group%d' % i))
    for k in _SCALARS:
        if k in d:
            setattr(g, k, d[k])
    g.header = d.get('header') or {}
    g.columns = list(d.get('columns') or [])
    g.marked_e, g.removed_e = list(d.get('marked_e') or []), list(d.get('removed_e') or [])
    pd = d.get('params')
    g.params = Params(**{k: v for k, v in pd.items() if k in _fieldnames(Params)}) if pd else None
    sd = d.get('spec')
    g.spec = ColumnSpec(**{k: v for k, v in sd.items() if k in _fieldnames(ColumnSpec)}) if sd else None
    for key in ('data', 'energy', 'mu'):
        name = 'g%d_%s' % (i, key)
        if name in arrays:
            setattr(g, key, np.array(arrays[name]))
    if 'g%d_pre_e' % i in arrays:
        g._pre_removal = (np.array(arrays['g%d_pre_e' % i]), np.array(arrays['g%d_pre_mu' % i]))
    return g


def write_project(path, groups=None, artemis=None, ui=None, extras=None):
    """프로젝트를 zip 으로 쓴다. groups 가 None 이면 Artemis 단독 파일(.xart). extras: {zip 안 경로: 텍스트}(보조 파일)."""
    arrays = {}
    doc = dict(kind=KIND_FULL if groups is not None else KIND_ARTEMIS, version=VERSION, ui=ui or {}, artemis=artemis)
    if groups is not None:
        doc['groups'] = [group_to_state(g, i, arrays) for i, g in enumerate(groups)]
    with zipfile.ZipFile(str(path), 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('project.json', _dump(doc))
        if arrays:
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            z.writestr('arrays.npz', buf.getvalue())
        for name, text in (extras or {}).items():
            z.writestr(name, text)
    return path


def read_project(path):
    """프로젝트 zip → dict(kind, groups[XafsGroup], artemis, ui). 형식이 아니면 ValueError. 그룹은 아직 분석되지 않은 상태."""
    try:
        with zipfile.ZipFile(str(path)) as z:
            doc = json.loads(z.read('project.json').decode('utf-8'))
            arrays = {}
            if 'arrays.npz' in z.namelist():
                with np.load(io.BytesIO(z.read('arrays.npz'))) as npz:
                    arrays = {k: npz[k] for k in npz.files}
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as e:
        raise ValueError(tx('X-Tributary 프로젝트 파일이 아닙니다: %s') % e)
    if doc.get('kind') not in (KIND_FULL, KIND_ARTEMIS):
        raise ValueError(tx('X-Tributary 프로젝트 파일이 아닙니다.'))
    if int(doc.get('version', 0)) > VERSION:
        raise ValueError(tx('더 새로운 버전의 프로젝트 파일입니다(version %s).') % doc.get('version'))
    groups = [state_to_group(d, i, arrays) for i, d in enumerate(doc.get('groups') or [])]
    return dict(kind=doc['kind'], groups=groups, artemis=doc.get('artemis'), ui=doc.get('ui') or {})
