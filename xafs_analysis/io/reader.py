# -*- coding: utf-8 -*-
"""데이터 읽기 — Larch `larch.io` 리더를 그대로 쓰고, PAL 8C 원본만 열 이름을 바로잡는다.

Larch `read_ascii`는 8C 헤더 `Ch1 (I0)` 를 `ch1`,`_i0` 두 열 이름으로 쪼개 열 이름이 어긋난다.
그래서 8C 형식(`Energy(eV)` 헤더)이면 `labels=` 로 열 이름을 명시한다.
"""
import os
import re

from larch.io import read_ascii, guess_filereader

from ..core.columns import ColumnSpec, infer_specs
from ..core.group import XafsGroup
from ..i18n import tx

# 8C 원본 열 머리글 → 표준 이름
_8C_CHANNELS = {'i0': 'i0', 'it': 'it', 'if': 'iff', 'ir': 'ir', 'im': 'im'}


class ReadError(Exception):
    """사용자가 고칠 수 있는 입력 문제."""


def _read_text(path):
    raw = open(path, 'rb').read()
    for enc in ('utf-8', 'cp949'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='ignore')


def parse_8c_header(text):
    """8C 원본의 열 이름 목록과 메타데이터를 읽는다. 8C 형식이 아니면 (None, {})."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith('Energy(eV)'):
            cols = [c.strip() for c in ln.strip().split('\t')]
            labels = ['energy']
            for c in cols[1:]:
                m = re.search(r'\(([^)]+)\)\s*$', c)
                key = (m.group(1) if m else c).strip().lower()
                labels.append(_8C_CHANNELS.get(key, re.sub(r'\W+', '_', key)))
            meta = {}
            for h in lines[:i]:
                for part in h.split('\t'):
                    if ':' in part:
                        k, _, v = part.partition(':')
                        meta[k.strip().rstrip(':')] = v.strip()
            return labels, meta
    return None, {}


def read_group(path, mode=None, spec=None):
    """파일 하나를 읽어 XafsGroup 을 돌려준다(= read_table + build_group).

    mode: 'transmission' | 'fluorescence' | 'fluorescence_me4' | 'reference' | 'mu' | None (자동)
    spec: ColumnSpec — 열 선택 대화상자의 지정(주면 mode 보다 우선, mode='custom')
    """
    return build_group(read_table(path), mode=mode, spec=spec)


def read_table(path):
    """파일을 읽어 열·헤더만 담은 XafsGroup(μ(E) 는 아직 없음)을 돌려준다. 열 선택 대화상자의 입력."""
    path = str(path)
    if not os.path.isfile(path):
        raise ReadError(tx('파일이 없습니다: %s') % path)
    labels, meta = parse_8c_header(_read_text(path))
    try:
        if labels:
            lg = read_ascii(path, labels=' '.join(labels))
            fmt = '8c'
        else:
            lg = read_ascii(path)
            fmt = guess_filereader(path) or 'ascii'
    except Exception as e:                       # larch 내부 예외를 사용자 오류로 접는다
        raise ReadError(tx('읽지 못했습니다(%s): %s') % (type(e).__name__, e))
    names = list(getattr(lg, 'array_labels', []) or [])
    if not names or lg.data.shape[1] < 5:
        raise ReadError(tx('수치 데이터가 너무 적습니다.'))

    g = XafsGroup(name=os.path.splitext(os.path.basename(path))[0], filename=path,
                  fmt=fmt, header=meta, columns=names, data=lg.data)
    if fmt == '8c':
        m = re.search(r'([\d.]+)', meta.get('Energy Origin(Eo)', ''))
        if m:
            g.e0_header = float(m.group(1))
    else:
        _canonicalize_columns(g)
    return g


def default_mode(g):
    """열 이름·헤더의 규칙으로 정하는 기본 모드. 규칙으로 정할 수 없으면 None."""
    if g.fmt == '8c':
        sm = g.header.get('Scanning Mode', '').lower()
        if 'me-4' in sm and 'me_4' in g.columns:
            return 'fluorescence_me4'          # IF 열은 ROI 가 맞지 않을 수 있어, ME-4 스캔은 다채널 합(All Ch)을 쓴다
        return 'fluorescence' if 'fluor' in sm else 'transmission'
    cols = set(g.columns)
    if {'i0', 'it'} <= cols:
        return 'transmission'
    if {'i0', 'iff'} <= cols:
        return 'fluorescence'
    if 'mu' in cols:
        return 'mu'
    return None


def spec_from_mode(g, mode):
    """모드 이름 → 같은 계산을 하는 ColumnSpec(열 선택 대화상자의 초기값). 열이 없으면 None."""
    idx = {c: i for i, c in enumerate(g.columns)}
    e = idx.get('energy', 0)
    pairs = {'transmission': (['i0'], ['it'], True), 'fluorescence': (['iff'], ['i0'], False),
             'fluorescence_me4': (['me_4'], ['i0'], False), 'reference': (['it'], ['ir'], True),
             'mu': (['mu'], [], False)}
    if mode not in pairs or any(c not in idx for c in pairs[mode][0] + pairs[mode][1]):
        return None
    num, den, ln = pairs[mode]
    return ColumnSpec(energy=e, numer=[idx[c] for c in num], denom=[idx[c] for c in den], ln=ln)


def suggest_specs(g, top=4):
    """대화상자에 보여 줄 제안 목록 [(점수, ColumnSpec, 근거)]. 이름·헤더 규칙의 기본값을 맨 앞에 둔다."""
    out = []
    dm = default_mode(g)
    base = spec_from_mode(g, dm) if dm else None
    if base is not None:
        out.append((99.0, base, tx('이름·헤더 규칙(%s)') % dm))
    seen = {(tuple(base.numer), tuple(base.denom)) for _, base, _ in out} if base else set()
    for sc, sp, why in infer_specs(g.data, list(g.columns), g.header, top=top + 1):
        if (tuple(sp.numer), tuple(sp.denom)) not in seen:
            out.append((sc, sp, why))
    return out[:top]


def match_mode(g, spec):
    """spec 이 이름 있는 모드(transmission 등)와 같은 계산이면 그 모드 이름, 아니면 None.
    열 선택 대화상자를 거쳐도 기본 조합이면 Mode 가 'custom' 이 아니라 원래 이름으로 남게 한다."""
    if spec.const != 1 or spec.invert or spec.units != 'eV' or spec.has_processing():
        return None          # 전처리·Rebin 이 있으면 이름 있는 모드로 대체할 수 없다
    for m in ('transmission', 'fluorescence', 'fluorescence_me4', 'reference', 'mu'):
        ref = spec_from_mode(g, m)
        if ref is not None and (ref.energy, ref.numer, ref.denom, ref.ln) == (spec.energy, spec.numer, spec.denom, spec.ln):
            return m
    return None


def apply_spec(g, spec):
    """열 지정을 그룹에 적용한다. 이름 있는 모드와 같으면 그 모드로, 아니면 mode='custom'."""
    m = match_mode(g, spec)
    if m is not None:
        g.spec = None
        g.set_mode(m)
    else:
        g.spec = spec.copy()
        g.set_mode('custom')
    return g


def build_group(g, mode=None, spec=None):
    """read_table 의 결과에 μ(E) 계산 방식을 적용한다. spec > mode > 이름·헤더 규칙 > 자동 추론 순."""
    if spec is not None:
        return apply_spec(g, spec)
    if mode is not None:
        g.set_mode(mode)
        return g
    dm = default_mode(g)
    if dm is not None:
        g.set_mode(dm)
        return g
    guesses = infer_specs(g.data, list(g.columns), g.header, top=1)       # 이름으로 정할 수 없을 때만 데이터 형태로 추론
    if guesses:
        g.spec = guesses[0][1]
        g.set_mode('custom')
        return g
    raise ReadError(tx('μ(E) 를 만들 열을 인식하지 못했습니다(열: %s). 에너지 열(단조 증가)과 i0·it·if·ir 또는 mu 열이 필요합니다.')
                    % ', '.join(map(str, g.columns)))


def build_reference(g, spec):
    """spec.use_ref 일 때 기준시료 채널(ref_numer/ref_denom)을 별도 그룹으로 만든다."""
    if not spec.use_ref:
        return None
    r = XafsGroup(name=g.name + '_ref', filename=g.filename, fmt=g.fmt, header=g.header, columns=g.columns,
                  data=g.data, e0_header=g.e0_header)
    r.spec = ColumnSpec(energy=spec.energy, numer=list(spec.ref_numer), denom=list(spec.ref_denom),
                        ln=spec.ref_ln, units=spec.units)
    r.set_mode('custom')
    return r


# 8C 가 아닌 일반 텍스트(.dat/.xmu 등): 흔한 열 이름을 표준 이름으로 바꾼다.
_ALIASES = {
    'energy': ('energy', 'energy_ev', 'mono_energy', 'e', 'ev', 'energy_kev', 'photon_energy'),
    'i0': ('i0', 'io', 'i_0', 'ion0', 'i0_ch', 'ichamber0'),
    'it': ('it', 'i1', 'itrans', 'i_t', 'itransmission'),
    'iff': ('if', 'iff', 'ifluor', 'i_f', 'fluor', 'ifl'),
    'ir': ('ir', 'i2', 'iref', 'i_r', 'ref'),
    'mu': ('mu', 'xmu', 'mutrans', 'mu_trans', 'mu_e', 'abs', 'absorbance'),
}


def _canonicalize_columns(g):
    seen, out = set(), []
    for i, name in enumerate(g.columns):
        key = re.sub(r'[^a-z0-9_]', '', str(name).lower().lstrip('_'))
        std = next((s for s, al in _ALIASES.items() if key in al and s not in seen), None)
        if std is None and i == 0 and 'energy' not in seen:
            std = 'energy'                              # 첫 열은 에너지로 본다(Athena 와 같은 관례)
        if std:
            seen.add(std)
        out.append(std or name)
    g.columns = out


def _guess_mode(g):
    cols = set(g.columns)
    if {'i0', 'it'} <= cols:
        return 'transmission'
    if {'i0', 'iff'} <= cols:
        return 'fluorescence'
    if 'mu' in cols:
        return 'mu'
    raise ReadError(tx('μ(E) 를 만들 열을 인식하지 못했습니다(열: %s). i0·it·if·ir 또는 mu 열이 필요합니다.')
                    % ', '.join(map(str, g.columns)))
