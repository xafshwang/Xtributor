# -*- coding: utf-8 -*-
"""경로별 피팅 파라미터 모델(Artemis 의 Path 입력칸) — N · S0² · ΔE0 · ΔR · σ² · Ei · 3rd · 4th.

각 칸에는 숫자 · 변수 이름 · 수식 중 하나를 쓴다(빈 칸은 기본값). 변수는 guess(피팅으로 정해질 값, 시작값) / def(다른 변수의 수식) /
set(고정값) 세 종류. 수식 계산은 파이썬 `ast` 로 안전하게(+ − × ÷ ** · sqrt/exp/log/abs/min/max · pi) 처리한다.
칸 ↔ Larch `feffit` 경로 파라미터: N→degen, S0²→s02, ΔE0→e0, ΔR→deltar, σ²→sigma2, Ei→ei, 3rd→third, 4th→fourth.
"""
import ast
import copy
import math
import operator
import re
from ..i18n import tx

KEYS = ('n', 's02', 'e0', 'dr', 'ss', 'ei', 'c3', 'c4')
LABELS = {'n': 'N', 's02': 'S0²', 'e0': 'ΔE0', 'dr': 'ΔR', 'ss': 'σ²', 'ei': 'Ei', 'c3': '3rd', 'c4': '4th'}
LARCH_NAMES = {'n': 'degen', 's02': 's02', 'e0': 'e0', 'dr': 'deltar', 'ss': 'sigma2', 'ei': 'ei', 'c3': 'third', 'c4': 'fourth'}
DEFAULTS = {'s02': 1.0, 'e0': 0.0, 'dr': 0.0, 'ss': 0.0, 'ei': 0.0, 'c3': 0.0, 'c4': 0.0}      # N 의 기본값은 경로의 degeneracy
KINDS = ('guess', 'range', 'def', 'set', 'skip')          # skip: 피팅 파라미터에 넣지 않는 변수(값은 계산되지만 Larch 에 전달하지 않음)
_IDENT = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_NUMBER = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')
_FUNCS = {'sqrt': math.sqrt, 'exp': math.exp, 'log': math.log, 'abs': abs, 'min': min, 'max': max}
_CONST = {'pi': math.pi}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}

FREE = ('guess', 'range')                        # 피팅으로 값이 정해지는 종류(range 는 min/max 범위가 있는 guess)


def bound(v, key):
    """변수 dict 의 범위값(min/max) → float 또는 None(빈칸·무한)."""
    t = str(v.get(key, '') or '').strip()
    return float(t) if t else None


class ExprError(ValueError):
    pass


def safe_eval(expr, names):
    """수식 문자열을 계산한다. names: {변수 이름: 값}. 허용되지 않은 문법·알 수 없는 이름은 ExprError."""
    try:
        tree = ast.parse(str(expr).strip(), mode='eval')
    except SyntaxError:
        raise ExprError(tx('수식 문법 오류'))

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in names:
                return float(names[n.id])
            if n.id in _CONST:
                return _CONST[n.id]
            raise ExprError(tx('알 수 없는 변수 "%s"') % n.id)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100:
                raise ExprError(tx('지수가 너무 큽니다'))
            try:
                return float(_BIN[type(n.op)](a, b))
            except (ZeroDivisionError, OverflowError, ValueError):
                raise ExprError(tx('계산할 수 없습니다(0 으로 나눔 등)'))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            try:
                return float(_FUNCS[n.func.id](*[ev(a) for a in n.args]))
            except (TypeError, ValueError):
                raise ExprError(tx('함수 인자 오류'))
        raise ExprError(tx('허용되지 않는 수식입니다'))

    return ev(tree)


def expr_names(text):
    """칸 입력(숫자 · 변수 이름 · 수식)에 쓰인 변수 이름들(함수 이름·예약 상수 제외, 등장 순서). 문법 오류면 빈 목록."""
    t = (text or '').strip()
    if t.startswith('='):
        t = t[1:].strip()
    if not t or _NUMBER.match(t):
        return []
    try:
        tree = ast.parse(t, mode='eval')
    except SyntaxError:
        return []
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id not in _CONST and n.id not in _FUNCS and n.id not in out and valid_name(n.id):
            out.append(n.id)
    funcs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return [x for x in out if x not in funcs]


def valid_name(name):
    return bool(_IDENT.match(name or '')) and name not in _FUNCS and name not in _CONST


def eval_variables(variables):
    """변수 목록 [dict(name, kind, expr)] → (값 dict, 오류 dict). guess/set 은 숫자(식)로, def 는 다른 변수에 의존하는 식으로 계산."""
    values, errors, names = {}, {}, set()
    for v in variables:
        nm = v.get('name', '')
        if not valid_name(nm):
            errors[nm] = tx('변수 이름이 올바르지 않습니다(영문자·숫자·_ 만, 숫자로 시작 불가)')
        elif nm in names:
            errors[nm] = tx('이름이 중복되었습니다')
        names.add(nm)
    for v in variables:
        nm = v.get('name', '')
        if nm in errors or v.get('kind') == 'def':
            continue
        try:
            values[nm] = safe_eval(v.get('expr', ''), {})
        except ExprError as e:
            errors[nm] = str(e)
    pending = [v for v in variables if v.get('kind') == 'def' and v.get('name') not in errors]
    last = {}
    for _ in range(len(pending) + 1):
        progress = False
        for v in list(pending):
            try:
                values[v['name']] = safe_eval(v.get('expr', ''), values)
                pending.remove(v)
                progress = True
            except ExprError as e:
                last[v['name']] = str(e)
        if not progress:
            break
    for v in pending:
        errors[v['name']] = last.get(v['name'], tx('계산할 수 없습니다')) + tx(' (순환 참조이거나 오류가 있는 변수에 의존)')
    return values, errors


def used_names(variables, texts):
    """칸 입력들(texts)이 직접·간접(def 수식을 거쳐)으로 쓰는 변수 이름 집합."""
    by = {v.get('name'): v for v in variables}
    out, todo = set(), []
    for t in texts:
        todo += expr_names(t)
    while todo:
        n = todo.pop()
        if n in out:
            continue
        out.add(n)
        v = by.get(n)
        if v is not None and v.get('kind') == 'def':
            todo += expr_names(v.get('expr', ''))
    return out


def classify(text, values, names):
    """칸의 입력을 분류한다. (종류, 값, 메시지): 종류는 default · number · var · expr · error."""
    t = (text or '').strip()
    if not t:
        return 'default', None, ''
    if t.startswith('='):
        t = t[1:].strip()
        if not t:
            return 'error', None, tx('수식이 비었습니다')
    if _NUMBER.match(t):
        return 'number', float(t), ''
    if _IDENT.match(t) and t not in _CONST:
        if t not in names:
            return 'error', None, tx('알 수 없는 변수 "%s" — Variables 탭에서 만들거나 이름을 확인하세요') % t
        if t not in values:
            return 'error', None, tx('변수 "%s" 에 오류가 있습니다') % t
        return 'var', values[t], ''
    try:
        return 'expr', safe_eval(t, values), ''
    except ExprError as e:
        return 'error', None, str(e)


GUESS_START = {'s02': 0.9, 'ss': 0.003}                     # 자동 등록하는 guess 변수의 시작값(그 밖의 칸은 0, N 은 경로의 degeneracy)


def guess_start(key, path=None):
    """칸에 새 변수 이름을 입력하면 자동으로 만드는 guess 변수의 시작값."""
    if key == 'n':
        return float(path['degen']) if path else 1.0
    return GUESS_START.get(key, 0.0)


def new_row(path=None):
    row = dict(include=False, label='')
    row.update({k: '' for k in KEYS})
    return row


def default_label(path):
    """경로의 기본 라벨: 산란 원자 기호를 이어 붙임(예: 'O', 'O-Co')."""
    legs = path.get('legs', [])
    syms = [l[4] for l in legs if l[3] != 0] or [l[4] for l in legs[:-1]]
    return '-'.join(syms) + ('' if path.get('nleg', 2) <= 2 else ' (MS)')


def resolve(row, path, values, names):
    """한 경로의 입력 → Larch 파라미터 값(dict, 키는 KEYS)과 오류 목록. N 기본값은 degeneracy."""
    out, errs = {}, []
    for k in KEYS:
        kind, val, msg = classify(row.get(k, ''), values, names)
        if kind == 'default':
            val = float(path['degen']) if k == 'n' else DEFAULTS[k]
        elif kind == 'error':
            errs.append('%s: %s' % (LABELS[k], msg))
            val = None
        out[k] = val
    return out, errs


LIMITS = {'dr': (-0.3, 0.3), 'ss': (0.0, 0.03)}      # dr_ · ss_ 변수의 기본 한계(ΔR Å · σ² Å²)


def with_limits(v, lim):
    """변수를 한계가 있는 range 로 바꾼다(lim=(최소, 최대), None 이면 그대로). 시작값이 한계 밖이면 한계 안으로 당긴다."""
    if not lim:
        return v
    lo, hi = float(lim[0]), float(lim[1])
    try:
        v['expr'] = '%g' % min(max(float(v['expr']), lo), hi)
    except (TypeError, ValueError):
        pass
    v.update(kind='range', min='%g' % lo, max='%g' % hi)
    return v


EDGE_MARGIN = 0.2             # 범위 끝에서 이 거리(Å) 안에 걸친 경로는 윈도 가장자리에 눌려 결정되지 않으므로 포함하지 않는다
PATH_SHIFT = 0.4              # 경로의 R 공간 피크 ≈ Reff − 이 값(Å, 위상 이동)
MERGE_DIST = 0.1             # Quick fill: 이 거리(Å) 안에서 겹친 껍질은 변수를 하나로 묶는다


def _atomic_number(sym):
    try:
        from pymatgen.core import Element
        return Element(sym).Z
    except Exception:
        return 0


def quick_fill(paths, tol=0.06, amp=0.9, ss0=0.003, mixed=(), merge=MERGE_DIST, info=None, limits=None, rmax=None, shift=PATH_SHIFT):
    """흔한 모델을 한 번에 만든다. 반환 (변수 목록, {경로 번호: 행}).

    · 공통 amp(S0², guess)와 enot(ΔE0, guess), 단일 산란 껍질(원소·Reff ±tol)마다 dr_X·ss_X(guess).
    · N 은 degeneracy(빈 칸). 다중 산란 경로는 그 경로가 지나는 산란 원자들의 단일 산란 껍질 변수에서 파생:
      ΔR = 평균(dr), σ² = 합(ss) — 해당 껍질을 못 찾으면 기본값(0).
    · merge(Å): 서로 거의 같은 거리(예: Li 3.001 Å · TM 3.022 Å)에 겹친 단일 산란 껍질은 구별할 수 없으므로 dr_·ss_ 변수를 대표 껍질 하나만 guess 로 두고 나머지는 def(= 대표 변수)로 만든다 — 껍질마다 변수 이름은 따로 있어 필요하면 guess 로 바꿔 분리할 수 있다
      (대표는 가장 무거운 원소 껍질, 혼합 자리 'TM' 이 가장 무겁다고 본다). 0 이면 묶지 않는다. info 목록에 묶은 내용을 (대표, [같이 쓰는 껍질들]) 로 덧붙인다.
    · rmax(Å): 피팅 R 범위의 끝을 주면 그 범위 안의 단일 산란 경로만 포함(✔)한다 — 경로의 R 공간 위치는 Reff − shift(위상 이동, 약 0.4 Å) 이고, 범위 끝에서 EDGE_MARGIN(0.2 Å) 안쪽까지만 센다. 범위 밖 경로는 신호가 없어
      그 변수가 떠다니며 모든 변수의 오차를 없애므로, 범위 밖 껍질의 변수는 skip(자동 skip 표시 was)으로 만든다. 경로를 다시 체크하면 원래 종류로 돌아온다.
    · limits: {'dr': (최소, 최대), 'ss': (최소, 최대)} 를 주면 dr_·ss_ 변수를 range 로 만들어 그 한계 안에서만 움직이게 한다(None 이면 한계 없는 guess).
    · mixed: 한 자리에 섞여 있는 원소들(예: NMC 의 Ni·Mn·Co) — 이 원소들은 같은 거리 껍질에서 변수 이름(dr_TM1·ss_TM1)을 공유한다.
    · 다중 산란 경로는 변수(ΔR·σ²)만 정의해 채우고 피팅에는 넣지 않는다(✔ 해제) — 필요하면 직접 체크한다."""
    mixed = set(mixed or ())

    def cls(sym):
        return 'TM' if sym in mixed else sym

    variables = [dict(name='amp', kind='guess', expr='%g' % amp), dict(name='enot', kind='guess', expr='0')]
    shells = []                                                     # [sym, reff, tag]
    count = {}
    for p in sorted([p for p in paths if p['nleg'] == 2], key=lambda p: p['reff']):
        sym = cls(p['legs'][0][4])
        if any(s[0] == sym and abs(s[1] - p['reff']) < tol for s in shells):
            continue
        count[sym] = count.get(sym, 0) + 1
        shells.append([sym, p['reff'], '%s%d' % (sym, count[sym])])

    def weight(sh):                                                 # 묶음의 대표를 고르는 기준: 가장 무거운 원소
        return 10 ** 3 if sh[0] == 'TM' else _atomic_number(sh[0])
    alias = {}                                                      # 껍질 태그 → 변수를 만들 대표 태그
    if merge and merge > 0:
        group = []
        for sh in shells + [None]:
            if sh is not None and (not group or sh[1] - group[0][1] <= merge):
                group.append(sh)
                continue
            if len(group) > 1:
                rep = max(group, key=weight)
                for m in group:
                    alias[m[2]] = rep[2]
                if info is not None:
                    info.append((rep[2], [m[2] for m in group if m is not rep]))
            group = [sh] if sh is not None else []
    for sh in shells:
        rep = alias.get(sh[2], sh[2])
        if rep == sh[2]:
            variables.append(with_limits(dict(name='dr_' + sh[2], kind='guess', expr='0'), (limits or {}).get('dr')))
            variables.append(with_limits(dict(name='ss_' + sh[2], kind='guess', expr='%g' % ss0), (limits or {}).get('ss')))
        else:                                                       # 겹친 껍질도 자기 변수를 갖되 기본은 def(대표 껍질을 따라감) — 나중에 guess 로 바꾸면 따로 피팅된다
            variables.append(dict(name='dr_' + sh[2], kind='def', expr='dr_' + rep))
            variables.append(dict(name='ss_' + sh[2], kind='def', expr='ss_' + rep))

    def shell_of(sym, r):
        best = min((s for s in shells if s[0] == cls(sym)), key=lambda s: abs(s[1] - r), default=None)
        return best[2] if best is not None and abs(best[1] - r) < 0.5 else None      # 경로의 산란 원자-흡수 원자 거리 ≈ 그 껍질의 Reff

    rows = {}
    for p in paths:
        row = new_row(p)
        row.update(include=p['nleg'] == 2 and (rmax is None or p['reff'] - shift <= rmax - EDGE_MARGIN), label=default_label(p), s02='amp', e0='enot', reff=p['reff'])
        scat = [l for l in p['legs'] if l[3] != 0]
        tags = []
        for x, y, z, ip, sym in scat:
            t = shell_of(sym, math.sqrt(x * x + y * y + z * z))
            if t:
                tags.append(t)
        if p['nleg'] == 2 and tags:
            row.update(dr='dr_' + tags[0], ss='ss_' + tags[0])
        elif tags and len(tags) == len(scat):
            drs = ['dr_' + t for t in tags]
            row.update(dr=('(%s)/%d' % (' + '.join(drs), len(drs))) if len(drs) > 1 else drs[0],
                       ss=' + '.join('ss_' + t for t in tags))
        rows[p['index']] = row
    if rmax is not None:                                            # 포함된 경로가 하나도 쓰지 않는 껍질 변수는 skip
        used = used_names(variables, [str(r.get(k, '')) for r in rows.values() if r['include'] for k in KEYS])
        for v in variables:
            if v['kind'] == 'range' or v['kind'] == 'guess':
                if v['name'][:3] in ('dr_', 'ss_') and v['name'] not in used:
                    v['was'], v['kind'] = v['kind'], 'skip'
    return variables, rows


SCATTER = {'dr': (-0.25, 0.25), 'ss': (0.0005, 0.02), 'am': (0.4, 1.2), 'en': (-10.0, 10.0)}      # 재시도 때 시작값을 흩뿌리는 범위(변수 이름 앞 두 글자: dr_ · ss_ · amp · enot)


def scatter_start(variables, rng):
    """guess/range 변수의 시작값을 무작위로 흩뿌린 사본을 돌려준다(재시도용). range 변수는 그 한계 안으로 제한한다.
    이름이 dr_ · ss_ · amp · enot 인 변수만 흩뿌리고, 그 밖의 변수는 그대로 둔다."""
    out = copy.deepcopy(variables)
    for v in out:
        if v.get('kind') not in FREE or v.get('name', '')[:2] not in SCATTER:
            continue
        lo, hi = SCATTER[v['name'][:2]]
        if v['kind'] == 'range':
            try:
                lo, hi = max(lo, float(v['min'])), min(hi, float(v['max']))
            except (TypeError, ValueError, KeyError):
                pass
        if hi > lo:
            v['expr'] = '%.6g' % rng.uniform(lo, hi)
    return out
