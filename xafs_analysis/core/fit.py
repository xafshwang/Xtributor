# -*- coding: utf-8 -*-
"""Artemis 식 EXAFS 경로 피팅 — 경로 입력 표(core.pathmodel)와 변수 → Larch `feffit` 실행.

실험 χ(k)(현재 데이터 그룹)와 FEFF 경로 파일(feffNNNN.dat)로 `feffit` 를 돌려 변수 값·오차·R-factor 와 모델 곡선을 돌려준다.
변수: guess=피팅 대상(시작값), set=고정, def=다른 변수의 수식. 경로 칸의 숫자·변수 이름·수식은 Larch 경로 파라미터
(degen · s02 · e0 · deltar · sigma2 · ei · third · fourth)에 그대로 전달된다.
"""
import math
import os

import numpy as np

from . import pathmodel as pm
from ..i18n import tx

WINDOWS = ('hanning', 'kaiser', 'welch', 'parzen', 'sine', 'gaussian')
SPACES = {'R': 'r', 'k': 'k', 'q': 'q'}


class FitError(ValueError):
    """피팅을 시작할 수 없는 입력 문제(메시지는 사용자에게 그대로 보인다)."""


def default_settings(group=None):
    """피팅 설정의 기본값(Artemis 와 같은 모양: k 3–?, dk 1, hanning, R 1–3, k-weight 1·2·3)."""
    kmax = None
    if group is not None and getattr(group, 'result', None) is not None:
        kmax = group.kmax_used or float(np.max(group.result.k))
    return dict(kmin=3.0, kmax=kmax, dk=1.0, window='hanning', rmin=1.0, rmax=3.0, space='R', kw=[1, 2, 3], other_kw=None)


def _arg(text, default):
    """칸 텍스트 → Larch 경로 파라미터 인자(숫자 또는 수식 문자열). 빈 칸은 기본값."""
    t = (text or '').strip()
    if t.startswith('='):
        t = t[1:].strip()
    if not t:
        return default
    return float(t) if pm._NUMBER.match(t) else t


def validate(items, variables, workdir):
    """피팅 전 검사. 문제가 있으면 FitError(모든 문제를 줄 단위로)."""
    problems = []
    values, errs = pm.eval_variables(variables)
    for name, msg in errs.items():
        problems.append(tx('변수 %s: %s') % (name or tx('(이름 없음)'), msg))
    names = {v['name'] for v in variables}
    if not items:
        problems.append(tx('포함(✔)한 경로가 없습니다.'))
    for path, row in items:
        _, perr = pm.resolve(row, path, values, names)
        for e in perr:
            problems.append(tx('경로 %.3f Å (%s): %s') % (path['reff'], row.get('label') or pm.default_label(path), e))
        if not os.path.isfile(os.path.join(workdir, 'feff%04d.dat' % path['index'])):
            problems.append(tx('경로 %d 의 feff%04d.dat 가 없습니다(FEFF 를 다시 실행하세요).') % (path['index'], path['index']))
    skipped = {v['name'] for v in variables if v['kind'] == 'skip'}
    if skipped:
        used = pm.used_names(variables, [str(row.get(k, '')) for _, row in items for k in pm.KEYS])
        bad = sorted(skipped & used)
        if bad:
            problems.append(tx('skip 변수 %s 를 포함(✔)한 경로가 쓰고 있습니다 — 종류를 guess/set 으로 바꾸거나 해당 경로의 ✔ 를 해제하세요.') % ', '.join(bad))
    for v in variables:
        if v['kind'] == 'range':
            try:
                lo, hi = pm.bound(v, 'min'), pm.bound(v, 'max')
            except ValueError:
                problems.append(tx('변수 %s: min/max 는 숫자여야 합니다.') % v['name'])
                continue
            if lo is not None and hi is not None and not lo < hi:
                problems.append(tx('변수 %s: min(%g) 은 max(%g) 보다 작아야 합니다.') % (v['name'], lo, hi))
            x = values.get(v['name'])
            if x is not None and ((lo is not None and x < lo) or (hi is not None and x > hi)):
                problems.append(tx('변수 %s: 시작값 %g 이 범위(%s ~ %s) 밖입니다.') % (v['name'], x, '' if lo is None else '%g' % lo, '' if hi is None else '%g' % hi))
    if not any(v['kind'] in pm.FREE for v in variables):
        problems.append(tx('피팅할 guess 변수가 없습니다(Variables 탭 또는 경로 칸에 변수를 입력하세요).'))
    if problems:
        raise FitError('\n'.join(problems))


def correlation_matrix(covar, names):
    """공분산 행렬 → 변수 상관계수 {names, matrix}. 공분산을 못 구했으면(변수 없음·수렴 실패) None."""
    try:
        c = np.asarray(covar, dtype=float)
        names = [str(n) for n in names]
        if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] != len(names) or not len(names):
            return None
        d = np.sqrt(np.abs(np.diag(c)))
        with np.errstate(divide='ignore', invalid='ignore'):
            m = c / np.outer(d, d)
        m = np.where(np.isfinite(m), np.clip(m, -1.0, 1.0), np.nan)
        np.fill_diagonal(m, 1.0)
        return dict(names=names, matrix=m.tolist())
    except (TypeError, ValueError):
        return None


def n_independent(kmin, kmax, rmin, rmax):
    """독립 데이터 점 수 추정(Stern): 2·Δk·ΔR/π + 1 — Larch 가 쓰는 값과 같다."""
    return 2.0 * (float(kmax) - float(kmin)) * (float(rmax) - float(rmin)) / math.pi + 1.0


def precheck(k, items, variables, settings):
    """피팅 전에 변수 개수와 독립 점 수를 비교한다. 반환 dict(nvar, nidp, level, names)
    level: 'error' = 변수 ≥ 독립 점(피팅이 의미 없음), 'warn' = 변수 > 독립 점의 절반(결과를 믿기 어려움), 'ok'."""
    st = dict(default_settings(), **settings)
    k = np.asarray(k, dtype=float)
    kmax = float(st['kmax']) if st.get('kmax') else float(k.max())
    nidp = n_independent(st['kmin'], min(kmax, float(k.max())), st['rmin'], st['rmax'])
    dropped = {v['name'] for v in variables if v['kind'] == 'skip'}
    for v in variables:
        if v['kind'] == 'def' and dropped & set(pm.expr_names(v['expr'])):
            dropped.add(v['name'])
    live = [v for v in variables if v['name'] not in dropped]
    used = pm.used_names(live, [str(row.get(key, '')) for _, row in items for key in pm.KEYS])
    names = [v['name'] for v in live if v['kind'] in pm.FREE and v['name'] in used]
    nvar = len(names)
    level = 'error' if nvar and nvar >= nidp else 'warn' if nvar and nvar > nidp / 2 else 'ok'
    return dict(nvar=nvar, nidp=nidp, level=level, names=names)


WEAK_SIGNAL = 0.02            # 변수가 쓰이는 모든 경로의 신호(rms)가 데이터의 이 비율보다 작으면 '영향 없음'


def inert_variables(variables, items, paths, params, data, k, kmin, kmax):
    """피팅 결과에 거의 영향을 주지 못하는 변수 찾기 → [(변수 이름, 이유)].
    ① 변수가 쓰이는 모든 경로의 신호가 데이터에 비해 너무 작다(약한 산란체·R/k 범위 밖·N 이 0 …) ② ΔR · σ² 가 물리적으로 말이 안 되는 값으로 달아났다.
    영향 없는 변수가 하나라도 있으면 공분산 행렬이 특이해져 모든 변수의 오차가 사라진다."""
    sel = (np.asarray(k) >= kmin) & (np.asarray(k) <= kmax)

    def rms(a, kk=None):
        a = np.asarray(a, dtype=float)
        m = sel if kk is None or len(kk) != len(sel) else (np.asarray(kk) >= kmin) & (np.asarray(kk) <= kmax)
        return float(np.sqrt(np.mean(a[m] ** 2))) if a.size and m.any() else 0.0
    ref = rms(data) or 1.0
    strength = {p['index']: rms(p['chi'], p['k']) / ref for p in paths}
    by_path = {}
    for path, row in items:
        for n in pm.used_names(variables, [str(row.get(key, '')) for key in pm.KEYS]):
            by_path.setdefault(n, []).append(path['index'])
    out = []
    for p in params:
        if p['kind'] not in pm.FREE or not p['vary']:
            continue
        idx = [i for i in by_path.get(p['name'], []) if i in strength]
        top = max((strength[i] for i in idx), default=0.0)
        if idx and top < WEAK_SIGNAL:
            out.append((p['name'], tx('이 변수를 쓰는 경로의 신호가 데이터의 %.1f%% 뿐입니다') % (100 * top)))
            continue
        for path, row in items:
            vals = {key: str(row.get(key, '')).strip() for key in ('dr', 'ss')}
            if vals['dr'] == p['name'] and abs(p['value']) > 1.0:
                out.append((p['name'], tx('ΔR 이 %.3g Å 로 달아났습니다') % p['value']))
                break
            if vals['ss'] == p['name'] and (p['value'] < 0 or p['value'] > 0.1):
                out.append((p['name'], tx('σ² 가 %.3g 로 비정상입니다') % p['value']))
                break
    return out


def run_fit(k, chi, workdir, items, variables, settings):
    """feffit 를 실행한다.

    k, chi: 실험 데이터(χ(k), k-weight 없음) · workdir: FEFF 작업 폴더 · items: [(경로 dict, 입력 행 dict)] (포함한 경로)
    variables: [dict(name, kind, expr)] · settings: default_settings() 와 같은 키.
    반환: dict(ok, message, report, params[{name, value, stderr, init, vary, expr}], stats, k, data, model, paths, settings)."""
    from larch import Group, Interpreter
    from larch.fitting import guess, param
    from larch.xafs import feffit, feffit_dataset, feffit_report, feffit_transform, feffpath

    validate(items, variables, workdir)
    st = dict(default_settings(), **settings)
    kw = sorted({int(w) if float(w) == int(w) else float(w) for w in (st.get('kw') or [])})
    if st.get('other_kw') not in (None, ''):
        kw.append(float(st['other_kw']))
    if not kw:
        raise FitError(tx('k-weight 를 하나 이상 고르세요.'))
    k = np.asarray(k, dtype=float)
    chi = np.asarray(chi, dtype=float)
    kmax = float(st['kmax']) if st.get('kmax') else float(k.max())
    kmin, rmin, rmax = float(st['kmin']), float(st['rmin']), float(st['rmax'])
    if not (kmax > kmin) or not (rmax > rmin):
        raise FitError(tx('k 범위(kmin < kmax)와 R 범위(rmin < rmax)를 확인하세요.'))
    if kmin >= float(k.max()):
        raise FitError(tx('kmin 이 데이터의 k 범위를 벗어났습니다(데이터 k 최대 %.2f).') % k.max())
    space = SPACES.get(st.get('space', 'R'), 'r')

    _larch = Interpreter()
    pg = Group()
    values, _ = pm.eval_variables(variables)
    init = {}
    dropped = {v['name'] for v in variables if v['kind'] == 'skip'}          # skip 은 파라미터에서 뺀다
    for v in variables:                                                     # skip 변수에 기대는 def 도 뺀다(쓰이는 경우는 validate 가 막는다)
        if v['kind'] == 'def' and dropped & set(pm.expr_names(v['expr'])):
            dropped.add(v['name'])
    variables = [v for v in variables if v['name'] not in dropped]
    used = pm.used_names(variables, [str(row.get(k, '')) for _, row in items for k in pm.KEYS])
    unused = [v['name'] for v in variables if v['kind'] in pm.FREE and v['name'] not in used]   # Larch 가 자동으로 고정(vary=False)할 변수
    for v in variables:
        nm = v['name']
        if v['kind'] in pm.FREE and nm in unused:                           # 쓰이지 않는 변수는 우리가 직접 고정한다(Larch 의 자동 판정에 맡기지 않는다)
            setattr(pg, nm, param(values[nm], vary=False))
        elif v['kind'] == 'range':
            bnd = {k: b for k, b in (('min', pm.bound(v, 'min')), ('max', pm.bound(v, 'max'))) if b is not None}
            setattr(pg, nm, guess(values[nm], **bnd))
        elif v['kind'] == 'guess':
            setattr(pg, nm, guess(values[nm]))
        elif v['kind'] == 'set':
            setattr(pg, nm, param(values[nm], vary=False))
        else:
            setattr(pg, nm, param(expr=v['expr']))
        init[nm] = (v['kind'], v['expr'])
    pathlist = []
    for path, row in items:
        fn = os.path.join(workdir, 'feff%04d.dat' % path['index'])
        pathlist.append(feffpath(fn, label=row.get('label') or pm.default_label(path),
                                 degen=_arg(row.get('n'), float(path['degen'])), s02=_arg(row.get('s02'), 1.0),
                                 e0=_arg(row.get('e0'), 0.0), deltar=_arg(row.get('dr'), 0.0),
                                 sigma2=_arg(row.get('ss'), 0.0), ei=_arg(row.get('ei'), 0.0),
                                 third=_arg(row.get('c3'), 0.0), fourth=_arg(row.get('c4'), 0.0), _larch=_larch))
    kw_arg = kw[0] if len(kw) == 1 else kw                      # Larch 는 k-weight 가 하나일 때 리스트를 받으면 실패한다
    tr = feffit_transform(kmin=kmin, kmax=kmax, kw=kw_arg, dk=float(st['dk']), window=st['window'], rmin=rmin, rmax=rmax,
                          fitspace=space, _larch=_larch)
    ds = feffit_dataset(data=Group(k=k, chi=chi), pathlist=pathlist, transform=tr, _larch=_larch)
    try:
        out = feffit(pg, ds, fix_unused_variables=False, _larch=_larch)
    except Exception as e:
        hint = ''
        if 'NaN' in str(e):
            hint = (tx('\n힌트: 모델 값이 NaN 이 되었습니다 — 변수가 독립 데이터 점보다 너무 많거나(경로·변수를 줄이세요), '
                    '시작값이 데이터와 너무 다르거나, σ² 가 음수로 가는 경우입니다. 포함(✔)한 경로와 guess 변수를 줄여 보세요.'))
        raise FitError(tx('Larch feffit 가 실패했습니다: %s: %s%s') % (type(e).__name__, e, hint))
    d0 = out.datasets[0]
    params = []
    for v in variables:
        p = out.params.get(v['name'])
        if p is None:
            continue
        params.append(dict(name=v['name'], kind=v['kind'], min=v.get('min'), max=v.get('max'), value=float(p.value), stderr=None if p.stderr is None else float(p.stderr),
                           init=init[v['name']][1], vary=bool(p.vary), expr=p.expr))
    paths = []
    for (path, row), pf in zip(items, d0.pathlist):
        try:
            paths.append(dict(index=path['index'], label=row.get('label') or pm.default_label(path), k=np.array(pf.k), chi=np.array(pf.chi)))
        except Exception:
            pass
    nvar, nidp = int(out.nvarys), float(out.n_independent)
    correl = correlation_matrix(getattr(out, 'covar', None), getattr(out, 'var_names', None))
    msg = tx('Fit 완료: R-factor %.4g, reduced χ² %.4g, 변수 %d개 / 독립 데이터 %.1f') % (out.rfactor, out.chi2_reduced, nvar, nidp)
    if nvar >= nidp:
        msg += tx(' ⚠ 변수가 독립 데이터 점보다 많거나 같습니다(결과를 믿기 어렵습니다).')
    elif nvar > nidp / 2:
        msg += tx(' ⚠ 변수가 독립 데이터 점의 절반을 넘습니다(변수 %d개 / 독립 점 %.1f개) — 값이 비물리적으로 나오거나 오차가 커지기 쉽습니다.') % (nvar, nidp)
    fixed = [p['name'] for p in params if p['kind'] in pm.FREE and not p['vary']]
    inert = []
    if any(p['vary'] and p['stderr'] is None for p in params):             # 오차를 못 구했을 때만 원인 후보를 찾는다
        try:
            inert = inert_variables(variables, items, paths, params, d0.data.chi, d0.data.k, kmin, kmax)
        except Exception:
            inert = []
        if inert:
            msg += tx('\n⚠ 오차를 구하지 못한 변수가 있습니다. 결과에 영향을 주지 못하는 변수가 하나라도 있으면 모든 변수의 오차가 사라집니다 — 원인 후보: ') \
                + '; '.join('%s (%s)' % x for x in inert) + tx('. skip 으로 바꾸거나 다른 껍질과 묶거나 경로를 빼 보세요.')
        else:
            msg += tx('\n⚠ 오차를 구하지 못한 변수가 있습니다 — 두 변수가 서로 완전히 상관되었거나, 변수가 한계(min/max)에 붙었거나, 변수가 독립 데이터 점보다 많을 수 있습니다.')
    if fixed:
        msg += (tx('\n⚠ guess 변수 %s 는 피팅 중 고정(vary=False)되었습니다 — 포함(✔)한 경로의 칸에서 쓰이지 않는 변수는 Larch 가 자동으로 고정합니다. '
                '경로 칸에 이름을 넣거나, 필요 없으면 skip 으로 바꾸세요.') % ', '.join(fixed))
    return dict(ok=True, message=msg, fixed=fixed, unused=unused, inert=inert, correl=correl, report=feffit_report(out, _larch=_larch), params=params,
                stats=dict(rfactor=float(out.rfactor), chi_square=float(out.chi_square), chi2_reduced=float(out.chi2_reduced),
                           nvarys=nvar, n_independent=nidp, ndata=int(out.ndata), aic=float(out.aic), bic=float(out.bic)),
                k=np.array(d0.model.k), data=np.array(d0.data.chi), model=np.array(d0.model.chi), paths=paths,
                settings=dict(st, kw=kw, kmax=kmax, space=st.get('space', 'R')))
