# -*- coding: utf-8 -*-
"""Artemis 쪽 구조 모델: CIF 읽기 → 흡수 원자 중심 클러스터(= FEFF 가 쓰는 ATOMS 목록) → feff.inp 작성 → FEFF6L 실행 → 경로 목록.

pymatgen 으로 CIF 를 읽고(느리므로 함수 안에서 불러온다), FEFF 실행 파일은 xraylarch 에 들어 있는 feff6l 을 쓴다.
"""
import math
import os
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np
from ..i18n import tx

HOLE_CODES = {'K': 1, 'L1': 2, 'L2': 3, 'L3': 4}          # FEFF6 의 HOLE 카드(core-hole 번호)
MAX_ATOMS = 400                                              # FEFF6 의 ATOMS 한도(500)보다 조금 낮게

# 3D 표시용 색(CPK 근사)과 대략의 원자 반지름(Å)
CPK = {'H': '#ffffff', 'Li': '#cc80ff', 'Be': '#c2ff00', 'B': '#ffb5b5', 'C': '#909090', 'N': '#3050f8', 'O': '#ff0d0d',
       'F': '#90e050', 'Na': '#ab5cf2', 'Mg': '#8aff00', 'Al': '#bfa6a6', 'Si': '#f0c8a0', 'P': '#ff8000', 'S': '#ffff30',
       'Cl': '#1ff01f', 'K': '#8f40d4', 'Ca': '#3dff00', 'Ti': '#bfc2c7', 'V': '#a6a6ab', 'Cr': '#8a99c7', 'Mn': '#9c7ac7',
       'Fe': '#e06633', 'Co': '#f090a0', 'Ni': '#50d050', 'Cu': '#c88033', 'Zn': '#7d80b0', 'Zr': '#94e0e0', 'Mo': '#54b5b5',
       'Ru': '#248f8f', 'Rh': '#0a7d8c', 'Pd': '#006985', 'Ag': '#c0c0c0', 'Sn': '#668080', 'Pt': '#d0d0e0', 'Au': '#ffd123',
       'Ta': '#4da6ff', 'W': '#2194d6', 'Ir': '#175487', 'Ce': '#ffffc7', 'La': '#70d4ff'}
_PALETTE = ['#e6194b', '#3b7dd8', '#2e9e4f', '#f58231', '#911eb4', '#17a2b8', '#d4a000', '#c2185b', '#6d4c41', '#607d8b']


def element_color(sym):
    return CPK.get(sym) or _PALETTE[sum(map(ord, sym)) % len(_PALETTE)]


def load_structure_text(text):
    """CIF 텍스트를 Structure 로(프로젝트 파일 복원용)."""
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix='.cif')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
        return load_structure(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def parse_mix(text):
    """'Ni 1 Mn 1 Co 1' · 'Ni:0.33, Mn:0.33, Co:0.34' → {원소: 비율}(합 1 로 정규화, 입력 순서 유지). 잘못되면 ValueError."""
    import re
    toks = [t for t in re.split(r'[\s,;:=]+', str(text or '').strip()) if t]
    out = {}
    i = 0
    while i < len(toks):
        sym = toks[i]
        if not element_ok(sym):
            raise ValueError(tx('원소 기호가 올바르지 않습니다: "%s"') % sym)
        val = 1.0
        if i + 1 < len(toks) and re.fullmatch(r'[0-9.]+(e-?\d+)?', toks[i + 1], re.I):
            val, i = float(toks[i + 1]), i + 1
        if not val > 0:
            raise ValueError(tx('%s 의 비율은 0 보다 커야 합니다.') % sym)
        out[sym] = out.get(sym, 0.0) + val
        i += 1
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


def load_structure(path):
    """CIF 파일을 pymatgen Structure 로 읽는다(첫 구조). 부분 점유(무질서) CIF 는 가장 많은 원소로 정리한다. 실패하면 ValueError."""
    return load_structure_mix(path)[0]


def load_structure_mix(path):
    """(Structure, mix). CIF 에 부분 점유(예: Ni 0.33 Mn 0.33 Co 0.34)가 있으면 그 자리를 최다 원소로 정리한 구조와,
    첫 무질서 자리의 조성에서 만든 기본 혼합 dict(host, text, absorber)를 함께 돌려준다(없으면 None)."""
    from pymatgen.io.cif import CifParser
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            sts = CifParser(path).parse_structures(primitive=False)
        except Exception as e:
            raise ValueError(tx('CIF 를 읽지 못했습니다: %s: %s') % (type(e).__name__, e))
    if not sts:
        raise ValueError(tx('CIF 에서 구조를 찾지 못했습니다.'))
    st, mix = sts[0], None
    if not st.is_ordered:
        st = st.copy()
        for i, site in enumerate(st):
            if site.is_ordered:
                continue
            comp = {e.symbol: float(o) for e, o in site.species.items()}
            top = max(comp, key=lambda k: (comp[k], _z(k)))
            if mix is None:
                tot = sum(comp.values())
                mix = dict(host=top, text=' '.join('%s %.4g' % (k, v / tot) for k, v in sorted(comp.items(), key=lambda kv: -kv[1])),
                           absorber=top)
            st.replace(i, top)
    return st, mix


def _z(sym):
    from pymatgen.core import Element
    return Element(sym).Z


def absorber_sites(structure):
    """흡수 원자로 고를 수 있는 자리 목록 [(index, 'Co', '라벨')] — 대칭으로 같은 자리는 하나로 묶는다."""
    n = len(structure)
    groups = None
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            groups = SpacegroupAnalyzer(structure, symprec=0.01).get_symmetrized_structure().equivalent_indices
    except Exception:
        pass
    if not groups:
        groups = [[i] for i in range(n)]
    out = []
    for k, g in enumerate(sorted(groups, key=lambda g: min(g)), 1):
        i = min(g)
        sym = structure[i].specie.symbol
        out.append((i, sym, '%s  (site %d, ×%d)' % (sym, k, len(g))))
    return out


def apply_mix(cluster, host, fractions, absorber=None):
    """클러스터에서 원소 host 인 원자들을 fractions({원소: 비율})대로 섞어 바꾼다 — 예: 층상 산화물의 TM 자리 = Ni/Mn/Co.
    흡수 원자가 host 면 absorber 원소(기본: 첫 원소)로, 이웃은 가까운 순서로 비율에 가장 모자란 원소부터 채워(껍질마다 고르게 섞인다) 정한다.
    ipot 번호·원소 목록을 다시 매긴다. 새 dict 를 돌려준다."""
    from pymatgen.core import Element
    names = list(fractions)
    atoms = [dict(a) for a in cluster['atoms']]
    counts, k = {n: 0 for n in names}, 0
    for j, a in enumerate(atoms):
        if a['sym'] != host:
            continue
        if j == 0:
            new = absorber if absorber in fractions else names[0]
        else:
            new = max(names, key=lambda n: (fractions[n] * (k + 1) - counts[n], -names.index(n)))
            counts[new] += 1
            k += 1
        a['sym'], a['Z'] = new, Element(new).Z
        try:
            a['rad'] = float(Element(new).atomic_radius or 1.4)
        except Exception:
            a['rad'] = 1.4
    pots = {}
    for j, a in enumerate(atoms):
        a['ipot'] = 0 if j == 0 else pots.setdefault(a['sym'], len(pots) + 1)
    out = dict(cluster, atoms=atoms, pots=pots, absorber=atoms[0]['sym'], elements=sorted({a['sym'] for a in atoms}))
    out['formula'] = '%s [%s on %s]' % (cluster.get('formula', ''), '/'.join('%s %.2f' % (n, fractions[n]) for n in names), host)
    return out


def build_cluster(structure, index, radius=6.0, mix=None):
    """흡수 원자(index) 중심, 반지름 radius Å 안의 원자들. 가까운 순. atoms: dict(sym, Z, xyz(Å, 흡수 원자 기준), r, ipot)."""
    from pymatgen.core import Element
    center = structure[index].coords
    sites = structure.get_sites_in_sphere(center, float(radius))
    rows = sorted(((float(np.linalg.norm(s.coords - center)), s) for s in sites), key=lambda t: t[0])
    if len(rows) > MAX_ATOMS:
        rows = rows[:MAX_ATOMS]
    absorber = structure[index].specie.symbol
    pots, atoms = {}, []
    for r, s in rows:
        sym = s.specie.symbol
        if r < 1e-4 and not atoms:
            ipot = 0
        else:
            ipot = pots.setdefault(sym, len(pots) + 1)
        try:
            rad = float(Element(sym).atomic_radius or 1.4)
        except Exception:
            rad = 1.4
        atoms.append(dict(sym=sym, Z=Element(sym).Z, xyz=[float(v) for v in (s.coords - center)], r=r, ipot=ipot, rad=rad))
    if not atoms or atoms[0]['ipot'] != 0:
        raise ValueError(tx('흡수 원자를 클러스터 중심에서 찾지 못했습니다.'))
    elements = sorted({a['sym'] for a in atoms})
    cl = dict(absorber=absorber, radius=float(radius), atoms=atoms, pots=pots, elements=elements,
              formula=structure.composition.reduced_formula, n_atoms=len(atoms),
              cell=[float(x) for x in structure.lattice.abc] + [float(x) for x in structure.lattice.angles])
    if mix and mix.get('fractions') and mix.get('host'):
        cl = apply_mix(cl, mix['host'], mix['fractions'], mix.get('absorber'))
    return cl


def element_ok(sym):
    """원소 기호가 올바른가(pymatgen)."""
    try:
        from pymatgen.core import Element
        Element(str(sym).strip())
        return True
    except Exception:
        return False


def _fib_dir(n, k, offset=0.0):
    """구 위에 거의 고르게 퍼진 n 개 방향 중 k 번째(피보나치 구). offset: 방위각 회전(라디안)."""
    i = k + 0.5
    phi = math.acos(1.0 - 2.0 * i / n)
    th = math.pi * (1.0 + 5 ** 0.5) * i + offset
    return (math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), math.cos(phi))


def build_shell_cluster(absorber, shells, max_display=24):
    """CIF 없이 껍질(원소·배위수 N·거리 R)로 만든 모델 — 단일 원자·비정질·용액처럼 결정 구조가 없는 시료용.

    shells: [dict(sym, n, r)]. 반환 (feff_cluster, display_cluster):
      · feff_cluster: **껍질마다 대표 원자 1개**(서로 다른 방향) — FEFF 는 단일 산란 경로를 껍질마다 하나 만들고(degeneracy 1),
        경로 표의 N 칸에 껍질의 배위수를 넣어 쓴다. 비결정질에서 다중 산란 기하는 정해지지 않으므로 MS 는 쓰지 않는다(NLEG 2).
      · display_cluster: 3D 그림용 — 껍질마다 round(N) 개(최대 max_display)를 구 위에 고르게 배치.
    잘못된 입력(원소 기호·N ≤ 0·R 범위)은 ValueError."""
    from pymatgen.core import Element
    absorber = str(absorber).strip()
    if not element_ok(absorber):
        raise ValueError(tx('흡수 원자 원소 기호가 올바르지 않습니다: "%s"') % absorber)
    rows = []
    for s in shells:
        sym, n, r = str(s['sym']).strip(), float(s['n']), float(s['r'])
        if not element_ok(sym):
            raise ValueError(tx('원소 기호가 올바르지 않습니다: "%s"') % sym)
        if not n > 0:
            raise ValueError(tx('%s 껍질의 N 은 0 보다 커야 합니다.') % sym)
        if not 0.5 <= r <= 10.0:
            raise ValueError(tx('%s 껍질의 R 은 0.5 ~ 10 Å 범위여야 합니다.') % sym)
        rows.append((r, sym, n))
    if not rows:
        raise ValueError(tx('껍질이 하나도 없습니다. Add shell 로 추가하세요.'))
    rows.sort()
    pots = {}
    for _, sym, _ in rows:
        pots.setdefault(sym, len(pots) + 1)

    def atom(sym, xyz, r, ip):
        try:
            rad = float(Element(sym).atomic_radius or 1.4)
        except Exception:
            rad = 1.4
        return dict(sym=sym, Z=Element(sym).Z, xyz=[float(v) for v in xyz], r=float(r), ipot=ip, rad=rad)

    center = atom(absorber, (0.0, 0.0, 0.0), 0.0, 0)
    fa, da = [center], [dict(center)]
    m = max(4, 2 * len(rows))
    for idx, (r, sym, n) in enumerate(rows):
        d = _fib_dir(m, 2 * idx)
        fa.append(atom(sym, [r * v for v in d], r, pots[sym]))
        cnt = int(min(max_display, max(1, round(n))))
        for k in range(cnt):
            dd = _fib_dir(cnt, k, offset=idx * 2.399963)
            da.append(atom(sym, [r * v for v in dd], r, pots[sym]))
    elements = sorted({a['sym'] for a in da})
    formula = absorber + ''.join('%s%g' % (sym, n) for _, sym, n in rows)
    common = dict(absorber=absorber, radius=float(rows[-1][0]) + 0.3, pots=pots, elements=elements, formula=formula,
                  cell=None, kind='shell')
    return (dict(common, atoms=fa, n_atoms=len(fa)), dict(common, atoms=da, n_atoms=len(da)))


def shells(cluster, tol=0.06):
    """이웃 껍질 요약 [(원소, 개수, R)] — 같은 원소·거리(±tol Å)끼리 묶어 가까운 순."""
    out = []
    for a in cluster['atoms'][1:]:
        for s in out:
            if s[0] == a['sym'] and abs(s[2] - a['r']) < tol:
                s[1] += 1
                break
        else:
            out.append([a['sym'], 1, a['r']])
    return [tuple(s) for s in out]


def feff_input(cluster, edge='K', rmax=None, title='', ms=True):
    """FEFF6 용 feff.inp 텍스트. 흡수 원자가 ipot 0, 나머지는 원소별 ipot.

    RMAX 는 FEFF 의 경로 반길이(Reff) 한도다. 다중 산란 경로(다리 3개 이상)도 Reff ≤ RMAX 이면 포함되고, 그런 경로에 쓰이는 원자는
    모두 중심에서 RMAX 안에 있다(두 다리 길이의 평균 ≤ Reff 이므로) — 클러스터 반경 = RMAX 로 충분하다. ms=False 면 단일 산란(NLEG 2)만."""
    from pymatgen.core import Element
    rmax = float(rmax or cluster['radius'])
    lines = ['TITLE %s' % (title or cluster['formula']), 'HOLE %d 1.0' % HOLE_CODES.get(edge, 1),
             'CONTROL 1 1 1 1 1 1', 'PRINT 1 0 0 0 0 3', 'RMAX %.2f' % rmax] + ([] if ms else ['NLEG 2']) + ['POTENTIALS',
             '0 %d %s' % (cluster['atoms'][0]['Z'], cluster['absorber'])]
    for sym, ip in sorted(cluster['pots'].items(), key=lambda kv: kv[1]):
        lines.append('%d %d %s' % (ip, Element(sym).Z, sym))
    lines.append('ATOMS')
    for a in cluster['atoms']:
        x, y, z = a['xyz']
        lines.append('%10.5f %10.5f %10.5f %d %s' % (x, y, z, a['ipot'], a['sym']))
    lines.append('END')
    return '\n'.join(lines) + '\n'


def feff6_executable():
    """xraylarch 에 들어 있는 feff6l 실행 파일 경로(없으면 PATH). 못 찾으면 None."""
    import shutil
    try:
        import larch
        d = os.path.join(os.path.dirname(larch.__file__), 'bin')
        plat = 'win64' if sys.platform.startswith('win') else ('darwin64' if sys.platform == 'darwin' else 'linux64')
        exe = os.path.join(d, plat, 'feff6l.exe' if sys.platform.startswith('win') else 'feff6l')
        if os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return shutil.which('feff6l')


_HEAD = re.compile(r'^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+index, nleg, degeneracy, r=\s*([\d.]+)')


def parse_paths_dat(text):
    """paths.dat → [dict(index, nleg, degen, reff, legs=[(x, y, z, ipot, label)])]"""
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        m = _HEAD.match(lines[i])
        if not m:
            i += 1
            continue
        idx, nleg, degen, reff = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
        legs = []
        for ln in lines[i + 2:i + 2 + nleg]:
            f = ln.split()
            try:
                legs.append((float(f[0]), float(f[1]), float(f[2]), int(f[3]), f[4].strip("'")))
            except (ValueError, IndexError):
                break
        out.append(dict(index=idx, nleg=nleg, degen=degen, reff=reff, legs=legs))
        i += 2 + nleg
    return out


def run_feff6(cluster, edge='K', workdir=None, timeout=120, rmax=None, ms=True):
    """클러스터로 feff.inp 를 쓰고 FEFF6L 을 실행한다. 반환: dict(ok, inp, workdir, paths, log, message)."""
    inp = feff_input(cluster, edge, rmax, ms=ms)
    workdir = workdir or tempfile.mkdtemp(prefix='xafs_feff_')
    os.makedirs(workdir, exist_ok=True)
    with open(os.path.join(workdir, 'feff.inp'), 'w', encoding='utf-8') as f:
        f.write(inp)
    exe = feff6_executable()
    res = dict(ok=False, inp=inp, workdir=workdir, paths=[], log='', message='')
    if exe is None:
        res['message'] = tx('feff6l 실행 파일을 찾지 못했습니다(xraylarch 설치 확인). 클러스터와 feff.inp 는 만들어졌습니다.')
        return res
    try:
        cp = subprocess.run([exe], cwd=workdir, capture_output=True, text=True, timeout=timeout,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        res['log'] = (cp.stdout or '') + (cp.stderr or '')
    except subprocess.TimeoutExpired:
        res['message'] = tx('FEFF 가 %d초 안에 끝나지 않았습니다.') % timeout
        return res
    except OSError as e:
        res['message'] = tx('FEFF 를 실행하지 못했습니다: %s') % e
        return res
    pd = os.path.join(workdir, 'paths.dat')
    if os.path.isfile(pd):
        with open(pd, encoding='utf-8', errors='replace') as f:
            res['paths'] = parse_paths_dat(f.read())
        listed = len(res['paths'])
        # FEFF 는 중요도 기준(CRITERIA)을 못 넘긴 경로는 paths.dat 에 적고도 feffNNNN.dat 를 만들지 않는다 — 계산 파일이 있는 경로만 쓴다
        res['paths'] = [p for p in res['paths'] if os.path.isfile(os.path.join(workdir, 'feff%04d.dat' % p['index']))]
        res['dropped'] = listed - len(res['paths'])
    err = os.path.join(workdir, 'feff.err')
    if not res['paths']:
        tail = res['log'].strip().splitlines()[-3:]
        res['message'] = tx('FEFF 가 경로를 만들지 못했습니다: ') + ' / '.join(t.strip() for t in tail)
        return res
    res['ok'] = True
    res['message'] = tx('FEFF6L 완료: 경로 %d개 (작업 폴더 %s)') % (len(res['paths']), workdir)
    if res.get('dropped'):
        res['message'] += tx(' — 중요도가 낮아 FEFF 가 계산하지 않은 경로 %d개는 제외했습니다.') % res['dropped']
    return res


def path_amplitude(datfile, n, reff, kmin=3.0, kmax=12.0):
    """feffNNNN.dat 로부터 한 껍질(단일 산란)의 EXAFS 신호 크기 추정 — k∈[kmin,kmax] 평균 N·|F(k)|·S0red·exp(-2R/λ)/R².
    (σ² 감쇠·k 가중은 뺀 값이라 껍질끼리 상대 비교용이다.) 읽지 못하면 None."""
    import numpy as _np
    rows, on = [], False
    try:
        with open(datfile, encoding='utf-8', errors='replace') as f:
            for line in f:
                if on:
                    p = line.split()
                    if len(p) >= 6:
                        rows.append([float(x) for x in p[:6]])
                elif 'real[2*phc]' in line:
                    on = True
        a = _np.array(rows)
        m = (a[:, 0] >= kmin) & (a[:, 0] <= kmax)
        if not m.any():
            return None
        lam = _np.maximum(a[m, 5], 1e-6)
        return float(_np.mean(float(n) * a[m, 2] * a[m, 4] * _np.exp(-2.0 * reff / lam)) / reff ** 2)
    except (OSError, ValueError, IndexError):
        return None
