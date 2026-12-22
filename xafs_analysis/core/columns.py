# -*- coding: utf-8 -*-
"""열 지정(Athena 의 "Column selection") 모델과 열 조합 자동 추론.

ColumnSpec 은 "어느 열이 에너지이고, μ(E) 를 어떤 열의 조합으로 만들지"를 담는다.
    μ = const · f( Σ numerator / Σ denominator ),   f = ln (Natural log) 또는 항등,  Invert 면 분모·분자를 뒤집는다.
BL8C 가 아닌 다른 시설의 데이터는 열 구성이 제각각이라, 파일을 열 때 이 지정을 사용자가 확인·수정할 수 있어야 한다.

자동 추론(`infer_specs`)은 3단계 근거를 점수로 합친다 — 결과는 **제안**일 뿐이며 사용자가 대화상자에서 확정한다.
  1) 이름·메타: 열 이름(i0/it/if/ir/mu …)과 헤더의 Scanning Mode(Transmission/Fluorescence).
  2) 데이터 형태: 에너지 열은 단조 증가·물리적 범위, 후보 μ(E) 는 흡수단(점프)이 잡히고 잡음 대비 점프가 클수록 높은 점수.
  3) 물리 일치: 점프 위치가 실제 원소의 K/L3 흡수단(xraydb) 근처이면 가산.
"""
import re
from dataclasses import dataclass, field

import numpy as np
from ..i18n import tx

K_PER_EV = 0.512316


@dataclass
class ColumnSpec:
    energy: int = 0                                   # 0 기반 열 번호
    numer: list = field(default_factory=list)
    denom: list = field(default_factory=list)
    ln: bool = True                                   # Natural log
    invert: bool = False
    const: float = 1.0                                # Multiplicative constant
    units: str = 'eV'                                 # 'eV' | 'keV'
    dtype: str = 'mu'                                 # 'mu' | 'norm' (정규화된 μ(E) 가 들어 있는 경우도 μ 로 읽는다)
    use_ref: bool = False                             # 기준시료 채널을 별도 그룹으로 가져오기
    ref_numer: list = field(default_factory=list)
    ref_denom: list = field(default_factory=list)
    ref_ln: bool = True
    # --- Preprocess (μ(E) 를 만든 뒤, 분석 전에 적용) --------------------------------------
    skip_first: int = 0                               # 앞쪽 N 개 점 제거
    skip_last: int = 0                                # 뒤쪽 N 개 점 제거
    trunc: bool = False                               # 에너지 범위로 자르기
    trunc_min: float = None                           # eV(절대값), None = 제한 없음
    trunc_max: float = None
    despike: bool = False                             # 스파이크(글리치) 점 제거
    despike_sigma: float = 6.0                        # 중앙값 필터 잔차가 이 값 × MAD 보다 크면 제거
    # --- Rebin: Athena 의 표준 3구간 격자(프리엣지 · XANES · EXAFS k 간격)로 다시 만들기 ------------
    rebin: bool = False
    rebin_e0: float = None                            # None = 자동(최대 미분)
    rebin_pre1: float = -200.0                        # 프리엣지 시작(E0 기준 eV)
    rebin_pre2: float = -30.0                         # 프리엣지 끝 = XANES 시작
    rebin_pre_step: float = 10.0
    rebin_xanes_step: float = 0.5
    rebin_exafs1: float = 50.0                        # XANES 끝 = EXAFS 시작(E0 기준 eV)
    rebin_exafs2: float = None                        # EXAFS 끝(E0 기준 eV), None = 데이터 끝
    rebin_kstep: float = 0.05                         # EXAFS 구간 k 간격(Å⁻¹)
    rebin_method: str = 'boxcar'                      # boxcar | centroid | spline

    def has_processing(self):
        """전처리·Rebin 이 하나라도 켜져 있는가(이름 있는 모드로 대체할 수 없다)."""
        return bool(self.skip_first or self.skip_last or self.trunc or self.despike or self.rebin)

    def copy(self):
        return ColumnSpec(**{k: (list(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()})

    def expression(self, labels):
        """사람이 읽는 식. 예: ln( (I0) / (IT) )"""
        nm = lambda idx: ' + '.join(str(labels[i]) if i < len(labels) else '#%d' % (i + 1) for i in idx)
        if not self.numer:
            return tx('(분자 열을 선택하세요)')
        num, den = nm(self.numer), nm(self.denom)
        a, b = (den, num) if self.invert and self.denom else (num, den)
        core = '(%s)' % a if not self.denom else '(%s) / (%s)' % (a, b)
        if self.ln:
            core = 'ln( %s )' % core
            if self.invert and not self.denom:
                core = '-' + core
        elif self.invert and not self.denom:
            core = '1 / ' + core
        core = core if self.const == 1 else '%g × %s' % (self.const, core)
        if self.has_processing():
            ops = [n for n, on in (('skip', self.skip_first or self.skip_last), ('truncate', self.trunc),
                                   ('despike', self.despike), ('rebin', self.rebin)) if on]
            core += '   [%s]' % ', '.join(ops)
        return core


def _sum(data, idx):
    return np.sum([np.asarray(data[i], dtype=float) for i in idx], axis=0)


def _mu(data, numer, denom, ln, invert, const):
    if not numer:
        raise ValueError(tx('분자(Numerator) 열을 하나 이상 선택하세요.'))
    num = _sum(data, numer)
    with np.errstate(divide='ignore', invalid='ignore'):
        if denom:
            den = _sum(data, denom)
            ratio = den / num if invert else num / den
            return const * (np.log(ratio) if ln else ratio)
        if ln:
            v = np.log(num)
            return const * (-v if invert else v)
        return const * (1.0 / num if invert else num)


MIN_POINTS = 20


def _clean_sorted(spec, data):
    e = np.asarray(data[spec.energy], dtype=float) * (1000.0 if spec.units == 'keV' else 1.0)
    mu = _mu(data, spec.numer, spec.denom, spec.ln, spec.invert, spec.const)
    ok = np.isfinite(mu) & np.isfinite(e)
    if ok.sum() < MIN_POINTS:
        raise ValueError(tx('유효한 점이 %d개뿐입니다(NaN·0·음수로 나눈 값 제외). Numerator/Denominator·Natural log 설정을 확인하세요.')
                         % ok.sum())
    order = np.argsort(e[ok], kind='stable')
    return e[ok][order], mu[ok][order]


def find_spikes(mu, sigma=6.0, half=5):
    """Hampel 필터: 각 점을 '자기 주변 창(2·half+1 점)'의 중앙값·MAD 와 비교해 σ × MAD 를 넘으면 스파이크로 본다.

    전역 MAD 로 비교하면 잡음이 거의 없는 곡선에서 곡률 자체가 스파이크로 잡히고, 흡수단처럼 가파른 구간이 오탐된다.
    창 안의 MAD 는 가파른 구간에서 커지므로 흡수단 점은 지워지지 않고, 평평한 구간의 튀는 점만 잡힌다.
    (가파른 구간 바로 옆의 작은 스파이크는 놓칠 수 있다 — 보수적으로 동작한다.)
    """
    from numpy.lib.stride_tricks import sliding_window_view
    mu = np.asarray(mu, dtype=float)
    win = sliding_window_view(np.pad(mu, half, mode='edge'), 2 * half + 1)
    med = np.median(win, axis=1)
    mad = 1.4826 * np.median(np.abs(win - med[:, None]), axis=1)
    floor = 1e-5 * (np.ptp(mu) + 1e-12)                  # 잡음이 거의 없는 데이터에서 수치 오차가 잡히지 않게
    typical = np.median(mad)                              # 전형적인 잡음 수준 — 작은 창의 MAD 가 우연히 너무 작아져 생기는 오탐을 막는다
    return np.abs(mu - med) > sigma * np.maximum(np.maximum(mad, typical), floor)


def rebin_xafs_grid(e, mu, spec):
    """Athena 의 Rebin: 표준 3구간 격자로 다시 만든다(Larch rebin_xafs). → (energy, μ, 사용한 e0)"""
    from larch import Group
    from larch.xafs import pre_edge, rebin_xafs
    e0 = spec.rebin_e0
    if e0 is None:
        g = Group(energy=np.array(e), mu=np.array(mu))
        pre_edge(g)
        e0 = float(g.e0)
    kw = dict(e0=e0, pre1=spec.rebin_pre1, pre2=spec.rebin_pre2, pre_step=spec.rebin_pre_step,
              xanes_step=spec.rebin_xanes_step, exafs1=spec.rebin_exafs1, exafs_kstep=spec.rebin_kstep,
              method=spec.rebin_method)
    if spec.rebin_exafs2 is not None:
        kw['exafs2'] = spec.rebin_exafs2
    out = Group()
    rebin_xafs(np.array(e), mu=np.array(mu), group=out, **kw)
    rb = out.rebinned
    return np.asarray(rb.energy, dtype=float), np.asarray(rb.mu, dtype=float), float(e0)


def process(e, mu, spec):
    """Preprocess → Rebin 을 순서대로 적용한다. → (energy, μ, info). info 는 단계별 점 수 변화."""
    info = {'n_in': len(e), 'skipped': 0, 'truncated': 0, 'spikes': 0, 'rebinned': False, 'e0': None}
    n0 = len(e)
    if spec.skip_first or spec.skip_last:
        a, b = max(0, int(spec.skip_first)), len(e) - max(0, int(spec.skip_last))
        e, mu = e[a:b], mu[a:b]
        info['skipped'] = n0 - len(e)
    if spec.trunc and (spec.trunc_min is not None or spec.trunc_max is not None):
        keep = np.ones(len(e), bool)
        if spec.trunc_min is not None:
            keep &= e >= spec.trunc_min
        if spec.trunc_max is not None:
            keep &= e <= spec.trunc_max
        info['truncated'] = int((~keep).sum())
        e, mu = e[keep], mu[keep]
    if spec.despike and len(e) >= MIN_POINTS:
        bad = find_spikes(mu, spec.despike_sigma)
        info['spikes'] = int(bad.sum())
        e, mu = e[~bad], mu[~bad]
    if len(e) < MIN_POINTS:
        raise ValueError(tx('전처리 후 남은 점이 %d개뿐입니다(최소 %d개). 자르기·제거 설정을 줄여 보세요.') % (len(e), MIN_POINTS))
    if spec.rebin:
        try:
            e, mu, info['e0'] = rebin_xafs_grid(e, mu, spec)
        except Exception as ex:                                   # Larch 내부 오류를 읽을 수 있는 메시지로
            raise ValueError(tx('Rebin 을 적용하지 못했습니다(%s: %s). E0·구간 설정을 확인하세요.') % (type(ex).__name__, ex))
        info['rebinned'] = True
        if len(e) < MIN_POINTS:
            raise ValueError(tx('Rebin 결과가 %d점뿐입니다. 구간·간격 설정을 확인하세요.') % len(e))
    info['n_out'] = len(e)
    return e, mu, info


def compute_with_info(spec, data, apply_processing=True):
    """spec → (energy[eV], μ, info). apply_processing=False 이면 전처리·Rebin 없이 원 신호(미리보기 비교용)."""
    e, mu = _clean_sorted(spec, data)
    if not apply_processing or not spec.has_processing():
        return e, mu, {'n_in': len(e), 'n_out': len(e), 'skipped': 0, 'truncated': 0, 'spikes': 0, 'rebinned': False, 'e0': None}
    return process(e, mu, spec)


def compute(spec, data):
    """spec + 열 데이터(data[열][행]) → (energy[eV], μ). 비정상 값은 제외·에너지 순 정렬 후 전처리·Rebin 을 적용한다."""
    e, mu, _ = compute_with_info(spec, data)
    return e, mu


def compute_reference(spec, data):
    """기준시료 채널. 주 신호와 같은 에너지 격자를 쓰도록 전처리·Rebin 설정도 그대로 적용한다."""
    r = spec.copy()
    r.numer, r.denom, r.ln, r.invert, r.const, r.use_ref = list(spec.ref_numer), list(spec.ref_denom), spec.ref_ln, False, 1.0, False
    return compute(r, data)


# ----------------------------------------------------------------------------- 자동 추론
_NAME_ROLES = {
    'energy': ('energy', 'energyev', 'monoenergy', 'e', 'ev', 'energykev', 'photonenergy', 'setenergy'),
    'i0': ('i0', 'io', 'ion0', 'ichamber0', 'monitor', 'i0ch'),
    'it': ('it', 'i1', 'itrans', 'itransmission', 'ion1'),
    'if': ('if', 'iff', 'ifluor', 'ifl', 'fluor', 'fluorescence', 'sdd', 'me4', 'allch', 'allchme4'),
    'ir': ('ir', 'i2', 'iref', 'reference', 'ref', 'ion2'),
    'mu': ('mu', 'xmu', 'mutrans', 'mufluor', 'absorbance', 'abs'),
}


def _key(name):
    return re.sub(r'[^a-z0-9]', '', str(name).lower())


def name_role(name):
    """열 이름 → 역할(energy/i0/it/if/ir/mu) 또는 None. '(I0)' 같은 괄호 안 표기도 본다."""
    cands = [_key(name)]
    cands += [_key(m) for m in re.findall(r'\(([^)]*)\)', str(name))]
    for k in cands:
        for role, al in _NAME_ROLES.items():
            if k in al:
                return role
    return None


_EDGES = None


def _known_edges():
    """원소 K·L3 흡수단 에너지(eV) 목록(xraydb). 없으면 빈 배열."""
    global _EDGES
    if _EDGES is None:
        try:
            import xraydb
            vals = []
            for z in range(11, 96):
                for ed in ('K', 'L3'):
                    try:
                        e = xraydb.xray_edge(z, ed)
                        if e is not None and 1500 < e.energy < 115000:
                            vals.append(float(e.energy))
                    except Exception:
                        pass
            _EDGES = np.array(sorted(vals))
        except Exception:
            _EDGES = np.array([])
    return _EDGES


def find_energy_column(data, names=None):
    """에너지 열 후보 번호를 점수순으로. 단조 증가 + eV(1000~120000) 또는 keV(1~120) 범위."""
    out = []
    for i in range(len(data)):
        x = np.asarray(data[i], dtype=float)
        if len(x) < 20 or not np.all(np.isfinite(x)):
            continue
        d = np.diff(x)
        mono = max(np.mean(d > 0), np.mean(d < 0))
        med = abs(float(np.median(x)))
        units = 'eV' if 1000 <= med <= 120000 else ('keV' if 1 <= med <= 120 else None)
        if mono < 0.95 or units is None or np.ptp(x) <= 0:
            continue
        score = mono + (0.5 if names and name_role(names[i]) == 'energy' else 0) + (0.2 if i == 0 else 0)
        out.append((score, i, units))
    out.sort(reverse=True)
    return out


def edge_quality(e, mu):
    """μ(E) 후보의 '흡수단다움'. (점수, e0, 점프 SNR, 가까운 실제 흡수단 에너지 또는 None)"""
    n = len(e)
    if n < 30 or not np.all(np.isfinite(mu)):
        return -9.0, None, 0.0, None
    w = max(5, (n // 40) | 1)
    k = np.ones(w) / w
    sm = np.convolve(np.pad(mu, (w // 2, w // 2), mode='edge'), k, mode='valid')
    d = np.gradient(sm, e)
    lo, hi = int(0.08 * n), int(0.92 * n)
    i = lo + int(np.argmax(d[lo:hi]))
    e0 = float(e[i])
    pre = mu[e < e0 - 20]
    post = mu[(e > e0 + 30)]
    if len(pre) < 5 or len(post) < 5:
        return -9.0, e0, 0.0, None
    step = float(np.median(post[: max(5, len(post) // 2)]) - np.median(pre))
    noise = float(np.std(mu - sm)) + 1e-12 * (abs(np.median(mu)) + 1)
    snr = step / noise
    if step <= 0:
        return -3.0, e0, snr, None
    score = float(np.log10(max(snr, 1e-2)))
    near = None
    edges = _known_edges()
    if len(edges):
        j = int(np.argmin(np.abs(edges - e0)))
        if abs(edges[j] - e0) <= 40:
            near = float(edges[j])
            score += 1.0                                   # 실제 흡수단 근처 → 강한 증거
    # 점프가 μ 전체 변화의 대부분이어야 한다(잡음·드리프트 구분)
    rel = step / (np.ptp(mu) + 1e-12)
    score += 0.5 * min(rel, 1.0)
    return score, e0, float(snr), near


def header_mode_hint(meta):
    """헤더 값 어딘가에 Transmission / Fluorescence 가 적혀 있으면 'transmission'/'fluorescence'."""
    txt = ' '.join(str(v) for v in (meta or {}).values()).lower()
    key = str((meta or {}).get('Scanning Mode', '')).lower()
    if 'fluor' in key:
        return 'fluorescence'
    if 'transmission' in key:
        return 'transmission'
    if 'fluor' in txt and 'transmission' not in txt:
        return 'fluorescence'
    if 'transmission' in txt and 'fluor' not in txt:
        return 'transmission'
    return None


def infer_specs(data, names, meta=None, top=4):
    """자동 추론 — [(점수, ColumnSpec, 근거 문자열)] 점수 내림차순. 에너지 열을 못 찾으면 [].

    후보: ln(a/b)(투과·기준시료형), a/b(형광형), 단일 열 a(이미 μ(E)). 점수 = 흡수단 SNR(log) + 실제 흡수단 일치
    + 이름 규칙 + 헤더 Scanning Mode 일치. (점수 차가 작으면 `confident=False` 에 해당 — `is_confident` 참고)
    """
    ecols = find_energy_column(data, names)
    if not ecols:
        return []
    _, ei, units = ecols[0]
    e = np.asarray(data[ei], dtype=float) * (1000.0 if units == 'keV' else 1.0)
    order = np.argsort(e, kind='stable')
    hint = header_mode_hint(meta)
    n_rows = len(e)
    cols = []
    for i in range(len(data)):
        if i == ei:
            continue
        y = np.asarray(data[i], dtype=float)
        key = _key(names[i])
        if 'time' in key or 'preset' in key:                       # 적분 시간·타이머 열은 신호가 아니다
            continue
        if (np.all(np.isfinite(y)) and np.ptp(y) > 0 and np.mean(y > 0) > 0.98
                and len(np.unique(y)) > 0.3 * n_rows):             # 계단형(몇 개 값만 반복) 열 제외
            cols.append(i)
    roles = {i: name_role(names[i]) for i in range(len(data))}
    cands = []

    # 이름·헤더가 주된 근거다. 투과 스캔에서는 IF/I0 나 IT/IR(기준시료)도 모두 흡수단이 보이므로
    # '흡수단이 잘 보이는가'만으로는 시료 투과와 구분할 수 없다 → 의미(역할) 가산점을 크게 둔다.
    def role_bonus(ra, rb, form):
        if form == 'single':
            return (3.0, tx('열 이름: μ')) if ra == 'mu' else (0.0, '')
        if form == 'ln' and (ra, rb) == ('i0', 'it'):
            return (1.0, tx('열 이름: ln(I0/IT) — 시료 투과')) if hint == 'fluorescence' else (3.0, tx('열 이름: ln(I0/IT) — 시료 투과'))
        if form == 'ln' and (ra, rb) == ('it', 'ir'):
            return 1.5, tx('열 이름: ln(IT/IR) — 기준시료')
        if form == 'ratio' and (ra, rb) == ('if', 'i0'):
            return (1.5, tx('열 이름: IF/I0')) if hint == 'transmission' else (3.0, tx('열 이름: IF/I0 — 형광'))
        return 0.0, ''

    def add(numer, denom, ln, invert=False):
        spec = ColumnSpec(energy=ei, numer=list(numer), denom=list(denom), ln=ln, invert=invert, units=units)
        try:
            ee, mu = compute(spec, data)
        except ValueError:
            return
        edge_sc, e0, snr, near = edge_quality(ee, mu)
        if edge_sc < -2:
            return
        why = [tx('흡수단 %.0f eV, 점프 SNR %.0f') % (e0, snr)]
        if near:
            why.append(tx('실제 흡수단 %.0f eV 근처') % near)
        form = 'ln' if ln and denom else ('ratio' if denom else 'single')
        bonus, label = role_bonus(roles.get(numer[0]), roles.get(denom[0]) if denom else None, form)
        if label:
            why.append(label)
        if hint and bonus >= 3.0:
            why.append(tx('헤더: %s 와 일치') % hint)
            bonus += 1.0
        sc = bonus + 0.6 * edge_sc                                 # 데이터 형태는 보조 근거(같은 역할 후보끼리의 우열 등)
        cands.append((sc, spec, ', '.join(why)))

    for a in cols:
        add([a], [], False)                                # 단일 열이 이미 μ(E)
        for b in cols:
            if a != b:
                add([a], [b], True)                        # ln(a/b)
                add([a], [b], False)                       # a/b
    cands.sort(key=lambda t: -t[0])
    uniq, seen = [], set()
    for sc, sp, why in cands:                              # 같은 (분자,분모) 는 점수 높은 형태만
        k = (tuple(sp.numer), tuple(sp.denom))
        if k in seen:
            continue
        seen.add(k)
        uniq.append((sc, sp, why))
    return uniq[:top]


def is_confident(specs, min_gap=0.4, min_score=1.0):
    """1순위가 충분히 높고 2순위와 차이가 날 때만 자동 적용을 신뢰한다."""
    if not specs:
        return False
    if specs[0][0] < min_score:
        return False
    return len(specs) < 2 or specs[0][0] - specs[1][0] >= min_gap
