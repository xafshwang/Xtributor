# -*- coding: utf-8 -*-
"""Athena 의 data group 에 해당하는 객체 — 원자료(열) + 현재 분석 파라미터 + 분석 결과."""
from dataclasses import dataclass, field

import numpy as np
from ..i18n import tx

# 'fluorescence' = IF/I0 (단일 채널), 'fluorescence_me4' = ME-4 다채널 합 / I0, 'mu' = 열에 이미 μ(E) 가 있는 경우
# 'custom' = 사용자가 열 선택 대화상자에서 지정한 조합(self.spec, core.columns.ColumnSpec)
MODES = ('transmission', 'fluorescence', 'fluorescence_me4', 'reference', 'mu', 'custom')


@dataclass(eq=False)          # 그룹은 값이 아니라 동일성으로 비교한다(numpy 배열 필드 비교 오류 방지)
class XafsGroup:
    name: str
    filename: str = ''
    fmt: str = ''
    header: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)
    data: np.ndarray = None                      # (열, 행)
    mode: str = 'transmission'
    e0_header: float = None
    energy: np.ndarray = None
    mu: np.ndarray = None
    params: object = None                        # core.analysis.Params
    result: object = None                        # larch Group (pre_edge/autobk/xftf 결과)
    kmax_used: float = None                      # 실제 적용된 정방향 FT kmax
    eshift: float = 0.0                          # Energy shift (eV): 분석 때 energy + eshift
    mult: float = 1.0                            # Plot multiplier (표시 전용)
    yoff: float = 0.0                            # y-axis offset (표시 전용)
    frozen: bool = False                         # Freeze: 파라미터 변경 잠금
    element: str = ''
    edge: str = ''
    spec: object = None                          # ColumnSpec — 열 선택 대화상자의 지정(mode='custom')
    process_info: dict = None                    # 전처리·Rebin 결과(점 수 변화) — 열 선택 대화상자에서 켠 경우
    note: str = ''                               # 분석 중 알림(예: clamp 를 낮춰 재시도함)
    clamp_hint: tuple = None                     # (요청한 clamp_hi, 실제 수렴한 clamp_hi) — 재계산 시 느린 실패를 건너뜀
    quality: dict = None                        # PALADIN 판정 결과(quality.assess) — 참고용 힌트
    fit: object = None                           # Artemis 피팅 결과(core.fit.run_fit 의 dict) — 그래프에 겹쳐 그린다
    marked_e: list = field(default_factory=list)    # 글리치로 표시한 점의 에너지(group.energy 값, 아직 제거 전)
    removed_e: list = field(default_factory=list)   # 글리치로 제거한 점의 에너지 — set_mode 로 다시 만들어도 같은 점을 뺀다
    _pre_removal: tuple = None                   # 첫 제거 직전의 (energy, mu) — 병합·프로젝트 그룹의 복원용

    # 글리치 점 표시·제거 -----------------------------------------------------------
    def toggle_mark(self, e):
        """에너지 e 의 점 표시를 켜고 끈다. 켜졌으면 True."""
        for m in self.marked_e:
            if abs(m - e) < 1e-6:
                self.marked_e.remove(m)
                return False
        self.marked_e.append(float(e))
        self.marked_e.sort()
        return True

    def _drop_removed(self):
        if self.removed_e and self.energy is not None:
            keep = np.ones(len(self.energy), bool)
            for e in self.removed_e:
                keep &= np.abs(self.energy - e) >= 1e-6
            self.energy, self.mu = self.energy[keep], self.mu[keep]

    def remove_points(self, energies):
        """에너지가 energies 인 점들을 데이터에서 뺀다(분석은 호출한 쪽이 다시 돌린다). 제거한 개수를 돌려준다."""
        energies = [float(e) for e in energies]
        keep = np.ones(len(self.energy), bool)
        for e in energies:
            keep &= np.abs(self.energy - e) >= 1e-6
        n = int((~keep).sum())
        if n == 0:
            return 0
        if keep.sum() < 20:
            raise ValueError(tx('점이 너무 적게 남아 제거할 수 없습니다.'))
        if self._pre_removal is None:
            self._pre_removal = (self.energy.copy(), self.mu.copy())
        self.energy, self.mu = self.energy[keep], self.mu[keep]
        self.removed_e = sorted(set(self.removed_e) | set(energies))
        self.marked_e = [m for m in self.marked_e if all(abs(m - e) >= 1e-6 for e in energies)]
        self.result = None
        return n

    def restore_removed(self):
        """제거한 점을 모두 되살린다(원본 파일 그룹은 열 지정대로 다시 만들고, 병합·프로젝트 그룹은 저장해 둔 값으로)."""
        self.removed_e = []
        self.marked_e = []
        if self.data is not None and self.fmt not in ('merged', 'athena') and self.mode in MODES:
            self.set_mode(self.mode)
        elif self._pre_removal is not None:
            self.energy, self.mu = (a.copy() for a in self._pre_removal)
        self._pre_removal = None
        self.result = None

    def column(self, name):
        if name not in self.columns:
            return None
        return np.asarray(self.data[self.columns.index(name)], dtype=float)

    def set_mode(self, mode):
        """채널에서 μ(E)를 만든다. 투과 ln(I0/IT), 형광 IF/I0, 기준시료 ln(IT/IR)."""
        if mode not in MODES:
            raise ValueError(tx('mode 는 %s 중 하나') % (MODES,))
        if mode == 'custom':
            if self.spec is None:
                raise ValueError(tx("열 지정이 없습니다. 'Columns…' 버튼으로 에너지·분자·분모 열을 선택하세요."))
            from .columns import compute_with_info
            self.energy, self.mu, self.process_info = compute_with_info(self.spec, self.data)
            self.mode, self.result = 'custom', None
            self._drop_removed()
            return
        e = self.column('energy')
        if e is None:
            e = np.asarray(self.data[0], dtype=float)
        i0, it, iff, ir = (self.column(c) for c in ('i0', 'it', 'iff', 'ir'))
        with np.errstate(divide='ignore', invalid='ignore'):
            if mode == 'mu':
                mu = self.column('mu')
                if mu is None:
                    raise ValueError(tx("'mu' 모드에 필요한 열(mu)이 없습니다."))
            elif mode == 'transmission':
                num, den, f = i0, it, np.log
            elif mode == 'fluorescence':
                num, den, f = iff, i0, lambda x: x
            elif mode == 'fluorescence_me4':
                num, den, f = self.column('me_4'), i0, lambda x: x
            else:
                num, den, f = it, ir, np.log
            if mode != 'mu':
                if num is None or den is None:
                    raise ValueError(tx('%s 모드에 필요한 열이 없습니다.') % mode)
                mu = f(num / den)
        ok = np.isfinite(mu) & np.isfinite(e)
        order = np.argsort(e[ok], kind='stable')
        self.energy, self.mu = e[ok][order], mu[ok][order]
        self.mode = mode
        self.result = None
        self._drop_removed()
