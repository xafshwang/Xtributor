# -*- coding: utf-8 -*-
"""WT-EXAFS — k·R 두 축으로 EXAFS 신호를 보는 연속 웨이블릿 변환(Morlet).

푸리에 변환은 'R 성분이 있다'만 알려 주지만, 웨이블릿 변환은 그 성분이 어느 k 영역에서 오는지도 보여 준다.
같은 R 에 있는 가벼운 원자/무거운 원자는 k 의존성(후방산란 진폭)이 달라 이 지도에서 구분된다(Munoz 2003, Funke 2005).

구현: 분석(analytic) Morlet 웨이블릿을 주파수 영역에서 곱해 FFT 로 계산한다.
  척도 a 와 R 의 관계  R = η / (2a)   (χ(k) ∝ sin(2kR) 이므로 웨이블릿 주파수 η/a = 2R)
  σ 는 k 해상도와 R 해상도의 균형을 정한다(크면 R 해상도↑, k 해상도↓).
출력 진폭은 sin(2kR0) 형 신호의 진폭 A 에 대해 지도의 최대값이 대략 A 가 되도록 규격화했다.
"""
import numpy as np
from ..i18n import tx


def morlet_cwt(k, signal, rgrid, eta=10.0, sigma=1.0):
    """k: 균일 간격 격자(오름차순), signal: 같은 길이의 신호(예: k^w·χ), rgrid: 계산할 R(Å) 배열.
    반환: |W| 배열, shape (len(k), len(rgrid)) — 첫 축이 k.
    """
    k = np.asarray(k, dtype=float)
    f = np.asarray(signal, dtype=float)
    if k.ndim != 1 or f.shape != k.shape or len(k) < 8:
        raise ValueError(tx('k 와 신호는 같은 길이(8점 이상)의 1차원 배열이어야 합니다.'))
    dk = float(np.mean(np.diff(k)))
    if not np.allclose(np.diff(k), dk, rtol=1e-3, atol=1e-9) or dk <= 0:
        raise ValueError(tx('k 격자가 균일하지 않습니다.'))
    rgrid = np.asarray(rgrid, dtype=float)
    if np.any(rgrid <= 0):
        raise ValueError(tx('R 은 0 보다 커야 합니다.'))
    n = len(f)
    npad = 1 << int(np.ceil(np.log2(2 * n)))            # 가장자리 순환(wrap-around) 방지용 0 채움
    F = np.fft.fft(f, npad)
    w = 2 * np.pi * np.fft.fftfreq(npad, d=dk)           # 각주파수(rad/Å⁻¹)
    pos = (w > 0).astype(float)                          # 해석 신호: 양의 주파수만
    out = np.empty((n, len(rgrid)))
    for j, R in enumerate(rgrid):
        a = eta / (2.0 * R)
        g = np.exp(-0.5 * (sigma * (a * w - eta)) ** 2) * pos
        out[:, j] = np.abs(np.fft.ifft(F * g * 2.0)[:n])     # 해석 신호(양의 주파수 ×2)의 크기 = 진폭 A
    return out


def wt_exafs(k, chi, kweight=2, kmin=0.0, kmax=None, rmin=0.2, rmax=6.0, nr=120, eta=10.0, sigma=1.0):
    """χ(k) 에서 WT-EXAFS 지도를 만든다. 반환 (k_crop, R, |W|) — |W| 는 (len(k_crop), nr).
    k 가 0.05 간격이 아니어도 균일 격자로 보간한다.
    """
    k = np.asarray(k, dtype=float)
    chi = np.asarray(chi, dtype=float)
    ok = np.isfinite(k) & np.isfinite(chi)
    k, chi = k[ok], chi[ok]
    if len(k) < 8:
        raise ValueError(tx('χ(k) 점이 너무 적습니다.'))
    kmax = float(k[-1]) if kmax is None else float(kmax)
    if not (0 <= kmin < kmax):
        raise ValueError(tx('k 범위가 올바르지 않습니다(0 ≤ kmin < kmax).'))
    if not (0 < rmin < rmax):
        raise ValueError(tx('R 범위가 올바르지 않습니다(0 < Rmin < Rmax).'))
    dk = 0.05
    kk = np.arange(0.0, k[-1] + dk / 2, dk)               # 0 부터 균일 격자 — 0 이전 구간은 신호 0
    f = np.interp(kk, k, chi * k ** kweight, left=0.0, right=0.0)
    f[kk < k[0]] = 0.0
    R = np.linspace(rmin, rmax, int(nr))
    W = morlet_cwt(kk, f, R, eta=eta, sigma=sigma)
    sel = (kk >= kmin) & (kk <= kmax)
    return kk[sel], R, W[sel]
