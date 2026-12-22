# -*- coding: utf-8 -*-
"""3단계 글리치 — "처음 보는 에너지" 구역 전용 **1D CNN**(번들 키 `stage3_glitch_novel_cnn`).  🟢 [추가, 2026-11-25]

왜 CNN 인가(Job list J-16, 정식 코퍼스 5-fold out-of-fold): 점 단위 HGB(수작업 feature)는 `energy_recurrence`(그 에너지에 다른 파일의 글리치가 있었는가)를
가장 강한 단서로 쓴다. 그래서 다른 파일에 한 번도 글리치가 없던 에너지의 글리치(정식 5%·레거시 14%)는 구조적으로 못 잡는다(재현율 0).
곡선(μ, 1차·2차 차분, 위치)만 보는 합성곱 신경망은 그 단서를 쓰지 않아 이 구역에서 재현율 0.58 을 냈다. 반복 에너지 구역은 HGB, 새 에너지 구역은 CNN 이 판정하는
구역 혼합이 전체 F1 을 유지(0.812→0.819)하면서 새 에너지 글리치를 상당수 잡는다 — 같은 오탐 수에서 기존 leave-one-file-out HGB 혼합보다 더 많이 잡았다.

설계 제약
  · **추론은 numpy 만** 쓴다(PyTorch 는 앱·웹 배포물에 넣기에 무겁고, 설치된 버전은 RTX 5060 Ti 를 지원하지 않는다). 가중치는 번들에 numpy 배열로 저장한다.
  · **학습만 PyTorch(CPU)** 를 쓴다 — `fit_fcn` 안에서 늦게 import 하므로 추론·배포 경로는 torch 없이 돈다. `import torch` 에는 `KMP_DUPLICATE_LIB_OK=TRUE` 가 필요(이 프로세스 한정).
  · 입력은 정규화된 μ(E) 곡선 하나뿐이다 — 학습·추론이 같은 `cnn_inputs()` 를 쓴다(feature 를 두 곳에서 따로 만들면 어긋난다는 ml/features.py 의 원칙 그대로).
"""
import os

import numpy as np

CNN_VERSION = 1
CNN_CHANNELS = 40
CNN_DILATIONS = (1, 2, 4, 8, 1, 2)
CNN_GROUPS = 4
CNN_MIN_POINTS = 30
# 구역 혼합에서 새 에너지 구역의 판정 임계값. A/B(정식 코퍼스 5-fold OOF, 새 에너지 구역 양성 233점):
#   0.99  → 전체 F1 0.817, 새 구역 TP 89 / FP 76 (정밀도 0.54, 재현율 0.38)
#   0.995 → 전체 F1 0.819, 새 구역 TP 73 / FP 37 (정밀도 0.66, 재현율 0.31)   ← 채택(글리치 후보는 정밀도 우선 — 기존 임계값 0.98 과 같은 방침)
CNN_NOVEL_THRESHOLD = 0.995


def _robust_scale(v):
    return 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-6


def cnn_inputs(mu):
    """곡선 하나 → (4, n) float32: [μ(−1~3 로 자름), 1차 차분/MAD, 2차 차분/MAD (±25 로 자름), 위치(0~1)]. 학습·추론 공용."""
    mu = np.nan_to_num(np.asarray(mu, dtype=float), nan=0.0, posinf=3.0, neginf=-1.0)
    n = len(mu)
    d1 = np.diff(mu, prepend=mu[0])
    d2 = np.zeros(n)
    if n > 2:
        d2[1:-1] = mu[2:] - 2 * mu[1:-1] + mu[:-2]
    return np.stack([np.clip(mu, -1, 3), np.clip(d1 / _robust_scale(d1), -25, 25),
                     np.clip(d2 / _robust_scale(d2), -25, 25), np.linspace(0, 1, n)]).astype(np.float32)


# ---------------------------------------------------------------- numpy 추론
def _erf(x):
    from scipy.special import erf          # scipy 는 이미 필수 의존성(larch / savgol)
    return erf(x)


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _conv1d(x, w, b, dilation):
    """x: (cin, n), w: (cout, cin, k), 'same' 제로 패딩(PyTorch 의 padding=dilation*(k-1)/2 와 같다)."""
    cout, cin, k = w.shape
    n = x.shape[1]
    pad = dilation * (k - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad)))
    out = np.zeros((cout, n), dtype=np.float32)
    for j in range(k):
        out += w[:, :, j] @ xp[:, j * dilation: j * dilation + n]
    return out + b[:, None]


def _group_norm(x, weight, bias, groups, eps=1e-5):
    c, n = x.shape
    g = x.reshape(groups, c // groups, n)
    mean = g.mean(axis=(1, 2), keepdims=True)
    var = g.var(axis=(1, 2), keepdims=True)
    g = (g - mean) / np.sqrt(var + eps)
    return g.reshape(c, n) * weight[:, None] + bias[:, None]


def cnn_logits(cnn, X):
    """번들 `cnn`(dict) 과 입력 (4, n) → 점마다 로짓 (n,)."""
    w = cnn['weights']
    h = _gelu(_conv1d(X, w['inp.weight'], w['inp.bias'], 1))
    for i, dl in enumerate(cnn.get('dilations', CNN_DILATIONS)):
        z = _conv1d(h, w['blocks.%d.weight' % i], w['blocks.%d.bias' % i], dl)
        z = _group_norm(z, w['norms.%d.weight' % i], w['norms.%d.bias' % i], cnn.get('groups', CNN_GROUPS))
        h = h + _gelu(z)
    return (w['out.weight'][:, :, 0] @ h + w['out.bias'][:, None])[0]


def cnn_curve_probs(cnn, mu):
    """곡선 전체의 점별 글리치 확률 (n,). 곡선이 너무 짧으면 None(호출부는 HGB 새 에너지 모델로 대신한다)."""
    if cnn is None or mu is None or len(mu) < CNN_MIN_POINTS:
        return None
    logit = cnn_logits(cnn, cnn_inputs(mu))
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))


# ---------------------------------------------------------------- 학습(PyTorch, CPU)
def fit_fcn(samples, epochs=14, seed=0, batch=12, pos_weight=25.0, log=print):
    """samples: [{'X': (4,n) float32, 'y': (n,) float32, 'w': (n,) float32(손실 가중치, 0=판단 안 함)}, ...] → 번들용 dict(가중치 numpy).
    길이가 비슷한 스펙트럼끼리 묶어 패딩을 최소화한다(추론은 패딩 없이 한 곡선씩 돌므로 둘의 차이를 줄이려는 것).
    5-fold 실험(ml/evaluate_cnn_vs_hgb.py)의 설정을 그대로 따른다: AdamW lr 2e-3 매 에폭 ×0.85, BCE pos_weight 25."""
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FCN(nn.Module):
        def __init__(self, cin=4, ch=CNN_CHANNELS):
            super().__init__()
            self.inp = nn.Conv1d(cin, ch, 5, padding=2)
            self.blocks = nn.ModuleList([nn.Conv1d(ch, ch, 5, padding=2 * dl, dilation=dl) for dl in CNN_DILATIONS])
            self.norms = nn.ModuleList([nn.GroupNorm(CNN_GROUPS, ch) for _ in self.blocks])
            self.out = nn.Conv1d(ch, 1, 1)

        def forward(self, x):
            h = F.gelu(self.inp(x))
            for c, nm in zip(self.blocks, self.norms):
                h = h + F.gelu(nm(c(h)))
            return self.out(h).squeeze(1)

    torch.set_num_threads(max(1, min(12, os.cpu_count() or 4)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FCN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    order = sorted(range(len(samples)), key=lambda i: samples[i]['X'].shape[1])
    chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
    pw = torch.tensor(float(pos_weight))

    def pad(arrs):
        L = max(a.shape[-1] for a in arrs)
        out = np.zeros((len(arrs),) + arrs[0].shape[:-1] + (L,), np.float32)
        for k, a in enumerate(arrs):
            out[k, ..., :a.shape[-1]] = a
        return torch.from_numpy(out)

    for ep in range(epochs):
        model.train()
        tot = 0.0
        for ci in rng.permutation(len(chunks)):
            b = [samples[i] for i in chunks[ci]]
            X, Y, M = pad([s['X'] for s in b]), pad([s['y'] for s in b]), pad([s['w'] for s in b])   # 패딩(0)은 손실에서 제외
            loss = (F.binary_cross_entropy_with_logits(model(X), Y, pos_weight=pw, reduction='none') * M).sum() / M.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        for g in opt.param_groups:
            g['lr'] *= 0.85
        log("    CNN 에폭 %d/%d  loss %.4f" % (ep + 1, epochs, tot / max(len(chunks), 1)))
    weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    return {'version': CNN_VERSION, 'weights': weights, 'dilations': list(CNN_DILATIONS), 'groups': CNN_GROUPS,
            'channels': CNN_CHANNELS, 'epochs': epochs, 'seed': seed, 'threshold': CNN_NOVEL_THRESHOLD}
