# -*- coding: utf-8 -*-
"""웹 코어가 쓰는 상수.

BL8C 에서는 이 값들이 `views/analysis_window.py`(PyQt5 모듈) 안에 있어서 Qt 없이 가져올 수 없었다.
값은 그 파일과 **같아야** 한다(리뷰 화면과 같은 곡선·같은 구간을 보게 하려는 것) —
`tests/test_parity.py` 가 BL8C 쪽 값과 대조한다.
"""

# 리뷰 화면의 기본 정규화 파라미터(analysis_window.DEFAULT_NORM_SETTINGS)
DEFAULT_NORM_SETTINGS = {
    'e0': 'auto', 'pre1': '-150', 'pre2': '-30',
    'norm1': '150', 'norm2': '800', 'nnorm': '2',
    'rbkg': '1.0', 'kmin': '0.0', 'kmax': '14.0',
    'ft_kmin': '3.0', 'ft_kmax': '13.0', 'kweight': '2',
    'edge_step': 'N/A',
}

GLITCH_KSPACE_BOUNDARY = 2.0      # 이 k 미만은 μ(E) 화면이 더 잘 보이는 구간(안내용)
GLITCH_KSPACE_REVIEW_MAX = 14.0   # 이 k 초과 글리치 후보는 사람이 판단하지 않는 구간
K_FROM_EV = 0.512316              # k[Å⁻¹] = 0.512316 · √(E − E0 [eV])
RSPACE_PLOT_RMAX = 6.0

# 후보 확률을 얼마까지 내려보낼지(화면의 임계값 슬라이더 범위 = 0.50~0.99)
CANDIDATE_MIN_PROB = 0.50

# 1·2·2b 단계 "그렇다" 판정, 0단계 낮은 확신도 기준 (ml/auto_review.py 와 동일)
STAGE12_THRESHOLD = 0.5
STAGE0_LOW_CONFIDENCE = 0.30
KR_SPACE_TIMEOUT_SEC = 3.0
MIN_POINTS = 20

# 학습에서 제외한 스캐닝 모드(ml/train_pipeline.EXCLUDED_SCAN_MODES)
EXCLUDED_SCAN_MODES = {"Fly-Scan"}
LEGACY_FORMAT_COLUMN_MARKER = 'Set-Energy(eV)'
LEGACY_FORMAT_MAX_YEAR = 2020

# 업로드 제한(내부망이라도 서버가 한 파일에 묶이지 않도록)
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_FILES_PER_JOB = 200
