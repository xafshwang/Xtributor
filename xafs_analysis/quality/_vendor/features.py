"""ML 파이프라인 학습(ml/train_pipeline.py)과 GUI 실시간 예측(views/analysis_window.py)이
공유하는 feature 계산 로직. 학습 때 쓴 계산식과 추론(실시간 예측) 때 쓰는 계산식이 조금이라도
다르면 예측이 무의미해지므로, 반드시 이 파일 하나만 두 곳에서 그대로 가져다 쓸 것 — 절대
각자 따로 구현하지 말 것.
"""
from collections import defaultdict
import numpy as np
# 🟢 [추가, 2026-09-21] compute_detrended_point_features()용 — 국소 추세 제거(Savitzky-Golay)와 강건 스케일
# (이동 중앙값). larch가 이미 scipy에 의존하므로 새 의존성은 아니다.
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter
# 🟢 [추가, 2026-09-17] compute_background_shape_features()가 mu를 평탄화(normalize)하는 데만 쓴다 —
# autobk/xftf 같은 무거운 연산은 쓰지 않는다(아래 BKG_* 상수 주석 참고).
from larch import Group
from larch.xafs import pre_edge

# 🟢 [추가, 2026-09-24] compute_true_kspace_point_features()용 — views/analysis_window.py의 같은
# 상수와 동일(k = 0.512316·√(E−E0)). 두 곳이 각자 정의하지만 물리 상수라 값을 공유할 필요는 없고
# 독립적으로 유지해도 안전하다 — 학습/추론 일관성은 이 파일 하나만 쓰는 원칙으로 이미 보장됨.
K_FROM_EV = 0.512316

WINDOW = 7
# 🟢 [추가] compute_spectrum_features의 candidate_glitch_frac이 "글리치처럼 보이는 포인트"를
# 셀 때 쓰는 MAD z-score 임계값. CodeSaver/glitch_detector.py의 기본 threshold(3.0)와 맞춰서,
# 규칙 기반 로직과 같은 기준으로 "후보"를 정의한다.
CANDIDATE_MAD_THRESHOLD = 3.0
# 🟢 [추가] energy_recurrence(아래 build_energy_recurrence)가 절대 에너지를 묶는 반올림 단위(eV).
# DCM(모노크로미터) 글리치 등 시료와 무관하게 항상 같은 절대 에너지에서 반복되는 신호를
# 실제 리뷰 데이터에서 확인했을 때(예: 8642eV가 서로 다른 128개 파일에서 반복) 쓴 값과 동일.
ENERGY_RECURRENCE_BIN_EV = 1
# 🟢 [추가, 2026-09-16] 이종 엣지(다른 원소의 흡수단 혼입)는 물리적으로 한 포인트가 아니라 계단
# 모양으로 여러 포인트에 걸쳐 나타나는 "사건"인데, 리뷰어는 사건 하나당 대표 포인트 하나만 클릭해
# 마킹하는 경우가 흔하다(사용자 지적, 2026-09-16: "이종엣지에 엣지스텝 구간이 다수 추천이 붙는
# 경우가 있는데 난 오로지 하나만 체크하고 있어. 따라서 정확도에 영향을 줄 것 같은데"). 실제로
# 모델은 그 구간 전체를 후보로 올바르게 잡아내는데(Recall이 Precision보다 훨씬 높게 나오는 패턴,
# CLAUDE.md 참고), 마킹 안 된 나머지 포인트들이 학습/집계에서 강제로 "확실한 음성"으로 취급되면서
# 훈련 라벨 노이즈와 Prediction_Log Precision 왜곡을 동시에 만든다. 이 여유값(10eV)은 이미 이
# 앱에서 "이종 엣지 감지 시 post-edge(norm2)/kmax 자동 축소"에 쓰던 EDGE_MARGIN_EV와 동일 — 새
# 숫자를 만들지 않고 기존 관례를 재사용한다(views/analysis_window.py, core/xafs_engine.py 참고).
EDGE_LABEL_TOLERANCE_EV = 10.0
# 🟢 [추가, 2026-09-28] 위 대칭 허용오차(±10eV)와 별개로, **글리치 후보 억제**에는 비대칭 창을
# 쓴다. 사용자 재지적(2026-09-28, "이종엣지 부근에서는 비정상적으로 포인트가 치솟다보니 글리치로
# 오인하는것 같아"): 리뷰어가 이종 엣지를 마킹해 놨는데도 그 바로 위에 글리치 후보가 계속 떴다.
# 실측 원인 — 스크린샷 사례(Ni_CoNiCuMnRu.000)의 오탐은 마킹 지점에서 11.97eV 위라 ±10eV 창을
# 2eV 차이로 비껴갔다. 이종 엣지 마킹 147건 전체에서 마킹 기준 '부호 있는 거리'별 후보 밀도를
# 재보니(edge_distance_profile) 오탐은 +5~+15eV에 몰려 있었고(후보율 2.03%/0.68% vs 배경 0.1~0.4%),
# -10~+50eV 구간에는 리뷰어가 찍은 진짜 글리치가 **단 한 점도 없었다**. 반대로 -30eV 아래와
# +60eV 위의 후보는 전부 실제 글리치였다. 즉 교란은 엣지 위쪽(제2원소의 XANES 백색선·첫 진동)으로
# 비대칭하게 퍼지며, 그 폭은 대략 +20eV에서 끝난다. 그래서 창을 -10 ~ +20eV로 잡는다 — 관측된
# 오탐 덩어리를 여유 있게 덮으면서, 진짜 글리치가 실제로 존재하는 +60eV 대까지는 절대 닿지 않는다.
# ⚠️ 이 창은 **리뷰어가 직접 마킹한** 이종 엣지에만 적용한다(모델이 예측만 한 엣지는 제외) —
# 엣지 예측이 틀렸을 때 진짜 글리치를 조용히 숨기는 일이 없어야 하기 때문.
EDGE_SUPPRESS_BELOW_EV = 10.0
EDGE_SUPPRESS_ABOVE_EV = 20.0
# 🟢 [추가, 2026-09-18] "배경 이상"(is_background_anomaly) 전용 형상 feature — 아래
# compute_background_shape_features() 참고. post-edge 구간을 "엣지에서 이만큼 떨어진 뒤부터"로
# 자를 때 쓰는 여유(eV)와, 국소 편차를 재는 스무딩 창(포인트 수) 3종(좁음/중간/넓음).
# 🟢 [배경] 2026-09-17에 먼저 시도한 rspace_low_r_residual(R<1.2Å 잔여 신호)은 제거했다 — 실측
# 조사 결과 모델이 놓치는 양성(FN)을 정상과 구분하는 힘이 AUC 0.517(동전던지기 수준)로 사실상
# 없었는데, 계산 비용은 autobk+xftf라 가장 비쌌다(파일 클릭마다 실시간 계산). 아래 형상 feature는
# pre_edge만 쓰므로 훨씬 싸면서 FN 구분 AUC가 0.899(bkg_broad_rise)로 압도적이다.
BKG_POST_EDGE_MARGIN_EV = 50.0
BKG_SMOOTH_WINDOWS = {'bkg_local_dev_s': 7, 'bkg_local_dev_m': 21, 'bkg_local_dev_l': 61}
SPECTRUM_FEATURES = ['n_points', 'energy_span', 'mu_range', 'mu_std', 'roughness', 'monotonic_frac',
                      'i0_roughness', 'candidate_glitch_frac', 'is_fluorescence',
                      'bkg_local_dev_s', 'bkg_local_dev_m', 'bkg_local_dev_l',
                      'bkg_broad_rise', 'bkg_trend_reversals',
                      'noise_d2_abs', 'noise_d1_abs']
# 🟢 [추가, 2026-11-12] 절대 잡음 2종(noise_d2_abs/noise_d1_abs) — 정식 코퍼스에서 **Noisy + 이종 엣지가 함께
# 있는 스펙트럼의 Noisy 재현율이 0.63**(Noisy만 0.89, 5-fold OOF, Noisy+엣지 18건)으로 낮았다. 기존 거칠기
# feature(`roughness`)는 mu_range 로 정규화한 값이라 이 스펙트럼들은 μ(E)에서 절대 잡음이 32% 더 작게
# 나와(0.0016 대 0.0023, edge step=1 단위) 놓쳤고, 이 두 feature 는 edge step=1 로 정규화된 곡선의
# **절대 점간 잡음**(MAD 기반이라 엣지 계단 몇 점에는 흔들리지 않음)을 직접 준다. 엣지 위치를 몰라도 되고
# 계산이 가볍다. 5-fold OOF A/B(시드 5회 평균): Noisy+엣지 재현율 0.633→0.800, 전체 Noisy F1 0.872→0.880
# (정식), 0.919→0.932(레거시, 엣지 겹침 57건은 0.912→0.930). 엣지 앞에서 잘라 계산하는 안(V1)은 정식 0.767,
# 레거시 무효라 채택하지 않았다. ⚠️ 이 목록이 바뀌면 1·2·2b 모델은 재학습해야 한다 — 추론은 번들에 저장된
# 목록을 읽으므로 옛 모델은 그대로 동작한다.
# 🟢 [추가, 2026-09-21] 국소 추세 제거 잔차 z 4종(mu_res_z_7/15/31, mu_spike_z) — 아래
# compute_detrended_point_features() 참고. 레거시 2,075건 A/B(5개 분할 평균): 기존 8개만 F1 0.545~0.574 →
# 추가 시 0.640~0.659(P 0.50→0.64, R 0.60→0.68, PR-AUC 0.49→0.61). 진단 근거: 리뷰어가 마킹한 글리치의
# 49.5%가 |mu_mad_z|<2였고 그중 61%는 I0 z/2차미분 z로도 안 보였다 — 7점 창 raw μ의 MAD가 기울기/EXAFS
# 진동 구간에서 부풀어 작은 스파이크를 묻어버리는 게 원인(같은 이유로 급경사 구간의 정상 점은 튀어 보여
# 오탐). 추세를 먼저 빼고 잔차로 z를 재면 두 문제가 같이 풀린다. 같은 실험에서 분자/분모 원본 채널 z,
# 스펙트럼 맥락(roughness/e0 거리 등), 비최대 억제(NMS)는 유의미한 추가 이득이 없어 채택 안 함.
# ⚠️ 이 목록을 바꾸면 배포된 모델의 입력 차원이 달라진다 — views/analysis_window.py는 번들에 저장된
# point_features 목록으로 X를 만들므로(spectrum_features와 같은 구조) 재학습 안 한 코퍼스(정식, 논문 전
# 보류)도 깨지지 않지만, 새 feature 효과는 재학습한 코퍼스에서만 난다.
POINT_FEATURES = ['mu_mad_z', 'mu_d1_z', 'mu_d2_z', 'mu_zscore', 'pos_frac', 'i0_mad_z', 'i0_d1_z',
                   'energy_recurrence',
                   'mu_res_z_7', 'mu_res_z_15', 'mu_res_z_31', 'mu_spike_z',
                   'k_res_z_7', 'k_res_z_15', 'k_res_z_31', 'k_spike_z']
DETREND_WINDOWS = (7, 15, 31)
SPIKE_SCALE_WINDOW = 15
# 🟢 [추가, 2026-09-24] compute_true_kspace_point_features()용 — 리뷰 화면(병합 탭)의 k-space
# 플롯과 같은 계산(autobk 배경 제거 후 k^w·χ(k))을 쓴다. 학습·추론 어디서나 항상 이 고정값으로
# 계산해야 한다 — 리뷰어가 화면에서 rbkg/kmax/kweight를 조정해도 이 feature 계산에는 영향을
# 주지 않는다(그 값을 쓰면 같은 파일의 feature가 리뷰 시점마다 달라져 학습/추론이 어긋난다).
TRUE_K_RBKG, TRUE_K_KMIN, TRUE_K_KMAX, TRUE_K_WEIGHT = 1.0, 0.0, 14.0, 2
TRUE_K_FEATURES = ['k_res_z_7', 'k_res_z_15', 'k_res_z_31', 'k_spike_z']
# 🟢 [기각 기록, 2026-09-23 → 2026-09-24 재검증 후 채택으로 정정] k-weight 반영 point feature
# 3종(k_value / chi_k2_amp = |잔차|×k² / chi_k2_rel = |잔차| ÷ 국소 EXAFS 진동 포락선)을 만들어
# A/B한 뒤 처음엔 채택하지 않았다 — 재라벨링 116건 5겹 OOF에서 F1 0.738→0.728로 오히려 하락.
# **원인이 나중에 밝혀졌다**: 그 chi_k2_* feature는 사실 진짜 k-space가 아니었다 — autobk를 아예
# 안 부르고 pre_edge가 만든 flat μ(E)(배경 제거 전, 원본 에너지 격자)를 E→k 좌표만 바꿔 쓴 근사였다.
# 리뷰어가 실제로 화면에서 판단하는 건 autobk로 배경을 제거한 뒤 균일 k 격자(0.05 Å⁻¹ 간격) 위에
# 그려지는 k²·χ(k)다. 사용자 제안(2026-09-24): "kspace 기반으로 리뷰해보니 느낀건데, smooth 펑션
# 같은 기반으로 k-weight 처럼 k값이 높아질수록 smooth 거칠기 반영을 다르게 하여 컷오프 하는 방식을
# 쓰면 좋아질것 같은데" — 이걸 계기로 **진짜** autobk 출력 위에서 재시도(ml/evaluate_kspace_relabel.py
# 실험 D)했더니 확실히 개선됐다: 레거시 203건(양성 393점) 5겹 OOF 통합 채점, 리뷰 구간(2≤k≤14)
# 필터 적용 상태에서 F1 0.705[짝지은 비교 기준]→0.738, 짝지은 차이 +0.033 95%CI[+0.007,+0.059]
# P(개선)99% — CI가 0을 완전히 벗어남. 세 k 구간(2–6/6–10/10–14) 전부 개선(macro-F1 0.631→0.660),
# 한 구간 과적합이 아님. 같은 코퍼스로 근사(flat μ 기반) 버전을 다시 돌려도 여전히 유의하지
# 않았다(-0.020, CI[-0.054,+0.012]) — "k 도메인이 쓸모없다"가 아니라 "가짜 k 도메인을 썼다"가
# 지난 기각의 진짜 원인이었다는 뜻. **채택**: compute_true_kspace_point_features() 참고.

# 🟢 [추가, 2026-08-18] 0단계: Item(Energy/Numerator/Denominator/Log) 자동 선택.
# 실제 리뷰 데이터를 확인해보니(view_settings.main 분포) 사용자가 쓰는 조합은 사실상 이 3가지뿐이다
# (1-based index, core/xafs_engine.process_xafs_data의 settings 딕셔너리와 동일한 규격):
#   transmission        : Numerator=2(I0)/Denominator=3(IT), Log — mu=ln(I0/IT), 표준 투과 공식
#   fluorescence_if      : Numerator=4(IF)/Denominator=2(I0), 무Log — mu=IF/I0, 표준 형광 공식
#   fluorescence_me4sum  : Numerator=7(All Ch ME-4)/Denominator=2(I0), 무Log — ME-4 다중소자 합산채널/I0
# 사용자 확인: 투과 스캔에서도 transmission vs fluorescence_if 둘 다 실제로 골라져 왔고(Scanning
# Mode 라벨과 무관하게 둘 다 유효한 후보), fluorescence_me4sum은 raw scan_data에 'All Ch (ME-4)'
# 컬럼이 있는 ME-4 형광 스캔에서만 물리적으로 계산 가능하다(get_valid_item_candidates가 컬럼 개수로
# 판단 — Scanning Mode 문자열이 아니라 실제 컬럼 존재 여부를 기준으로 삼아야 정확하다).
ITEM_CANDIDATES = [
    {'name': 'transmission', 'Energy': 1, 'Numerator': 2, 'Denominator': 3, 'Log': True},
    {'name': 'fluorescence_if', 'Energy': 1, 'Numerator': 4, 'Denominator': 2, 'Log': False},
    {'name': 'fluorescence_me4sum', 'Energy': 1, 'Numerator': 7, 'Denominator': 2, 'Log': False},
]
# 🟢 절대값 feature 4개(n_points/energy_span/roughness/candidate_glitch_frac) + 상대값(같은 파일의
# 다른 후보들 대비 비율) feature 2개(roughness_rel/candidate_glitch_frac_rel). roughness와
# candidate_glitch_frac만 상대화하는 이유: 이 둘은 "낮을수록 좋다"는 방향이 명확한 지표라 —
# 시료마다 절대적인 거칠기 수준 자체가 천차만별이라(강한 흡수체 vs 약한 흡수체), 절대값보다
# "같은 스캔의 다른 후보 대비 상대적으로 얼마나 거친가"가 "이 후보가 더 나은가"를 훨씬 잘 반영한다.
# (mu_range/mu_std는 원래 절대값 feature로 있었으나 2026-09-15에 제거 — 아래 "제거" 주석 참고.)
# 🟢 [추가, 2026-09-15] kspace_roughness(_rel) — 사용자 지적: "글리치 및 노이지가 없어도 k-exafs
# 상에서 왜곡이 보일때가 있어." mu(E) raw 곡선만 보면 매끈해도, autobk 배경 제거 후 k^2·chi(k)로
# 넘어가면 특정 채널 조합에서만 드러나는 고주파 왜곡(자기흡수, 잔류 배경 등)이 있을 수 있다 —
# 0단계 후보 비교에 이 신호를 추가로 반영한다. HistGradientBoostingClassifier는 NaN을 네이티브로
# 처리하므로(i0_roughness와 동일 관례), k-space 계산이 실패한 후보는 그냥 NaN으로 둔다.
# 🟢 [추가, 2026-09-15, 같은 날 후속] rspace_tail_residual(_rel) — 실제 Item 후보 미리보기에서
# kweight=2였을 때 k-space만으로는 Transmission/Fluorescence 중 어느 쪽이 더 나은지 육안으로도
# 헷갈리는 케이스가 나왔다(사용자 확인: kweight를 낮춰 다시 보니 k-space 자체는 양쪽이 비슷해
# 보였음). 대신 R-space(|FT(chi(k))|, tab_idx=3)에서 구조 피크(R<4Å) 이후의 "꼬리" 구간(R>=4Å,
# 물리적으로 실제 배위 구조가 없어 0 근처로 가라앉아야 함)이 얼마나 남아있는지가 더 뚜렷한
# 배경제거 품질 신호였다(사용자 제안) — 그 꼬리의 RMS를 R-space 주 피크 높이로 정규화해서 쓴다.
# 🟢 [제거, 2026-09-15 또 후속] mu_range/mu_std를 절대값으로 넣었었는데(위 6개 절대값 feature 중
# 2개), 실제 사례(Pd_Singleatom.001)에서 ablation 테스트로 확인해보니 이 둘이 0단계 판정을
# 사실상 단독으로 지배하고 있었다 — ME-4 Sum 후보는 k-space/R-space 품질 feature 전부 최악인데도
# mu_range(4.05, log 변환 없이 4채널을 그냥 합산해서 다른 후보 대비 10~40배 큼)만으로 모델이
# 99.96% 확신 추천을 내고 있었다(mu_range/mu_std만 Transmission 수준으로 낮추면 확률이
# 0.9996→0.073로 폭락, 반대로 품질 feature들만 전부 "좋은" 값으로 바꿔도 0.9996→0.951로 거의
# 안 바뀜 — 확인 완료). mu_range/mu_std는 정규화(같은 파일 후보 간 상대값)해도 근본 문제가
# 안 풀린다 — 애초에 후보 "종류"(log 투과율 vs raw 형광비 vs raw 다채널 합산)에 따라 스케일
# 자체가 몇 자릿수씩 차이나므로, 상대값으로 바꿔도 "이게 ME-4 Sum이다"라는 지문 역할을 그대로
# 한다. 그래서 상대화가 아니라 아예 이 둘을 0단계 feature에서 뺐다 — roughness/candidate_glitch_frac은
# 같은 문제가 없다(세 후보 간 절대값 차이가 미미했음, 실측 0.0147/0.0139/0.0139)는 것도 이번에
# 같이 확인했으므로 그대로 둔다.
# 🟢 [추가, 2026-09-15 또또 후속] monotonic_frac_rel — 실제 사례(Ni_2_FNTHCC.000)에서 단일-feature
# ablation으로 확인: Transmission/Fluorescence IF 두 후보가 상대 품질 지표 4개 전부 비슷한데도
# (절대값 차이는 작음) monotonic_frac 절대값(0.309 vs 0.790, 엣지 이후 배경이 내려가는지/
# 올라가는지의 차이일 뿐 — 원래 이 feature는 1단계 Test-scan 판별용으로 "엣지를 지나며 크게
# 오르는 구간이 있는가"를 보려고 만든 것)이 모델 확률을 0.9996→0.0001로 완전히 뒤집는 단독
# 지배 변수였다. mu_range 때와 달리 monotonic_frac 자체는 1단계에서 여전히 유효한 절대 신호라
# 제거하지 않고(사용자 지시: "제거하지 말고 _rel로만 상대화해줘"), roughness/candidate_glitch_frac과
# 동일한 방식(같은 파일 후보 중 최댓값 대비 비율)으로 상대화한 monotonic_frac_rel을 추가한다 —
# 절대값 monotonic_frac은 그대로 유지.
# 🟢 [추가, 2026-09-15 또또또 후속] edge_step_penalty — 사용자 관찰: "투과모드에서 edge-step이
# 0.2~1.5 사이에 포함되지 않으면 높은 확률로 Fluorescence 신호를 선택하고 있어" — 기존
# self-absorption 경고(edge_step > 1.5일 때 형광 후보에 경고 배지)와 같은 계산을 재사용하되,
# 상한뿐 아니라 하한(0.2 미만 — 너무 얇아 투과 신호가 약한 시료)까지 범위로 넣어 0단계 feature로도
# 반영한다. Transmission edge_step은 "이 파일이 얼마나 두꺼운/진한 시료인가"를 나타내는 값이라
# 후보 종류와 무관하게 같은 값이지만, 이 값 자체가 아니라 "Transmission 후보 입장에서 이 값이
# 정상 범위를 벗어난 정도"를 feature로 넣는다 — Transmission 행에는 범위를 벗어난 만큼의 양수
# 페널티를, 나머지 후보(형광) 행에는 항상 0을 매겨서, 모델이 "이 행(Transmission)에 결함이
# 있다"는 신호로 직접 학습할 수 있게 한다(같은 값을 모든 후보에 동일하게 주면 어느 후보를
# 깎아야 할지 모델이 구분할 수 없음). edge_step 계산 자체가 안 되면(Transmission 후보가 아예
# 없는 파일 등) NaN.
EDGE_STEP_SWEET_MIN = 0.2
EDGE_STEP_SWEET_MAX = 1.5

# 🟢 [추가, 2026-11-13] 글리치 밀집(burst) feature 2종 — 사용자 사례(Ru20at.000): 투과 후보의 k-space 에 k≈8.6~9.9 구간으로
# 아래로 꽂히는 튀는 점이 4~5개 몰려 있는데도, 기존 kspace_roughness 는 전체 평균이라 "한 구간에 몰렸다"를 보지 못한다.
ITEM_FEATURES_V13 = ['n_points', 'energy_span', 'roughness', 'monotonic_frac',
                     'candidate_glitch_frac', 'roughness_rel', 'candidate_glitch_frac_rel',
                     'monotonic_frac_rel', 'edge_step_penalty',
                     'kspace_roughness', 'kspace_roughness_rel',
                     'rspace_tail_residual', 'rspace_tail_residual_rel']
# 🟢 [결정, 2026-11-13] A/B(같은 데이터 2,515건·같은 분할·test 608파일)에서 밀집 feature 를 넣어도 0단계 top-1 이 오르지 않아(0.947 vs 0.949)
# 모델 입력은 13개로 되돌렸다. 밀집 지표 자체는 미리보기 경고용으로 계속 계산한다(compute_item_candidate_features 의 kspace_burst* 키).
# 15개 목록은 이미 학습된 v11 번들이 있을 때를 위한 호환용으로만 남긴다.
ITEM_FEATURES_V15 = ITEM_FEATURES_V13 + ['kspace_burst', 'kspace_burst_rel']
ITEM_FEATURES = list(ITEM_FEATURES_V13)


def item_features_for_model(stage0):
    """0단계 모델이 **학습 때 쓴** feature 목록. 0단계는 추론 시 번들의 목록을 읽지 않고 코드 상수를 쓰던 구조라, feature 를 늘리면
    배포된 옛 모델(13개)의 입력 차원이 어긋나 Item 추천이 통째로 깨진다(2026-09-15 사고). 모델의 `n_features_in_` 으로 알려진 목록 중
    맞는 것을 골라 쓰면 feature 목록이 다른 모델들이 코드 하나로 같이 동작한다 — 어느 쪽도 아니면 조용히 틀린 입력을 넣지 않고 예외를 던진다."""
    n = getattr(stage0, 'n_features_in_', None)
    for names in (ITEM_FEATURES, ITEM_FEATURES_V15):
        if n == len(names):
            return names
    raise ValueError("0단계 모델의 feature 개수(%s)가 알려진 목록(%d/%d)과 맞지 않습니다" % (
        n, len(ITEM_FEATURES), len(ITEM_FEATURES_V15)))


def get_valid_item_candidates(col_names):
    """col_names(raw scan_data의 실제 컬럼 목록) 길이만으로, ITEM_CANDIDATES 중 이 파일에서
    실제로 계산 가능한 후보만 걸러낸다 — Scanning Mode 문자열은 신뢰하지 않는다(사용자 확인:
    'Transmission'이라고 적힌 스캔에서도 fluorescence_if를 고르는 경우가 실제로 있었고, 반대로
    fluorescence_me4sum은 'All Ch (ME-4)' 컬럼이 실제로 존재할 때만 물리적으로 계산 가능하다).
    1-based index이므로 필요한 최대 인덱스가 len(col_names) 이하여야 한다."""
    n = len(col_names)
    return [c for c in ITEM_CANDIDATES if max(c['Numerator'], c['Denominator'], 1) <= n]


def compute_kspace_roughness(k, chi_kw, kmin_focus=3.0):
    """k-공간(chi(k)*k^weight, process_xafs_data의 tab_idx=2 결과) 거칠기 — compute_spectrum_features의
    raw mu(E) roughness와 같은 발상(이웃 포인트 차분의 표준편차를 값 범위로 정규화)이지만, EXAFS
    진동이 실제로 나타나는 구간(k>=kmin_focus, 기본 3 Å⁻¹ — 근처 엣지의 저-k 구간은 제외)에서만
    계산한다. 글리치/노이즈 라벨과 무관하게, autobk 배경 제거 후에야 드러나는 왜곡(자기흡수, 잔류
    배경, 검출기 특이 신호 등)을 잡기 위한 것 — 사용자 지적: "글리치 및 노이지가 없어도 k-exafs
    상에서 왜곡이 보일때가 있어." 포인트가 너무 적으면(k>=kmin_focus 구간이 짧은 스캔 등) None."""
    k = np.asarray(k, dtype=float)
    chi_kw = np.asarray(chi_kw, dtype=float)
    if len(k) < 10:
        return None
    mask = k >= kmin_focus
    if mask.sum() < 10:
        mask = np.ones_like(k, dtype=bool)  # EXAFS 구간이 너무 짧으면 전체 k 범위로 대체
    k_f, c_f = k[mask], chi_kw[mask]
    c_range = float(c_f.max() - c_f.min())
    d_c = np.diff(c_f)
    return float(np.std(d_c) / (c_range + 1e-9))


BURST_DEV_FRAC = 0.12       # 튀는 점: 7점 이동중앙값에서 벗어난 폭 > 곡선 진폭(5~95 백분위 폭)의 12%
BURST_NOISE_MULT = 6.0       # 그리고 > 그 후보 자신의 잡음 수준(편차 중앙값×1.4826)의 6배 — 전체가 거친 후보는 기준이 같이 올라간다
BURST_WINDOW_PTS = 20        # 균일 k 격자(0.05 Å⁻¹) 20점 = 1 Å⁻¹ 창


def compute_kspace_burst(k, chi_kw, kmin=2.0):
    """k-space 에서 **튀는 점이 한 구간에 몰려 있는 정도**. 반환 (개수, k_시작, k_끝) 또는 None.
    튀는 점 = 7점 이동중앙값에서 벗어난 폭이 곡선 진폭(k≥2 의 5~95 백분위 폭)의 BURST_DEV_FRAC 를 넘는 점(진폭 대비라 스캔마다 스케일이
    달라도 같은 기준). 1 Å⁻¹ 창 안의 개수의 최댓값을 쓴다 — 고르게 퍼진 잡음은 창당 개수가 낮고, 몰린 글리치는 높다.
    칼리브레이션(2026-11-13, 다후보 파일 262건): **리뷰어가 고른 후보**의 창당 최대 개수는 중앙값 1·p90 5.9·p95 7, 고르지 않은 후보는
    중앙값 4·p90 12·p95 14 — 모델 feature 로 쓸 만한 판별력이 있다. Ru20at.000 투과 후보 5 vs 형광 후보 0."""
    k = np.asarray(k, dtype=float)
    y = np.asarray(chi_kw, dtype=float)
    if len(k) < 60 or not np.all(np.isfinite(y)):
        return None
    m = k >= kmin
    if m.sum() < BURST_WINDOW_PTS + 5:
        return None
    span = float(np.percentile(y[m], 95) - np.percentile(y[m], 5))
    if span <= 1e-12:
        return None
    dev = np.abs(y - median_filter(y, size=7, mode='nearest'))
    thr = max(BURST_DEV_FRAC * span, BURST_NOISE_MULT * 1.4826 * float(np.median(dev[m])))
    out = (dev > thr) & m
    c = np.concatenate([[0], np.cumsum(out)])
    counts = c[BURST_WINDOW_PTS:] - c[:len(c) - BURST_WINDOW_PTS]
    j = int(np.argmax(counts))
    best = int(counts[j])
    if best == 0:
        return 0, None, None
    idx = np.where(out[j:j + BURST_WINDOW_PTS])[0] + j
    return best, float(k[idx[0]]), float(k[idx[-1]])


def compute_rspace_tail_residual(r, chi_r_mag, tail_rmin=4.0):
    """R-공간(|FT(chi(k))|, process_xafs_data의 tab_idx=3 결과) "꼬리" 잔여 신호 — 구조 피크가
    있는 저-R 구간(R<tail_rmin, 기본 4Å) 이후는 물리적으로 실제 배위 구조가 없어 0 근처로 가라앉는
    게 정상이다. 그 구간(R>=tail_rmin)의 RMS를 전체 R-space 주 피크 높이로 정규화해서 반환 —
    값이 클수록 배경제거/노이즈로 인한 잔여 신호가 많이 남아있다는 뜻(사용자 제안, 2026-09-15:
    kweight를 낮춰 다시 보니 k-space만으로는 후보 판단이 애매했는데, R-space 꼬리 구간이 얼마나
    가라앉는지가 더 뚜렷한 배경제거 품질 신호였음 — 실제 Li7ZnSb.000 사례에서 Transmission은
    R=4~10Å에도 잔물결이 남아있던 반면 Fluorescence는 더 납작하게 가라앉는 차이를 육안으로 확인).
    r 배열이 tail_rmin까지 못 미치는 등 포인트가 너무 적으면 None."""
    r = np.asarray(r, dtype=float)
    chi_r_mag = np.asarray(chi_r_mag, dtype=float)
    if len(r) < 10:
        return None
    mask = r >= tail_rmin
    if mask.sum() < 5:
        return None
    tail = chi_r_mag[mask]
    peak = float(chi_r_mag.max())
    return float(np.sqrt(np.mean(tail ** 2)) / (peak + 1e-9))


def _moving_avg(y, w):
    """단순 이동평균(가장자리는 'same' 컨볼루션이라 살짝 눌리지만, 아래 feature들은 전부 '차이'나
    '최대폭'을 보는 상대량이라 그 영향이 판별에 의미 있게 작용하지 않는다)."""
    if w < 3 or len(y) < w:
        return np.asarray(y, dtype=float).copy()
    return np.convolve(np.asarray(y, dtype=float), np.ones(w) / w, mode='same')


def compute_background_shape_features(energy, mu):
    """"배경 이상"(엣지 이후 EXAFS가 정상적으로 감쇠하지 않고 완만하게 또는 급격하게 다시
    오르내리는 현상) 전용 형상 feature 5종. pre_edge로 평탄화한 mu(gr.flat)의 post-edge 구간만
    보고, 서로 다른 스무딩 스케일의 차이(band-pass)로 "그 스케일에서만 튀는 성분"을 잰다.
    🟢 [추가, 2026-09-18] 사용자 관찰에서 출발: 배경 이상은 한 가지 모양이 아니라 최소 두 가지
    (11V_OER.001처럼 수백 eV에 걸친 완만한 "언덕", 231127_03_IrFe_1250mV.001처럼 수십 eV 폭의
    급격한 notch)로 나타나는데, 기존 SPECTRUM_FEATURES는 전부 스펙트럼 전체 요약 통계라
    "국소적으로만 튀는" 유형을 아예 못 본다("이상 배경에 대한 다양성을 수용하지 못하는 것처럼
    느껴졌어"). 실측 조사(양성 107건/음성 450건, 교차검증 out-of-fold)로 확인한 결과:
      - 기존 10개 feature는 모델이 놓친 양성(FN) 32건을 정상과 전혀 구분 못 함(모든 feature의
        FN-대-음성 AUC가 0.33~0.62, 즉 동전던지기 수준)
      - 아래 bkg_broad_rise는 FN에 대해서도 AUC 0.899로, 바로 그 사각지대를 직접 본다
      - 5종을 추가하니 Recall 0.701→0.832, F1 0.765→0.832(Precision은 0.843→0.832로 유지)
    스케일별 의미: local_dev_s/m/l은 좁은/중간/넓은 폭의 국소 이상(notch류), broad_rise는 넓게
    스무딩한 곡선이 진행 중 최저점 대비 다시 올라간 폭(언덕류), trend_reversals는 추세 반전
    횟수(정상 EXAFS는 규칙적 진동이 남아 반전이 많고, 배경 이상은 큰 완만한 편차가 지배해 오히려
    적다 — 실측 median 정상 13회 vs 양성 7회로 역방향 신호).
    pre_edge 실패(포인트 부족, 흡수단 불명확 등)나 post-edge 구간이 너무 짧으면 전부 NaN —
    i0_roughness/is_fluorescence와 동일한 관례(HistGradientBoostingClassifier가 NaN 네이티브 처리)."""
    out = {k: np.nan for k in list(BKG_SMOOTH_WINDOWS) + ['bkg_broad_rise', 'bkg_trend_reversals']}
    energy = np.asarray(energy, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if len(energy) < 60:
        return out
    try:
        gr = Group(energy=energy, mu=mu)
        pre_edge(energy, mu, group=gr)
        flat = np.asarray(gr.flat, dtype=float)
        e0 = float(gr.e0)
    except Exception:
        return out

    post = energy > (e0 + BKG_POST_EDGE_MARGIN_EV)
    if post.sum() < 50:
        return out
    y = flat[post]
    # 기준선: 가장 넓은 스무딩(= EXAFS 진동까지 다 눌러버린 "배경 추세선")
    wide = _moving_avg(y, max(41, len(y) // 8))

    for key, w in BKG_SMOOTH_WINDOWS.items():
        if len(y) > w:
            out[key] = float(np.max(np.abs(_moving_avg(y, w) - wide)))
    # 정상이라면 배경 추세선은 대체로 단조 감소해야 한다 — 진행 중 최저점 대비 다시 올라간 최대폭
    out['bkg_broad_rise'] = float(np.max(wide - np.minimum.accumulate(wide)))
    d = np.diff(wide)
    d = d[np.abs(d) > 1e-6]
    out['bkg_trend_reversals'] = float(np.sum(np.diff(np.sign(d)) != 0)) if len(d) > 2 else 0.0
    return out


def compute_item_candidate_features(candidates_xy, candidates_kspace=None, candidates_rspace=None,
                                     transmission_edge_step=None):
    """candidates_xy: [(name, energy_list, mu_list), ...] — 같은 파일에서 유효한 후보들 각각을
    실제 계산한(process_xafs_data의 tab_idx=0 raw 결과) 값. 이 함수가 상대 feature를 계산하려면
    "같은 파일의 다른 후보들"을 한꺼번에 봐야 하므로, 후보 하나씩이 아니라 리스트 전체를 받는다.
    candidates_kspace: [(name, k_list, chi_kw_list), ...] (process_xafs_data의 tab_idx=2 결과) —
    🟢 [추가, 2026-09-15] 선택 인자. candidates_rspace: [(name, r_list, chi_r_mag_list), ...]
    (process_xafs_data의 tab_idx=3 결과) — 🟢 [추가, 2026-09-15 같은 날 후속] 마찬가지로 선택 인자.
    둘 다 None이거나 특정 후보가 빠져 있으면 그 후보의 해당 feature는 NaN으로 채운다
    (HistGradientBoostingClassifier는 NaN을 네이티브로 처리 — i0_roughness와 동일 관례). autobk/xftf가
    필요해 계산 비용이 더 크고, 0단계 리뷰 시점엔 아직 글리치/이종 엣지가 마킹되기 전이라 기본
    정규화 설정으로 만든 1차 참고 신호일 뿐임을 호출부(train_pipeline.py/analysis_window.py)가
    인지하고 있을 것 — 같은 파일의 후보 간 상대 비교 용도로는 여전히 유효하다.
    transmission_edge_step: Transmission 후보를 tab_idx=1(pre_edge)로 계산했을 때 나오는 edge_step
    (없으면 None) — 🟢 [추가, 2026-09-15 또또또 후속] edge_step_penalty 계산용. 호출부가 미리
    한 번만 계산해서 넘긴다(self-absorption 경고와 같은 계산 재사용, 중복 계산 방지).
    반환: [(name, feature_dict), ...] — 포인트가 너무 적어 계산 불가능한 후보는 조용히 빠진다."""
    raw = []
    for name, energy, mu in candidates_xy:
        feat = compute_spectrum_features(energy, mu)
        if feat is not None:
            raw.append((name, feat))
    if not raw:
        return []

    max_roughness = max(f['roughness'] for _, f in raw) + 1e-9
    max_glitch_frac = max(f['candidate_glitch_frac'] for _, f in raw) + 1e-9
    max_monotonic_frac = max(f['monotonic_frac'] for _, f in raw) + 1e-9

    if transmission_edge_step is None:
        edge_step_penalty = None
    elif transmission_edge_step < EDGE_STEP_SWEET_MIN:
        edge_step_penalty = EDGE_STEP_SWEET_MIN - transmission_edge_step
    elif transmission_edge_step > EDGE_STEP_SWEET_MAX:
        edge_step_penalty = transmission_edge_step - EDGE_STEP_SWEET_MAX
    else:
        edge_step_penalty = 0.0

    kspace_by_name = {}
    burst_by_name = {}
    if candidates_kspace:
        for name, k, chi_kw in candidates_kspace:
            kspace_by_name[name] = compute_kspace_roughness(k, chi_kw)
            burst_by_name[name] = compute_kspace_burst(k, chi_kw)
    valid_burst = [v[0] for v in burst_by_name.values() if v is not None]
    max_burst = max(valid_burst) if valid_burst else None
    valid_kspace = [v for v in kspace_by_name.values() if v is not None]
    max_kspace_roughness = (max(valid_kspace) + 1e-9) if valid_kspace else None

    rspace_by_name = {}
    if candidates_rspace:
        for name, r, chi_r_mag in candidates_rspace:
            rspace_by_name[name] = compute_rspace_tail_residual(r, chi_r_mag)
    valid_rspace = [v for v in rspace_by_name.values() if v is not None]
    max_rspace_tail = (max(valid_rspace) + 1e-9) if valid_rspace else None

    result = []
    for name, feat in raw:
        row = {k: feat[k] for k in
               ['n_points', 'energy_span', 'mu_range', 'mu_std', 'roughness', 'monotonic_frac',
                'candidate_glitch_frac']}
        row['roughness_rel'] = feat['roughness'] / max_roughness
        row['candidate_glitch_frac_rel'] = feat['candidate_glitch_frac'] / max_glitch_frac
        row['monotonic_frac_rel'] = feat['monotonic_frac'] / max_monotonic_frac
        if edge_step_penalty is None:
            row['edge_step_penalty'] = np.nan
        else:
            row['edge_step_penalty'] = edge_step_penalty if name == 'transmission' else 0.0
        kr = kspace_by_name.get(name)
        row['kspace_roughness'] = kr if kr is not None else np.nan
        row['kspace_roughness_rel'] = (kr / max_kspace_roughness) if (
            kr is not None and max_kspace_roughness) else np.nan
        bu = burst_by_name.get(name)
        row['kspace_burst'] = float(bu[0]) if bu is not None else np.nan
        # 상대값: 같은 파일 후보 중 최댓값 대비(+1 — 전부 0 이면 0/1 로 0). 위치는 모델 입력이 아니라 화면 경고용.
        row['kspace_burst_rel'] = (bu[0] / (max_burst + 1.0)) if (bu is not None and max_burst is not None) else np.nan
        row['kspace_burst_klo'] = bu[1] if bu is not None else None
        row['kspace_burst_khi'] = bu[2] if bu is not None else None
        rt = rspace_by_name.get(name)
        row['rspace_tail_residual'] = rt if rt is not None else np.nan
        row['rspace_tail_residual_rel'] = (rt / max_rspace_tail) if (
            rt is not None and max_rspace_tail) else np.nan
        result.append((name, row))
    return result


def compute_ablation_importances(feat_by_name, target_name, item_features, predict_fn, top_n=3):
    """target_name 후보의 예측 확률이 실제로 어떤 feature에 가장 좌우되는지 순위로 낸다 —
    🟢 [추가, 2026-09-15] 사용자 지적: "Recommendation basis 표기가 모델 신뢰도 의존도가 높다보니
    나머지 지표가 얼마나 이 판단에 기여했는지 전혀 감이 오지 않을 것 같아... 공동 저자들에게는
    꽤 혼란을 가저올것 같은데" — 지금까지 화면엔 4개 상대 품질 지표를 마치 동등한 투표권을 가진
    것처럼 나열했지만, 실제로는 이 세션에서 여러 번 확인했듯(mu_range/monotonic_frac/
    edge_step_penalty 등) 단일 feature 하나가 판정을 거의 독점하는 경우가 흔하다. 이 함수는
    Pd_Singleatom.001/Ni_2_FNTHCC.000 케이스에서 스크립트로 수동으로 했던 것과 똑같은 ablation을
    모든 feature에 대해 자동으로 돌린다 — 각 feature를 하나씩만 "다른 후보들 값의 평균"으로
    바꿔보고(그 feature 하나만, 나머지는 그대로) 확률이 얼마나 바뀌는지(delta = 원래 확률 - 바꾼
    확률) 본다. delta가 클수록 그 feature가 지금 이 후보의 확률을 그만큼 떠받치고(양수) 있거나
    깎아먹고(음수) 있다는 뜻이다.
    predict_fn: [값1, 값2, ...](item_features 순서) -> 확률(float) 콜백 — 어떤 모델을 쓰는지 이
    함수가 몰라도 되게 분리했다(sklearn 의존을 ml/features.py에 넣지 않기 위함, 호출부가
    stage0.predict_proba를 감싸서 넘긴다).
    반환: [(feature_key, delta), ...] — |delta| 내림차순 상위 top_n개. 다른 후보가 없거나(단독
    후보) 값이 전부 NaN/동일해서 비교가 불가능한 feature는 건너뛴다."""
    target_feat = feat_by_name.get(target_name)
    if target_feat is None:
        return []
    other_names = [n for n in feat_by_name if n != target_name]
    if not other_names:
        return []
    original_row = [target_feat.get(k, np.nan) for k in item_features]
    original_prob = predict_fn(original_row)

    results = []
    for i, key in enumerate(item_features):
        other_vals = [feat_by_name[n].get(key) for n in other_names]
        other_vals = [v for v in other_vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if not other_vals:
            continue
        avg_other = sum(other_vals) / len(other_vals)
        this_val = target_feat.get(key)
        if this_val is None or (isinstance(this_val, float) and np.isnan(this_val)):
            continue
        if abs(avg_other - this_val) < 1e-12:
            continue
        row2 = list(original_row)
        row2[i] = avg_other
        new_prob = predict_fn(row2)
        results.append((key, original_prob - new_prob))
    results.sort(key=lambda x: -abs(x[1]))
    return results[:top_n]


def compute_spectrum_features(energy, mu, i0=None, scanning_mode=None):
    """스펙트럼 전체를 하나의 벡터로 요약한다(1단계 분석가능성/2단계 Noisy 판별용 — 둘 다
    포인트 단위가 아니라 스펙트럼 전체에 대한 판단이라서). 포인트가 너무 적으면 None.
    scanning_mode는 Experiment_Metadata의 'Scanning Mode' 문자열(예: 'Step Scan (Transmission)',
    'ME-4 Step Scan (Fluorescence)') — 모르면 None으로 둬도 된다(해당 feature만 NaN 처리)."""
    energy = np.asarray(energy, dtype=float)
    mu = np.asarray(mu, dtype=float)
    n = len(energy)
    if n < 10:
        return None

    mu_range = float(mu.max() - mu.min())
    d_mu = np.diff(mu)
    feat = {
        'n_points': n,
        'energy_span': float(energy.max() - energy.min()),
        'mu_range': mu_range,
        'mu_std': float(np.std(mu)),
        # 거칠기: 이웃 포인트 차분의 표준편차를 mu 스케일로 정규화 — 노이즈가 심할수록 커짐
        'roughness': float(np.std(d_mu) / (mu_range + 1e-9)),
        # 단조 상승 비율: 정상 XAFS는 엣지를 지나며 크게 오르는 구간이 있음 —
        # 테스트/중단 스캔은 이 구간이 없거나 짧을 수 있음
        'monotonic_frac': float(np.mean(d_mu > 0)),
    }
    # 🟢 [추가, 2026-11-12] 절대 잡음(위 SPECTRUM_FEATURES 주석 참고) — mu 는 edge step=1 로 정규화된 곡선이라
    # 이 값 자체가 "edge step 대비 잡음"이다. 2차 차분은 완만한 추세에, 1차 차분은 계단에 덜 민감한 쪽을 둘 다 준다.
    _d2 = mu[2:] - 2 * mu[1:-1] + mu[:-2]
    feat['noise_d2_abs'] = float(np.median(np.abs(_d2 - np.median(_d2))) * 1.4826 / np.sqrt(6.0))
    feat['noise_d1_abs'] = float(np.median(np.abs(d_mu - np.median(d_mu))) * 1.4826 / np.sqrt(2.0))
    if i0 is not None and len(i0) == n:
        i0_arr = np.asarray(i0, dtype=float)
        d_i0 = np.diff(i0_arr)
        feat['i0_roughness'] = float(np.std(d_i0) / (np.std(i0_arr) + 1e-9))
    else:
        feat['i0_roughness'] = np.nan

    # 🟢 [추가] "글리치가 너무 많으면 Noisy"라는 패턴을 2단계 학습에 명시적으로 넣기 위한 feature.
    # 실제 마킹된 glitch_indices(라벨)를 쓰면 아직 리뷰 안 된 스펙트럼(실시간 추론 시점)엔 못 쓰고,
    # 학습된 3단계 모델을 쓰면 순환 참조가 생긴다(3단계 자체가 "비Noisy"로 걸러진 데이터로만
    # 학습됨). 그래서 라벨도 학습된 모델도 없이, 포인트별 MAD z-score(compute_point_features와
    # 동일 계산)만으로 "후보 비율"을 센다 — 학습 시점과 실시간 추론 시점에 항상 똑같이 계산 가능.
    # 🟢 [버그 수정, 2026-09-24] candidate_glitch_frac은 point_rows의 'mu_mad_z'만 쓰는데(아래),
    # compute_point_features()가 kspace_feats를 안 받으면 내부에서 진짜 k-space feature 4종을
    # 자체 계산하며 autobk를 호출한다(compute_true_kspace_point_features) — 여기서는 전혀 안 쓰는
    # 값인데도 그 비용을 그대로 물게 된다. 특히 이 함수는 Stage-0(Item 후보 자동 선택)가 파일당
    # 후보 3개(투과/형광IF/형광ME-4합) 각각에 대해 부르므로 비용이 3배로 불어난다(사용자 리포트:
    # "학습이 왜이렇게 오래걸리는거야" — 실측: 이 누락으로 재학습이 몇 분 내 안 끝나 강제 중단함).
    # NaN으로 채운 kspace_feats를 미리 넘겨 내부 autobk 호출 자체를 건너뛰게 한다.
    _nan_kspace = {name: np.full(n, np.nan) for name in TRUE_K_FEATURES}
    point_rows = compute_point_features(energy, mu, i0, kspace_feats=_nan_kspace)
    if point_rows:
        candidate_count = sum(1 for _, pf in point_rows if pf['mu_mad_z'] > CANDIDATE_MAD_THRESHOLD)
        feat['candidate_glitch_frac'] = candidate_count / n
    else:
        feat['candidate_glitch_frac'] = 0.0

    # 🟢 [추가] Fluorescence 측정은 Transmission보다 원래 신호대잡음비가 낮아 Noisy와 물리적으로
    # 직접 연관된다. Fly-Scan은 학습/추론 대상에서 통째로 제외하므로 남는 값은 사실상
    # Transmission/Fluorescence 둘뿐이라 이진 feature 하나로 충분하다.
    if scanning_mode:
        feat['is_fluorescence'] = 1.0 if 'Fluorescence' in scanning_mode else 0.0
    else:
        feat['is_fluorescence'] = np.nan

    # 🟢 [추가, 2026-09-18] "배경 이상" 전용 형상 feature 5종(compute_background_shape_features
    # docstring에 실측 근거 정리). 위 feature들이 전부 스펙트럼 전체 요약 통계라 국소적 배경 이상을
    # 못 보는 사각지대를 메운다. pre_edge만 쓰므로(autobk/xftf 없음) 실시간 예측에도 부담이 적다.
    feat.update(compute_background_shape_features(energy, mu))

    return feat


def build_energy_recurrence(docs, label_key='glitch_indices'):
    """docs 전체에서 label_key(예: glitch_indices/interfering_edge_indices)로 마킹된 포인트들의
    절대 에너지를 ENERGY_RECURRENCE_BIN_EV 단위로 반올림해서, 그 에너지 부근에 마킹이 있었던
    서로 다른 파일의 비율을 계산한다 — 포인트 개수가 아니라 파일 개수를 세는 이유는, 한
    스펙트럼 안에서 같은 글리치 이벤트가 여러 점으로 찍히는 것과 서로 다른 시료에 걸쳐 반복되는
    것을 구분해야 하기 때문이다. DCM(모노크로미터) 글리치나 이종 원소 엣지처럼 시료와 무관하게
    항상 같은 절대 에너지에서 나타나는 신호를, 포인트 단위 로컬 통계만으로는 구분 못 하는 문제를
    보완하기 위한 데이터 기반 feature다(실제 리뷰 데이터에서 8642eV가 128개의 서로 다른 파일에
    걸쳐 반복되는 것을 확인하고 추가함, 2026-08-13).
    train/test로 나눠 평가할 땐 반드시 train 쪽 docs만으로 만들 것 — test 라벨이 이 feature를
    통해 새어 들어가면(leakage) 벤치마크가 실제보다 좋게 나온다. 최종 배포용 모델을 재학습할
    땐 train+test를 합친 전체 docs로 다시 만들어서 써야 한다(ml/train_pipeline.py 참고)."""
    energy_to_files = defaultdict(set)
    for d in docs:
        energy = d.get('energy', [])
        for idx in d.get(label_key, []):
            if idx < len(energy):
                energy_to_files[round(energy[idx] / ENERGY_RECURRENCE_BIN_EV)].add(d.get('FileName'))
    total = len(docs)
    if not total:
        return {}
    return {e: len(files) / total for e, files in energy_to_files.items()}


def build_energy_recurrence_files(docs, label_key='glitch_indices'):
    """build_energy_recurrence 와 같은 계산의 중간 결과 — (에너지 bin → 그 bin 에 마킹이 있는 파일 집합, 전체 문서 수).
    leave-one-file-out 학습(LeaveOneOutRecurrence)이 "자기 파일을 뺀" 값을 만들 때 쓴다."""
    energy_to_files = defaultdict(set)
    for d in docs:
        energy = d.get('energy', [])
        for idx in d.get(label_key, []) or []:
            if idx < len(energy):
                energy_to_files[round(energy[idx] / ENERGY_RECURRENCE_BIN_EV)].add(d.get('FileName'))
    return dict(energy_to_files), len(docs)


class LeaveOneOutRecurrence:
    """학습 전용 — `.get(bin, default)` 로 build_energy_recurrence 의 dict 처럼 쓰이되, **자기 파일의 마킹은 뺀** 반복 비율을 돌려준다.
    🟢 [추가, 2026-11-16] 왜: 학습 때 모든 문서의 라벨로 만든 recurrence 를 그 문서의 점에 그대로 쓰면, 학습용 양성은 자기 파일이 그 에너지
    bin 에 들어 있어 값이 항상 0 보다 크다(정식 3,765/3,765). 모델이 "recurrence = 0 이면 음성"을 필수 조건으로 배워서, 다른 파일에 한 번도
    글리치가 없던 에너지의 글리치(정식 5%·레거시 14%)는 신호가 아무리 커도 확률 0.001 로 눌린다(사례 CrK_NiReCr.000 6223.4 eV: 이 feature
    하나를 0 → 0.001 로 바꾸면 0.001 → 0.997). 추론에서는 새 파일의 라벨이 사전에 없으므로 "남의 파일만 센 값"이 실제 상황이다 — 학습도 같게 맞춘다.
    평가용 test 점과 배포용 사전(build_energy_recurrence)은 그대로다."""

    def __init__(self, bin_to_files, total, own_file):
        self._b, self._total, self._own = bin_to_files, total, own_file

    def get(self, key, default=0.0):
        files = self._b.get(key)
        if not files or not self._total:
            return default
        n = len(files) - (1 if self._own in files else 0)
        return (n / self._total) if n > 0 else default

    def __bool__(self):
        return True


# 🟢 [추가, 2026-11-16] 혼합 글리치 판정 — "처음 보는 에너지" 구역 전용 모델(번들 `stage3_glitch_novel`)의 판정 임계값.
# A/B(정식 코퍼스 5-fold out-of-fold): 반복 에너지 구역은 기존 모델(임계값 0.98), recurrence=0 인 점만 leave-one-file-out 으로 학습한 모델을
# 0.99 로 판정하면 전체 F1 0.815(기존 0.812) 로 손실 없이 새 에너지 글리치를 26% 잡는다(Job list J-15). 0.985 면 37%·오탐 2배.
GLITCH_NOVEL_THRESHOLD = 0.99


def hybrid_glitch_probs(stage3, stage3_novel, X, point_names, base_threshold, novel_threshold=GLITCH_NOVEL_THRESHOLD,
                        cnn=None, mu=None, point_idx=None, return_source=False):
    """혼합 설계의 **유효 확률**. 반환값을 `>= base_threshold` 로 거르면 그것이 곧 혼합 판정이다(호출부가 임계값 하나로 계속 거를 수 있게).
      · recurrence > 0 인 점(그 에너지에서 다른 파일의 글리치가 있었음): 기존 모델의 확률 그대로. (트랙 1: HGB)
      · recurrence = 0 인 점(처음 보는 에너지): 새 에너지 모델의 확률 q — q >= 임계값이면 max(q, base_threshold) 로 끌어올리고,
        아니면 base_threshold 바로 아래로 눌러 후보에서 뺀다. (트랙 2)
    🟢 [변경, 2026-11-25] 트랙 2 의 판정자: 번들에 CNN(`cnn`, ml.cnn_novel)이 있고 곡선(`mu`)과 각 행의 곡선 인덱스(`point_idx`)가 주어지면 **CNN**
    (자기 임계값 cnn['threshold']), 아니면 기존 leave-one-file-out HGB(`stage3_novel`, novel_threshold). 둘 다 없으면(구버전 번들) 기존 모델 확률 그대로.
    return_source=True 면 (유효 확률, 트랙 2 가 판정한 점의 불리언 마스크)를 돌려준다 — 화면이 "새 에너지(CNN) 후보"를 따로 표시할 수 있게.
    X: (n, 특징) 배열/리스트, point_names: 열 이름."""
    Xa = np.asarray(X, dtype=float)
    p = stage3.predict_proba(Xa)[:, 1]
    source = np.zeros(len(p), dtype=bool)

    def _ret(out):
        return (out, source) if return_source else out

    if 'energy_recurrence' not in point_names:
        return _ret(p)
    novel = Xa[:, list(point_names).index('energy_recurrence')] == 0
    if not novel.any():
        return _ret(p)
    q, thr = None, novel_threshold
    if cnn is not None and mu is not None and point_idx is not None:
        try:
            try:
                from .cnn_novel import cnn_curve_probs          # 웹(paladin_core._vendor)처럼 패키지 안에서 불릴 때
            except ImportError:
                from ml.cnn_novel import cnn_curve_probs        # 데스크톱 앱(ml 이 네임스페이스 패키지)
            curve = cnn_curve_probs(cnn, mu)
            if curve is not None:
                q = curve[np.asarray(point_idx, dtype=int)[novel]]
                thr = cnn.get('threshold', novel_threshold)
        except Exception:
            q = None                      # CNN 실패는 판정을 막지 않는다 — 아래 HGB 새 에너지 모델로 대신한다
    if q is None:
        if stage3_novel is None:
            return _ret(p)
        q = stage3_novel.predict_proba(Xa[novel])[:, 1]
        thr = novel_threshold
    eff = np.where(q >= thr, np.maximum(q, base_threshold), np.minimum(q, base_threshold - 1e-6))
    out = p.copy()
    out[novel] = eff
    source[novel] = True
    return _ret(out)


def expand_edge_label_tolerance(energy, marked_indices, tolerance_ev=EDGE_LABEL_TOLERANCE_EV):
    """마킹된(또는 예측된) 이종 엣지 포인트 각각의 앞뒤 tolerance_ev(eV) 이내에 있는 다른 포인트
    인덱스까지 "같은 사건"으로 묶어서 함께 반환한다(마킹된 포인트 자신도 포함) — 위 모듈 docstring
    (EDGE_LABEL_TOLERANCE_EV) 참고. 두 곳에서 쓴다: ① `ml/train_pipeline.py`의
    `build_point_dataset()` — 이 구간 중 실제로 마킹되지 않은 포인트는 라벨이 애매하므로 확실한
    음성으로 강제하지 않고 아예 학습에서 제외한다. ② `views/analysis_window.py`의 Prediction_Log
    기록 지점 — 모델이 이 구간 안에서 예측한 포인트를 오탐(FP)으로 잘못 세지 않도록, DB에 실제
    저장되는 `interfering_edge_indices`(리뷰어가 실제로 클릭한 원본 마킹)는 그대로 두고, 로그
    집계용으로만 이 확장된 집합을 넘긴다. energy 범위를 벗어난 인덱스는 조용히 무시한다."""
    marked_indices = [i for i in marked_indices if 0 <= i < len(energy)]
    if not marked_indices:
        return set()
    energy = np.asarray(energy, dtype=float)
    marked_energies = energy[marked_indices]
    dist = np.abs(energy[:, None] - marked_energies[None, :])
    within = np.any(dist <= tolerance_ev, axis=1)
    return set(int(i) for i in np.nonzero(within)[0])


def edge_suppression_window(energy, marked_indices,
                            below_ev=EDGE_SUPPRESS_BELOW_EV, above_ev=EDGE_SUPPRESS_ABOVE_EV):
    """리뷰어가 마킹한 이종 엣지 각각을 기준으로 [-below_ev, +above_ev] 안에 있는 포인트 인덱스를
    모두 반환한다(마킹 포인트 자신 포함) — 이 구간에서는 글리치 후보를 띄우지 않는다.

    expand_edge_label_tolerance()와 목적이 다르다. 저쪽은 "라벨이 애매하니 학습에서 빼자"는
    대칭 허용오차이고, 이쪽은 "여기서 나온 후보는 엣지 계단을 스파이크로 오인한 것이니 화면에
    올리지 말자"는 비대칭 억제 창이다. 창을 비대칭으로 잡은 근거와 실측은 위
    EDGE_SUPPRESS_BELOW_EV/ABOVE_EV 주석 참고. energy 범위를 벗어난 인덱스는 조용히 무시한다.

    ⚠️ 왜 학습 제외만으로는 부족한가: 제외는 그 구간을 '음성으로 가르친' 게 아니라 **아예 안
    보여준** 것이라, 모델에겐 사각지대로 남고 외삽 결과가 그대로 후보로 올라온다. 배포 모델이
    train+test 전체에 refit 되는데도 이 구간에서만 오탐이 남는 이유가 이것이다."""
    marked_indices = [i for i in marked_indices if 0 <= i < len(energy)]
    if not marked_indices:
        return set()
    energy = np.asarray(energy, dtype=float)
    diff = energy[:, None] - energy[marked_indices][None, :]   # 포인트 - 엣지 (위쪽이 양수)
    within = np.any((diff >= -float(below_ev)) & (diff <= float(above_ev)), axis=1)
    return set(int(i) for i in np.nonzero(within)[0])


def _robust_local_z(x, w):
    """|x - 국소중앙값| / (1.4826 × 국소 MAD) — 창 w의 강건 z(전부 벡터 연산, 경계는 nearest)."""
    med = median_filter(x, size=w, mode='nearest')
    mad = median_filter(np.abs(x - med), size=w, mode='nearest') * 1.4826 + 1e-12
    return np.abs(x - med) / mad


def compute_detrended_point_features(mu):
    """국소 추세 제거 후 잔차의 강건 z — {'mu_res_z_7'|'15'|'31': array, 'mu_spike_z': array}.
    mu_res_z_w: 창 w의 2차 Savitzky-Golay 평활을 추세로 보고 뺀 잔차를, 같은 창의 이동 MAD로 정규화한 z.
      작은 창(7)은 1~2점 스파이크, 큰 창(31)은 EXAFS 진동 주기보다 좁은 이상만 남긴다.
    mu_spike_z: 1점 스파이크 매치필터 mu[i] - (mu[i-1]+mu[i+1])/2 를 창 15의 이동 MAD로 정규화한 z.
    포인트가 창보다 적으면 그 feature는 NaN(HistGradientBoosting이 네이티브 처리)."""
    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    out = {}
    for w in DETREND_WINDOWS:
        if n <= w:
            out[f'mu_res_z_{w}'] = np.full(n, np.nan)
            continue
        res = mu - savgol_filter(mu, w, 2, mode='interp')
        out[f'mu_res_z_{w}'] = _robust_local_z(res, w)
    if n <= SPIKE_SCALE_WINDOW:
        out['mu_spike_z'] = np.full(n, np.nan)
    else:
        s = np.zeros(n)
        s[1:-1] = mu[1:-1] - 0.5 * (mu[:-2] + mu[2:])
        out['mu_spike_z'] = _robust_local_z(s, SPIKE_SCALE_WINDOW)
    return out


def compute_true_kspace_point_features(energy, mu):
    """진짜 k-space(autobk 배경 제거 후 균일 k 격자 위의 k^w·χ(k))에, μ(E) 강건 z와 완전히 같은
    방법(Savitzky-Golay 추세 제거 + 국소 MAD z, _robust_local_z)을 그대로 적용한다. 격자가
    균일(autobk 기본 간격 0.05 Å⁻¹)이므로 같은 점 개수 창(DETREND_WINDOWS=7/15/31)이 모든 k에서
    같은 물리적 Δk(0.35/0.75/1.55 Å⁻¹)를 본다 — 사용자 제안("k값이 높아질수록 smooth 거칠기 반영을
    다르게 하여 컷오프")의 실제 구현: 창 자체는 고정이지만 균일 격자 덕분에 완만한 고-k 위에 얹힌
    작은 스파이크와 급한 저-k 변화가 자동으로 다른 z-score 스케일로 잡힌다.
    A/B 검증: ml/evaluate_kspace_relabel.py 실험 D(레거시 203건, 양성 393점) — POINT_FEATURES
    위쪽 채택 기록 주석 참고.
    반환: {'k_res_z_7'|'15'|'31': array, 'k_spike_z': array} — 전부 원본 에너지 인덱스 길이(n)로,
    autobk 실패·격자→원본 매핑 실패(범위 밖/허용오차 0.25 초과) 지점은 NaN(HistGradientBoosting이
    네이티브 처리, 기존 feature들과 동일한 관례)."""
    from larch import Group
    from larch.xafs import pre_edge, autobk
    energy = np.asarray(energy, dtype=float)
    mu = np.asarray(mu, dtype=float)
    n = len(energy)
    out = {name: np.full(n, np.nan) for name in TRUE_K_FEATURES}
    if n < 60:
        return out
    # 🟢 [버그 수정, 2026-09-24] 처음엔 이 try가 autobk 호출까지만 감쌌는데, Stage-0(Item 후보
    # 자동 선택) 학습이 실제로 선택되지 않는 비정상 후보 조합(분모가 거의 0에 가까운 채널 등)까지
    # 전부 시도하다 보니 autobk 자체는 "성공"해도 그 결과 chi(k)가 퇴화된 경우(거의 상수, NaN 섞임
    # 등)가 나왔고, 그 아래 savgol_filter(polyfit 내부)가 `LinAlgError: SVD did not converge`로
    # 죽어 전체 재학습이 중단됐다(실측: build_item_selection_dataset 도중 크래시). 이 함수는 학습/
    # 추론 어디서든 실패하면 그냥 NaN feature로 조용히 넘어가야 한다는 원칙(다른 feature들과 동일)
    # 이므로, autobk 이후 단계까지 전부 하나의 try로 묶는다 — 여기서 예외가 나도 나머지 11개
    # feature만으로 정상 동작해야 한다.
    try:
        gr = Group(energy=energy, mu=mu)
        pre_edge(energy, mu, group=gr)
        autobk(energy, mu, group=gr, rbkg=TRUE_K_RBKG, kmin=TRUE_K_KMIN, kmax=TRUE_K_KMAX,
               kweight=TRUE_K_WEIGHT)
        karr = np.asarray(gr.k, dtype=float)
        chi_kw = np.asarray(gr.chi, dtype=float) * karr ** TRUE_K_WEIGHT
        e0 = float(gr.e0)
        if len(karr) < 40 or not np.all(np.isfinite(chi_kw)) or not np.isfinite(e0):
            return out

        kgrid_feats = {}
        for w in DETREND_WINDOWS:
            if len(chi_kw) <= w:
                kgrid_feats[f'k_res_z_{w}'] = np.full(len(chi_kw), np.nan)
                continue
            res = chi_kw - savgol_filter(chi_kw, w, 2, mode='interp')
            kgrid_feats[f'k_res_z_{w}'] = _robust_local_z(res, w)
        if len(chi_kw) <= SPIKE_SCALE_WINDOW:
            kgrid_feats['k_spike_z'] = np.full(len(chi_kw), np.nan)
        else:
            sp = np.zeros(len(chi_kw))
            sp[1:-1] = chi_kw[1:-1] - 0.5 * (chi_kw[:-2] + chi_kw[2:])
            kgrid_feats['k_spike_z'] = _robust_local_z(sp, SPIKE_SCALE_WINDOW)

        # 원본 에너지 인덱스 → 균일 k 격자 최근접점(허용오차 0.25, GUI _kplot_xy_for_indices와 동일 규칙)
        above = energy - e0
        k_of_point = np.where(above > 0, K_FROM_EV * np.sqrt(np.clip(above, 0, None)), 0.0)
        j = np.searchsorted(karr, k_of_point)
        j = np.clip(j, 1, len(karr) - 1)
        left = j - 1
        use_left = np.abs(karr[left] - k_of_point) <= np.abs(karr[j] - k_of_point)
        nearest = np.where(use_left, left, j)
        ok = np.abs(karr[nearest] - k_of_point) <= 0.25
        for name in TRUE_K_FEATURES:
            vals = np.full(n, np.nan)
            vals[ok] = kgrid_feats[name][nearest[ok]]
            out[name] = vals
    except Exception:
        return {name: np.full(n, np.nan) for name in TRUE_K_FEATURES}  # 실패하면 전부 NaN으로 되돌림
    return out


def compute_point_features(energy, mu, i0=None, energy_recurrence=None, kspace_feats=None):
    """스펙트럼 하나에서 포인트별 feature를 계산한다(3단계 글리치/이종 엣지 탐지용).
    CodeSaver/glitch_detector.py의 MAD+2차미분 아이디어를 일반화하고, I0 원본 채널(존재하면)도
    같이 넣는다 — glitch는 시료 흡수와 무관하게 I0 자체에서 더 뚜렷하게 보이는 경우가 많다.
    energy_recurrence는 build_energy_recurrence()가 만든 {반올림 에너지: 비율} 딕셔너리
    (없으면 전부 0.0으로 처리 — 학습 안 된 모델을 쓰거나 아직 이 feature가 없던 구버전 호출부와도
    호환됨). kspace_feats는 compute_true_kspace_point_features()의 결과를 미리 계산해 넘길 때 쓴다
    — 같은 (energy, mu)로 Glitch/이종 엣지 두 모델용을 각각 호출하는 GUI(views/analysis_window.py)가
    autobk를 두 번 돌리지 않도록 한 번만 계산해 공유하기 위함(없으면 이 함수가 직접 계산).
    (idx, feature_dict) 튜플 리스트를 반환."""
    energy = np.asarray(energy, dtype=float)
    mu = np.asarray(mu, dtype=float)
    n = len(energy)
    if n < WINDOW + 4:
        return []

    has_i0 = i0 is not None and len(i0) == n
    i0_arr = np.asarray(i0, dtype=float) if has_i0 else None

    d1_mu = np.gradient(mu, energy)
    d2_mu = np.gradient(d1_mu, energy)
    mu_mean, mu_std = np.mean(mu), np.std(mu) + 1e-9
    d1_std = np.std(d1_mu) + 1e-9
    d2_std = np.std(d2_mu) + 1e-9

    if has_i0:
        d1_i0 = np.gradient(i0_arr, energy)
        d1_i0_std = np.std(d1_i0) + 1e-9

    detrended = compute_detrended_point_features(mu)  # 🟢 [추가, 2026-09-21] 벡터로 한 번에
    # 🟢 [추가, 2026-09-24] 진짜 k-space 강건 z 4종 — kspace_feats로 미리 계산해 넘기지 않으면
    # 여기서 직접 계산(autobk 1회 호출).
    kspace_feats = kspace_feats if kspace_feats is not None else compute_true_kspace_point_features(energy, mu)

    half = WINDOW // 2
    rows = []
    for i in range(half, n - half):
        window_vals = mu[i - half:i + half + 1]
        median = np.median(window_vals)
        mad = np.median(np.abs(window_vals - median)) + 1e-9

        feat = {
            'mu_mad_z': abs(mu[i] - median) / mad,
            'mu_d1_z': abs(d1_mu[i]) / d1_std,
            'mu_d2_z': abs(d2_mu[i]) / d2_std,
            'mu_zscore': abs(mu[i] - mu_mean) / mu_std,
            'pos_frac': i / n,
        }
        if has_i0:
            i0_window = i0_arr[i - half:i + half + 1]
            i0_median = np.median(i0_window)
            i0_mad = np.median(np.abs(i0_window - i0_median)) + 1e-9
            feat['i0_mad_z'] = abs(i0_arr[i] - i0_median) / i0_mad
            feat['i0_d1_z'] = abs(d1_i0[i]) / d1_i0_std
        else:
            feat['i0_mad_z'] = np.nan
            feat['i0_d1_z'] = np.nan
        feat['energy_recurrence'] = (energy_recurrence or {}).get(round(energy[i] / ENERGY_RECURRENCE_BIN_EV), 0.0)
        for key, arr in detrended.items():
            feat[key] = float(arr[i])
        for key, arr in kspace_feats.items():
            feat[key] = float(arr[i])
        rows.append((i, feat))
    return rows
