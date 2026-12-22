import math
import numpy as np
import traceback
from larch import Group
from larch.xafs import pre_edge, autobk, xftf, etok

# 🟢 [추가, 2026-09-15] norm_settings에 kweight가 없을 때(0단계 Item 후보 k-space/R-space 미리보기·
# feature 계산이 {}를 넘기는 경우)만 적용되는 기본값 — process_xafs_data와 그 값을 화면에 표시하는
# views/analysis_window.py가 이 상수 하나만 보고 항상 같은 값을 쓰도록 공유한다(사용자가 2→1로
# 낮춰서 다시 보자고 요청, k² 가중치가 고-k 잡음을 과도하게 키운다는 지적).
DEFAULT_KWEIGHT_UNSPECIFIED = 1

# 🟢 [추가, 2026-09-15 또또또또또 후속] kweight와 같은 이유로, norm_settings에 kmax가 없을 때만
# 적용되는 기본값 — 사용자 요청: "k-space 최대값을 13으로 해줘". 이전 기본값(20.0)은 Item 후보
# 미리보기 k-space 플롯이 실제 EXAFS 진동이 다 죽은 고-k 구간(k>13 부근)까지 늘어져 보이게 했다.
# 실제 Normalization 탭은 항상 완전한 norm_settings(사용자가 직접 입력한 kmax)를 넘기므로 이
# 기본값과 무관하다 — 오직 0단계 미리보기/학습(빈 {} 전달)에만 적용됨(DEFAULT_KWEIGHT_UNSPECIFIED와
# 동일한 적용 범위).
# 🟢 [변경, 2026-09-24] 13.0 → 14.0. 글리치 리뷰 상한(analysis_window.GLITCH_KSPACE_REVIEW_MAX)과
# 같은 값으로 맞춰, 0단계 미리보기의 k/R-space와 리뷰 화면이 같은 구간을 보게 한다.
DEFAULT_KMAX_UNSPECIFIED = 14.0

# 🟢 [추가, 2026-09-24] kmax가 스펙트럼의 실제 측정 k 범위 경계에 너무 가까우면 autobk의 배경
# 스플라인 피팅이 수렴하지 않아 수 초씩 걸리다 실패하는 문제(아래 process_xafs_data 안 주석 참고)
# 를 막기 위한 안전 여백. 실측(파일 Cu_3381_Si_Nodetune_3sec.000, 실제 최대 k≈13.36): kmax=13.2는
# 8ms 성공, kmax=13.3은 2.8초 뒤 실패 — 경계 폭이 매우 좁고 급격해서 넉넉히 잡았다.
KMAX_BOUNDARY_MARGIN = 0.5
K_FROM_EV_XAFS = 0.512316


def compute_effective_kmax(marked_edge_energies, e0, default_kmax=DEFAULT_KMAX_UNSPECIFIED, margin_ev=10.0):
    """이종 엣지(다른 원소의 흡수단이 관심 엣지 스캔 범위에 혼입된 경우)가 이미 마킹/확인된
    파일이면, 그 시작 에너지 이전까지만 EXAFS(k-space) 추출 범위를 잡도록 kmax를 줄인다 — 사용자
    요청: "k-space 최대값을 13으로 해줘, 물론 이중엣지가 발견되면 그에 맞게 유연하게 적용될 수
    있도록". 혼입 엣지를 그대로 포함해 autobk/xftf를 돌리면 그 지점부터 계단형 왜곡이 chi(k)에
    섞여 들어가므로, 고정된 13Å⁻¹보다 혼입 엣지가 더 낮은 k에서 시작한다면 그 앞에서 끊는 게 맞다
    (analysis_window.py의 "이종 엣지 감지 시 post-edge(norm2) 자동 축소"와 같은 발상, 같은 여유값
    10eV — 다만 그쪽은 norm2(eV 단위, pre_edge 정규화 구간)를 줄이고 이건 kmax(Å⁻¹ 단위, autobk/xftf
    추출 구간)를 줄인다는 점이 다르다).
    marked_edge_energies: 이미 마킹된(또는 예측된) 이종 엣지 포인트들의 절대 에너지(eV) 목록 —
    비어있으면(아직 리뷰 전이라 마킹이 없는 게 정상) 그냥 default_kmax를 반환한다.
    e0: 이 후보의 흡수단 에너지(eV, pre_edge가 산출한 값) — 없으면 변환 불가하므로 default_kmax.
    반환값은 항상 default_kmax 이하(혼입 엣지 때문에 줄어들 수는 있어도 그 이상 늘어나진 않음)이고,
    최소 2.0Å⁻¹은 보장한다(그 아래로는 EXAFS 진동 구간 자체가 의미 없이 짧아짐)."""
    if not marked_edge_energies or e0 is None:
        return default_kmax
    delta_e = (min(marked_edge_energies) - float(e0)) - margin_ev
    if delta_e <= 0:
        # 혼입 엣지가 e0 바로 근처/이전으로 계산되면(마킹 오류 등 비정상 케이스) 무시하고 기본값 사용
        return default_kmax
    return max(2.0, min(default_kmax, float(etok(delta_e))))


def extract_raw_channel(data_dict, settings, channel='Numerator'):
    """지정한 채널(기본값 Numerator=I0)의 원본 값을, mu 계산(process_xafs_data)과 완전히 동일한
    정렬·중복행 병합 규칙으로 추출합니다. 같은 scan_data/Energy 컬럼을 입력받는 한 반환되는
    에너지 배열이 process_xafs_data가 만드는 energy 배열과 인덱스 단위로 정확히 일치하므로,
    이미 마킹된 glitch_indices를 그대로 I0 배열에도 대응시킬 수 있습니다."""
    scan_data = data_dict.get('scan_data', [])
    if not scan_data: return [], []

    col_names = data_dict.get('Column Names', list(scan_data[0].keys()))

    e_idx = settings['Energy'] - 1
    c_idx = settings[channel] - 1

    if e_idx < 0 or e_idx >= len(col_names) or c_idx < 0 or c_idx >= len(col_names):
        return [], []

    e_key = col_names[e_idx]
    c_key = col_names[c_idx]

    x_vals, c_vals = [], []
    for row in scan_data:
        try:
            x_vals.append(float(row[e_key]))
            c_vals.append(float(row[c_key]))
        except (ValueError, KeyError, TypeError):
            continue

    if x_vals and c_vals:
        sorted_pairs = sorted(zip(x_vals, c_vals))
        clean_x, clean_c = [], []
        for px, pc in sorted_pairs:
            if not clean_x or clean_x[-1] != px:
                clean_x.append(px)
                clean_c.append(pc)
            else:
                clean_c[-1] = (clean_c[-1] + pc) / 2.0
        x_vals, c_vals = clean_x, clean_c

    return x_vals, c_vals

def process_xafs_data(data_dict, settings, norm_settings, tab_idx=0, exclude_indices=None):
    """XAFS 데이터를 받아 설정값에 맞춰 Larch 연산을 수행하는 순수 계산 엔진입니다."""
    scan_data = data_dict.get('scan_data', [])
    if not scan_data: return [], [], None
    
    col_names = data_dict.get('Column Names', list(scan_data[0].keys()))

    e_idx = settings['Energy'] - 1
    n_idx = settings['Numerator'] - 1
    d_idx = settings['Denominator'] - 1

    if e_idx < 0 or e_idx >= len(col_names) or n_idx < 0 or n_idx >= len(col_names):
        return [], [], None

    e_key = col_names[e_idx]
    n_key = col_names[n_idx]
    d_key = col_names[d_idx] if 0 <= d_idx < len(col_names) else None

    x_vals, y_vals = [], []

    for row in scan_data:
        try:
            x = float(row[e_key])
            num = float(row[n_key])
            
            if d_key:
                den = float(row[d_key])
                if den == 0: continue
                val = num / den
            else:
                val = num
                
            if settings['Log']:
                if val == 0: continue
                y = math.log(abs(val)) 
            else:
                y = val                
                
            x_vals.append(x)
            y_vals.append(y)
        except (ValueError, KeyError, TypeError):
            continue

    if x_vals and y_vals:
        sorted_pairs = sorted(zip(x_vals, y_vals))
        clean_x, clean_y = [], []
        for px, py in sorted_pairs:
            if not clean_x or clean_x[-1] != px:
                clean_x.append(px)
                clean_y.append(py)
            else:
                clean_y[-1] = (clean_y[-1] + py) / 2.0
        x_vals, y_vals = clean_x, clean_y

    # [추가, 2026-09-24] 리뷰 화면에서 Glitch로 마킹된 포인트를 계산 입력에서 실시간으로 빼기 위한
    # 옵션(r-space 4분할 화면에서 "이 점을 지우면 R 공간이 어떻게 달라지는가"를 즉시 보여준다).
    # 인덱스 좌표계는 **정렬·중복제거가 끝난 뒤의 배열 기준** — analysis_window의 glitch_indices와
    # 정확히 같다(마킹은 tab_idx<=1이 돌려준 x 배열에서 argmin으로 고른 인덱스이므로).
    # 반드시 정렬/중복제거 직후, pre_edge 호출 전에 걸러야 제외가 정규화·autobk·FT에 모두 반영된다.
    if exclude_indices:
        drop = {int(i) for i in exclude_indices}
        if drop:
            x_vals = [v for i, v in enumerate(x_vals) if i not in drop]
            y_vals = [v for i, v in enumerate(y_vals) if i not in drop]

    if tab_idx > 0 and len(x_vals) > 10:
        try:
            arr_x = np.array(x_vals, dtype=np.float64)
            arr_y = np.array(y_vals, dtype=np.float64)

            gr = Group(energy=arr_x, mu=arr_y)
            
            e0_str = str(norm_settings.get('e0', 'auto')).strip().lower()
            e0_val = None if e0_str == 'auto' else float(e0_str)
            p1 = float(norm_settings.get('pre1', '-150'))
            p2 = float(norm_settings.get('pre2', '-30'))
            n1 = float(norm_settings.get('norm1', '150'))
            n2 = float(norm_settings.get('norm2', '800'))
            nn = int(norm_settings.get('nnorm', '2'))
            
            # Larch 규격화 연산 실행 -> gr.edge_step 생성됨
            pre_edge(arr_x, arr_y, group=gr, e0=e0_val, pre1=p1, pre2=p2, norm1=n1, norm2=n2, nnorm=nn)
            
            # 🟢 [핵심 수정] UI 단(analysis_window)에서 접근할 수 있도록 원본 data_dict에 기록 유실 방지
            if hasattr(gr, 'edge_step'):
                data_dict['edge_step'] = gr.edge_step
            # 🟢 [추가, 2026-09-15] e0(edge energy, eV)를 edge_step과 같은 방식으로 되돌려준다 —
            # norm2(post-edge 범위 최대, e0 기준 상대값)를 이종 엣지 감지 위치에 맞춰 자동으로
            # 줄이려면(analysis_window.py) 실제 계산된 절대 e0 값이 필요한데, pre_edge()가 e0='auto'일
            # 때 내부적으로 자동 산출한 값은 원래 gr 객체 안에만 있고 밖으로 안 나갔다.
            if hasattr(gr, 'e0'):
                data_dict['e0'] = gr.e0

            if tab_idx == 1: 
                if hasattr(gr, 'flat'):
                    y_vals = gr.flat.tolist()
                elif hasattr(gr, 'norm'):
                    y_vals = gr.norm.tolist() 
                return x_vals, y_vals, None
            
            rbkg_val = float(norm_settings.get('rbkg', 1.0))
            kmin_val = float(norm_settings.get('kmin', 0.0))
            kmax_val = float(norm_settings.get('kmax', DEFAULT_KMAX_UNSPECIFIED))
            # 실제 Normalization 탭(calculate_plot_data)은 항상 kw_btns에서 고른 값을 담은 완전한
            # norm_settings를 넘기므로 아래 기본값과 무관하다 — 오직 0단계 미리보기/학습(빈 {} 전달)에만 적용됨.
            kw_val = int(norm_settings.get('kweight', DEFAULT_KWEIGHT_UNSPECIFIED))

            # [추가, 2026-09-24] kmax가 이 스펙트럼이 실제로 측정한 k 범위의 경계에 너무 가까우면
            # larch autobk의 배경 스플라인 피팅이 수렴하지 않고(leastsq covariance가 None으로
            # 나와 TypeError) 예외를 던지기 전까지 1~3초를 허비한다(실측: kmax가 실제 최대 k보다
            # 0.16 Å⁻¹ 낮은 정도로만 가까워도 실패, 0.36 이상 여유를 두면 즉시(<10ms) 성공).
            # 병합 탭이 k-space/r-space를 항상 함께 그리면서(2026-09-24 병합) 이 실패가 클릭마다
            # 반복되면 체감 렉이 된다(사용자 리포트: "Normalization 탭으로 넘어갈때 엄청난 랙").
            # 이 함수는 kmax를 조용히 낮추기만 한다 — 사용자가 입력한 값은 norm_settings/화면
            # 그대로 두고, autobk에 실제로 넘기는 값만 안전한 상한으로 자른다.
            if kmax_val > kmin_val:
                try:
                    e0_for_kmax = float(getattr(gr, 'e0', None) if getattr(gr, 'e0', None) is not None
                                        else data_dict.get('e0'))
                    max_e = float(np.max(arr_x))
                    if max_e > e0_for_kmax:
                        available_kmax = K_FROM_EV_XAFS * np.sqrt(max_e - e0_for_kmax)
                        safe_kmax = available_kmax - KMAX_BOUNDARY_MARGIN
                        if kmax_val > safe_kmax:
                            kmax_val = max(safe_kmax, kmin_val + 0.5)
                except (TypeError, ValueError):
                    pass  # e0 미검출 등 — autobk가 알아서 실패하도록 원래 kmax_val 그대로 둔다

            autobk(arr_x, arr_y, group=gr, rbkg=rbkg_val, kmin=kmin_val, kmax=kmax_val, kweight=kw_val)
            
            if tab_idx == 2: 
                x_vals = gr.k.tolist()
                y_vals = (gr.chi * (gr.k ** kw_val)).tolist() 
                return x_vals, y_vals, None
                
            if tab_idx == 3: 
                ft_kmin_val = float(norm_settings.get('ft_kmin', '3.0'))
                ft_kmax_val = float(norm_settings.get('ft_kmax', '12.0'))
                
                xftf(gr.k, gr.chi, group=gr, kmin=ft_kmin_val, kmax=ft_kmax_val, kweight=kw_val)
                x_vals = gr.r.tolist()
                y_vals = gr.chir_mag.tolist() 
                return x_vals, y_vals, None
                
        except Exception as e:
            print(traceback.format_exc())
            return [], [], str(e)

    return x_vals, y_vals, None