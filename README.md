# X-Tributary

**A companion to Demeter and Larch** — a desktop app for XAFS analysis that follows the
Athena / Artemis workflow, built on [Larch (xraylarch)](https://xraypy.github.io/xraylarch/).

[한국어 안내는 아래에 있습니다.](#한국어)

---

## Features

**Athena mode** (Ctrl+F1)
- Import beamline data files, with a column-selection dialog (transmission, fluorescence, custom)
- Normalization, background removal (AUTOBK), and Fourier transforms in k and R
- Overlay plots of E, k and R; merge, energy alignment and calibration, undo / redo
- WT-EXAFS wavelet k–R map
- Optional AI data-quality check (PALADIN pipeline) with CSV / HTML reports

**Artemis mode** (Ctrl+F2)
- Read a CIF file (pymatgen) and calculate FEFF paths with the `feff6l` bundled with xraylarch
- Shell models without a CIF, and mixed sites (for example Ni / Co / Mn fractions)
- Paths and variables editor with guess / def / set / skip variables; *Quick fill* sets up
  overlapping shells with separate variables tied by `def`
- Larch `feffit` fitting, single or multiple data sets, with an optional
  *retry from scattered starts* that keeps the best result
- Results as parameters, correlations, per-data-set statistics and a report;
  fit table export to CSV / Excel
- 3D view of the cluster around the absorber

**General**
- Three-column layout: lists | parameters or model editor | plots and fit.
  Panels can be floated or moved to a second monitor; *View ▸ Reset layout to default*
  (Ctrl+Shift+0, or the ⟲ button next to the mode switch) restores the default layout
- Project files `.xtrib` hold data, analysis parameters and Artemis models;
  Athena `.prj` export
- Korean and English interface (*View ▸ Language*), light and dark themes

## Requirements

- Windows (tested on Windows 11); the code is plain Python and Qt, so other platforms may work
- Python 3.10 or later (developed with Python 3.13 from Anaconda; Anaconda or Miniconda recommended)
- Packages: `xraylarch`, `PySide6`, `qtpy`, `pyqtgraph`, `numpy`, `scipy`, `pymatgen`,
  `xraydb`, `scikit-learn`, `joblib`, `openpyxl`

```powershell
pip install xraylarch PySide6 qtpy pyqtgraph pymatgen xraydb scikit-learn joblib openpyxl
```

## Running

```powershell
python -m xafs_analysis
```

On Windows you can also double-click `run_gui.bat`. It looks for Python in
`%USERPROFILE%\anaconda3` or `%USERPROFILE%\miniconda3`.

Options: data files given on the command line are opened at start;
`--windowed` (normal window instead of maximized), `--minimal` (hide the side panels),
`--dual` (put the panels in separate windows on another monitor).

Sample spectra (Fe K edge: Fe2O3, Fe3O4, FeS2) are in `Examples/rawdata`.

Settings are saved in `%USERPROFILE%\.x_tributary\settings.ini`.

## Tests

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest tests -q
```

Two tests in `tests/test_p4_quality.py` (`test_vendored_files_unchanged`,
`test_decisions_match_bl8c`) compare against the original BL8C quality pipeline and need
that source tree; skip them with `--deselect` when it is not available.

## Layout of the repository

| Path | Contents |
|---|---|
| `xafs_analysis/core` | Analysis: reading groups, normalization, merge, alignment, FEFF, path models, fitting, projects |
| `xafs_analysis/gui` | PySide6 interface (main window, Athena settings, Artemis panel, plots, 3D view) |
| `xafs_analysis/io` | File reading and export |
| `xafs_analysis/quality` | AI data-quality check (PALADIN pipeline). The trained model file is not in the repository; without it the AI check reports that the model is missing |
| `tests` | pytest suite |
| `tools` | Helper scripts (icon generation, syncing the quality pipeline) |
| `Examples/rawdata` | Sample reference spectra |

The package folder keeps its development name, `xafs_analysis`.

## License and citation

No copyright is claimed on X-Tributary; anyone may use, copy, modify and distribute it.
It is provided as is, without warranty. Third-party components keep their own licenses.
See [LICENSE.txt](LICENSE.txt).

If you publish results obtained with this program, please cite Larch:

> M. Newville, "Larch: An Analysis Package for XAFS and Related Spectroscopies",
> *J. Phys.: Conf. Ser.* **430**, 012007 (2013).

Citing FEFF, pymatgen and Demeter is also welcome (*Help ▸ About X-Tributary*).

---

## 한국어

**X-Tributary** 는 Demeter 의 Athena · Artemis 작업 흐름을 따르는 XAFS 분석 데스크톱 앱입니다.
계산은 [Larch (xraylarch)](https://xraypy.github.io/xraylarch/) 를 씁니다.

### 주요 기능

**Athena 모드** (Ctrl+F1)
- 빔라인 데이터 불러오기(열 선택 대화상자: transmission · fluorescence · 직접 지정)
- 정규화, 배경 제거(AUTOBK), k · R 푸리에 변환
- E · k · R 겹쳐 그리기, 병합(merge), 에너지 정렬 · 보정, 실행 취소 · 다시 실행
- WT-EXAFS 웨이블릿 k–R 지도
- 선택 기능: AI 데이터 품질 판독(PALADIN), CSV · HTML 보고서

**Artemis 모드** (Ctrl+F2)
- CIF 읽기(pymatgen)와 FEFF 경로 계산(xraylarch 에 들어 있는 `feff6l`)
- CIF 없이 만드는 껍질 모델, 혼합 자리(예: Ni · Co · Mn 비율)
- 경로 · 변수 편집(guess · def · set · skip). *Quick fill* 은 겹친 껍질에 각자 변수를 만들고 `def` 로 묶어 둡니다
- Larch `feffit` 피팅(단일 · 여러 데이터 동시), 선택 기능 *흩뜨린 시작값으로 재시도* — 가장 좋은 결과를 남깁니다
- 결과: 파라미터 · 상관관계 · 데이터별 통계 · 보고서, 피팅 표를 CSV · Excel 로 저장
- 흡수 원자 주변 클러스터의 3D 보기

**공통**
- 3열 화면: 목록 | 파라미터 또는 모델 편집 | 그래프와 피팅. 패널을 떼어 내거나 다른 모니터로 옮길 수 있고,
  *View ▸ Reset layout to default*(Ctrl+Shift+0, 또는 ⟲ 버튼)로 기본 배치로 돌아갑니다
- 프로젝트 파일 `.xtrib`(데이터 · 분석 파라미터 · Artemis 모델), Athena `.prj` 내보내기
- 한국어 · 영어 화면(*View ▸ Language*), 밝은 · 어두운 테마

### 설치와 실행

Python 3.10 이상(개발은 Anaconda 의 Python 3.13, Anaconda · Miniconda 권장)에 위의 패키지를 설치한 뒤:

```powershell
python -m xafs_analysis
```

Windows 에서는 `run_gui.bat` 을 더블클릭해도 됩니다(`%USERPROFILE%\anaconda3` 또는 `miniconda3` 의 Python 을 찾습니다).
예제 참조 스펙트럼은 `Examples/rawdata` 에 있고, 설정은 `%USERPROFILE%\.x_tributary\settings.ini` 에 저장됩니다.

### 저작권과 인용

X-Tributary 에는 저작권을 주장하지 않습니다. 누구나 제한 없이 사용 · 복사 · 수정 · 배포할 수 있으며,
어떤 보증도 없이 있는 그대로 제공됩니다. 외부 구성요소는 각자의 라이선스를 따릅니다([LICENSE.txt](LICENSE.txt)).
이 프로그램으로 얻은 결과를 게재할 때는 위의 Larch 문헌을 인용해 주세요.
