# 최종 실행 가이드

> 2026년 교수님 CSV는 지금 파일과 같은 형식(4절)이라고 보고 만들었다.

## 1. 이 꾸러미가 하는 일

교수님이 제공한 월별 자료와 공개 자료로 KOSPI 보통주의 종목×월 피처 표를 만들고, 고정된 모델로 다음 달 수익률 순위를 예측한다.
명령 하나가 2000년부터 자료의 마지막 달까지 모든 표를 다시 계산하고 예측한다. 교수님 CSV·marcap·KRX 목록·코스피 지수·DataGuide·DART는
자료를 추가하면 코드와 설정을 고치지 않고 읽힌다(4절).

## 2. 환경

- Python 3.12.10, 패키지는 `requirements.txt`(버전 고정). 팀원 실험용 패키지(torch·catboost·interpret-core는 MLP·CatBoost·EBM을
  처음부터 학습할 때, statsmodels는 H2 실험 재채점에)도 함께 설치된다.
- Windows PowerShell 기준 명령. 프로젝트 루트에서 실행한다. Linux·Colab 터미널·GPU 서버에서는 2-2를 본다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2-1. 자료와 모델 두기

- 팀 공유 드라이브의 `data` 폴더(https://drive.google.com/drive/folders/1V85u5knSaYdM0NyOQS4diZodeZn4PTCK)를 내려받아 프로젝트 폴더 안
  `data/`로 둔다. 로그인하지 않아도 열린다. 여러 zip으로 나뉘어 받아지면 같은 폴더에 푼다. 원자료(`raw/`), 공시 표, 학습용 표
  (`interim/`, `processed/`), 최종 표(`final/`)가 모두 들어 있다(5절).
- `models/final/`(제출 모델, GPU로 학습), `models/final_cpu/`(같은 설정을 CPU로 학습한 비교용 모델), `outputs/tuning/`(모델을 고른 기록),
  `outputs/model_results/jiun/`(16 Fold 검증 결과. 분석·강건성·누수 점검 단계가 읽음)도 같은 위치에 둔다. `models/`가 없으면 예측 전에
  학습부터 하게 되어 제출본과 다른 모델이 된다(3-2).
- `data` 폴더 자체를 링크로 두어도 되지만, 안의 파일을 하나씩 다른 곳으로 링크하면 읽기를 거부한다.
- 한글 이름 파일이 있어 Windows 탐색기로 압축해 Linux에서 풀면 이름이 깨질 수 있다. 드라이브에서 받거나 파이썬으로 압축한 파일을 쓴다.

### 2-2. GPU와 CPU, 다른 운영체제

- XGBoost 장치는 `--device cuda`(기본, GPU) 또는 `--device cpu`로 고른다. LightGBM과 선형모형은 항상 CPU다.
- GPU를 못 쓰는데 `cuda`면 학습 단계에서 멈춘다(XGBoost는 원래 경고만 내고 CPU로 학습한다). `--device cpu`를 붙여 다시 실행한다.
- `requirements.txt`의 XGBoost 3.4.1은 CUDA 13용이다. NVIDIA 드라이버 580 이상이 필요하다(`nvidia-smi`의 CUDA Version이 13 이상).
  드라이버를 올릴 수 없으면 `--device cpu`를 쓴다.
- Linux·GPU 서버·Colab 터미널:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt      # Colab은 pip install -r requirements.txt 뒤 python
.venv/bin/python -B -X utf8 -m src.run_pipeline --preset predict --execute
.venv/bin/python -B -X utf8 -m src.run_pipeline --preset reproduce --execute
```

- 그림의 한글 글꼴: Malgun Gothic, Nanum Gothic 등 있는 것을 골라 쓴다. Linux에 한글 글꼴이 없으면 `apt-get install fonts-nanum`.

## 3. 실행

실행 명령은 `python -m src.run_pipeline` 하나다. 단계 목록·순서·예상 시간은 `config/pipeline.yaml`에 있고, 이 명령이 단계마다 필요한
하위 명령을 차례로 부른다. `src/pipeline.py`는 그 하위 명령 가운데 하나(1단계 `dev_tables`가 학습용 표를 만들 때 부름)라 따로 실행하지 않는다.

### 3-0. 명령 읽는 법

| 붙이는 것 | 뜻 |
|---|---|
| (아무것도 붙이지 않음) | 단계 목록, 예상 시간, 지금 실행할 수 있는지만 보여 준다. 아무것도 실행하지 않는다 |
| `--preset <묶음>` | 정해 둔 묶음을 실행한다. `predict` = final_tables·predict·manifest·summary, `reproduce` = predict 묶음에 train을 더함, `selection` = models·inputs·tuning·contribution·select |
| `--steps a,b` | 적은 단계만 실행한다. 이름은 아래 표의 영어 이름을 쉼표로 띄어쓰기 없이 잇는다 |
| `--all` | 모든 단계를 순서대로 실행한다 |
| `--skip a,b` | 위 셋으로 고른 단계 가운데 뺄 단계. `--preset`·`--steps`·`--all` 어디에나 붙는다 |
| `--execute` | 실제로 실행한다. 없으면 고른 단계와 실행할 수 있는지만 보여 준다 |
| `--device cuda` 또는 `cpu` | XGBoost 학습 장치(기본 `cuda`). 저장된 모델로 하는 예측은 장치와 관계없이 같다(3-2) |
| `--run <이름>` | 모델 선정 결과를 두는 이름(기본 `final`, `outputs/tuning/<이름>/`). 선정을 다시 돌릴 때 새 이름을 준다 |

- `--preset`, `--steps`, `--all` 가운데 하나만 쓴다. 고른 단계는 아래 표의 순서대로 돈다.
- 필요한 입력이 없는 단계는 이유를 적고 건너뛴다. 실패한 단계가 있으면 그 자리에서 멈추고 로그 위치를 알려 준다. 건너뛴 필수 단계가
  있거나 실패하면 종료 코드가 1이다.
- 기록: `outputs/pipeline/<시각>/`(어떤 코드로 실행했는지 코드 해시, 단계별 로그). 요약은 `outputs/final/run_summary.json`.

| 순서 | 이름 | 하는 일 | 예상 시간(CPU) | 2022년 이후 자료 |
|---|---|---|---|---|
| 1 | `dev_tables` | 학습용 표(2000~2021): 패널·적격성·자기자본 시점·H1·H3·기본 피처 | 35분 | |
| 2 | `hypothesis` | 가설 4개의 월별 IC·회귀 검정 | 2분 | |
| 3 | `models` | baseline·모델 비교(선형 → 트리 회귀 → 순위 모델, 16 Fold) | 80분 | |
| 4 | `inputs` | 입력 선택(순위 모델 3개 × 입력 5개) | 138분 | |
| 5 | `tuning` | 학습률·트리 수 → L2·잎·추출 → 시드 5개 | 531분 | |
| 6 | `contribution` | 가설별 기여와 학습 창 비교 | 90분 | |
| 7 | `select` | 튜닝에서 고른 설정이 고정한 최종 모델(`config/experiment.yaml`의 `FINAL_MODEL`)과 같은지 확인 | 1분 | |
| 8 | `missing_fill` | 결측 채움 방법 4가지 비교 | 75분 | |
| 9 | `validation` | 16 Fold 검증 예측·SHAP | 48분 | |
| 10 | `final_tables` | 최종 표: 2000년부터 자료 끝까지 10개 | 20분 | 씀 |
| 11 | `train` | 최종 학습. 저장된 모델이 있으면 비교만 하고 덮어쓰지 않음 | 8분 | |
| 12 | `predict` | 저장된 모델로 2022년 이후 예측 | 3분 | 씀 |
| 13 | `analysis` | 성과 분석, 부트스트랩·거래비용, 보고서 그림 9개 | 25분 | 씀 |
| 14 | `robustness` | 의심 입력(배당·회계·EPU)을 빼고 다시 학습 | 60분 | |
| 15 | `leak_checks` | 누수 점검: 재무 시작일, 학습·검증·테스트 분리, 정답 섞기·한 달 늦추기 | 90분 | 씀 |
| 16 | `leak_truncation` | 기준월 뒤 자료를 지우고 표를 다시 만들어 값이 같은지(3개 기준월) | 115분 | 씀 |
| 17 | `manifest` | 자료 목록 `data_manifest.csv` | 1분 | 씀 |
| | `team_h2`, `team_h4`, `team_mlp`, `team_catboost`, `team_ebm` | 팀원 실험: 저장된 결과를 다시 채점해 맞는지 확인 | | |
| 18 | `summary` | 실행 요약 `outputs/final/run_summary.json` | 1분 | 씀 |

모델을 고르는 단계(1~9)는 2021년까지의 표만 쓴다.

**자주 쓰는 명령**

```powershell
# 단계 목록·예상 시간·실행할 수 있는지만 보기
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline
# 저장된 모델로 예측(제출 결과 재현): 원자료 → 최종 표 → 예측 → 자료 목록 → 실행 요약. 약 25분
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset predict --execute
# 다시 학습해 저장된 모델과 비교하고 예측. 약 35분(CPU). GPU가 없으면 --device cpu를 붙인다
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset reproduce --execute
# 모델을 고르는 과정. 보고서의 선정 표는 CPU로 만들었으므로 CPU로, 새 이름으로 돌린다. 약 14시간
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset selection --run rerun --device cpu --execute
# 고른 단계만: 분석과 실행 요약
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --steps analysis,summary --execute
# 묶음에서 한 단계 빼기: 예측 묶음에서 자료 목록을 빼고
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset predict --skip manifest --execute
# 오래 걸리는 모델 선정 단계와 이후 자료 차단을 빼고 전부
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --all --skip models,inputs,tuning,leak_truncation --execute
```

- 제출 모델(GPU)을 다시 학습하는 것은 `--preset reproduce`(기본 cuda)이고, 모델 선정 표(CPU)를 다시 만드는 것은 `--preset selection --run <새 이름> --device cpu`다.
  저장된 선정 결과(`outputs/tuning/final`)와 다른 장치로 같은 이름의 models·inputs·tuning을 실행하면 덮어쓰기 전에 멈춘다.
- 팀원 실험(`team_*`)은 최종 모델·예측에 영향을 주지 않는다. 팀원 결과(`outputs/model_results/<이름>/`)가 저장소에 들어 있어
  학습하지 않고 저장된 예측을 지금 학습용 표로 다시 채점해 맞는지 본다. 결과 파일이 하나라도 없으면 처음부터 학습하는데, 이때 쓰는
  torch·catboost·interpret도 `requirements.txt`에 들어 있다. 팀원 실험만 돌리려면 `--steps team_h2,team_h4,team_mlp,team_catboost,team_ebm,summary`.

### 3-1. 최종 표와 예측

- 최종 표(`src.final_build`): 패널·적격성·거래일 → 자기자본 공시일 → 자기자본 → H1·H3 → 기본 피처 → H4. 결과는 `data/final/`의 표 10개.
  새로 만든 과거 값이 학습에 쓴 표·이전 최종 표와 다르면 표를 바꾸지 않고 멈춘다(어느 표·열·몇 행인지 출력). 소수점 끝자리 차이
  (상대 1e-9 안)는 다른 컴퓨터에서 계산하면 생기므로 같은 값으로 보고 건수만 적는다. 허용된 차이는
  `config/experiment.yaml`의 `DATA_PERIOD.known_history_changes`에 이유와 함께 적혀 있다.
- 예측(`src.final_predict predict`): 저장된 고정 모델(`models/final/`)로 예측만 하고 학습하지 않는다. 모델 파일의 해시가 기록과 다르면 멈춘다.
- 결과: `outputs/final/predict/<시각>/`. `predictions_self_test.csv`(목표월 2022-01~2025-12, 48개월), `predictions.csv`(목표월 2026-01~06 여섯 달이
  모두 있을 때만, 일부 달만 있으면 `predictions_partial.csv`), `run.json`(모델·입력 표 해시, 월별 IC 요약). 저장 전에 중복, 점수의 유한,
  적격 종목 전부, 목표월 = 기준월 + 1을 검사한다.
- 예측 파일 세 개의 열은 같다(UTF-8 BOM 포함이라 엑셀에서 한글이 깨지지 않음, 쉼표 구분). 한 행 = 기준월에 적격인 종목 하나.

| 열 | 뜻 |
|---|---|
| `stock_id` | 종목 코드 6자리(앞의 0 유지, 교수님 CSV의 종목 코드와 같음) |
| `base_month` | 기준월 t(YYYY-MM). 이 달 말까지의 정보로 예측한다 |
| `target_month` | 목표월 t+1(YYYY-MM). 순위를 예측하는 수익률의 달 |
| `score` | 모델 점수. 클수록 다음 달 수익률 순위가 높다고 예측한 것이다. 같은 달 안의 순서만 뜻이 있고 크기는 수익률이 아니다 |
| `rank_in_month` | 같은 목표월 안의 `score` 순위(1 = 가장 높음, 동점은 파일에서 먼저 나온 행이 앞) |
- 파이프라인의 분석 단계는 지금 저장된 모델·최종 표와 해시가 같은 예측 폴더만 쓴다.

### 3-2. 재현과 다시 학습

확인 방법은 두 가지이고, 같다고 보장하는 범위가 다르다.

| 확인 | 명령 | 같다고 보장하는 것 | GPU |
|---|---|---|---|
| 재현: 제출한 결과 확인 | `--preset predict`(약 25분) | 최종 표, 두 예측 파일, 2022~2025 IC가 제출본과 같다 | 필요 없음 |
| 다시 학습: 과정 확인 | `--preset reproduce`(최종 모델, CPU 약 35분), `--preset selection`(선정 전체, CPU 약 14시간) | 같은 설정으로 학습된다. 모델 파일은 장치가 같으면 같고, 다르면 조금 다르다 | 선택 |

- **재현**: 예측은 저장된 모델 파일(`models/final/`)로만 하고, 모델을 CPU로 읽어 계산하므로 GPU가 있든 없든 같다.
  같은 모델로 Colab(Linux)과 Windows에서 예측한 2022~2025 점수와 월 안 순위가 모두 같았다(점수 차이 0).
  2026년 예측(`predictions.csv`)도 이 명령으로 만든다.
- **다시 학습**: 학습은 종목 쌍과 입력을 무작위로 뽑는다(시드 0). 장치(GPU·CPU), GPU 종류, 운영체제가 다르면 계산 순서가 달라 모델이
  조금 다르게 나올 수 있다. 이때 `train`은 저장된 모델을 덮어쓰지 않고 점수 순위 상관과 상위 10% 겹침을 출력한다.
  - 제출 모델은 GPU(Colab Tesla T4, 드라이버 580.82)로 학습했다.
  - 같은 설정을 CPU로 학습한 모델은 `models/final_cpu/`에 있다. `--device cpu`로 다시 학습하면 이 모델과 바이트가 같은지도 출력한다.
  - 우리가 본 장치 차이(CPU 대 T4): H3 감쇠계수 span 12 대 36(2021년 내부 검증 IC 0.1788 대 0.1798, 후보 사이 차이가 작아 장치에 따라
    바뀜), 2022~2025 점수의 월별 순위 상관 평균 0.984(최소 0.944), 상위 10% 종목 겹침 88%.
  - 다시 학습한 차이의 크기(GPU 대 CPU): 검증 IC(2006~2021) 0.1170 대 0.1172(차이 −0.0002, NW t −0.26), 자체 테스트 IC(2022~2025)
    0.1636 대 0.1653(차이 −0.0017, NW t −1.44). 두 기간 모두 차이가 유의하지 않다. 같은 장치에서 다시 학습하면 모델 파일까지 같았다.

## 4. 2026년분 자료 넣기

자료의 마지막 달은 교수님 CSV의 마지막 달로 자동으로 정해진다. 아래 자료를 같은 기간까지 넣고 `--preset predict`를 실행한다.
코드와 설정은 고치지 않는다. 새로 만든 표의 과거 값이 그대로인지도 같은 명령이 확인한다.

- **교수님 CSV**: 지금 파일과 같은 형식의 파일 6개를 `data/raw/`에 넣는다. 이름은 `<이름>__<변수>.csv`이고 변수는
  `adjusted_monthly_return`, `raw_month_end_market_cap`, `raw_month_end_price`, `raw_month_end_shares_outstanding`, `company_name`, `isin`이다
  (예: `live_2026__adjusted_monthly_return.csv`). 첫 달은 2026-01이어야 하고 빠진 달이 없어야 한다. 종목 열은 지금 파일과 같은 종목이어야 한다
  (순서는 달라도 열 이름대로 맞춰 읽는다). 종목이 다르면 더해진·빠진 종목 코드를 알려 주고 멈춘다.
- **마지막 달**: CSV가 2026-05까지면 2026-05 말까지의 정보로 2026-06을 예측한다(6월 수익률은 없어도 된다). 이때 marcap과 상장·폐지 목록은
  2026-06까지 있어야 한다.
- **코스피 지수·EPU**: 예측에 쓰는 기준월까지 있어야 한다. 2026-06을 예측하려면 2026-05까지 필요하다. 없으면 표를 만들기 전에 어느 달이
  없는지 알려 주고 멈춘다.
- **상장폐지 목록**: 지금 상장 목록에는 2026년 1~6월 폐지일이 적힌 종목이 이미 있다(450140, 033180, 042670, 019440, 138490).
  2026년 상장폐지 목록을 넣지 않으면 2026년 자료가 한 달만 들어와도 멈춘다(4-2의 5번).
- **DART 공시 목록·DataGuide**: 넣지 않아도 멈추지 않는다. 그 대신 2025 사업보고서(2026년 3월 접수)·2026 1분기 보고서를 쓰지 못해
  2026-03~05 기준월도 2025 3분기·2024 사업보고서 값으로 예측한다(18개월 안이라 빈 칸은 아니다).

| 자료 | 받는 곳 | 넣을 폴더 | 파일 이름 |
|---|---|---|---|
| 교수님 월별 CSV(수익률·시가총액·가격·주식 수·이름·ISIN) | 교수님 | `data/raw/` | `<이름>__<변수>.csv` 6개(위 설명) |
| 일별 시세(marcap) | https://github.com/FinanceData/marcap (원천 KRX) | `data/raw/marcap/` | `marcap-YYYY.parquet` 그대로 |
| KRX 상장 목록 | KRX Data Marketplace [20001] 신규상장종목 현황 | `data/raw/상장/` | 자유(폴더 안 CSV 전부 읽음, cp949) |
| KRX 상장폐지 목록 | KRX Data Marketplace [20037] 상장폐지종목 현황 | `data/raw/상장폐지/` | 자유 |
| 코스피 지수 | KOSIS 표 DT_343_2010_S0033 | `data/raw/external_data/` | 받은 이름 그대로(`코스피_지수_<시각>.csv`, 가장 최근 것을 읽음) |
| DataGuide 재무·시장 대표 업종 | DataGuide | `data/raw/external_data/`(하위 폴더 허용) | 자유(파일 머리의 항목 코드로 종류를 찾음) |
| DART 공시 목록 | OpenDART API | `data/raw/opendart/market_list/` | 수집 명령이 만듦 |
| 경제정책 불확실성(EPU) | https://policyuncertainty.com/korea_chokim.html | `data/raw/external_data/` | `Korea_Overall_EPU.xlsx`(시트 Korean New EPU Index) |

### 4-1. marcap
링크의 `data` 폴더에서 필요한 연도 파일(예: `marcap-2026.parquet`)을 받아 같은 이름으로 넣는다.

### 4-2. KRX 상장·상장폐지 목록
1. https://data.krx.co.kr/contents/MDC/MDI/mdiLoader/index.cmd?menuId=MDC0201020501 접속 → 왼쪽 위 "화면번호/화면명 검색"에 화면 번호 입력.
2. 상장폐지 [20037]: 시장구분 KOSPI, 폐지일 직접 입력(예: 20260101 ~ 20260630) → 조회 → CSV 다운로드 → `data/raw/상장폐지/`.
3. 신규상장 [20001]: 시장구분 KOSPI, 상장유형·증권구분·국적 전체, 상장일 직접 입력 → 조회 → CSV → `data/raw/상장/`.
4. 기간이 길면 조회가 안 될 수 있어 2년 단위로 나눠 받는다.
5. `delisting_missing_from_delisting_list:<종목코드>`로 멈추면, 상장 목록에는 폐지일이 있는데 그 기간의 상장폐지 목록이 없는 것이다. 2번을 받아 넣는다.

### 4-3. 코스피 지수(KOSIS)
1. 「증권·파생상품시장통계」 한국거래소 "코스피 지수(월,년)" 표(DT_343_2010_S0033).
2. 조회설정 → 주가구분별: "연월말"·"등락폭"만 체크. 시점: "월"만, 2000.02 ~ 받을 마지막 달.
3. 조회 → 다운로드 → CSV → 받은 이름 그대로 `data/raw/external_data/`.

### 4-4. DataGuide
DataGuide는 학교 IP(교내 네트워크)에서만 접속할 수 있는 유료 데이터베이스다. 교내에서 접속해 아래 항목 코드로 내려받는다.
종류마다 아래 항목 코드가 파일 머리(처음 20줄)에 모두 있어야 한다. 한 파일에 여러 종류가 함께 있어도 된다.
같은 종류 파일이 여럿이면 이어 붙이고, 겹치는 (회사, 회계연도, 분기)의 값이 다르면 멈춘다.
점검 명령: `.\.venv\Scripts\python.exe -B -X utf8 -m src.preprocessing.dataguide_files --include-test --values`

| 종류 | 항목 코드 |
|---|---|
| K-GAAP 개별 재무상태표 | 1000910000 자산총계, 1000920000 부채총계, 1000930000 자본총계 |
| K-GAAP 연결 재무상태표 | 4000910000 자산총계, 4000920000 부채총계, 4000930000 자본총계, 4000930001 지배주주지분, 4000930002 비지배주주지분 |
| K-GAAP 결산월 | CP10002200 |
| K-IFRS 연결 재무상태표 | 6000901001 자산총계, 6000902001 부채총계, 6000903001 자본총계, 6000903003 지배주주지분, 6000903004 비지배주주지분, CP10002200 결산월 |
| K-IFRS 개별 재무상태표 | 3000901001 자산총계, 3000902001 부채총계, 3000903001 자본총계 |
| K-GAAP 연결 손익·현금흐름 | 4000960002 지배주주순이익, 4000950000 영업이익, 4000940000 매출액, 4000945000 매출원가, 4000961000 영업활동현금흐름 |
| K-GAAP 개별 손익·현금흐름 | 1000960000 순이익, 1000950000 영업이익, 1000940000 매출액, 1000945000 매출원가, 1000961000 영업활동현금흐름 |
| K-IFRS 연결 손익·현금흐름 | 6000908004 지배주주순이익, 6000906001 영업이익, 6000904001 매출액, 6000905001 매출원가, 6000909001 영업활동현금흐름 |
| K-IFRS 개별 손익·현금흐름 | 3000908004 순이익, 3000906001 영업이익, 3000904001 매출액, 3000905001 매출원가, 3000909001 영업활동현금흐름 |
| 시장 대표 업종(결산 연도별) | CP30900010 |

업종(KSIC 현재 분류, CP10001394)과 수정주가수익률(S410007900)은 최종 계산에서 쓰지 않는다. 다만 위 점검 명령은 이 두 종류의
파일이 없으면 "파일이 없습니다"라고 알린다. 그 두 건은 무시해도 된다.

받는 순서(지금 파일을 받은 설정이며, 받은 엑셀의 머리에 그대로 적혀 있다):

1. 교내 네트워크에서 DataGuide를 열고 「회계기준」 탭을 고른다.
2. 코드 포트폴리오는 「코스피 상장주」, 아이템 포트폴리오는 위 표의 항목 코드. 연결·개별은 항목 코드로 갈린다
   (K-IFRS 연결 6000…, 개별 3000…, K-GAAP 연결 4000…, 개별 1000…).
3. 출력주기 「분기 누적」, 통화 「원화」, 단위 「원」. 출력형식 「재무년월」, 「오름차순」.
4. 기간은 회계연도로 넣는다. 처음부터 받으면 K-GAAP 1999–2010, K-IFRS 2009–자료 끝. 2026년분을 더할 때는 새로 필요한 해만 받는다.
5. 시장 대표 업종(CP30900010, 기업정보(회계기준 전용))은 같은 설정에 출력주기만 「결산」으로 받는다(회계연도마다 한 값).
6. 엑셀(.xlsx)로 저장해 `data/raw/external_data/`에 넣고 위 점검 명령을 실행한다. 이미 받은 해와 겹치면 겹치는 값이 같은지
   확인하고, 다르면 어느 회사·연도인지 알려 주고 멈춘다(6절).

### 4-5. DART 공시 목록
API 키는 https://opendart.fss.or.kr 에서 발급받아 환경 변수 `OPENDART_API_KEY`로 준다(코드·설정 파일에 적지 않는다).
프로젝트 루트의 `.env` 파일에 `OPENDART_API_KEY=<키>` 한 줄로 둬도 읽는다(`.env`는 Git 제외 대상).

```powershell
$env:OPENDART_API_KEY = '<발급받은 키>'
# 1) 목록 수집: 실행하면 바로 요청한다(이 명령에는 dry-run이 없음). 날짜는 접수일 기준, 2026년 1~6월 예시.
.\.venv\Scripts\python.exe -B -X utf8 -m src.preprocessing.dart_collect list --market-wide --start-date 20260101 --end-date 20260630
# 2) 공통 표에 덧붙이기: 먼저 검사만, 그다음 --execute로 쓰기
.\.venv\Scripts\python.exe -B -X utf8 -m src.preprocessing.dart_filings
.\.venv\Scripts\python.exe -B -X utf8 -m src.preprocessing.dart_filings --execute
```

- 1)의 결과: `data/raw/opendart/market_list/market_<시작>_<끝>/filings.parquet`. 실행마다 요청 상한은 `--max-calls`(기본 4000)다.
  OpenDART 하루 한도(2만 회)나 오류 코드 020·HTTP 429로 멈추면 다음 날 같은 명령을 다시 실행하면 이어 받는다.
- 2)는 수집이 끝난 폴더만 읽는다. 기존 행 순서를 유지하고 새 공시만 뒤에 붙이며, 같은 접수번호의 회사·접수일이 다르면 멈춘다.
  쓰기 전 기존 표를 `data/interim/_backups/`에 복사한다. 같은 명령을 여러 번 돌려도 결과가 같다.

## 5. 꾸러미에 들어 있는 것

- 코드(`src/`), 설정(`config/`), 테스트(`tests/`), `requirements.txt`, 이 가이드.
- 2000~2025 원자료: 교수님 CSV, marcap, KRX 목록, 코스피 지수, DataGuide 원본, EPU.
- DART: 공시 목록 표(`data/interim/dart_filings.parquet`)와 공시에서 뽑은 관측표(`data/interim/dart_equity_facts.parquet`).
  계산은 공시 목록의 최초 접수일을 쓰고 원문은 열지 않는다(2026-11-30). 관측표는 어느 보고서의 값인지와 2010년 이전 연결 재무제표
  유무를 확인할 때만 쓴다.
- 학습용 표(2000~2021, `data/interim/`, `data/processed/`)와 최종 표(`data/final/`). 학습용 표는 `--steps dev_tables`로, 최종 표는
  `final_tables` 단계로 원자료에서 다시 만들 수 있다.
- 팀원이 만든 H2·H4 학습용 표(`data/processed/h2.parquet`, `h4_epu_current.parquet`). 파이프라인이 다시 만들지 않으므로 위 드라이브의
  `data` 폴더에서 받은 그대로 둔다. 가설 검정, 모델 비교, 입력 선택, 튜닝, 검증 단계가 읽는다. H4는 최종 표 단계가 코드로 새로 계산한
  값의 2021년까지 부분이 이 표와 같은지 확인하고, 다르면 멈춘다.
- 보고서 그림 9개를 그리는 코드(`src/evaluation/report_figures.py`). 분석 단계(`analysis`)가 저장된 검증·예측 결과로
  `outputs/analysis/final/report_figures/`에 다시 그린다. 그림 번호와 파일 이름의 대응은 그 파일 첫 부분에 있다.
- 팀원 실험 결과(`outputs/model_results/h2`, `h4`, `mlp`, `catboost`, `ebm`). 저장소에 들어 있고, `team_*` 단계가 학습 없이
  저장된 예측을 다시 채점해 월별 IC가 같은지와 형식(192개월, 공통 채점 표본의 달별 종목 수)을 확인한다.
- 고정된 모델 파일과 기록(`models/final/`의 `.ubj`, `.json`, GPU로 학습). 최종 모델은 `xgb_pairwise__base_h1_h3_h4`.
  같은 설정을 CPU로 학습한 비교용 모델은 `models/final_cpu/`.

## 6. 알고 있는 한계

다시 실행할 때 결과에 영향을 줄 수 있는 것만 적는다. 분석 방식의 한계는 보고서 5절에 있다.

- **DataGuide 값은 받은 날 기준이다.** 나중에 정정된 값이 들어 있을 수 있다. 교수님 확인(2026-11): 나중에 고쳐진 재무 숫자는 누수가
  아니다. 금액은 DataGuide 값을 그대로 쓰고, 쓰기 시작하는 날만 그 보고서의 DART 최초 접수일로 정한다. 같은 기간을 다른 날 다시
  받으면 값이 조금 다를 수 있고, 그러면 과거 값 자동 확인이 멈추고 바뀐 열과 행 수를 알려 준다.
- **배당 피처(dy)**는 실제 현금배당수익률이 아니라 수익률 차이로 추정한 배당 기여분이다: (교수님 CSV 배당 포함 수익률 − marcap 주가
  수익률) × 전월 말 시가총액을, t월까지 공시된 정기보고서의 가장 최근 보고 기간 끝까지 12개월 더해 t월 말 시가총액으로 나눈다.
  "보고서가 공시되면 그 기간 배당 기여분을 안다"는 가정은 확인되지 않았다(2022~2025 표본만 대조, 학습 기간·정정 전후는 미확인).
  배당락일을 12월에서 다음 해 2~3월로 옮긴 회사는 전환기에 12개월 합이 0이 될 수 있다.
- **EPU(t)**는 t월 기사로 만든 지수를 t월 피처로 쓴다(팀 결정). 지수 공표일은 확인하지 못해 t월 말에 이미 공개됐는지는 알 수 없다.
- **업종**은 사업보고서 결산월까지의 시장 대표 업종 기록으로 정한다(없으면 그 전 기록, 그때까지 기록이 하나도 없으면 "모름"). 금융업과
  모름은 재무 피처 6개(GP/A·CF/P 등)를 비운다. 현재 분류 하나뿐인 KSIC는 쓰지 않는다.
- **월말 마지막 거래일**은 marcap 거래 기록에서 정한다(공식 휴장일 목록과 대조하지 않음).
- **종목 범위**는 교수님 CSV의 1,086종목이다. 이 목록 밖의 KOSPI 종목은 예측하지 않는다.
