<!-- 프로젝트의 목적, 가설, 데이터 및 평가 방법을 설명한다.
폴더 구조와 개발 환경, 파이프라인 실행 방법을 안내한다. -->

# KOSPI 차월 수익률 예측

금융데이터인텔리전스 2026년 2학기 팀05 프로젝트.
기업 특성과 통화정책·경제뉴스 정보를 활용하여 KOSPI 보통주의 차월 수익률과 종목 간 상대순위를 예측한다.

## 0. 최종 모델과 실행

아래 1\~11절은 연구 초기 명세와 중간 기록을 담고 있다. 최종 모델·실행 방법은 이 절이 우선한다.

| 항목 | 내용 |
| --- | --- |
| 모델 | XGBoost pairwise 순위 학습(정답 = 그 달 수익률 10분위), 깊이 3, 학습률 0.01, 트리 500, L2 1, 트리마다 입력의 50%를 무작위로 사용, 짝 8개, 시드 0 |
| 입력 | 기본 피처 + H1 + H3 + H4, 30개. H2는 검증에서 도움이 확인되지 않아 제외 |
| 입력 변환 | 매달 순위 [−1, 1]. 시장 공통 4개·H4 두 열은 값 그대로, 빈 칸은 0 |
| 고른 방법 | 2006\~2021년 검증의 평균 월별 IC가 가장 높은 것을 단계별로 선택(입력 → 모델·학습률·트리 수 → 규제·추출 → 시드 5개 평균 → 학습 창) |
| 학습 | 목표월 2001\~2020(2001-01·02 제외). 2021년은 H3 감쇠계수를 고르는 데만 사용(제출한 GPU 모델은 span 36개월, 같은 설정을 CPU로 학습하면 12개월) |
| 예측 | 2022년 이후는 저장된 모델로 예측만 하고 다시 학습하지 않는다 |
| 검증 | 2006\~2021년 16개 해. Y년은 2001~Y−2년으로 학습하고 Y−1년으로 H3 감쇠계수를 골라 예측 |

### 실행

`data/` 폴더(팀 공유 드라이브에서 받음)와 `models/final/`을 프로젝트 폴더 안에 둔다. 경로는 모두 프로젝트 폴더 기준이고 노트북은 쓰지 않는다.
자료 받는 곳, 2026년 자료 넣는 법, 장치별 차이, 알려진 한계는 실행 가이드 [FINAL_RUN_GUIDE.md](FINAL_RUN_GUIDE.md)에 있다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 단계 목록, 예상 시간, 실행할 수 있는지 보기(아무것도 실행하지 않음)
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline
# 저장된 모델로 예측: 원자료 → 최종 표 → 예측 → 실행 요약. 약 25분
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset predict --execute
# 다시 학습해 저장된 모델과 비교하고 예측. XGBoost는 기본이 GPU(cuda), --device cpu를 붙이면 CPU
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset reproduce --execute
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset reproduce --device cpu --execute
# 모델 선정 과정(모델 비교와 튜닝). 저장된 선정 결과는 CPU로 만들었으므로 CPU로, 새 이름으로 돌린다. 약 14시간
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset selection --run rerun --device cpu --execute
# 고른 단계만
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --steps models,inputs --run rerun --device cpu --execute
# 묶음에서 한 단계 빼기 / 오래 걸리는 단계를 빼고 전부
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --preset predict --skip manifest --execute
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline --all --skip models,inputs,tuning,leak_truncation --execute
# 테스트
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_*.py'
```

- Linux·Colab 터미널·GPU 서버: `.\.venv\Scripts\python.exe` 대신 `.venv/bin/python`(Colab은 `python`)을 쓴다. 나머지 명령은 같다.
- 장치: `--device cuda`(기본) 또는 `cpu`. LightGBM·선형은 항상 CPU다. GPU를 못 쓰는데 `cuda`면 학습 단계에서 멈추고 `--device cpu`를 안내한다.
  `requirements.txt`의 XGBoost 3.4.1은 CUDA 13용이라 NVIDIA 드라이버 580 이상이 필요하다. 드라이버가 낮으면 `--device cpu`를 쓴다.
  장치·GPU 종류·운영체제가 다르면 다시 학습한 모델이 조금 다를 수 있고, 얼마나 다른지 출력한다. 예측은 언제나 저장된 모델로 한다.
- 제출 모델(GPU)을 다시 학습하는 것은 `--preset reproduce`(기본 cuda), 모델 선정 표(CPU)를 다시 만드는 것은 `--preset selection --run <새 이름> --device cpu`다.
  저장된 선정 결과(`outputs/tuning/final`)와 다른 장치로 같은 이름의 models·inputs·tuning을 실행하면 덮어쓰기 전에 멈춘다.
- 단계는 [config/pipeline.yaml](config/pipeline.yaml)에 있다: 학습용 표 → 가설 검정 → baseline·모델 비교 → 입력 선택 → 튜닝 → 가설별 기여 →
  최종 선정 → 결측 비교 → 검증 예측 → 최종 표·학습·예측 → 분석 → 누수 점검 → 실행 요약. 단계마다 예상 시간, 필요한 입력, 2022년 이후 자료를
  쓰는지가 적혀 있다.
- 모델 선정까지의 단계는 2021년까지의 표만 쓴다. 최종 설정은 `config/experiment.yaml`의 `FINAL_MODEL`에 고정하고, `select` 단계가
  튜닝 결과와 같은지 확인한다.
- 옵션의 뜻(`--preset`·`--steps`·`--all`은 고르기, `--skip`은 빼기, `--execute`가 없으면 확인만)과 단계 이름 표는 실행 가이드 3-0절에 있다.
  `src/pipeline.py`는 1단계가 학습용 표를 만들 때 부르는 하위 명령이라 따로 실행하지 않는다.
- 필요한 입력이 없는 단계는 이유를 적고 건너뛴다. 실패하면 멈추고 로그 위치를 알려 준다. 기록은 `outputs/pipeline/<시각>/`.
- 팀원 실험 결과(`outputs/model_results/h2`, `h4`, `mlp`, `catboost`, `ebm`)는 저장소에 있고, `team_*` 단계가 학습 없이 다시 채점해 형식을 확인한다.
- `data/`와 `models/`는 Git에 없다. 원자료, 공시 표 2개(`data/interim/dart_filings.parquet`, `dart_equity_facts.parquet`),
  팀원이 만든 H2·H4 학습용 표(`data/processed/h2.parquet`, `h4_epu_current.parquet`)는 팀 공유 드라이브의 `data` 폴더에 함께 있다
  (파이프라인이 다시 만들지 않음, 가이드 2-1·5절). 모델 파일(`models/final/`)도 따로 받아 같은 위치에 둔다.
  계산은 DART 원문을 열지 않는다.
- 최종 표는 새로 만든 과거 값이 기존 표와 다르면 바꾸지 않고 멈춘다(소수점 끝자리 차이는 건수만 적는다). 예측은 모델 파일 해시가 기록과 다르면 멈춘다.
- 결과 파일: `outputs/final/predict/<시각>/`의 `predictions_self_test.csv`(2022-01\~2025-12), 2026년 자료가 있으면 `predictions.csv`(2026-01\~06).
  전체 요약은 `outputs/final/run_summary.json`.
- 2026년 교수님 CSV의 형식과 예측 파일의 열 형식은 확정 전이다.

## 1. 프로젝트 목적

기준월 말까지 이용 가능한 정보가 차월 종목별 수익률의 상대순위를 설명하는지 검증한다. 정형 금융 특징을 사용하는 기준모형에 정책·뉴스 특징을 추가하고, OLS·Ridge·MLP를 같은 종목·기간·검증 구간에서 비교한다.

핵심 평가 지표는 월별 **Spearman Rank IC**다. 각 가설의 예상 방향과 실제 검증 결과는 구분한다.

### 연구 대상과 용어

| 항목 | 정의 |
| --- | --- |
| 연구 대상 | 현재 또는 과거 KOSPI에 상장된 보통주 |
| 관측 단위 | 종목 `i` × 기준월 `t` |
| 기준월 `base_month` | 특징을 구성하는 정보의 기준 월 |
| 목표월 `target_month` | 기준월의 다음 달 달력월 `t+1` |
| 목표값 `y` | 목표월의 개별 종목 수정 월수익률 |
| 예측값 `yhat` | 모형이 예측한 목표월 수익률 |
| 특징 | 기준월 말까지 공개된 자료로 구성한 설명변수 |
| PIT 결합 | 해당 시점에 실제 이용 가능했던 정보만 연결하는 방식 |

종목별 행 순서가 아니라 달력월로 목표값을 연결한다. 예를 들어 2001년 1월 목표수익률에는 2000년 12월 기준 특징을 사용한다.

## 2. 연구 가설과 특징 정의

### H1. 복합 금융 팩터

**소형주·고장부가치비율·정모멘텀 특성을 결합한 점수가 높을수록 차월 수정 월수익률의 상대순위가 높을 것이다.**

규모·가치 요인과 과거 수익률 지속성을 바탕으로 다음 특징을 결합한다.

```text
Size(i,t) = ln(월말 시가총액)
B/M(i,t)  = t월 말까지 공개된 유효 자기자본 / 월말 시가총액
Mom(i,t)  = ∏[1 + R(i,s)] - 1,  s = t-11, ..., t-1
H1(i,t)   = [-Z(Size(i,t)) + Z(B/M(i,t)) + Z(Mom(i,t))] / 3
```

- 시가총액과 자기자본은 양수여야 한다. 자기자본은 연결 지배기업 소유주지분을 우선하고, 대체 계정·별도재무제표를 사용하면 근거를 기록한다.
- Mom은 기준월을 제외한 정확히 11개 달력월의 누적수익률이다. 한 달이라도 빠지면 기간을 줄여 계산하지 않는다.
- 세 구성값이 모두 유효한 당월 공통 종목집합에서 평균과 표본표준편차(`ddof=1`)로 각각 표준화한다.
- 종목 수가 2개 미만이거나 표준편차가 0이면 미산출 처리한다. 미래 목표수익률의 관측 여부로 표준화 집합을 선택하지 않는다.

2001년 1월 목표의 기준월은 2000년 12월이며, 모멘텀에는 2000년 1\~11월 수익률을 사용한다.

### H2. 통화정책 기조와 부채비율

**기준월 말까지 공개된 통화정책 발표문이 완화적일수록, 부채비율이 높은 종목의 차월 수정 월수익률 상대순위가 높을 것이다.**

```text
정책점수 P(t)   = 한국은행 통화정책방향 발표문의 문장 규칙 점수(완화 +1 ~ 긴축 −1), 그 달 전 종목 공통
부채비율 D(i,t) = t월 말까지 공개된 가장 최근 보고서의 부채비율
1단계(매달)     IC(t) = Spearman[D(i,t), R(i,t+1)]
2단계(월 사이)  IC(t) = α + γ × Z(P(t)) + u(t),   예상 부호 γ > 0
```

- 정책점수는 발표일이 기준월 말일보다 앞선 발표문으로 정한다. Z(P)는 검정에 쓴 달들에서 평균 0·표준편차 1로 바꾼 값이라, γ는 정책점수 1 표준편차당 IC 변화다.
- 부채비율은 OpenDART·DataGuide로 만든 팀원 표를 쓴다. 쓰기 시작하는 날은 그 보고서의 DART 공시 접수일이고, 접수일이 없으면 결산일 6개월 뒤다(검정 행의 약 91%).
- 1단계는 부채비율이 관측된 적격 종목만 쓴다. 2단계는 Newey–West 표준오차(시차 `L = floor(4(T/100)^(2/9))`, T = 월 수)로 검정하고 네 가설을 Holm으로 보정한다.
- 결과: γ = +0.004(t 0.76, Holm p 0.45), 234개월(기준월 2002-06\~2021-11). 평균 IC α는 −0.024(t −4.05)로, 부채비율이 높은 종목은 평균적으로 다음 달 순위가 낮았다. 완화적인 달에 이 차이가 줄어드는 방향은 예상과 같지만 유의하지 않다.
- 모델 비교에서는 부채비율을 매달 적격 종목 안에서 1%/99% 윈저 → z로 바꾼 값과, 정책점수 × 그 값을 입력으로 넣었다. 검증 평균 IC를 낮춰(−0.0013, t −1.84) 최종 입력에서 뺐다(0절).
- 중간보고서는 기업규모(Size)를 썼고, 기업별 자금조달 부담을 더 직접 반영하는 부채비율로 바꿨다(보고서 표 3).
- 코드: `src/features/h2.py`(특징표 `data/processed/h2.parquet`), `src/evaluation/hypothesis_tests_debt.py`(검정). 팀원 쪽 상세(확장 변수 8개, 실험 기록)는 [src/h2/README_H2.md](src/h2/README_H2.md).

### H3. EWMA 총변동성

**종목별 EWMA 총변동성이 높을수록 차월 수정 월수익률의 상대순위가 낮을 것이다.**

수정 월수익률로 분산 상태를 누적하고 최근 관측 가용성을 충족한 월에 변동성을 공개한다.

```text
초기화: 최초 유효 수익률 10개의 표본분산(ddof=1)을 v(i,τ)로 설정
갱신:   v(i,t) = 0.97 × v(i,t-1) + 0.03 × R(i,t)²
결측월: v(i,t) = v(i,t-1)
원 특징: sqrt(v(i,t))
```

- 초기화한 10번째 관측월 `τ`의 수익률을 재귀식에 다시 반영하지 않는다.
- 전체 이력에서 상태를 이어가며 12개월·연도·Fold마다 재초기화하지 않는다.
- 최근 12개 달력월 `t-11~t` 중 유효 수익률이 10개 이상일 때만 특징을 공개한다. 조건 미달 시 해당 월 특징은 결측으로 두고 상태는 보존한다.
- `sqrt(v)`를 월별 표본표준편차(`ddof=1`)로 표준화한다. 유효 종목 부족이나 표준편차 0은 미산출 처리한다.

H3는 기준월 `t`의 수익률을 포함하며, 개별 종목의 총변동성을 측정한다.

### H4. 경제정책 불확실성과 모멘텀

**경제정책 불확실성이 높은 달에는 모멘텀과 차월 수정 월수익률 사이의 양의 관계가 약해질 것이다.**

```text
불확실성 N(t)   = 한국 경제정책 불확실성 지수(Cho–Kim 2023의 News-based EPU), 그 달 전 종목 공통
H4 상호작용     = N(t) × Mom(i,t)
1단계(매달)     IC(t) = Spearman[Mom(i,t), R(i,t+1)]
2단계(월 사이)  IC(t) = α + γ × Z(N(t)) + u(t),   예상 부호 γ < 0
```

- EPU는 t월 기사로 만든 지수를 t월에 쓴다(팀 결정). 지수 공표일은 확인하지 못해 t월 말에 이미 공개됐는지는 알 수 없다(실행 가이드 6절).
- Mom은 H1과 같은 11개 달력월 누적수익률이고, 1단계는 11개월이 모두 있는 적격 종목만 쓴다. Z(N)과 검정 방식(Newey–West, Holm)은 H2와 같다.
- 결과: γ = −0.015(t −1.67, Holm p 0.19), 251개월(기준월 2001-01\~2021-11). 평균 모멘텀 IC α는 +0.026(t 2.57). 불확실성이 높은 달에 모멘텀 효과가 약해지는 방향은 예상과 같지만 유의하지 않다.
- 모델 입력은 EPU와 EPU × Mom 두 열을 순위로 바꾸지 않고 값 그대로 넣는다. 검증 평균 IC를 높여(+0.0009, t 0.95) 최종 입력에 넣었다(0절).
- 처음 명세는 직접 모은 뉴스 기사 비율이었다. 장기간 일관된 월별 자료가 있고 지수 구성 방법에 선행연구가 있는 Cho–Kim EPU를 정책 불확실성의 대리 지표로 바꿔 쓴다(보고서 표 3). 코드: `src/features/h4.py`(특징표 `data/processed/h4_epu_current.parquet`).

## 3. 데이터와 정보시점

### 데이터 구성

| 자료 | 용도 | 출처·범위 |
| --- | --- | --- |
| 월간 패널 | 수정 월수익률·월말 시가총액·기업정보 | 기본 제공 파일, 준비·학습용 2000\~2021년 |
| 재무 공시 | H1 자기자본 | OpenDART 우선, 과거 미조회 자료는 DART 원문·KIND 확인 |
| 부채비율 | H2 부채비율 | OpenDART·DataGuide(팀원 표), DART 공시 접수일부터 사용, 접수일이 없으면 결산일 6개월 뒤 |
| 정책 발표문 | H2 정책점수 | 한국은행 통화정책방향 발표문, 2001\~2021년 |
| 경제정책 불확실성(EPU) | H4 불확실성 | Cho–Kim 한국 EPU(policyuncertainty.com), 월별 |
| 시장 보조자료 | 시가총액 대조·종목 이력·시장 국면 확인 | marcap 및 ECOS KOSPI 지수 |

자료별 출처·수집일·이용 가능 시점은 `config/data_sources.yaml`과 실행 가이드 4절에 있다.

### 공통 입력 형식

| 파일 | 주요 항목 |
| --- | --- |
| `panel.csv` | 종목코드, 관측월, 수정수익률, 시가총액, 종목 적격 여부 |
| `security_map.csv` | 종목코드, 기업번호, 유효 시작·종료일, 연결 근거 |
| `dart.csv` | 기업번호, 회계기간, 공개시점, 접수번호, 자기자본, 연결·별도, 계정, 단위, 정정 버전 |
| `documents.csv` | 문서 ID, 출처, 공개시점, 원문 경로, 수집 상태; 뉴스 제목·요약·발행일·URL·수집방식 |

종목코드는 6자리 문자열, DART 기업번호는 8자리 문자열로 관리한다. 월은 `YYYY-MM`, 수익률은 소수, 금액은 원 단위를 사용한다. 원본 열 이름과 적격 여부의 출처를 확인하고 공통 필드에 대응시킨다.

### 시점·결측 처리

- 한국시간 기준 월말까지 실제 공개된 유효 정보를 사용한다. H2는 실제 공개일을 우선하며, 확인이 어려운 과거 발표문에서 회의일을 대용하면 proxy 여부를 별도 기록한다.
- 공개일 불명 자료는 제외한다. 월말에 공개됐지만 공개시각이 불명인 외부 공시·문서는 다음 기준월부터 반영한다.
- 정정공시를 과거에 소급하지 않는다. 시장 월말 값은 마지막 거래일 종료 후 확정된 값을 사용한다.
- 종목과 기업번호는 당시 유효한 대응표로 연결한다. 코드 재사용·합병·상폐의 불명확한 연결은 사유를 남긴다.
- 실제 0, 자료 부재, 수집·추출·연결 실패를 구분한다. 결측을 0이나 전체기간 평균으로 채우지 않는다.
- 원본과 출처·이용조건을 보존한다. 재배포 제한 자료는 목록과 합법적 재수집 절차로 관리하며 API 인증정보는 환경변수에 둔다.

## 4. 기간 분할과 검증

분할 기준은 `target_month`다.

| 구간 | 기간 | 사용 범위 |
| --- | --- | --- |
| Warmup | 2000년 | 특징·과거 시차·EWMA 초기화. 모형 학습·평가 제외 |
| Train | 2001\~2021년 | 모형 학습·내부 검증·설정 선택 |
| Test | 2022\~2025년 | 설정을 고정한 뒤 최종평가 |

연 단위 Expanding Window는 다음과 같이 구성한다.

```text
2001\~2005 학습 → 2006 검증
2001\~2006 학습 → 2007 검증
...
2001\~2020 학습 → 2021 검증
```

총 16개 Fold를 사용한다. 추가 학습형 전처리 변환기는 해당 Fold의 학습행만으로 적합한다. 외부자료 하위기간도 최소 5년 학습 후 다음 해를 검증하며, 이력이 부족하면 해당 확장 검증을 보류한다.

기준모형은 H1·H3와 목표값이 모두 유효한 공통 종목·월 표본을 사용한다. H2·H4 확장 시에는 해당 자료가 겹치는 종목·월로 기준모형도 다시 학습·평가한다. 특징 계산·표준화가 끝난 뒤 목표값을 연결하고, 특징 결측과 목표 결측 사유를 분리한다.

## 5. 예측모형과 평가 기준

### 모형 후보

| 모형 | 설정 |
| --- | --- |
| OLS | 절편 포함 선형회귀 |
| Ridge | 절편 포함, `alpha={0.01, 0.1, 1, 10, 100}` |
| MLP | 은닉층 `(32,)` 또는 `(64,32)`, `alpha={0.0001, 0.01}` |

MLP 공통 설정은 ReLU, Adam, 학습률 `0.001`, 배치 `256`, 최대 반복 `500`, 난수값 `42`, `shuffle=False`, `early_stopping=False`다. 은닉층과 alpha를 조합한 기본 후보는 4개다.

후보는 공통 유효 검증월의 평균 Rank IC로 선택한다. 동률이면 Ridge는 큰 alpha, MLP는 은닉층 총 노드 수가 적은 후보와 큰 alpha를 순서대로 우선한다. 수렴 실패 후보는 사유를 기록하고 제외한다.

### 월별 Spearman Rank IC

예측과 실제수익률을 종목·목표월로 1:1 연결하고 월별 순위상관을 계산한다. 동순위는 평균순위를 사용한다.

- 유효 종목이 3개 미만이거나 예측·실제 순위 중 하나가 상수이면 IC를 미산출 처리한다.
- 미산출 IC는 0으로 대체하지 않고 사유를 기록한다.
- 공통 유효월의 IC를 동일가중 평균하고 월별 종목 수·평가월 수·제외 사유를 함께 보고한다.

### MLP 추가 실험

`src/models/mlp.py`에는 활성화 함수·Optimizer 비교와 학습 안정성·강건성 검토 제안이 정리되어 있다. 추가 후보와 선택 기준을 확정한 뒤 별도 실험으로 관리하며, 위 기본 후보에는 자동 포함하지 않는다. RMSE·MAE는 보조 지표 제안이다.

## 6. 프로젝트 구조

```text
.
├── README.md
├── requirements.txt
├── config/
│   ├── __init__.py
│   ├── experiment.yaml      # 경로·기간·피처·최종 모델 설정
│   └── pipeline.yaml        # 전체 실행의 단계 목록·순서·예상 시간
├── src/
│   ├── contracts.py
│   ├── data_io.py
│   ├── run_pipeline.py      # 전체 실행(0절)
│   ├── pipeline.py          # 학습용 표·초기 H1·H3 분석의 단계별 명령(run_pipeline이 부름)
│   ├── preprocessing/       # 패널·자기자본(DART 수집·추출, DataGuide 추출, 공개일 연결, as-of)
│   ├── features/            # H1·H2·H3·H4 특징
│   ├── models/              # OLS·Ridge·MLP와 공통 인터페이스
│   └── evaluation/          # 확장창·Rank IC
├── tests/                   # 특징·모형·기간·스키마·IC 검증 골격
├── notebook/                # model_test 실행 노트북(공용), notebook/<이름>/ = 각자 노트북
├── data/
│   ├── raw/                 # 원본·외부 원문·공통 CSV
│   ├── interim/             # 정리 패널·공개시점 결합자료
│   └── processed/           # 특징·목표·공통 표본
├── archive/h2/              # 팀원 H2의 종료된 실험·정리 스크립트
├── models/                  # 학습된 모형·입력 변환기
└── outputs/
    ├── validation/          # 내부 검증 예측·월별 IC
    ├── final_test/          # 최종평가 예측·월별 IC·요약표
    ├── model_results/       # model_test 결과(팀 공유): <이름>/<시각>_<실험>_<모델·단계>/result.zip만 Git
    └── run_id/              # 실행·검사·수정 이력(개인, 공유 안 함)
```

`src/models/`는 Python 모형 코드, 루트 `models/`는 학습 후 저장할 모형 객체와 입력 변환기를 위한 경로다.

## 7. 실험 설정

`config/experiment.yaml`에서 경로·열 대응·단위·시점 규칙·특징 정의·기간 분할·검증구간·모형 후보·난수값·평가 기준·표본 ID를 관리한다. 미확정 열 대응과 표본 ID는 `null`이다.

| 설정 | 내용 |
| --- | --- |
| `PATHS`, `COLUMN_MAPPING`, `UNITS`, `KEY_FORMATS` | 파일 경로·원본 열 대응·단위·식별자 형식 |
| `PIT`, `TIMEZONE`, `TARGET_MONTH_OFFSET` | 공개시점과 목표월 연결 |
| `H1`, `H3` | 기준 특징 계산 조건 |
| `H2`, `H4` | 확장 사용 여부와 정책점수·부채비율·검색·집계 명세 |
| `PERIODS`, `FOLDS` | 목표월 기간 구분과 연별 검증창 |
| `OLS`, `RIDGE`, `MLP` | 모형 설정과 후보·동률 규칙 |
| `EVALUATION`, `SAMPLE_ID` | 평가 규칙과 공통 표본 식별값 |
| `REPRODUCIBILITY_PREDICTION_ATOL` | 동일 조건 예측값 재현성 허용오차 `1e-10` |
| `FINAL_TEST_ENABLED`, `TEST_ACCESS_REQUIRES_FROZEN_CONFIG` | 최종평가 접근 설정 |

H2·H4의 기본 활성화 값은 `false`다. 활성 확장은 필수 명세를 설정한 뒤 처리하도록 설계한다. 비활성 확장의 결측으로 기준모형 표본을 줄이지 않는다.

공통 스키마는 `src/contracts.py`에서 관리한다. 기준 특징·표본 스키마에 활성 확장의 주효과·상호작용·가용성·제외 사유를 연결한다.

## 8. 개발 환경과 실행 방법

Python 3.12.10을 개발 기준으로 하며 의존성은 `requirements.txt`에서 관리한다. 직접 의존성은 실제 설치·import·`pip check` 검증 후 정확한 버전으로 고정한다. Python 3.11 신규 설치는 하지 않으며 Docker는 최종 통합 단계로 연기한다.

### 환경 생성

프로젝트 루트의 PowerShell에서 사용하는 명령이다.

```powershell
py -3.12 -m venv .venv
$runPython = '.\.venv\Scripts\python.exe'
$cfg = 'config/experiment.yaml'
& $runPython -m pip install -r requirements.txt
```

### 단계별 실행

실행은 0절의 `python -m src.run_pipeline` 하나다. 옵션 뜻과 단계 이름은 실행 가이드 3-0절에 있다.

`src/pipeline.py`(`--stage <단계>`)는 학습용 표를 만드는 하위 명령(`ingest`, `features`, `base-features`)과 초기 H1·H3 분석 단계
(`h1-test`~`h3-overlap`)를 담는다. 1단계 `dev_tables`가 앞의 세 개를 부르고, 최종 표 단계(`src.final_build`)가 같은 함수로 2000년부터
자료 끝까지의 표를 만든다. 처음 계획의 `validate`(내부 검증)와 `final-test`(최종평가)는 이 진입점에서 구현하지 않았고(`validate`는 빈 단계,
`final-test`는 막혀 있음), 그 일은 `run_pipeline`의 `validation`(16 Fold 검증)과 `final_tables`·`train`·`predict`(최종 표·학습·예측)가 한다.

수집기와 분석기는 분리한다. 수집기는 원문·출처·공개시점·수집 상태를 보존하고, 분석기는 저장된 원문·추출문·정리자료를 사용한다. 재실행 시 기존 원문을 재사용하고 실패·재수집 범위만 구분하여 중복 수집을 방지한다.

## 9. 산출물과 오류 검사

| 산출물 | 주요 내용 |
| --- | --- |
| `features.parquet` | 종목·기준월·목표월, H1·H3·Mom, 확장 특징·가용성·제외 사유 |
| `samples.parquet` | 목표값·기간 구분·공통 표본 ID·제외 사유 |
| `predictions.csv` | model, candidate, fold, stock_id, target_month, yhat, y |
| `monthly_ic.csv` | model, candidate, fold, target_month, n, ic, reason |
| `outputs/run_id/` | 환경·버전·난수·파일 및 설정 식별값·명령·검사·수정 이력 |

필수 열 누락, 키 중복, 단위 불명, 미래정보 혼입은 후속 단계를 중단한다. 개별 자료 부재는 공통 유효 표본 규칙에 따라 처리하고, 제외 종목·기간·사유를 기록한다. 오류 수정 후에는 이전 정상 산출물부터 재실행한다.

## 10. 구현 상태

2026-11-08 기준 기록이다. 현재 최종 모델·실행은 0절을 따른다.

- 구현: 입력 계약, 자기자본 공개시점 결합, 상장 적격성, 공통 패널 생성, H1 특징·점수, H1·H3 가용성 관측, H1 합성 방식 비교·가설검정.
- 모형 학습·공통 표본 통합·최종평가는 STUB/PLANNED다. H2·H4는 다른 팀원 담당이다.
- H1의 현재 산식은 원값·11개월 모멘텀·1/3 동일가중이다. 비교 실험은 기본 지수를 변경하지 않는다.

## 11. 공통 입력과 실행 기록

- 계산은 `data/`의 입력과 코드·설정을 사용한다. `outputs/`가 비어 있어도 실행할 수 있으며 노션 연결을 요구하지 않는다.
- 특징 생성에 필요한 공통 입력은 `data/interim/{panel,eligibility,asof}.parquet`다. H1 분석은 `data/processed/{h1_components,mom,h1}.parquet`도 사용한다.
- 일반·부호 제약 주성분의 계수와 점수는 기존 특징표에서 같은 산식으로 계산해 메모리에서 전달한다. 실행을 위한 계수·점수 파일을 추가하지 않는다.
- 공시 공통 입력은 `data/interim/dart_filings.parquet`(공시 접수 정보 283,398행, 2025년까지)과 `data/interim/dart_equity_facts.parquet`(공시에서 추출한 회계 관측값 345,282행)이다. 공시별 자기자본 선택·단위 판정은 `dart_extract`가 계산하며, 공개일 결합과 정정 버전은 `equity_dating`, 기준월별 사용 값은 `equity_asof`가 계산한다.
- `data/`에는 실행 로그·응답 캐시 목록·재개 상태를 준비하지 않아도 된다. 공시 공통표는 관측값, 공시 형식, 표 위치와 출처를 보존한다. 동일 금액의 반복 관측과 표 내부 구성항목 확인 정보는 기존 선택 규칙에 사용하므로 유지한다.
- 수집 도구의 새 운영 기록은 `outputs/collection/`에 쓴다. 수집 감사·재개 명령은 운영 기록을 다루는 별도 도구이며, 특징 생성·분석·가설검정의 선행 단계에 포함되지 않는다.
- `outputs/run_id/`는 명령·입력/코드 해시·건수·검사 결과와 결과 사본을 보관한다. 후속 계산에서 과거 실행 폴더를 읽지 않는다.
- 붙여넣기 보고서는 실행 시 `outputs/h1_report.md`로 생성한다. 출력 폴더와 이전 보고서는 미리 준비하지 않아도 된다.
- 데이터는 Git에서 제외된다. 팀원에게 필요한 `data/` 입력을 별도로 전달한다. 최종평가 승인 전에는 2022\~2025 봉인 자료를 사용하지 않는다.

다른 컴퓨터에서는 Python 3.12 환경에서 `requirements.txt`를 설치하고, 같은 `data/`를 프로젝트 루트에 둔 뒤 0절의 명령으로 실행한다.
학습용 표만 다시 만들려면 `python -m src.run_pipeline --steps dev_tables --execute`. 초기 H1 분석 하나만 돌리려면
`python -m src.pipeline --stage h1-mean-tests --execute`처럼 단계 이름을 준다. 각 명령은 필요한 출력 폴더를 생성한다.

`h1-mean-tests`는 공통 특징에서 고정된 10개 지수와 월별 순위 상관을 계산해 검정한다. 이전 PCA·검정 실행 폴더가 필요하지 않다. 공시 선택만 확인하려면 `python -m src.preprocessing.dart_extract`를 사용한다. 자기자본 전체를 재생성하는 명령(`equity_dating`, `equity_asof`)은 DataGuide 원본 등 해당 원천 입력도 사용하며 별도로 실행한다.

## 12. 팀 실험과 결과 공유 (2026-11-16)

모델·특징·하이퍼파라미터·학습 기간·노트북 형식은 자유다. 결과를 서로 비교할 수 있게 아래 네 가지만 지킨다.

1. **테스트 자료 금지**: 2022\~2025년 자료(`data/raw/test_2022_2025__*.csv`)는 열지 않는다. 개발 파일과 같은 폴더에 있으므로 `data/`를 폴더째 읽거나 검색·복사하지 않는다.
2. **미래 정보 금지**: 어떤 해를 예측하는 모델은 그 전 해까지의 자료로만 학습하고 하이퍼파라미터를 고른다. 다음 달 수익률은 행을 당기지(`shift`) 말고 달력 기준 다음 달로 붙인다.
3. **채점 통일**: 목표월 2006-01\~2021-12의 192개월, 매달 다음 달 수익률이 있는 전 종목(133,876행). 특징이 비어도 행을 지우지 말고 채워서(예: 0) 예측한다. 점수는 매달 예측과 실제 수익률의 Spearman 순위 상관(IC) → 192개월 평균 IC, ICIR(평균 ÷ 표준편차). 채점 행과 순서는 `model_test.validation_rows`, 월별 IC는 `model_test.monthly_ic`로 얻을 수 있다.
4. **결과 저장**: 결과 표(csv)를 `outputs/model_results/<이름>/` **바로 아래**에 둔다(`<이름>`은 영문). `outputs/`의 다른 위치나 더 깊은 폴더의 csv는 Git에 올라가지 않는다. 칸: 모델, 하이퍼파라미터, 조건(바꾼 것), 개월 수, 평균 IC, ICIR. 예측값(`predictions.parquet`)은 아래 「파이프라인에 팀원 실험 넣기」의 칸 이름 폴더에만 둔다.

공유 방법
- 코드·노트북·결과는 Git, 입력 `data/`만 Drive(내려받아 저장소 `data/`에 그대로 둔다).
- Git 충돌을 막기 위해 공용 파일(`src/`의 기존 모듈, `notebook/`의 공용 노트북, `config/experiment.yaml`, `requirements.txt`)은 관리자만 고친다. 각자는 `notebook/<이름>/`, `src/team/<이름>/`에 새 파일만 만든다.
- 예시: `notebook/model_test_experiment_example.ipynb`(복사해서 `notebook/<이름>/`에서 쓴다. 따를 필요는 없다).
- XGBoost는 GPU(Colab). Colab 결과는 내 드라이브에 저장한 뒤 내려받아 로컬 `outputs/model_results/<이름>/`에 넣고 커밋한다.
- 관리자 공용 노트북(선형·부스팅) 결과는 `outputs/model_results/<이름>/<시각>_<실험>_<모델·단계>/`에 생기고 Git에는 실행마다 `result.zip`(표·곡선, 예측값 제외)만 올라간다. 무엇을 돌렸는지는 표의 열과 폴더 이름, 코드는 Git 이력으로 본다.

### 파이프라인에 팀원 실험 넣기

칸은 `config/pipeline.yaml`의 `team` 아래 5개다: `h2`, `h4`, `mlp`, `catboost`, `ebm`. 다른 실험이면 같은 모양으로 한 줄을 더한다.
2026-12-08 현재 다섯 칸 모두 명령이 채워져 있고 결과도 저장소에 있다. 각 단계는 학습하지 않고 저장된 예측을 다시 채점해 아래 조건을 확인한다
(결과 파일이 없으면 h4·mlp·catboost·ebm은 처음부터 학습한다).

1. 코드를 `src/team/<이름>/`에 두고 `python -m src.team.<이름>.<모듈> ...` 한 줄로 실행되게 한다. 2022년 이후 자료는 읽지 않고, 모델·설정은 검증(2006\~2021) IC로만 고른다.
2. 결과를 `outputs/model_results/<칸 이름>/monthly_ic.csv`에 저장한다(예: `outputs/model_results/mlp/monthly_ic.csv`). 사람 이름 폴더가 아니라 칸 이름 폴더여야 파이프라인이 읽는다. 열은 `target_month, model, input_set, n, ic`다. 통과 조건은 다섯 가지다.
   - `model`·`input_set`에 이름이 있다(결측·빈 칸·공백만 있는 칸은 실패).
   - 모델·입력마다 2006-01\~2021-12의 192개월이 모두 있고, 같은 달·모델·입력은 한 줄씩이다.
   - `ic`는 유한한 값이고 −1\~1 안에 있다.
   - `n`(그 달 채점한 종목 수)이 공통 채점 표본(133,876행)의 그 달 종목 수와 같다. 아래 코드의 `mt.monthly_ic`가 내는 `n`을 그대로 쓰면 된다. 빈 특징이 있는 행을 지우고 채점하면 여기서 걸린다.
   - 파일이 비어 있지 않다.

   평가 표본은 공통 함수(`mt.validation_rows`)로 만들고, 자동 검사는 달별 채점 종목 수를 대조한다. 종목·목표월 키까지 맞추기 위해 예측도
   `outputs/model_results/<칸 이름>/predictions.parquet`(열 `stock_id, target_month, model, input_set, score`)로 함께 저장한다. 팀원 결과를
   합칠 때 이 키를 공통 표본과 한 번 대조하고, 그 키로 정답을 붙여 다시 채점한다.
3. `config/pipeline.yaml`에서는 자기 칸의 `commands`(명령)와 `requires`(꼭 있어야 하는 파일)만 채운다. 다른 줄은 공용이라 고치지 않는다. 명령은 `python -m` 뒤의 부분만 쓴다. 예: `mlp: {commands: ["src.team.<이름>.mlp --execute"], requires: [data/processed/base_features.parquet]}`. 비어 있거나 입력이 없으면 이유를 적고 건너뛴다.
4. `python -m src.run_pipeline --steps team_mlp,summary`로 실행할 수 있는지 보고, `--execute`를 붙여 실행한다. 형식 검사는 team_mlp 단계가 하고, 모델·입력별 평균 IC·ICIR은 summary 단계가 `outputs/final/run_summary.json`에 쓴다.

같은 입력, 같은 학습·검증 구간, 같은 채점을 쓰려면:

```python
from src.evaluation import base_model_runs as bmr, final_validation as fv, model_test as mt

config = fv.load_config()
prep = fv.prepare(fv.ROOT, config)                   # 입력 준비(약 1분). prep['data']의 x_<이름>이 입력, y가 다음 달 수익률
cols = bmr.input_sets('boosting')['base+h1+h3+h4']   # sigma는 x_sigma_span12·span36·span60 가운데 하나를 inner로 고른다
for fold in mt.plan_folds(config['MODEL_GRID']):     # 16개
    rows = mt.fold_rows(prep, fold)                  # fit(학습), inner(직전 1년), out(채점하는 해)
keys = mt.validation_rows(prep, config)              # 채점할 133,876행: stock_id, target_month, y
t = mt.monthly_ic(keys.target_month.to_numpy(), score, keys.y.to_numpy()).reset_index()   # score = keys와 같은 순서의 예측. 열: target_month, n, ic
name = {'model': 'MLP', 'input_set': 'base+h1+h3+h4'}
t.assign(**name)[['target_month', 'model', 'input_set', 'n', 'ic']].to_csv('outputs/model_results/mlp/monthly_ic.csv', index=False)
keys.assign(**name, score=score)[['stock_id', 'target_month', 'model', 'input_set', 'score']].to_parquet('outputs/model_results/mlp/predictions.parquet', index=False)
```
