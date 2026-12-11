<!-- 프로젝트의 목적, 가설, 데이터 및 평가 방법을 설명한다.
폴더 구조와 개발 환경, 파이프라인 실행 방법을 안내한다. -->

# KOSPI 차월 수익률 예측

금융데이터인텔리전스 2026년 2학기 팀05 프로젝트.
기업 특성과 통화정책·경제뉴스 정보를 활용하여 KOSPI 보통주의 차월 수익률과 종목 간 상대순위를 예측한다.

## 0. 최종 모델과 실행

1\~5절은 연구 가설·자료·평가 설계, 6\~11절은 폴더·설정·환경·산출물·확인 방법, 12절은 추가 실험의 규칙과 결과 형식이다.

### 이 폴더에서 먼저 볼 것

| 찾는 것 | 위치 |
| --- | --- |
| 실행 방법 | 아래 「실행」. 자세한 내용은 실행 가이드 [FINAL_RUN_GUIDE.md](FINAL_RUN_GUIDE.md) |
| 실행 진입점 | `python -m src.run_pipeline`(`src/run_pipeline.py`). 단계 목록은 [config/pipeline.yaml](config/pipeline.yaml) |
| 환경 파일 | `requirements.txt`(Python 3.12.10, 패키지 버전 고정) |
| 자체 테스트 예측 | 맨 위 `predictions_self_test.csv`(목표월 2022-01\~2025-12). 예측할 때마다 원본이 `outputs/final/predict/<시각>/`에 남는다 |
| 2026년 상반기 예측 | 맨 위 `predictions.csv`. 2026년 자료를 넣고 `--preset predict`를 실행하면 생긴다(가이드 4절) |
| 고정 모델 | `models/final/`(제출 모델, GPU로 학습). 같은 설정을 CPU로 학습한 모델은 `models/final_cpu/` |
| 분석 데이터와 자료 목록 | `data/`, `data_manifest.csv`(파일마다 출처·수집일·관측 기간·이용 가능 시점·행 수·해시·재배포 조건·재수집 절차) |
| 실행 요약 | `outputs/final/run_summary.json`(환경, 코드·입력·모델·예측 해시, 고른 설정, 검증·테스트 IC, 누수 점검) |
| 재현·미래 정보 차단 확인 | 10절 |
| 폴더 구조 | 6절 |

| 항목 | 내용 |
| --- | --- |
| 모델 | XGBoost pairwise 순위 학습(정답 = 그 달 수익률 10분위), 깊이 3, 학습률 0.01, 트리 500, L2 1, 트리마다 입력의 50%를 무작위로 사용, 짝 8개, 시드 0 |
| 입력 | 기본 피처 24개 + H1 구성값 3개 + H3 1개 + H4 2개, 30개. H2는 검증 평균 IC를 낮춰(−0.0013) 제외 |
| 입력 변환 | 매달 순위 [−1, 1]. 시장 공통 4개·H4 두 열은 값 그대로, 빈 칸은 0 |
| 고른 방법 | 2006\~2021년 검증의 평균 월별 IC가 가장 높은 것을 단계별로 선택(입력 → 모델·학습률·트리 수 → 규제·추출 → 시드 5개 평균 → 학습 창) |
| 학습 | 목표월 2001\~2020(2001-01·02 제외). 2021년은 H3 감쇠계수를 고르는 데만 사용(제출한 GPU 모델은 span 36개월, 같은 설정을 CPU로 학습하면 12개월) |
| 예측 | 2022년 이후는 저장된 모델로 예측만 한다 |
| 검증 | 2006\~2021년 16개 해. Y년은 2001~Y−2년으로 학습하고 Y−1년으로 H3 감쇠계수를 골라 예측 |

### 실행

제출 폴더에는 `data/`·`models/`·`outputs/`가 들어 있어 받은 폴더에서 그대로 실행한다. Git 저장소에서 시작하면 이 세 폴더를 제출 폴더에서
받아 같은 위치에 둔다(가이드 2-1절). 경로는 모두 프로젝트 폴더 기준이다. 아래 명령은 터미널에서 실행한다(노트북은 XGBoost를 GPU로 학습할 때만, 8절).
2026년 자료 넣는 법, 장치별 차이, 알려진 한계는 실행 가이드 [FINAL_RUN_GUIDE.md](FINAL_RUN_GUIDE.md)에 있다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 단계 목록, 예상 시간, 실행할 수 있는지 보기(확인만)
.\.venv\Scripts\python.exe -B -X utf8 -m src.run_pipeline
# 저장된 모델로 예측: 원자료 → 최종 표 → 예측 → 자료 목록 → 실행 요약. 약 25분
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
# 단위 테스트(419개, 약 4분, 8절)
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_*.py'
```

- Linux·Colab 터미널·GPU 서버: `.\.venv\Scripts\python.exe` 대신 `.venv/bin/python`(Colab은 `python`)을 쓴다. 나머지 명령은 같다.
- 장치: `--device cuda`(기본) 또는 `cpu`. LightGBM·선형은 항상 CPU다. GPU를 쓸 수 없는 환경에서 `cuda`를 주면 학습 단계에서 멈추고 `--device cpu`를 안내한다.
  `requirements.txt`의 XGBoost 3.4.1은 CUDA 13용이라 NVIDIA 드라이버 580 이상이 필요하다. 드라이버가 낮으면 `--device cpu`를 쓴다.
  MLP를 처음부터 학습할 때도 `--device`를 따른다. Windows의 torch는 CPU 빌드라 `--device cpu`로 돌리거나 CUDA 빌드를 설치한다(가이드 2-2절).
  장치·GPU 종류·운영체제가 다르면 다시 학습한 모델이 조금 다를 수 있고, 얼마나 다른지 출력한다. 예측은 언제나 저장된 모델로 한다.
- 제출 모델(GPU)을 다시 학습하는 것은 `--preset reproduce`(기본 cuda), 모델 선정 표(CPU)를 다시 만드는 것은 `--preset selection --run <새 이름> --device cpu`다.
  저장된 선정 결과(`outputs/tuning/final`)와 다른 장치로 같은 이름의 models·inputs·tuning을 실행하면 덮어쓰기 전에 멈춘다.
- 단계는 [config/pipeline.yaml](config/pipeline.yaml)에 있다: 학습용 표 → 가설 검정 → baseline·모델 비교 → 입력 선택 → 튜닝 → 가설별 기여 →
  최종 선정 → 결측 비교 → 검증 예측 → 최종 표·학습·예측 → 분석 → 누수 점검 → 실행 요약. 단계마다 예상 시간, 필요한 입력, 2022년 이후 자료를
  쓰는지가 적혀 있다.
- 모델 선정까지의 단계는 2021년까지의 표만 쓴다. 최종 설정은 `config/experiment.yaml`의 `FINAL_MODEL`에 고정하고, `select` 단계가
  튜닝 결과와 같은지 확인한다.
- 옵션의 뜻(`--preset`·`--steps`·`--all`은 고르기, `--skip`은 빼기, `--execute`가 없으면 확인만)과 단계 이름 표는 실행 가이드 3-0절에 있다.
  `src/pipeline.py`는 1단계가 학습용 표를 만들 때 부르는 하위 명령이다.
- 필요한 입력이 없는 단계는 이유를 적고 건너뛴다. 실패하면 멈추고 로그 위치를 알려 준다. 기록은 `outputs/pipeline/<시각>/`.
- 추가 실험 결과(`outputs/model_results/h2`, `h4`, `mlp`, `catboost`, `ebm`, `epu_comparison`)는 저장소에 있고, `team_*` 단계가 저장된 예측을 다시 채점해 형식을 확인한다.
  `epu_comparison` 단계는 EPU 지수 대체 비교의 두 조건 종목별 예측으로 월별 IC를 다시 채점하고 요약·검정을 다시 계산해 같은지 확인한다.
- `data/`·`models/`와 `outputs/`의 큰 결과는 용량 때문에 Git 대신 제출 폴더에 둔다. 원자료, 공시 표 2개
  (`data/interim/dart_filings.parquet`, `dart_equity_facts.parquet`), H2·H4 학습용 표(`data/processed/h2.parquet`,
  `h4_epu_current.parquet`)는 받은 그대로 읽는 입력이다(11절). 계산은 DART 원문 대신 공시 표 2개를 읽는다.
- 최종 표는 새로 만든 과거 값이 기존 표와 다르면 기존 표를 그대로 두고 멈춘다(소수점 끝자리 차이는 건수만 적는다). 예측은 모델 파일 해시가 기록과 다르면 멈춘다.
- 결과 파일: 맨 위의 `predictions_self_test.csv`(2022-01\~2025-12), 2026년 자료가 있으면 `predictions.csv`(2026-01\~06).
  예측할 때마다 `outputs/final/predict/<시각>/`에 새 폴더가 생겨 이전 결과는 그대로 남고, 맨 위 파일은 가장 최근 예측으로 바뀐다.
  전체 요약은 `outputs/final/run_summary.json`(맨 위 파일이 예측 폴더와 같은지도 적는다).
- 2026년 제공 CSV는 지금 파일과 같은 형식이라고 보고 만들었다. 넣는 법은 가이드 4절, 예측 파일의 열은 가이드 3-1절에 있다.

## 1. 프로젝트 목적

기준월 말까지 공개된 정보로 다음 달 KOSPI 보통주의 수익률 순위를 예측한다. 시장·재무 자료로 만든 기본 피처 24개에 가설 피처(H1\~H4)를
더하고, 선형 모형, 트리 회귀, 순위 모델, MLP·CatBoost·EBM을 같은 종목·기간·16 Fold 검증에서 비교한다(5절).

평가 지표는 월별 **Spearman Rank IC**다. 가설마다 예상 방향과 검증 결과를 함께 적는다(2절).

### 연구 대상과 용어

| 항목 | 정의 |
| --- | --- |
| 연구 대상 | 제공 CSV의 1,086종목 가운데 그 달 마지막 거래일에 KOSPI 보통주로 상장된 종목(적격 종목) |
| 관측 단위 | 종목 `i` × 기준월 `t` |
| 기준월 `base_month` | 피처를 만드는 정보의 기준 월. 그 달 말까지 공개된 정보만 쓴다 |
| 목표월 `target_month` | 기준월의 다음 달력월 `t+1` |
| 목표값 `y` | 목표월의 수정 월수익률 |
| 점수 `score` | 모델이 매긴 목표월 수익률 순위 점수. 같은 달 안의 순서만 뜻이 있다 |
| PIT 결합 | 그 시점에 실제로 이용할 수 있던 정보만 연결하는 방식 |

목표값은 종목별 행 순서 대신 달력월로 연결한다. 예를 들어 2001년 1월 목표수익률에는 2000년 12월 기준 피처를 쓴다.

### 기본 피처

| 종류 | 피처 |
| --- | --- |
| 수익률·가격 | 단기 반전(t월 수익률), 장기 반전(t−35\~t−12), 52주 고점 대비 주가, 주가(로그) |
| 거래·위험 | 회전율, 거래대금(로그), 비유동성(Amihud), 고유 변동성, 최대 일수익률, 베타 |
| 재무 | ROA, E/P, 배당 기여분(추정), 수익성(영업이익 / 자기자본), 자산 증가율, GP/A, CF/P, S/P, 발생액 비율, 매출 증가율 |
| 시장 공통 | KOSPI 수익률(1개월·3개월), KOSPI 변동성(12개월), 상승 종목 비율 |

정의와 근거 문헌은 `config/experiment.yaml`의 `BASE_FEATURES`에 있다. 금융업 종목은 재무 피처 6개(자산 증가율, GP/A, CF/P, S/P, 발생액
비율, 매출 증가율)를 비운다.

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

- 시가총액과 자기자본은 양수일 때만 쓴다. 자기자본은 DataGuide 재무상태표 금액으로, 연결 지배주주지분 → 연결 자본총계 − 비지배지분 →
  연결 자본총계 → 별도 자본총계 순서로 고른다. 쓰기 시작하는 달은 그 보고서의 DART 최초 접수일로 정하고, 재무상태표 기준일 18개월 뒤에 만료한다.
- Mom은 기준월을 뺀 11개 달력월(t−11\~t−1)의 누적수익률이고, 11개월이 모두 있을 때만 계산한다.
- 세 구성값이 모두 유효한 당월 공통 종목집합에서 평균과 표본표준편차(`ddof=1`)로 각각 표준화한다.
- 종목이 2개 이상이고 표준편차가 0보다 클 때 계산한다. 표준화 집합은 피처 값이 있는 종목으로 정하고, 다음 달 수익률 관측 여부와 무관하다.
- 가설 검정은 합성 점수 H1을 쓰고, 모델에는 세 구성값(Size, B/M, Mom)을 따로 넣는다.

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
- 부채비율은 OpenDART·DataGuide로 만든 표를 쓴다. 쓰기 시작하는 날은 그 보고서의 DART 공시 접수일이고, 접수일이 없으면 결산일 6개월 뒤다(검정 행의 약 91%).
- 1단계는 부채비율이 관측된 적격 종목만 쓴다. 2단계는 Newey–West 표준오차(시차 `L = floor(4(T/100)^(2/9))`, T = 월 수)로 검정하고 네 가설을 Holm으로 보정한다.
- 결과: γ = +0.004(t 0.76, Holm p 0.45), 234개월(기준월 2002-06\~2021-11). 평균 IC α는 −0.024(t −4.05)로, 부채비율이 높은 종목은 평균적으로 다음 달 순위가 낮았다. 완화적인 달에 이 차이가 줄어드는 방향은 예상과 같고, Holm p는 0.45다.
- 모델 비교에서는 부채비율을 매달 적격 종목 안에서 1%/99% 윈저 → z로 바꾼 값과, 정책점수 × 그 값을 입력으로 넣었다. 검증 평균 IC를 낮춰(−0.0013, t −1.84) 최종 입력에서 뺐다(0절).
- 중간보고서는 기업규모(Size)를 썼고, 기업별 자금조달 부담을 더 직접 반영하는 부채비율로 바꿨다(보고서 표 3).
- 코드: `src/features/h2.py`(특징표 `data/processed/h2.parquet`), `src/evaluation/hypothesis_tests_debt.py`(검정). 확장 변수 8개와 실험 기록은 [src/h2/README_H2.md](src/h2/README_H2.md).

### H3. EWMA 총변동성

**종목별 EWMA 총변동성이 높을수록 차월 수정 월수익률의 상대순위가 낮을 것이다.**

수정 월수익률로 분산 상태를 누적하고 최근 관측 가용성을 충족한 월에 변동성을 공개한다.

```text
초기화: 최초 유효 수익률 10개의 표본분산(ddof=1)을 v(i,τ)로 설정
갱신:   v(i,t) = 0.97 × v(i,t-1) + 0.03 × R(i,t)²
결측월: v(i,t) = v(i,t-1)
원 특징: sqrt(v(i,t))
```

- 재귀식은 초기화한 10번째 관측월 `τ`의 다음 달부터 적용한다.
- 상태는 전체 이력에 걸쳐 이어 가고, 연도·Fold가 바뀌어도 그대로 유지한다.
- 최근 12개 달력월(t−11\~t) 가운데 유효 수익률이 10개 이상인 달에 값을 낸다. 그 밖의 달은 값을 비우고 상태는 이어 간다.
- 가설 검정은 λ = 0.97로 만든 `sqrt(v)`를 월별 표본표준편차(`ddof=1`)로 표준화해 쓴다. 유효 종목이 부족하거나 표준편차가 0이면 값을 비운다.
- 모델 입력은 같은 규칙에 감쇠계수만 span 12·36·60개월(λ = 1 − 2/(span+1), 약 0.846·0.946·0.967) 세 후보로 만들고,
  Fold마다 직전 1년 내부 검증 IC가 가장 높은 것을 고른다. 제출 모델은 2021년 내부 검증으로 span 36을 골랐다.

H3는 기준월 `t`의 수익률을 포함하며, 개별 종목의 총변동성을 측정한다.

### H4. 경제정책 불확실성과 모멘텀

**경제정책 불확실성이 높은 달에는 모멘텀과 차월 수정 월수익률 사이의 양의 관계가 약해질 것이다.**

```text
불확실성 N(t)   = 한국 경제정책 불확실성 지수(Cho–Kim 2023의 News-based EPU), 그 달 전 종목 공통
H4 상호작용     = N(t) × Mom(i,t)
1단계(매달)     IC(t) = Spearman[Mom(i,t), R(i,t+1)]
2단계(월 사이)  IC(t) = α + γ × Z(N(t)) + u(t),   예상 부호 γ < 0
```

- 기준월 t에는 t월 기사로 만든 지수를 쓴다. 지수 공표일 기록이 없어 t월 말 공개 여부는 미확인이다(실행 가이드 6절).
- Mom은 H1과 같은 11개 달력월 누적수익률이고, 1단계는 11개월이 모두 있는 적격 종목만 쓴다. Z(N)과 검정 방식(Newey–West, Holm)은 H2와 같다.
- 결과: γ = −0.015(t −1.67, Holm p 0.19), 251개월(기준월 2001-01\~2021-11). 평균 모멘텀 IC α는 +0.026(t 2.57). 불확실성이 높은 달에 모멘텀 효과가 약해지는 방향은 예상과 같고, Holm p는 0.19다.
- 모델 입력에는 EPU와 EPU × Mom 두 열을 값 그대로 넣는다(EPU가 월 공통이라 순위로 바꾸면 EPU × Mom이 Mom과 같아진다). 검증 평균 IC를 높여(+0.0009, t 0.95) 최종 입력에 넣었다(0절).
- 처음 명세는 직접 모은 뉴스 기사 비율이었다. 장기간 일관된 월별 자료가 있고 지수 구성 방법에 선행연구가 있는 Cho–Kim EPU를 정책 불확실성의 대리 지표로 바꿔 쓴다(보고서 표 3). 코드: `src/features/h4.py`(특징표 `data/processed/h4_epu_current.parquet`).

## 3. 데이터와 정보시점

### 데이터 구성

| 자료 | 용도 | 출처·범위 |
| --- | --- | --- |
| 제공 CSV(월간 패널) | 수정 월수익률, 월말 시가총액·주가·상장주식수, 기업명, ISIN | 수업 제공 CSV 6종, 2000\~2025년. 2026년 자료를 넣으면 기간이 자동으로 늘어난다 |
| 일별 시세(marcap) | 월말 마지막 거래일, 거래·위험 피처, 배당 기여분 | FinanceData marcap(원천 KRX) |
| KRX 상장·상장폐지 목록 | 종목×월 적격성 | KRX Data Marketplace |
| 재무제표 | H1 자기자본, 재무 피처 | DataGuide 재무상태표·손익·현금흐름 금액 |
| DART 공시 목록 | 재무 값을 쓰기 시작하는 날(최초 접수일) | OpenDART |
| 업종 | 금융업 판정 | DataGuide 시장 대표 업종(결산 연도별) |
| 코스피 지수 | 시장 공통 피처 | KOSIS 표 DT_343_2010_S0033 |
| 부채비율 | H2 부채비율 | OpenDART·DataGuide. DART 공시 접수일부터 사용, 접수일이 없으면 결산일 6개월 뒤 |
| 정책 발표문 | H2 정책점수 | 한국은행 통화정책방향 발표문, 2001\~2021년 |
| 경제정책 불확실성(EPU) | H4 불확실성 | Cho–Kim 한국 EPU(policyuncertainty.com), 월별 |
| BBD 한국 EPU | EPU 지수 대체 비교(추가 실험, 모델 입력은 Cho–Kim) | Baker–Bloom–Davis 한국 EPU(policyuncertainty.com), 월별 |

자료별 출처·수집일·이용 가능 시점·재배포 조건·재수집 절차는 `data_manifest.csv`와 실행 가이드 4절에 있다.
목록에서 빼는 것은 두 가지다. 최종 표 단계가 표를 바꾸기 전에 만드는 백업(`data/interim/_backups/`, 실행할 때마다 새로 생김)과
단위 테스트 하나만 읽는 OpenDART 회사 대응표(`data/processed/opendart/company_mapping.parquet`)다.

### 입력 형식

- 제공 CSV는 `<묶음>__<변수>.csv` 형식의 넓은 표(행 = 월, 열 = 종목)다. 변수는 수정 월수익률, 월말 시가총액, 월말 주가, 상장주식수, 기업명, ISIN 6개다.
- 종목코드는 앞의 0을 살린 6자리 문자열, DART 회사 번호는 8자리 문자열, 월은 `YYYY-MM`, 수익률은 소수, 금액은 원 단위다.
- 계산에 쓰는 표는 모두 종목 × 기준월의 긴 표(parquet)다: `panel`(수익률·시가총액·적격성), `asof`(기준월마다 쓰는 자기자본),
  `h1_components`·`mom`·`h1`, `h3`, `base_features`, `h2`, `h4_epu_current`. 학습용은 `data/interim`·`data/processed`, 최종은 `data/final`에 있다.

### 시점·결측 처리

- 기준월 t의 피처는 t월 말까지 공개된 정보로 만든다. 시장 값은 그 달 마지막 거래일 값이다.
- 재무 값은 그 보고서의 DART 최초 접수일부터 쓴다. 그 달 마지막 거래일 당일이나 그 뒤에 접수된 보고서는 다음 달부터 쓴다. 금액은
  DataGuide 값이라 나중에 고쳐진 금액이 들어 있을 수 있다(가이드 6절).
- H2 정책점수와 H4 EPU의 시점 규칙은 2절에 있다.
- 수익률 0과 결측은 원래 값 그대로 둔다. 기본 피처 표와 자기자본 표는 값이 비면 이유 열을 함께 남긴다.
- 모델 입력은 매달 순위 [−1, 1]로 바꾼 뒤 빈 칸을 0(그 달 가운데 순위)으로 채운다. 시장 공통 4개와 H4 두 열은 값 그대로 넣는다.
  학습과 IC 계산은 그 달 적격이고 다음 달 수익률이 있는 종목을 쓴다. 제출 예측은 다음 달 수익률이 있는지와 관계없이 기준월에
  적격인 종목 전체를 대상으로 한다(수익률이 아직 없는 마지막 달 포함).
  빈 칸 처리 4가지(0 채움, 빈 칸 그대로, 빈 칸 표시 열 추가, 평균 채움)는 `missing_fill` 단계에서 비교했다.
- API 키는 코드·설정 파일 대신 환경 변수에 둔다(가이드 4-5절).

## 4. 기간 분할과 검증

분할 기준은 `target_month`다.

| 구간 | 기간 | 쓰는 곳 |
| --- | --- | --- |
| 준비 | 2000년 | 모멘텀·변동성 같은 과거 값 계산. 학습·평가에서 제외 |
| 개발 | 2001\~2021년 | 학습, 16 Fold 검증, 모델·설정 선택 |
| 자체 테스트 | 2022\~2025년 | 설정과 모델을 고정한 뒤 예측·평가 |
| 제출 예측 | 2026-01\~06 | 같은 모델로 예측 |

연 단위 확장 창으로 검증한다. 학습 기간의 마지막 1년을 내부 검증으로 떼어 조정값(H3 감쇠계수, 트리 수 등)을 고르고, 고른 모델 그대로 다음 해를 예측한다.

```text
Fold 1    2001~2004 학습, 2005 내부 검증 → 2006 예측
Fold 2    2001~2005 학습, 2006 내부 검증 → 2007 예측
...
Fold 16   2001~2019 학습, 2020 내부 검증 → 2021 예측
최종 모델  2001~2020 학습, 2021 내부 검증 → 2022년 이후 예측
```

- 학습 행: 각 Fold 학습 연도의 적격 종목 가운데 다음 달 수익률이 있는 행 전부. 2001-01·02 목표월은 시장 변동성 12개월 창이 차지 않아 학습에서 뺀다.
- 채점 행: 검증 연도의 같은 조건 행. 2006\~2021년 192개월, 133,876행이다.
- 입력 변환(매달 순위)과 정답 변환(10분위·백분위·월별 표준화)은 같은 달 종목끼리만 계산한다.

## 5. 예측모형과 평가 기준

### 모형 후보

| 계열 | 모형 | 학습 정답·손실 |
| --- | --- | --- |
| 선형 | OLS, Ridge | 윈저 수익률 또는 월별 표준화 수익률, MSE·Huber 2종 |
| 트리 회귀 | XGBoost, LightGBM | 윈저 수익률 또는 월별 표준화 수익률, MSE·Huber |
| 순위 회귀 | XGBoost, LightGBM | 매달 수익률 백분위, MSE |
| 순위 학습 | XGBoost pairwise | 매달 수익률 10분위, 종목 쌍 비교 |
| 추가 비교 | MLP, CatBoost, EBM | 같은 16 Fold·같은 채점(12절) |

고르는 순서는 모델 비교(선형 → 트리 회귀 → 순위 모델) → 입력 선택(순위 모델 3개 × 입력 5개) → 학습률·트리 수 → L2·잎 크기·추출 비율 →
시드 5개 평균 → 학습 창이다. 단계마다 2006\~2021 검증의 평균 월별 IC가 가장 높은 것을 고른다. 한 모델 안의 조정값(H3 감쇠계수 × 트리 수,
H3 감쇠계수 × Ridge λ)은 내부 검증 IC가 가장 높은 조합을 고르고, 같으면 트리 수는 적은 쪽, Ridge λ는 큰 쪽, H3 span은 긴 쪽을 고른다.
단계별 결과는 `outputs/tuning/final/report.md`에 있다.

### 월별 Spearman Rank IC

예측 점수와 실제 수익률을 종목·목표월로 짝지어 달마다 순위상관을 계산한다. 동순위는 평균 순위를 쓴다.

- 짝이 3개 이상이고 점수와 수익률이 모두 두 가지 이상의 값을 가질 때 계산한다. 그 밖의 달은 IC 칸을 비우고 이유를 적는다.
- 모델 비교는 같은 달들의 IC를 동일가중 평균하고, ICIR(평균 ÷ 표준편차)과 Newey–West t, 월별 종목 수를 함께 적는다.

## 6. 프로젝트 구조

제출 폴더의 구조다.

```text
.
├── README.md                  # 이 문서
├── FINAL_RUN_GUIDE.md         # 실행 가이드: 환경, 명령, 2026년 자료 넣기, 알려진 한계
├── requirements.txt           # 패키지 버전 고정(Python 3.12.10)
├── data_manifest.csv          # 자료 목록(manifest 단계가 만듦)
├── predictions_self_test.csv  # 자체 테스트 예측(predict 단계가 outputs/final/predict/<시각>/에서 복사)
├── config/
│   ├── experiment.yaml        # 경로·기간·피처·모델 후보·최종 모델(7절)
│   ├── pipeline.yaml          # 전체 실행의 단계 목록·순서·예상 시간·필요한 입력
│   ├── data_sources.yaml      # 자료별 출처·수집일·이용 가능 시점(자료 목록이 읽음)
│   ├── h2.yaml                # H2 실험 설정
│   └── *_overrides.json       # 자기자본·DataGuide 자료를 원문과 대조해 하나씩 고친 보정 목록
├── src/
│   ├── run_pipeline.py        # 실행 진입점(0절)
│   ├── pipeline.py            # 학습용 표를 만드는 하위 명령, 초기 H1·H3 분석
│   ├── final_build.py         # 최종 표(2000년부터 자료 끝까지)
│   ├── final_predict.py       # 최종 학습, 저장된 모델로 예측
│   ├── data_manifest.py       # 자료 목록
│   ├── periods.py             # 개발·최종 기간, 제공 CSV를 읽는 범위
│   ├── data_io.py             # 제공 CSV 읽기
│   ├── contracts.py           # 표 형식
│   ├── preprocessing/         # 패널, 상장 적격성, DART 공시, DataGuide, 자기자본 시점
│   ├── features/              # 기본 피처, H1·H2·H3·H4
│   ├── models/                # 선형(OLS·Ridge·Huber), 부스팅(XGBoost·LightGBM), 공통 입력·출력
│   ├── evaluation/            # 16 Fold 검증, 모델 비교·튜닝, 가설 검정, 성과 분석·그림, 누수 점검
│   ├── h2/, h4/               # H2·H4 자료 수집, 학습용 표 만들기, 실험
│   └── team/dan/              # MLP·CatBoost·EBM 실험, EPU 지수 대체 비교(epu_comparison/)
├── tests/                     # 단위 테스트(8절)
├── notebook/
│   ├── pipeline_colab.ipynb   # XGBoost 학습 단계를 GPU로(8절)
│   ├── final_model_gpu.ipynb  # GPU 시드 10개 비교(8절)
│   └── dan/, h4/              # MLP·CatBoost·EBM, H4 실험 노트북
├── archive/h2/                # H2의 끝난 실험·정리 스크립트
├── data/
│   ├── raw/                   # 원자료: 제공 CSV, marcap, KRX 상장·폐지 목록, 코스피 지수, DataGuide, EPU 등
│   ├── interim/               # 학습용 중간 표(패널·적격성·자기자본 시점), DART 공시 표 2개
│   ├── processed/             # 학습용 피처 표(2000~2021), H2·H4 표
│   └── final/                 # 최종 표 10개(2000년부터 제공 CSV 마지막 달까지)
├── models/
│   ├── final/                 # 제출 모델(GPU로 학습)과 기록
│   └── final_cpu/             # 같은 설정을 CPU로 학습한 비교용 모델
└── outputs/
    ├── final/                 # predict/<시각>/ 예측 파일, run_summary.json
    ├── tuning/final/          # 모델 비교·입력 선택·튜닝·가설별 기여·학습 창 결과
    ├── model_results/         # jiun/ = 최종 설정의 16 Fold 검증(GPU·CPU), h2·h4·mlp·catboost·ebm·epu_comparison = 추가 실험
    ├── analysis/final/        # 결측 비교, 성과 분석, 보고서 그림, 강건성, 누수 점검
    ├── gpu_seeds/             # GPU 시드 10개 비교 결과
    └── pipeline/<시각>/       # 실행할 때마다 생기는 단계별 로그
```

- `src/models/`는 모델 코드, 루트 `models/`는 학습된 모델 파일이다.
- Git 저장소의 `notebook/`에는 모델 비교 때 쓴 실험 노트북도 있다. 제출 폴더에는 위 네 가지만 넣었다.

## 7. 실험 설정

분석 설정은 `config/experiment.yaml`, 실행 순서는 `config/pipeline.yaml`에 있다. `experiment.yaml`의 주요 키는 다음과 같다.

| 키 | 내용 |
| --- | --- |
| `PATHS`, `COLUMN_MAPPING`, `UNITS` | 파일 경로, 제공 CSV 열 대응, 단위 |
| `H1`, `H2`, `H3`, `H4`, `BASE_FEATURES` | 가설 피처와 기본 피처의 계산 조건 |
| `PERIODS`, `FOLDS` | 기간 구분(2000 준비, 2001\~2021 개발, 2022\~2025 자체 테스트), 16 Fold(검증 2006\~2021) |
| `DATA_PERIOD` | 개발 기간의 끝(2021-12), 최종 표 위치, 최종 표의 과거 값이 학습용 표와 달라도 되는 예외 목록 |
| `MODEL_GRID` | 모델 비교의 공통 규칙(학습 시작 2001년, 내부 검증 1년, 동률 규칙, 학습 행·예측 행)과 모델 후보 |
| `MODEL_SELECTION`, `TRAIN_WINDOWS` | 입력 선택·튜닝 후보, 학습 창 비교 |
| `FINAL_MODEL` | 고정한 최종 모델 설정. `select` 단계가 튜닝 결과와 같은지 확인한다 |
| `FINAL_TEST_ENABLED` | 언제나 `false`. 모델 비교·검증 코드가 시작할 때 `false`인지 확인하고 개발 기간(2021년까지) 밖의 자료를 막는다. 최종 학습·예측 단계만 정해진 범위 안에서 기간을 자료 끝까지 넓힌다 |
| `H1_*`, `H3_*` | 초기 H1·H3 분석 설정 |

그 밖의 키(`PIT`, `OLS`, `RIDGE`, `MLP`, `EVALUATION`, `SAMPLE_ID` 등)는 처음 설계 때 적은 값이다. 계산은 위 표의 키를 읽는다.
설정 파일은 코드 해시에 들어가므로(11절) 결과를 낸 그대로 둔다.

## 8. 개발 환경과 실행 방법

- Python 3.12.10. 패키지는 `requirements.txt`에 버전을 고정했다. MLP·CatBoost·EBM·H2 실험용 패키지(torch·catboost·interpret-core·statsmodels)도 함께 설치된다.
- 새 Windows PC에는 Microsoft Visual C++ 재배포 가능 패키지(x64, https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)도 설치한다. XGBoost가 이 패키지의 DLL을 쓴다(가이드 2절).
- 명령은 Windows PowerShell 기준이고 프로젝트 폴더에서 실행한다. Linux·Colab 터미널은 가이드 2-2절.
- 실행은 0절의 `python -m src.run_pipeline` 하나다. 이 명령이 `config/pipeline.yaml`의 단계를 차례로 부른다. 옵션 뜻과 단계 표는 가이드 3-0절.
- `src/pipeline.py`(`--stage <단계>`)는 1단계 `dev_tables`가 학습용 표를 만들 때 부르는 하위 명령(`ingest`, `features`, `base-features`)과
  초기 H1·H3 분석 단계(`h1-test`\~`h3-overlap`)를 담는다. 최종 표 단계(`src.final_build`)는 같은 함수로 2000년부터 자료 끝까지의 표를 만든다.

### 단위 테스트

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_*.py'
```

- `tests/`의 40개 파일, 419개. 2026-12-10 제출 폴더에서 `requirements.txt`로 새로 만든 환경으로 실행해 모두 통과했다(노트북 CPU i7-8565U로 약 4분).
  DART 공시 원문 표본이 필요한 3개는 원문을 넣지 않은 제출 폴더에서 건너뛴다.
- 대부분 작은 합성 자료로 계산 규칙을 확인한다. 시간 순서와 2022년 이후 자료 차단을 보는 테스트는 10절에 있다.

### GPU 노트북

노트북은 XGBoost 학습을 GPU로 돌릴 때 쓴다. 같은 파일이 Colab과 NVIDIA GPU가 있는 PC에서 모두 실행된다.

| 노트북 | 하는 일 | 결과 |
| --- | --- | --- |
| `notebook/pipeline_colab.ipynb` | XGBoost를 학습하는 파이프라인 단계(contribution·validation·train·predict·robustness)와 누수 점검(정답 섞기·한 달 늦추기, 학습·검증·테스트 분리)을 GPU로 돌리고, 다시 학습해 저장된 모델과 같은지 본다. 제출 모델 `models/final`을 만든 노트북이다. T4에서 약 2시간 10분 | PC는 받은 폴더의 `outputs/`·`models/`, Colab은 내 드라이브 `FDI_Final_Team05_colab/` |
| `notebook/final_model_gpu.ipynb` | 최종 설정에서 L2(0·1) × 트리마다 쓰는 입력 비율(100%·50%)을 시드 10개로 비교하고, GPU 최종 학습 결과를 CPU 모델과 비교한다 | 제출한 결과는 `outputs/gpu_seeds/`, 다시 돌리면 `outputs/gpu_seeds_rerun/` |

- PC: 가상환경에 노트북 도구를 더 설치한다. 브라우저로 열면 `.\.venv\Scripts\python.exe -m pip install jupyterlab`,
  VS Code는 `.\.venv\Scripts\python.exe -m pip install ipykernel` 뒤 노트북 커널을 `.venv`로 고른다. NVIDIA 드라이버가
  580 이상인지 확인하고(`nvidia-smi`의 CUDA Version 13 이상), 받은 폴더의 `notebook/`에서 연다. 받은 폴더에서 그대로 실행된다.
- Colab: 제출 폴더를 내 드라이브에 바로가기로 추가하고 노트북 1번 칸의 `PROJECT` 경로를 맞춘다. 런타임 유형은 T4 GPU. 결과가 내 드라이브에
  남아 세션이 끊겨도 다시 실행하면 끝난 부분부터 이어 간다. `pipeline_colab`의 결과는 받은 폴더의 `outputs/`·`models/`에 넣고 나머지 CPU 단계(분석 등)를 PC에서 돌린다.
- 두 노트북은 시작할 때 자료를 `data_manifest.csv`의 해시와, 코드를 `outputs/final/run_summary.json`의 코드 해시와 대조해 같은지 출력한다.

## 9. 산출물과 오류 검사

| 산출물 | 만드는 단계 | 내용 |
| --- | --- | --- |
| `data/interim/`, `data/processed/` | `dev_tables` | 학습용 표(2000\~2021): 패널·적격성·자기자본 시점·H1·H3·기본 피처 |
| `outputs/analysis/<실행 이름>/hypothesis.json` | `hypothesis` | 가설 4개의 월별 IC·회귀 검정. 결과가 이미 있으면 다시 계산해 같은지만 확인하고 파일은 그대로 둔다 |
| `outputs/tuning/<실행 이름>/` | `models`·`inputs`·`tuning`·`contribution` | 모델 비교, 입력 선택, 튜닝, 가설별 기여, 학습 창 비교와 요약 `report.md` |
| `outputs/model_results/jiun/<시각>_main_<실행 이름>_xgb_pairwise_basefeat/` | `validation` | 최종 설정의 16 Fold 검증 예측·모델·SHAP |
| `data/final/` | `final_tables` | 최종 표 10개(2000년부터 제공 CSV 마지막 달까지) |
| `models/final/` | `train` | 최종 모델(`.ubj`)과 기록(`.json`: 설정, 학습 기간, 입력 표·모델 해시) |
| `outputs/final/predict/<시각>/` | `predict` | `predictions_self_test.csv`, `predictions.csv`(2026-01\~06이 모두 있을 때, 일부만 있으면 `predictions_partial.csv`), `run.json`. 예측 파일은 맨 위에도 복사한다 |
| `outputs/analysis/<실행 이름>/` | `missing_fill`·`analysis`·`robustness`·`leak_checks`·`leak_truncation` | 결측 비교, 성과 분석, 보고서 그림, 강건성, 누수 점검 |
| `outputs/analysis/dividend_check/compare_93.csv` | 파이프라인 밖(2026-11-29 원문 대조) | 배당 피처 가정 대조(가이드 6절): 2022~2025 정기보고서 93건의 접수번호(`rcept_no`), 추정 주당 배당(`implied_dps_monthend`), 보고서 금액과 위치, 확인 결과(`disclosure`). `original_path`는 대조한 PC의 원문 위치이고, 원문은 접수번호로 DART에서 연다 |
| `data_manifest.csv` | `manifest` | 자료 목록 |
| `outputs/model_results/epu_comparison/` | `epu_comparison` | EPU 지수 대체 비교의 두 조건 예측, 월별 IC·요약·차이 검정, 다시 학습에 쓰는 기준 예측·모형. 다시 채점·계산해 같은지만 확인하고 파일은 그대로 둔다 |
| `outputs/final/run_summary.json` | `summary` | 실행 요약 |
| `outputs/pipeline/<시각>/` | 실행할 때마다 | 단계별 로그, 코드 해시 |

제출 폴더에 들어 있는 예측 폴더는 세 개다. `outputs/final/predict/20261202T181441`은 제출 모델(`models/final/`, GPU)로 처음 만든 예측,
`20261211T173611`은 같은 모델로 한 마지막 확인 실행(예측 파일이 같음), `20261201T114318`은 같은 설정을 CPU로 학습한 비교 모델
(`models/final_cpu/`)의 예측이다(보고서 표 D8). 실행 요약과 맨 위 예측 사본은 지금 모델·최종 표와 해시가 같은 가장 최근 폴더를 가리킨다.

예측 파일의 열은 `stock_id, base_month, target_month, score, rank_in_month`다(가이드 3-1절). 실행 중 다음 경우에는 멈추거나 알린다.

- 필요한 입력이 없는 단계는 이유를 적고 건너뛴다. 실패한 단계가 있으면 그 자리에서 멈추고 로그 위치를 알려 준다. 건너뛴 필수 단계가 있거나 실패하면 종료 코드가 1이다.
- 최종 표: 새로 만든 2000\~2021 값이 학습용 표·이전 최종 표와 다르면 기존 표를 그대로 두고 멈춘다(상대 1e-9 안의 차이는 건수만 적음).
  허용한 예외는 `DATA_PERIOD.known_history_changes`에 이유와 함께 있다.
- 2026년 자료: 첫 달, 빠진 달, 종목 목록, 코스피 지수·EPU의 마지막 달을 확인하고, 어긋나면 멈춘다(가이드 4절).
- 예측: 모델 파일 해시가 기록과 다르면 멈춘다. 저장 전에 중복, 점수가 유한한지, 적격 종목 전부, 목표월 = 기준월 + 1을 검사한다.
- 학습: `train`은 저장된 `models/final/`과 비교만 하고 파일은 그대로 둔다. 저장된 선정 결과와 다른 장치로 같은 실행 이름의 선정 단계를 돌리면 덮어쓰기 전에 멈춘다.
- 추가 실험: `team_*` 단계가 192개월, 공통 채점 표본의 달별 종목 수, IC 범위를 확인한다(12절). `epu_comparison`은 다시 채점한 월별 IC나 다시 계산한 요약·검정이 저장된 결과와 다르면 멈춘다.

## 10. 재현과 미래 정보 차단 확인

### 재현

- `--preset predict`(약 25분, CPU로 실행): 원자료에서 최종 표를 다시 만들고 저장된 모델로 예측한다. 최종 표, 두 예측 파일,
  2022\~2025 IC가 제출본과 같다. 예측은 모델을 CPU로 읽어 계산하므로 GPU 유무와 관계없이 같다.
- 고정 모델: 최종 설정은 `config/experiment.yaml`의 `FINAL_MODEL`에 있고, 모델 파일은 `models/final/`이다. `select` 단계는 튜닝에서 고른
  설정이 `FINAL_MODEL`과 같은지, `predict` 단계는 모델 파일 해시가 기록과 같은지 확인한다.
- 난수: 학습은 시드 0으로 종목 쌍과 트리마다 쓰는 입력을 뽑는다. 같은 장치에서 다시 학습하면 모델 파일까지 같다. 장치·GPU 종류·운영체제가
  다르면 모델이 조금 다르게 나오고, `train`이 그 차이(점수 순위 상관, 상위 10% 겹침)를 출력한다. GPU와 CPU 사이의 차이는 가이드 3-2절에 있다.
- 다시 학습: `--preset reproduce`(최종 모델), `--preset selection --run <새 이름> --device cpu`(모델 선정 전체, 약 14시간).

### 미래 정보 차단: 설계

- 피처는 기준월 t 말까지 공개된 정보로 만들고, 목표값은 달력월 t+1의 수익률을 붙인다. 재무 값은 그 보고서의 DART 최초 접수일부터 쓴다.
- 16 Fold의 Y년 검증은 2001\~Y−2년으로 학습하고 Y−1년으로 H3 감쇠계수를 고른다. 최종 모델은 2001\~2020년으로 학습하고 2021년으로 감쇠계수를 고른다.
- 모델 선정(1\~9단계)은 2021년까지의 표만 쓴다. `pipeline.yaml`의 `uses_test`에 단계마다 2022년 이후 자료를 쓰는지 적혀 있고,
  검증 단계까지 `uses_test`가 하나라도 켜져 있으면 `run_pipeline`이 시작 전에 멈춘다. 개발 기간의 읽기 함수는 2022년 이후 CSV를 여는 요청을
  파일을 열기 전에 막는다.

### 미래 정보 차단: 테스트와 점검 단계

| 확인 | 방법 | 결과 |
| --- | --- | --- |
| 2022년 이후 자료 차단 | 단위 테스트 `test_period_guard`, `test_periods` | 테스트 통과 |
| Fold 경계·시간 순서 | 단위 테스트 `test_expanding_window`, `test_final_predict` | 테스트 통과 |
| 재무의 시작일 | `leak_checks`(annual): 기준월마다 실제로 쓴 사업보고서의 결산월·접수일이 그 기준월 말 이전인지 결과 표로 검사 | `outputs/analysis/final/annual_check.json` |
| 학습·검증·테스트 분리 | `leak_checks`(procedure): Fold 경계, 정답을 바꿔도 입력 열이 같은지, 검증 연도 뒤 정답을 바꿔도 그 Fold 예측이 같은지, 2022년 이후 정답을 바꿔도 최종 모델이 같은지 | `procedure_check.json` |
| 정답과 입력의 시점 | `leak_checks`(labels): 입력을 모두 한 달 전 값으로 바꿔 다시 학습한 IC(미래 정보가 섞였다면 크게 무너짐), 같은 달 안에서 정답을 종목끼리 섞어 학습한 IC(0 근처가 정상) | `leak_check.json` |
| 이후 자료 차단 | `leak_truncation`: 기준월 뒤의 자료를 지운 복사본으로 최종 표를 다시 만들어 그 기준월까지의 값이 같은지(2019-06, 2023-06, 2024-09) | `truncation.json` |

시점을 확인할 수 없는 부분(DataGuide가 나중에 고친 과거 금액, EPU 지수 공표일, 배당 피처의 가정)은 가이드 6절에 있다.

## 11. 입력과 실행 기록

- 계산 입력은 `data/`의 파일과 `config/`다. 앞 단계 결과를 읽는 단계(튜닝 → 선정, 검증·예측 → 분석·강건성·누수 점검)는
  `config/pipeline.yaml` 맨 위에 적힌 폴더를 읽는다. 분석 단계는 지금 모델·최종 표와 해시가 같은 예측 폴더만 쓴다.
- 파이프라인이 원자료에서 다시 만드는 것: 학습용 표(`dev_tables`), 최종 표(`final_tables`), 자료 목록(`manifest`).
- 파이프라인 밖에서 만들어 받은 그대로 읽는 표:
  - `data/interim/dart_filings.parquet`: DART 공시 목록. OpenDART 목록 수집(`src.preprocessing.dart_collect list`) 뒤
    `src.preprocessing.dart_filings`로 덧붙인다(가이드 4-5절).
  - `data/interim/dart_equity_facts.parquet`: 공시 원문에서 뽑은 자기자본 관측값(`src.preprocessing.dart_extract`). 어느 보고서의 값인지와
    2010년 이전 연결 재무제표 유무를 확인할 때 쓴다.
  - `data/processed/h2.parquet`, `h4_epu_current.parquet`: H2·H4 학습용 표(만든 코드는 `src/h2`, `src/h4`). H4는 최종 표 단계가
    코드로 새로 계산한 값의 2021년까지가 이 표와 같은지 확인하고, 다르면 멈춘다.
  - `src/h2/README_H2.md`, `src/h4/README.md`는 두 표를 처음 만들 때의 기록이다. 그 문서의 명령에는 예전 경로
    (`data/processed/final/debt_hybrid/`, `data/raw/Korea_Overall_EPU.xlsx`, `h4_epu.parquet`)가 남아 있고, H2 표를 다시 만들 때
    대조하는 예전 표(`data/processed/archive/h2_8features.parquet`)는 제출 폴더에 없다. 그래서 H2 표는 받은 그대로 쓰고,
    H4는 최종 표 단계가 `data/raw/external_data/Korea_Overall_EPU.xlsx`로 다시 계산해 확인한다.
  - H4 노트북 2개(`notebook/h4/`)가 부르는 `src/h4` 분석 코드는 지금 경로의 EPU 원자료를 읽어 제출 폴더에서 그대로 돈다.
    `src/h4/preprocessing/export.py`와 `src/h4/evaluation/ridge.py`는 처음 만든 표(`h4_epu.parquet`, 기준월 t에 EPU(t−1))용 코드로,
    지금 H4 표(`h4_epu_current.parquet`, EPU(t))와 정의가 달라 그대로 두었다. `notebook/h4/docs/`의 경로도 처음 만들 때 기록이다.
- 실행 기록: `outputs/pipeline/<시각>/`(단계별 로그, 코드 해시), `outputs/final/run_summary.json`. 코드 해시는 `src/`의 `.py` 파일과
  `config/`의 `.yaml`·`.json` 파일 내용으로 계산한다(줄바꿈 차이는 무시). 제출 폴더에서 실행한 코드 해시가 `run_summary.json`과 같으면 같은 코드다.
- 일부만 다시 만들기: 학습용 표는 `python -m src.run_pipeline --steps dev_tables --execute`, 초기 H1 분석 하나는
  `python -m src.pipeline --stage h1-mean-tests --execute`처럼 단계 이름을 준다. 각 명령은 필요한 출력 폴더를 만든다.

## 12. 추가 실험과 결과 형식

H2·H4, MLP·CatBoost·EBM, EPU 지수 대체 비교 실험은 최종 모델과 같은 기준으로 채점한다. 모델·피처·하이퍼파라미터·학습 기간은 실험마다 정하고, 아래 네 가지를 함께 지킨다.

1. **기간**: 모델과 설정은 2021년까지의 자료로 고른다. 2022\~2025년 파일(`data/raw/test_2022_2025__*.csv`)은 개발 파일과 같은 폴더에 있으므로 `data/`를 폴더째 읽거나 검색·복사할 때 이 파일을 빼고 다룬다.
2. **시간 순서**: 어떤 해를 예측하는 모델은 그 전 해까지의 자료로 학습하고 하이퍼파라미터를 고른다. 다음 달 수익률은 행을 당기는 `shift` 대신 달력 기준 다음 달로 붙인다.
3. **채점**: 목표월 2006-01\~2021-12의 192개월, 매달 다음 달 수익률이 있는 전 종목(133,876행). 피처가 빈 행도 채워서(예: 0) 예측한다. 점수는 매달 예측과 실제 수익률의 Spearman 순위 상관(IC) → 192개월 평균 IC, ICIR(평균 ÷ 표준편차). 채점 행과 순서는 `model_test.validation_rows`, 월별 IC는 `model_test.monthly_ic`로 얻는다.
4. **결과 저장**: 결과 표(csv)는 `outputs/model_results/<실험 이름>/` 바로 아래에 둔다(이름은 영문, 그 폴더의 csv만 Git에 올라간다). 칸: 모델, 하이퍼파라미터, 조건(바꾼 것), 개월 수, 평균 IC, ICIR. 예측값(`predictions.parquet`)은 아래 칸 이름 폴더에 둔다.

선형·부스팅 실행 결과는 `outputs/model_results/jiun/<시각>_<실험>_<모델·단계>/`에 생기고, Git에는 실행마다 `result.zip`(표·곡선)만 올라간다.

### 파이프라인에 추가 실험 넣기

칸은 `config/pipeline.yaml`의 `team` 아래 5개다: `h2`, `h4`, `mlp`, `catboost`, `ebm`. 다른 실험은 같은 모양으로 한 줄을 더한다.
EPU 지수 대체 비교는 결과 표가 모델·입력 대신 기존·새 지수 열로 되어 있어 `team` 칸 대신 별도 단계 `epu_comparison`으로 넣었다.
이 단계는 저장된 두 조건의 예측으로 월별 IC를 다시 채점하고 평균·검정을 다시 계산한다. 처음부터 다시 학습하는 데 쓰는 BBD 원본 엑셀과 기준 예측·모형도 제출 폴더에 있다(명령은 가이드 3-0절).
다섯 칸 모두 명령과 결과가 들어 있다. 각 단계는 저장된 예측을 다시 채점해 아래 조건을 확인한다(결과 폴더가 없거나 비어 있으면 h4·mlp·catboost·ebm은 처음부터 학습하고, 일부 파일만 있으면 멈춘다. h2는 결과 파일이 빠지면 건너뛴다. 가이드 3-0절).

1. 코드를 `src/team/<폴더>/`에 두고 `python -m src.team.<폴더>.<모듈> ...` 한 줄로 실행되게 한다. 학습과 선택에는 2021년까지의 자료만 쓰고, 모델·설정은 검증(2006\~2021) IC로 고른다.
2. 결과를 `outputs/model_results/<칸 이름>/monthly_ic.csv`에 저장한다(예: `outputs/model_results/mlp/monthly_ic.csv`). 파이프라인은 칸 이름 폴더를 읽는다. 열은 `target_month, model, input_set, n, ic`다. 통과 조건은 다섯 가지다.
   - `model`·`input_set`에 이름이 있다(결측·빈 칸·공백만 있는 칸은 실패).
   - 모델·입력마다 2006-01\~2021-12의 192개월이 모두 있고, 같은 달·모델·입력은 한 줄씩이다.
   - `ic`는 유한한 값이고 −1\~1 안에 있다.
   - `n`(그 달 채점한 종목 수)이 공통 채점 표본(133,876행)의 그 달 종목 수와 같다. 아래 코드의 `mt.monthly_ic`가 내는 `n`을 그대로 쓴다. 빈 피처가 있는 행을 지우고 채점하면 여기서 걸린다.
   - 파일에 행이 있다.

   평가 표본은 공통 함수(`mt.validation_rows`)로 만들고, 자동 검사는 달별 채점 종목 수를 대조한다. 종목·목표월 키까지 맞추기 위해 예측도
   `outputs/model_results/<칸 이름>/predictions.parquet`(열 `stock_id, target_month, model, input_set, score`)로 함께 저장한다. 결과를
   합칠 때 이 키를 공통 표본과 한 번 대조하고, 그 키로 정답을 붙여 다시 채점한다.
3. `config/pipeline.yaml`의 칸에는 `commands`(명령)와 `requires`(꼭 있어야 하는 파일)를 적는다. 명령은 `python -m` 뒤의 부분만 쓴다. 예: `mlp: {commands: ["src.team.<폴더>.mlp --execute"], requires: [data/processed/base_features.parquet]}`. 비어 있거나 입력이 없으면 이유를 적고 건너뛴다.
4. `python -m src.run_pipeline --steps team_mlp,summary`로 실행할 수 있는지 보고, `--execute`를 붙여 실행한다. 형식 검사는 team_mlp 단계가 하고, 모델·입력별 평균 IC·ICIR은 summary 단계가 `outputs/final/run_summary.json`에 쓴다.

같은 입력·학습·검증 구간·채점을 쓰는 코드:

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
