# MLP·CatBoost·EBM

저장 예측 검증과 학습 재현 코드다. 최신 main의 공용 전처리·검증 함수를 사용한다.

## 구성

| 경로 | 역할 |
|---|---|
| `pipeline.py` | 저장 예측 검증 또는 개발 데이터 학습 진입점 |
| `results.py` | 예측 키·정답 검사, 공통 월별 IC·ICIR 재계산 |
| `h4_export.py` | 공용 H4 함수로 EPU(t)를 기준월 t에 연결 |
| `h4_standalone.py` | H4 두 입력만 쓰는 OLS·Ridge·LightGBM 및 저장 예측 검증 |
| `checks.py` | 결과 연결·H4 정렬 검사 |
| `comparison.py` | 표 7의 13개 비교와 Holm 보정 재계산 |
| `training/mlp.py` | 수익률 목표 MLP의 후보 선택·연도별 실행 |
| `training/common.py` | 공통 전처리·채점·Fold 행·체크포인트·코드 해시 |
| `training/neural.py`, `tree_backend.py` | PyTorch·CatBoost·EBM 학습 본체 |
| `training/experts.py` | 과거 H2 전문 모델의 공통 처리 |
| `training/reporting.py` | 예측·학습 곡선·요약·비교 결과 저장 |
| `training/types.py` | 배열·설정·학습기 인터페이스 타입 |
| `training/ranking.py`, `ranknet.py` | 순위 목표 MLP·Pairwise |
| `training/trees.py` | CatBoost·EBM |
| `training/tests/` | 전처리·순위·쌍 추출·학습 반복 검사 |
| `notebook/dan/development_experiments.ipynb` | 공통 실행 노트북 |

## 실행

저장소 루트에서 실행한다. 공용 main 의존성에 더해 MLP 학습에는 PyTorch, 트리 학습에는 CatBoost·Interpret가 필요하다. 자동 설치하지 않는다. 데이터는 기존 팀 공유 경로로 준비하며 2022~2025 최종 테스트 원자료를 사용하지 않는다.

### 저장 결과 확인

```powershell
python -m src.team.dan.results --model mlp
python -m src.team.dan.results --model catboost
python -m src.team.dan.results --model ebm
```

`--execute`를 추가하면 검증한 결과를 저장한다. 기존 결과가 다르면 덮어쓰지 않고 중단한다. 원본은 `--source <파일>`로 지정한다. MLP 목표값 파일을 합칠 때는 여러 파일을 지정할 수 있다.

출력은 `outputs/model_results/<모델>/`의 `predictions.parquet`, `monthly_ic.csv`, `summary.csv`, `audit.json`이다. H2 포함 구성은 내보내지 않는다. 모델·목표값·입력 구성 안에서 키의 유일성을 검사한다.

### 학습 준비와 재현

```powershell
python -m src.team.dan.training.mlp --output outputs/model_results/mlp/reproduce_new --prepare-only
python -m src.team.dan.training.ranking --output outputs/model_results/mlp/ranking_new --prepared-cache outputs/model_results/mlp/reproduce_new/prepared.pkl --prepare-only
python -m src.team.dan.training.trees --model catboost --output outputs/model_results/catboost/reproduce_new --prepare-only
python -m src.team.dan.training.trees --model ebm --output outputs/model_results/ebm/reproduce_new --prepare-only
```

실제 학습은 `--prepare-only`를 `--execute`로 바꿔 시작한다. MLP의 기본값은 `--epochs 100`, 트리는 `--rounds 500`이다. 과거 500회 탐색은 `--epochs 500`으로 별도 재현한다. 순위 실행의 `percentile`은 순위 목표, `decile`은 Pairwise다. 상세 옵션은 각 모듈의 `--help`를 사용한다.

새 출력 폴더를 사용한다. 경로를 정리한 코드를 과거 체크포인트에 강제로 이어 붙이지 않는다. 준비 파일은 설정·입력·공용 코드 해시가 같아야 재사용한다. MLP의 내부 검증 12개월 IC가 정의되지 않는 후보는 제외하고, 모든 후보가 실패하면 중단한다. H2 전문 모델 함수는 과거 실험 재현용으로 보존했으며 파이프라인에는 H2 제외 결과를 연결한다.

Colab에서는 저장소·개발 입력·패키지·Python 커널을 먼저 준비하고 노트북의 ROOT를 지정한다. 지속 저장이 필요하면 직접 연결한 Drive 아래 새 OUTPUT 폴더를 지정한다. 기본 노트북 설정은 준비 검사이며 학습을 자동 시작하지 않는다.

### H4 입력

```powershell
python -m src.team.dan.h4_export
python -m src.team.dan.h4_export --execute --output outputs/model_results/h4/h4_epu_current_verified.parquet --audit-output outputs/model_results/h4/alignment_audit.json
```

기본 원본은 `data/raw/external_data/Korea_Overall_EPU.xlsx`, 원 MOM과 가용성은 공용 `h1_components.parquet`를 사용한다. 원본 위치는 `--source`로 바꿀 수 있다. 공용 `src.features.h4.build_h4`를 재사용하며 기존 입력은 덮어쓰지 않는다. `src.h4.features.epu.load_epu_index`의 엑셀 로더만 재사용한다. 과거 전월 정렬 분석 함수는 제출용 입력 생성에 사용하지 않는다. EPU 실제 공개일·빈티지까지 확인한 것은 아니다.

### H4 단독 실험

`python -m src.team.dan.h4_standalone --fit --execute`로 새 결과가 없는 폴더에서 학습한다. 기본 출력은 `outputs/model_results/h4/`다. 재학습은 `--output`으로 새 폴더를 지정해야 하며 기존 결과를 덮어쓰지 않는다. `team_h4`는 저장 예측이 있으면 검증하고, 없으면 단독 실험을 학습한다.

입력은 기준월 EPU(t)와 EPU(t)×원 MOM 두 개뿐이다. 목표값은 월별 Z-score 수익률이고, 2006~2021년 16 Fold·192개월·공통 키 133,876개를 사용한다. 공용 입력의 결측 0 채움 뒤 Fold 학습 행의 평균·표준편차로 표준화한다. OLS는 고정 설정, Ridge는 팀의 λ 6개를 직전 1년 IC로 선택하며 alpha=λ×학습 행 수다. LightGBM은 팀 시작 설정인 깊이 3·학습률 0.01·트리 500개로 고정한다. 세 모델 모두 공용 Fold의 학습 행만 사용하고 내부 검증 연도로 재학습하지 않는다. H3·기본 특성·MOM 단독 항은 입력하지 않는다. H4만 사용한 예측력이며, 전체 모델에서 H4를 추가한 효과나 가설 방향의 검정과는 별개다.

### 검사와 파이프라인

```powershell
python -m src.team.dan.comparison
python -m unittest discover -s src/team/dan/training/tests -v
```

`config/pipeline.yaml`의 H4·MLP·CatBoost·EBM commands·requires가 연결돼 있다. 공용 파일 전체를 교체하지 않는다. 파이프라인 팀원 단계는 표준 예측 파일이 있으면 재검증하고, 없으면 data/와 코드 설정에서 학습한 뒤 표준 결과를 생성한다. 과거 실행 폴더나 Notion 연결은 필요하지 않다. 빈 outputs에서는 전체 재학습으로 오래 걸리며 필요한 학습 패키지를 먼저 검사한다. 직접 실행할 때 MLP는 기본 CPU이고 --device cuda로 GPU를 지정할 수 있다. 공용 파이프라인에서는 상위 명령의 --device를 따른다. H2 전문 모델은 새 파이프라인 학습에서 제외한다. 작업 파일은 모델별 rebuild/에 생성한다.

개발 전용 사본에서 다음 명령으로 연결을 확인했다.

```powershell
python -m src.run_pipeline --steps team_h4,team_mlp,team_catboost,team_ebm,summary --device cpu --execute
```

공용 summary는 저장된 최종 테스트 요약도 읽을 수 있다. 테스트 접근 금지 작업에서는 최종 테스트 자료·요약이 없는 개발 전용 사본에서 실행한다. H2·앙상블 칸은 변경하지 않는다.

## 확인 결과와 제한

- 제출 MLP는 최종 입력 30개·H2 제외·100회·네 목표값이다. 2006~2021년 192개월, 구성별 133,876개 키에서 누락·추가·중복·비유한 점수·정답 불일치 0건이다. CatBoost·EBM은 기존 500회 탐색의 각 10개 구성을 유지한다.
- MLP 100·200·500회는 과거 학습 중 내부 검증을 비교했다. 100회 외부 검증은 네 목표값 모두 완료했으며, 200회 외부 검증은 실행하지 않았다. 500회 입력별 결과와 100회 최종 입력 결과를 섞어 입력 추가 효과를 계산하지 않는다.
- `outputs/model_results/mlp/model_comparison.csv`는 보고서 표 7의 시작 설정 CPU XGB(평균 IC 0.11606420035587141) 대비 13개 비교다. 기존 7개는 팀 models.json의 원 검정값을 재사용했고 추가 6개는 192개월 월별 IC로 계산했다. Newey–West 시차 4·양측 t분포(자유도 191)·Holm 13개 보정이다.
- `outputs/model_results/ebm/term_importance.csv`는 윈저 목표·H2 제외·최종 입력의 EBM 자체 항 분해다. 전체 기여와 월평균을 뺀 종목 구분 기여를 수익률 %p로 표시한다. 학습된 상호작용은 없는 Fold의 월을 0으로 계산했다. IC 개선량·인과효과·SHAP 비중이 아니다.
- H4 단독 결과는 공유 H4 표(`data/processed/h4_epu_current.parquet`, 174,710행 = 기준월 2000-12~2021-11의 적격 종목×월)로 다시 학습했다(2026-12-07, `audit.json`의 `h4_sha256`이 이 표의 지문). 이전에 쓰던 174,952행 표로 만든 결과와 예측 점수 401,628행·월별 IC·요약·Fold 표·검정 표가 같았다(차이 0). 저장 바이트 동일성과 값 일치는 구분한다.
- H4 단독 세 모델도 구성별 공통 키 133,876개와 일치했다. OLS·Ridge는 평균 IC 0.008268·ICIR 0.065411, LightGBM은 IC 0.034843·ICIR 0.367606이다. 별도의 Spearman 계산으로 576개 월별 IC를 확인했다. OLS·Ridge의 예측 점수는 다르지만 월별 순위가 거의 같아 표시된 성능이 같다.
- H4 단독 평균 IC=0의 Newey–West 양측 검정(시차 4, 자유도 191)을 세 모델끼리 Holm 보정하면 OLS·Ridge p=0.881837, LightGBM p=0.0000244054다(`mean_ic_tests.csv`). 입력의 EPU×MOM 자체에 모멘텀이 포함돼 있으므로, 이 검정은 EPU의 추가 예측력이나 H4 방향 가설의 입증이 아니다.
- 통합 검사 43개 중 42개를 통과했다. CatBoost·EBM 합성 학습 및 직렬화 검사를 포함한다. 로컬 PyTorch 부재로 Pairwise 합성 학습 검사 1개는 건너뛰었다. 합성 학습은 `DAN_RUN_FIT_TESTS=1`일 때 실행한다. 빈 outputs의 실행 계획·분기·실패 시 중단은 검사했으나, 빈 outputs에서 모든 모델을 끝까지 새로 학습하는 검사는 수행하지 않았다.
- 기존 탐색 전체를 재학습한 것은 아니다. MLP 최종 입력의 100회 외부 검증만 재학습했다. MLP 0.1666은 확인된 제출 결과에 포함하지 않는다.


## 제출 범위

이 폴더와 `notebook/dan/`, 모델별 표준 결과 네 파일 및 비교 검정·기여도 CSV만 추가한다. 원본 데이터·과거 실험 폴더·체크포인트·로그·백업·압축 파일 전체를 Git에 추가하지 않는다. `git add .` 대신 대상을 지정한다. 이전 작업 브랜치의 공용 코드 차이를 main에 덮어쓰지 않는다.

빈 outputs 실행 계획 확인: `python -m src.team.dan.pipeline --model mlp` (학습하지 않음). 실제 실행은 `--execute`를 붙인다. MLP는 최종 입력 30개에 네 목표값 100회, CatBoost와 EBM은 다섯 입력 구성과 두 목표값 500회다. 기존 결과가 있으면 새 학습을 시작하지 않는다. 새 학습은 현재 데이터와 코드 기준이며 과거 환경과 점수가 완전히 같다는 뜻은 아니다.

전체 검사는 `python -m unittest discover -s src/team/dan/training/tests -v` 한 명령으로 연결 및 학습 검사를 찾는다. 합성 학습은 `DAN_RUN_FIT_TESTS=1`로 활성화하며 PyTorch, CatBoost, Interpret가 필요하다.

실행 시작 시 칸 폴더의 predictions.parquet, monthly_ic.csv, summary.csv, audit.json을 함께 검사한다. 최종 파일이 일부만 있으면 패키지 검사·입력 준비·학습 전에 중단하며 누락 파일을 표시한다. 기존 파일은 변경하지 않는다. rebuild/ 작업 폴더만 있는 경우에는 체크포인트 이어하기를 허용한다.

학습 실행 파일은 모델별 후보 선택과 실행 순서를 담당하고, 공통 처리는 별도 모듈로 나눈다. 이전 mlp 모듈의 공개 함수 import는 호환성을 위해 유지한다. 준비 파일과 재개 기록은 분리된 학습 모듈들의 해시도 검사하며 코드가 바뀌면 기존 작업 폴더에 이어 붙이지 않는다. 구조 변경 전후의 작은 고정 표본에서 학습 입력·옵션, 예측, CSV 및 manifest, 체크포인트 재사용이 일치하는지 대조했다. 이는 전체 데이터 재학습 검사가 아니다.

제출 결과 구성은 MLP 네 목표값×최종 입력 1개, CatBoost·EBM은 각각 두 목표값×입력 5개로 검사한다. 하나라도 빠지거나 알 수 없는 구성이 추가되면 개별 행 채점과 저장 전에 중단한다.

검증 실행 기록의 operation은 train_then_verify(새 학습), resume_then_verify(학습 경로 실행·기존 체크포인트 재사용), verify_saved_predictions(저장 예측 재검증)으로 나눈다. retrained는 이번 실행의 실제 새 학습 여부다. MLP·CatBoost·EBM은 새 학습 체크포인트 생성으로, H4는 --fit 실행 여부로 판별한다. training_run에는 이번 실행, training_origin에는 최초로 확인한 학습 기록을 보존한다. 학습 manifest·선택적으로 존재하는 plan의 해시와 내용을 복사하므로 재검증 후에도 설정과 입력·코드 해시를 확인할 수 있다. 원래 학습 기록이 없는 과거 예측의 출처는 unrecorded로 남긴다. 재검증은 기존 audit.json과 예측·월별 IC·요약 파일을 바꾸지 않는다. 이번 실행 기록만 같은 폴더의 audit_last_run.json에 원자적으로 저장한다. 이 파일은 기존 outputs Git 제외 규칙에 따라 커밋하지 않는다. 공용 제외 규칙은 변경하지 않는다. 기존 메타데이터는 실행 기록에도 보존하며, 경로는 저장소 상대경로나 <local>/파일명으로 기록한다. 동일한 파이프라인 명령을 그대로 사용한다.
