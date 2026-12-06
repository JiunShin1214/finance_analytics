# MLP·CatBoost·EBM

저장 예측 검증과 학습 재현 코드다. 최신 main의 공용 전처리·검증 함수를 사용한다.

## 구성

| 경로 | 역할 |
|---|---|
| `results.py` | 예측 키·정답 검사, 공통 월별 IC·ICIR 재계산 |
| `h4_export.py` | 공용 H4 함수로 EPU(t)를 기준월 t에 연결 |
| `checks.py` | 결과 연결·H4 정렬 검사 |
| `training/mlp.py` | 수익률 목표 MLP와 공통 준비·스케일링·체크포인트 |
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

실제 학습은 `--prepare-only`를 `--execute`로 바꿔 시작한다. MLP는 `--epochs 500`, 트리는 `--rounds 500`을 지정할 수 있다. 순위 실행의 `percentile`은 순위 목표, `decile`은 Pairwise다. 상세 옵션은 각 모듈의 `--help`를 사용한다.

새 출력 폴더를 사용한다. 경로를 정리한 코드를 과거 체크포인트에 강제로 이어 붙이지 않는다. 준비 파일은 설정·입력·공용 코드 해시가 같아야 재사용한다. MLP의 내부 검증 12개월 IC가 정의되지 않는 후보는 제외하고, 모든 후보가 실패하면 중단한다. H2 전문 모델 함수는 과거 실험 재현용으로 보존했으며 파이프라인에는 H2 제외 결과를 연결한다.

Colab에서는 저장소·개발 입력·패키지·Python 커널을 먼저 준비하고 노트북의 ROOT를 지정한다. 지속 저장이 필요하면 직접 연결한 Drive 아래 새 OUTPUT 폴더를 지정한다. 기본 노트북 설정은 준비 검사이며 학습을 자동 시작하지 않는다.

### H4 입력

```powershell
python -m src.team.dan.h4_export
python -m src.team.dan.h4_export --execute --output outputs/model_results/h4/h4_epu_current_verified.parquet --audit-output outputs/model_results/h4/alignment_audit.json
```

기본 원본은 `data/raw/external_data/Korea_Overall_EPU.xlsx`, 원 MOM과 가용성은 공용 `h1_components.parquet`를 사용한다. 원본 위치는 `--source`로 바꿀 수 있다. 공용 `src.features.h4.build_h4`를 재사용하며 기존 입력은 덮어쓰지 않는다. 과거 `src/h4/`의 전월 분석 경로는 제출용 입력 생성에 사용하지 않는다. EPU 실제 공개일·빈티지까지 확인한 것은 아니다.

### 검사와 파이프라인

```powershell
python -m src.team.dan.checks
python -m unittest discover -s src/team/dan/training/tests -v
```

`config/pipeline.yaml`의 팀원 세 모델 commands·requires가 연결돼 있다. 공용 파일 전체를 교체하지 않는다. 파이프라인 팀원 단계는 저장 예측 재검증이며 새 학습을 시작하지 않는다.

개발 전용 사본에서 다음 명령으로 연결을 확인했다.

```powershell
python -m src.run_pipeline --steps team_mlp,team_catboost,team_ebm,summary --device cpu --execute
```

공용 summary는 저장된 최종 테스트 요약도 읽을 수 있다. 테스트 접근 금지 작업에서는 최종 테스트 자료·요약이 없는 개발 전용 사본에서 실행한다. H4 단독 결과·H2·앙상블 칸은 변경하지 않는다.

## 확인 결과와 제한

- 2006~2021년 192개월, 구성별 기준 키 133,876개. MLP 20개·CatBoost 10개·EBM 10개 구성에서 누락·추가·중복·비유한 점수·정답 불일치 0건.
- H4 재생성 174,952행은 기존 입력과 키·값·결측·가용성·EPU월이 일치했다. 저장 바이트 동일성과 값 일치는 구분한다.
- 학습 없는 검사 7개, 연결 검사 10개와 네 실행 경로의 입력 준비를 통과했다. 합성 학습 검사 2개는 기본적으로 건너뛰며 `DAN_RUN_FIT_TESTS=1`일 때만 실행한다.
- 전체 재학습은 하지 않았다. 최종 XGB와 모든 학습 조건이 동일하다는 인증도 아니다. MLP 0.1666의 출처는 확인하지 못했다.


## 제출 범위

이 폴더와 `notebook/dan/`, 모델별 결과 네 파일만 추가한다. 원본 데이터·과거 실험 폴더·체크포인트·로그·백업·압축 파일 전체를 Git에 추가하지 않는다. `git add .` 대신 대상을 지정한다. 이전 작업 브랜치의 공용 코드 차이를 main에 덮어쓰지 않는다.
