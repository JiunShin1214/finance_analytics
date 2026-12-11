# EPU 지수 대체 비교

기존에 확보한 Cho–Kim EPU에 2026년 상반기가 포함되지 않아 BBD를 대안으로 비교했다.
보유 파일의 범위에 관한 설명이며 기존 지수의 제공 중단을 의미하지 않는다.

## 결과

| 지수 | 평균 월별 Spearman IC | ICIR |
| --- | ---: | ---: |
| 기존 Cho–Kim | 0.117030 | 1.0405 |
| BBD | 0.116560 | 1.0315 |

BBD−기존의 IC 차이는 −0.000470이다. Newey–West 시차 4의 t=−0.448,
양측 p=0.655(자유도 191)로 유의한 차이가 아니다. 하나의 지수 교체 비교로
다중검정 보정은 적용하지 않았다. 개선 근거가 확인되지 않아 기존 지수를 유지했다.
ICIR은 월별 IC 평균/표본 표준편차이며 연율화하지 않았다.

## 비교 조건과 확인 범위

- 2026-12-08 실행. 원본 main: `c7edab3f707b19b6d7be995db7b23b4608bde662`.
- 팀 공유 개발 자료, 2006–2021년 192개월·16 Fold·133,876개 종목/목표월 키.
- 기본 특성 24+H1 3+H3 1+H4 2=30개, H2 제외.
- XGB Pairwise, 깊이 3, 학습률 0.01, 트리 500개, L2=1, 열 표본 비율 0.5,
  mean 방식 종목당 8쌍, 시드 0, 확장창. H3는 각 조건에서 같은 내부 검증 규칙으로 선택.
- EPU와 EPU×원 MOM만 교체. 두 조건의 나머지 입력·정답·채점 키가 같음을 준비 단계에서 확인.
- 기존 지수 재학습은 기준 예측과 점수 차이 0, 월별 IC 차이 0.
  16개 모형 파일과 H3 선택도 모두 일치했다. 이 확인 후 새 지수를 학습했다.
- 2022년 이후 최종 테스트 원자료는 사용하지 않았다.

`experiment.json`에는 입력 해시·설정·당시 기준 결과 대조 기록을 보존했다.
이번 저장소 반영에서는 학습을 다시 실행하지 않고 저장된 월별 IC를 재계산했다.
입력 키 검사는 당시 준비·학습 단계의 기록이며, 작은 IC 표만으로 키 대조를 재실행할 수는 없다.
처음에 팀 입력과 달랐던 비교 결과는 포함하지 않았다.

## 저장된 결과 재계산 — 학습 없음

저장소 루트에서 실행한다.

```bash
python src/team/dan/epu_comparison/stats.py outputs/model_results/epu_comparison/monthly_ic.csv
python -m unittest discover -s src/team/dan/epu_comparison -p "test_*.py"
```

표는 `outputs/model_results/epu_comparison/`의 `summary.csv`, `comparison.csv`,
월별 IC와 두 조건의 Fold별 선택 기록이다. 기존 최종 모형·공용 파이프라인 설정은 바꾸지 않는다.

## 당시 학습 절차 재실행 — 필요할 때만

`prepare.py`와 `run.py`는 실제 실행 절차의 경로를 명시적 인자로 바꾼 코드다.
Python 3.12.10, XGBoost 3.4.1(CUDA), 당시 Tesla T4를 사용했다.
준비 시 XLS 읽기에는 `xlrd`가 필요하다. 다른 장치/버전의 비트 단위 일치는 보장하지 않는다.

별도 체크아웃을 위 원본 커밋에 두고 동일 해시의 개발 자료를 제공해야 한다.
기준 예측 parquet와 기준 모형 pickle은 팀이 보유한 신뢰할 수 있는 파일을 사용한다.
공개 저장소에는 원자료·예측·모형·입력 묶음·개인 경로를 넣지 않는다.
공개 코드가 있는 경로를 `<code>`, 원본 체크아웃을 `<snapshot>`으로 표시했다.

```bash
python <code>/prepare.py --repo <snapshot> --output <private-bundle> --bbd-xls <BBD.xls> --reference-predictions <team_predictions.parquet> --reference-models <team_models.pkl>
python <code>/run.py --repo <snapshot> --bundle <private-bundle> --output <separate-run-directory>
```

준비는 빈 출력 폴더만 받으며 입력 해시·기준 예측 재현을 확인한다.
학습은 Fold별 체크포인트와 진행 상태를 쓰고 같은 설정의 완료 Fold를 재사용한다.
원본의 `prepared.pkl` 및 체크포인트는 로컬/개인 Drive에만 둔다.
경로를 인자로 바꾼 준비·학습 코드는 이번 반영에서 구문·CLI 검사를 했으며 재학습은 하지 않았다.

출처: [BBD 한국 EPU](https://www.policyuncertainty.com/korea_bbd.html),
[보고서 부록 I](https://docs.google.com/document/d/1aSWvG6Tju3N3891cClVfa_mdb7oKwbnsXdpfuOk2su0/edit).
