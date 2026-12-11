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
이번 보완에서는 최종 실행의 old/new 종목별 예측을 다시 받아 키·정답과 384개 월별 IC를 대조했다.
전체 32개 Fold 학습을 다시 수행한 것은 아니다. 준비와 저장 모형 예측 재현은 학습 없이 별도로 확인한다.
처음에 팀 입력과 달랐던 비교 결과는 포함하지 않았다.

## 저장된 결과 재계산 — 학습 없음

저장소 루트에서 실행한다.

```bash
python src/team/dan/epu_comparison/stats.py outputs/model_results/epu_comparison/monthly_ic.csv
python -m unittest discover -s src/team/dan/epu_comparison -p "test_*.py"
```

표는 `outputs/model_results/epu_comparison/`의 `summary.csv`, `comparison.csv`,
월별 IC와 두 조건의 Fold별 선택 기록이다. 기존 최종 모형·공용 파이프라인 설정은 바꾸지 않는다.

## 제출 폴더에서 다시 실행

BBD 수집일은 **2026-12-07**, 실험 실행일은 2026-12-08이다.
[출처 페이지](https://www.policyuncertainty.com/korea_bbd.html)와
[원본 다운로드 주소](https://www.policyuncertainty.com/media/Korea_Policy_Uncertainty_Data.xls)를
`experiment.json`, `config/data_sources.yaml`, `data_manifest.csv`에 기록했다.
`xlrd==2.0.2`는 당시 XLS 읽기에 사용한 별도 패키지 폴더의 버전으로 확인했으며 requirements에 고정했다.
사이트의 최신 파일은 갱신될 수 있으므로 재현에는 해시가 같은 12-07 원본을 사용한다.

추가 전달 묶음을 제출 폴더 루트에 풀면 다음 파일이 배치된다. 원자료·모형은 Git에 포함하지 않는다.

| 위치 | 내용 |
| --- | --- |
| `data/raw/external_data/new_epu_original.xls` | SHA256 `5bdeb815…`인 BBD 원본, 1990-01~2026-07 439개월 |
| `outputs/model_results/epu_comparison/old_predictions.parquet` | 최종 비교 실행의 기존 지수 예측 133,876행 |
| `outputs/model_results/epu_comparison/new_predictions.parquet` | 같은 실행의 BBD 예측 133,876행 |
| `outputs/model_results/epu_comparison/reference_predictions.parquet` | 준비에 실제 사용한 팀 원본 기준 예측(입력 조합 5개) |
| `outputs/model_results/epu_comparison/reference_models.pkl` | 준비에 실제 사용한 팀 원본 기준 모형; 최종 입력의 16개만 선택해 사용 |

기준 파일은 당시 내려받아 사용한 원본을 그대로 전달하며 두 SHA256을 `experiment.json`에 적었다.
2026-12-11에 기존 팀 공유 Drive의
`outputs/model_results/jiun/20261202T044149_main_final_xgb_pairwise_basefeat/`에서
`validation_predictions.parquet`와 `models.pkl`을 직접 내려받아 비교했다.
두 파일 모두 실제 사용한 기준 원본과 SHA256이 완전히 같았다. 따라서 이 jiun 폴더의 두 파일이 맞다.
이미 제출 폴더에 있으면 같은 파일을 중복해서 둘 필요 없이 준비 명령의
`--reference-predictions`와 `--reference-models`에 해당 경로를 지정하면 된다.
`reference_*` 파일은 같은 원본의 별칭 사본이다. pickle은 이 신뢰된 팀 원본만 읽는다.

저장소 루트에서 실행한다. Git 이력이 없는 제출 ZIP에서도 실행할 수 있다.
예전 커밋을 별도 체크아웃할 필요는 없다. 입력 해시와 고정 모델 설정을 먼저 검사하고,
현재 코드·설정 해시를 준비 기록에 남겨 학습 직전에 다시 대조한다.

```bash
python -m src.team.dan.epu_comparison.prepare --output outputs/epu_bundle
python src/team/dan/epu_comparison/run.py --bundle outputs/epu_bundle --output outputs/epu_rerun
python -m src.team.dan.epu_comparison.stats outputs/epu_rerun/monthly_ic.csv --output outputs/epu_rerun
```

첫 명령은 학습 없이 입력 준비·기준 모형 예측 재현을 확인한다.
두 번째가 GPU 학습이다. Python 3.12.10·XGBoost 3.4.1(CUDA)을 사용하며 당시 장치는 Tesla T4였다.
다른 장치의 비트 단위 일치는 보장하지 않는다. 기존 지수 16 Fold가 기준 예측·H3 선택을 재현하지
못하면 BBD 학습을 시작하지 않는다. 세 번째는 예측 두 파일의 키·정답·월별 IC와 요약·검정을 확인한다.

학습과 검산은 같은 `stats.save_tables`를 사용한다. `summary.csv`는
`variant, months, mean_ic, std_ic, rows, icir` 6열이며 검정은 `comparison.csv`에 저장한다.
`comparison.json`을 옮기거나 summary를 지우는 우회 절차는 필요 없다.
새 학습 결과를 제출 결과로 교체하려면 **별도 결과 폴더 전체를 검토한 뒤** 교체한다.

준비는 빈 출력 폴더만 받는다. 학습은 설정이 같은 완료 Fold만 이어서 사용하고,
출처 기록 없이 파일만 남은 출력 폴더나 불완전한 체크포인트는 학습 전에 거부한다.
입력 묶음·체크포인트는 Git에 올리지 않는다.

출처: [BBD 한국 EPU](https://www.policyuncertainty.com/korea_bbd.html),
[보고서 부록 I](https://docs.google.com/document/d/1aSWvG6Tju3N3891cClVfa_mdb7oKwbnsXdpfuOk2su0/edit).
