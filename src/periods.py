"""기간 끝·저장 위치를 한 곳에서 정한다(7-4 ③④, 2026-11-26 사용자 결정, config DATA_PERIOD).

- 개발(final=False, 기본): 자료 끝 = DATA_PERIOD.development_end(2021-12). 교수님 CSV는 개발 묶음(warmup·train)만,
  표는 PATHS 경로(data/interim·processed). 학습·검증·튜닝은 이 표만 읽는다(테스트 잠금은 그대로).
- 최종(final=True): 교수님 CSV 묶음 전체(테스트·2026 포함). 자료 끝 = 그 CSV들의 마지막 달. 표는 DATA_PERIOD.final_dir 아래
  PATHS와 같은 파일 이름. data/raw에 같은 형식의 묶음을 더 넣으면(<이름>__<변수>.csv 6개, 예: live_2026__…) 설정을 고치지 않아도
  읽는다. 앞 묶음의 다음 달부터 빠진 달 없이 이어져야 한다.
피처 기준월의 끝은 자료 끝의 전달이다(목표월 = 기준월 + 1). 제출 예측 기간(2026-01~06) 안에서 CSV가 끝나면 수익률이 빈 다음 달을
하나 더 두어, 마지막 달 정보로 다음 달을 예측할 수 있게 한다(예: CSV가 2026-05까지면 2026-06을 예측).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.contracts import DEVELOPMENT_MONTHS, PROVIDED_MONTHS, WIDE_VARIABLE_COLUMNS

FIRST_MONTH = "2000-01"
MARCAP_DIR = Path("data/raw/marcap")
WIDE_DIR = Path("data/raw")
LIVE_MONTHS = ("2026-01", "2026-06")      # 제출 예측 목표월(과제)


@dataclass(frozen=True)
class Period:
    final: bool
    end: str                    # 자료 마지막 달(YYYY-MM)
    groups: tuple[str, ...]     # 읽을 교수님 CSV 묶음(설정의 것 + 더 들어온 것)
    spans: dict = field(default_factory=dict)   # 묶음 → (첫 달, 마지막 달). 더 들어온 묶음만
    csv_end: str = ""           # CSV의 실제 마지막 달(end보다 한 달 앞이면 end는 수익률이 빈 달)

    @property
    def last_base_month(self) -> str:
        return str(pd.Period(self.end, "M") - 1)

    @property
    def end_year(self) -> int:
        return int(self.end[:4])

    @property
    def end_day(self) -> pd.Timestamp:
        return pd.Period(self.end, "M").end_time.normalize()

    def months(self, last: str | None = None) -> list[str]:
        return pd.period_range(FIRST_MONTH, last or self.end, freq="M").astype(str).tolist()


def _csv_months(path: Path) -> list[str]:
    """wide CSV의 첫 열(month)만 읽는다. 값 열은 읽지 않는다."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows)
        return [str(pd.Period(r[0], "M")) for r in rows if r]


def wide_path(group: str, variable: str) -> Path:
    return WIDE_DIR / f"{group}__{variable}.csv"


def added_groups(config: dict, root: Path) -> dict[str, tuple[str, str]]:
    """설정에 없지만 data/raw에 들어온 교수님 CSV 묶음 → (첫 달, 마지막 달). 시간순. 변수 파일이 모두 있고 앞 묶음에서 이어져야 한다."""
    root, known = Path(root), config["PATHS"]["wide_csv"]
    tail = "__adjusted_monthly_return.csv"
    names = [p.name.removesuffix(tail) for p in sorted((root / WIDE_DIR).glob("*" + tail))]
    spans = {}
    for g in (n for n in names if n not in known):
        missing = [v for v in WIDE_VARIABLE_COLUMNS if not (root / wide_path(g, v)).is_file()]
        if missing:
            raise FileNotFoundError(f"added_group_files_missing:{g}:{missing}")
        months = _csv_months(root / wide_path(g, "adjusted_monthly_return"))
        spans[g] = (min(months), max(months))
    spans = dict(sorted(spans.items(), key=lambda kv: kv[1]))
    last = max(PROVIDED_MONTHS[g][1] for g in known)
    for g, (first, end) in spans.items():
        if pd.Period(first, "M") != pd.Period(last, "M") + 1:
            raise ValueError(f"added_group_must_continue_after:{last}:{g}:{first}")
        last = end
    return spans


def resolve(config: dict, root: Path = Path("."), *, final: bool = False) -> Period:
    if not final and ("DATA_PERIOD" not in config or "wide_csv" not in config.get("PATHS", {})):
        # 최소 설정(합성 자료 테스트 등): 개발 기간은 계약(DEVELOPMENT_MONTHS)으로 정해져 있다
        groups = tuple(DEVELOPMENT_MONTHS)
        return Period(False, DEVELOPMENT_MONTHS[groups[-1]][1], groups)
    manifest = config["PATHS"]["wide_csv"]
    if not final:
        groups = tuple(g for g in manifest if g in DEVELOPMENT_MONTHS)
        if groups != tuple(DEVELOPMENT_MONTHS):
            raise ValueError(f"development_groups:{groups}")
        end = str(config["DATA_PERIOD"]["development_end"])
        if end != DEVELOPMENT_MONTHS[groups[-1]][1]:
            raise ValueError("development_end_must_match_last_development_group")
        return Period(False, end, groups)
    spans = added_groups(config, root)
    groups = (*manifest, *spans)
    last = max(max(_csv_months(Path(root) / wide_path(g, "adjusted_monthly_return"))) for g in groups)
    live = LIVE_MONTHS[0] <= last < LIVE_MONTHS[1]
    return Period(True, str(pd.Period(last, "M") + 1) if live else last, groups, spans, last)


def table_path(config: dict, key: str, *, final: bool = False) -> Path:
    """PATHS[key](개발) 또는 final_dir/같은 파일 이름(최종). root 기준 상대 경로."""
    path = Path(config["PATHS"][key])
    return Path(config["DATA_PERIOD"]["final_dir"]) / path.name if final else path


def marcap_paths(root: Path, period: Period) -> list[Path]:
    """marcap-2000 ~ 자료 끝 연도 파일(상대 경로). 하나라도 없으면 멈춘다."""
    paths = [MARCAP_DIR / f"marcap-{y}.parquet" for y in range(int(FIRST_MONTH[:4]), period.end_year + 1)]
    missing = [p.as_posix() for p in paths if not (Path(root) / p).is_file()]
    if missing:
        raise FileNotFoundError(f"marcap_missing:{missing}")
    return paths


def panel_csv(config: dict, period: Period, variable: str) -> list[Path]:
    """읽을 묶음의 교수님 CSV 경로(변수 하나)."""
    return [wide_path(g, variable) for g in period.groups]
