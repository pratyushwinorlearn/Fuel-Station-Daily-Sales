"""Command-line entry point for the MP237 training data audit."""

from argparse import ArgumentParser
import json

import pandas as pd

from .cleaning import normalize_ownership, target_typo_mask
from .inputs import CATEGORICAL, NUMERIC, TARGET, input_sha256, load_paths, read_data
from .reporting import write_data_findings, write_json


def numeric_bounds(column: str) -> tuple[float, float]:
    return {
        "highway_distance_km": (0, float("inf")),
        "nearby_pumps": (0, float("inf")),
        "price_rs": (0, 150),
        "trucks_passing": (0, float("inf")),
        "temp_c": (-30, 65),
        "staff": (1.5, float("inf")),
        TARGET: (0, float("inf")),
    }[column]


def unit_evidence(train: pd.DataFrame) -> tuple[dict, dict]:
    columns = [*NUMERIC, TARGET]
    groups = train.groupby("zone")[columns].agg(["min", "mean", "max"])
    stats = {}
    matches = []
    for column in columns:
        stats[column] = groups[column].round(5).to_dict(orient="index")
        for zone, current in groups[column].iterrows():
            other = train.loc[train["zone"].ne(zone), column].agg(["mean", "max"])
            ratios = current[["mean", "max"]].div(other)
            for factor in (10, 12, 60, 100, 1000, 1 / 10, 1 / 12, 1 / 60, 1 / 100, 1 / 1000):
                relative = ratios.div(factor)
                if relative.between(0.8, 1.2).all():
                    matches.append((float(relative.sub(1).abs().sum()), column, zone, factor))
    _, column, zone, factor = min(matches) if matches else (None, None, None, None)
    return {"present": bool(matches), "column": column, "group_value": zone, "factor": factor}, stats


def sensor_evidence(train: pd.DataFrame) -> dict:
    longest = {}
    dates = pd.to_datetime(train["date"])
    for column in NUMERIC:
        daily = train.groupby(dates, sort=True)[column].agg(["min", "max", "count", "size"])
        one_value = daily["min"].where(daily["min"].eq(daily["max"]) & daily["count"].eq(daily["size"]))
        breaks = one_value.ne(one_value.shift()) | daily.index.to_series().diff().ne(pd.Timedelta(days=1))
        runs = one_value.dropna().groupby(breaks.cumsum())
        days = runs.size()
        if days.empty:
            longest[column] = {"days": 0, "start_date": None, "end_date": None, "value": None}
            continue
        best = runs.get_group(days.idxmax())
        longest[column] = {
            "days": len(best),
            "start_date": best.index.min().date().isoformat(),
            "end_date": best.index.max().date().isoformat(),
            "value": float(best.iloc[0]),
        }
    return longest


def audit_frames(
    train: pd.DataFrame, later: pd.DataFrame, holdout: pd.DataFrame
) -> dict[str, object]:
    """Return separate data_issues and evidence mappings for the seven checks."""
    extra_columns = sorted(set(train.columns) - set(holdout.columns) - {TARGET})
    correlations = {}
    for column in extra_columns:
        candidate = pd.to_numeric(train[column], errors="coerce")
        if candidate.nunique() > 1:
            correlations[column] = float(candidate.corr(train[TARGET]))
    leaking = [column for column, correlation in correlations.items() if abs(correlation) >= 0.98]
    unit_issue, group_statistics = unit_evidence(train)

    invalid_counts = {}
    sentinels = []
    for column in (*NUMERIC, TARGET):
        low, high = numeric_bounds(column)
        invalid = train[column].notna() & ~train[column].between(low, high)
        invalid_counts[column] = int(invalid.sum())
        for value, count in train.loc[invalid, column].value_counts().items():
            if value in (-1, -999, 999, 9999) and count > 1:
                sentinels.append((int(count), column, int(value)))
    count, sentinel_column, sentinel = max(sentinels) if sentinels else (None, None, None)

    duplicates = train.duplicated()
    longest = sensor_evidence(train)
    sensor = max(longest, key=lambda column: longest[column]["days"])
    stuck = longest[sensor]["days"] >= 14
    typos = target_typo_mask(train[TARGET])
    category_counts = {column: train[column].value_counts().to_dict() for column in CATEGORICAL}
    clean_levels = {column: sorted(later[column].dropna().unique()) for column in CATEGORICAL}
    variants = [column for column in CATEGORICAL if set(category_counts[column]) - set(clean_levels[column])]
    variant = variants[0] if variants else None
    dates = pd.to_datetime(train["date"], errors="coerce")
    span = pd.date_range(dates.min(), dates.max())

    return {
        "data_issues": {
            "leaking_column": {"present": bool(leaking), "column": next(iter(leaking), None)},
            "unit_mixup": unit_issue,
            "sentinel_value": {"present": bool(sentinels), "column": sentinel_column, "value": sentinel, "count": count},
            "duplicate_rows": {"present": bool(duplicates.any()), "count": int(duplicates.sum()) if duplicates.any() else None},
            "stuck_sensor": {
                "present": stuck,
                "column": sensor if stuck else None,
                "start_date": longest[sensor]["start_date"] if stuck else None,
                "end_date": longest[sensor]["end_date"] if stuck else None,
            },
            "target_typos": {"present": bool(typos.any()), "count": int(typos.sum()) if typos.any() else None},
            "spelling_variants": {"present": bool(variant), "column": variant, "true_levels": len(clean_levels[variant]) if variant else None},
        },
        "evidence": {
            "leaking_column": {"train_only_non_target": extra_columns, "target_correlations": correlations},
            "unit_mixup": group_statistics,
            "sentinel_value": {"matches": sentinels, "invalid_by_column": invalid_counts},
            "duplicate_rows": {"extra_exact_rows": int(duplicates.sum()), "repeated_ids": int(train["record_id"].duplicated().sum())},
            "stuck_sensor": longest,
            "target_typos": {
                "largest_regular": int(train.loc[~typos, TARGET].max()),
                "smallest_flagged": int(train.loc[typos, TARGET].min()) if typos.any() else None,
                "raw_target_mean": float(train[TARGET].mean()),
                "raw_target_median": float(train[TARGET].median()),
                "raw_target_max": int(train[TARGET].max()),
                "flagged_values": sorted(train.loc[typos, TARGET].tolist()),
            },
            "spelling_variants": {
                "raw_counts": category_counts,
                "later_levels": clean_levels,
                "changed_ownership_rows": int(train["ownership"].ne(normalize_ownership(train["ownership"])).sum()),
            },
            "schema": {
                "rows": len(train),
                "types": train.dtypes.astype(str).to_dict(),
                "missing_by_column": train.isna().sum().to_dict(),
                "invalid_dates": int(dates.isna().sum()),
                "missing_calendar_days": len(span.difference(dates)),
                "date_start": dates.min().date().isoformat(),
                "date_end": dates.max().date().isoformat(),
                "fractional_count_rows": {column: int(train[column].mod(1).ne(0).sum()) for column in ("nearby_pumps", "trucks_passing", "staff")},
            },
        },
    }


def main() -> None:
    """Load the configured input files and print the resulting audit."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write-findings", action="store_true", help="Update data_issues in the report.")
    args = parser.parse_args()
    paths = load_paths()

    train = read_data(paths["train"], labelled=True)
    later = read_data(paths["later"], labelled=True)
    holdout = pd.read_csv(paths["holdout"], nrows=0)
    result = audit_frames(train, later, holdout)
    report = {"data_sha256": input_sha256(paths["train"]), **result}
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.write_findings:
        write_data_findings(paths["findings"], result["data_issues"])
        write_json(paths["audit_report"], report)


if __name__ == "__main__":
    main()
