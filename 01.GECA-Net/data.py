"""Input checks, crop trial splits and paired genotype/weather tensors."""

import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


def read_table(path, required, **options):
    """Keep string identifiers intact and catch duplicate headers before pandas renames them."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream, delimiter="\t"), [])
    if not columns or len(set(columns)) != len(columns) or not all(columns):
        raise ValueError(f"{path}: expected a nonempty TSV with distinct column names")
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return pd.read_csv(path, sep="\t", dtype={"line_id": str, "env_id": str}, **options)


def check_ids(frame, columns):
    if frame.empty:
        raise ValueError("The input contains no usable records")
    for col in columns:
        if frame[col].isna().any() or frame[col].str.strip().eq("").any():
            raise ValueError(f"Missing {col}")


def read_genotypes(path):
    frame = read_table(path, ["line_id"])
    check_ids(frame, ["line_id"])
    frame = frame.set_index("line_id", verify_integrity=True)
    if frame.shape[1] == 0 or not np.isfinite(frame.to_numpy(np.float32)).all():
        raise ValueError("Expected a complete matrix of numeric marker dosages")
    return frame.astype(np.float32)


def fill_missing_weather(values, window=5):
    """Use the previous five observed rows, falling back to the site mean."""
    for col in values:
        raw = values[col].to_numpy(dtype=np.float32)
        missing = np.flatnonzero(np.isnan(raw))
        if not len(missing):
            continue
        valid = raw[~np.isnan(raw)]
        fallback = valid.mean() if len(valid) else 0.0
        filled = raw.copy()
        for i in missing:
            previous = raw[max(0, i - window):i]
            previous = previous[~np.isnan(previous)]
            filled[i] = previous.mean() if len(previous) else fallback
        values[col] = filled
    return values


def read_weather(path, features=None):
    frame = read_table(path, ["env_id", "date"] + (features or []))
    check_ids(frame, ["env_id"])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    if frame.date.isna().any() or frame.duplicated(["env_id", "date"]).any():
        raise ValueError("Each weather row must have a unique (env_id, date) pair")
    if features is None:
        metadata = {"env_id", "date", "province", "city", "loc", "lat", "lon"}
        features = [c for c in frame.columns if c not in metadata]
    if not features:
        raise ValueError("No weather variables supplied")
    series = {}
    for env, rows in frame.groupby("env_id", sort=False):
        values = rows.set_index("date").sort_index()[features].astype(np.float32)
        if np.isinf(values.to_numpy()).any():
            raise ValueError(f"Infinite weather value in {env}")
        series[env] = fill_missing_weather(values)
    return series, features


def check_records(frame, endpoint, genotypes):
    check_ids(frame, ["line_id", "env_id"])
    if not frame.line_id.isin(genotypes.index).all():
        raise ValueError("Some line_id values do not occur in the genotype matrix")
    for col in ["sowing_date", endpoint]:
        frame[col] = pd.to_datetime(frame[col], format="%Y-%m-%d")
        if frame[col].isna().any():
            raise ValueError(f"Missing dates in {col}")
    if (frame[endpoint] < frame.sowing_date).any():
        raise ValueError("An endpoint precedes its sowing date")
    keys = ["line_id", "env_id", "sowing_date", endpoint]
    repeated = frame.duplicated(keys).sum()
    if repeated:
        warnings.warn(f"Keeping {repeated} repeat observations as separate rows. "
                      "Check replicate identifiers and unintended duplicates.")


def split_records(frame, cv, seed, env_index=None):
    """Return positional indices for fitting, monitoring loss and held-out prediction."""
    envs = sorted(frame.env_id.unique())
    if cv == 1:
        groups = [[], [], []]
        for env in envs:
            rows = frame.env_id.eq(env)
            lines = frame.loc[rows, "line_id"].unique()
            if len(lines) < 4:
                raise ValueError(f"CV1 requires at least four lines in {env}")
            # Preserve the original split fractions and first-occurrence ordering.
            fit, rest = train_test_split(lines, test_size=1 - 0.70, random_state=seed)
            monitor, test = train_test_split(rest, test_size=0.5, random_state=seed)
            for group, ids in zip(groups, [fit, monitor, test]):
                group.append(np.flatnonzero(rows & frame.line_id.isin(ids)))
        return tuple(np.concatenate(group) for group in groups)

    if cv not in (2, 3) or len(envs) < 2 or env_index is None or not 0 <= env_index < len(envs):
        raise ValueError("CV2 and CV3 need at least two environments and a valid --env-index")
    test = frame.env_id.eq(envs[env_index])
    fit = ~test
    if cv == 3:
        train_lines, test_lines = train_test_split(
            frame.line_id.unique(), train_size=0.85, test_size=0.15, random_state=seed
        )
        fit &= frame.line_id.isin(train_lines)
        test &= frame.line_id.isin(test_lines)
    if not fit.any() or not test.any():
        raise ValueError("Empty training or test split")
    # CV2/3 monitor training rows in evaluation mode. The held-out set stays separate.
    return np.flatnonzero(fit), np.flatnonzero(fit), np.flatnonzero(test)


def weather_windows(frame, weather, endpoint, max_days):
    """Reuse an inclusive daily window across all records with the same dates and site."""
    keys = ["env_id", "sowing_date", endpoint]
    codes, unique = pd.factorize(pd.MultiIndex.from_frame(frame[keys]), sort=False)
    arrays = []
    for env, start, end in unique:
        if env not in weather:
            raise ValueError(f"Missing weather for {env}")
        stop = min(end, start + pd.Timedelta(days=max_days - 1))
        window = weather[env].loc[start:stop]
        if not window.index.equals(pd.date_range(start, stop)):
            raise ValueError(f"Incomplete weather in {env} from {start.date()} to {stop.date()}")
        arrays.append(window.to_numpy(np.float32))
    return arrays, codes


def fit_scaler(windows, train):
    """Weight daily observations by the number of training records using them."""
    arrays, codes = windows
    values = np.concatenate([arrays[codes[i]] for i in train], axis=0)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


class TrialDataset(Dataset):
    def __init__(self, frame, genotypes, windows, max_days, mean, std, trait=None):
        self.geno = torch.from_numpy(genotypes.to_numpy(np.float32))
        self.lines = genotypes.index.get_indexer(frame.line_id)
        if (self.lines < 0).any():
            raise ValueError("Unmatched genotype")
        self.targets = None if trait is None else frame[trait].to_numpy(np.float32)
        arrays, self.codes = windows
        self.inputs = []
        for window in arrays:
            values = np.zeros((max_days, window.shape[1]), dtype=np.float32)
            mask = np.zeros(max_days, dtype=np.float32)
            values[:len(window)] = (window - mean) / std
            mask[:len(window)] = 1
            self.inputs.append((torch.from_numpy(values), torch.from_numpy(mask)))

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, i):
        features = (self.geno[self.lines[i]], *self.inputs[self.codes[i]])
        return features if self.targets is None else (*features, self.targets[i])
