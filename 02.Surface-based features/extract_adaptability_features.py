"""Extract 12 features per surface. With no arguments, use the 2023 maize EW summary."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


KEYS = ["line_id", "lat", "lon"]
# Archived surfaces and daily-prediction outputs use Q. Keep P labels on P inputs.
STATS = ("zmax", "zmin", "zmean", "zmedian", "zq95", "zq05", "zstd")
P_STATS = ("zmax", "zmin", "zmean", "zmedian", "zp95", "zp05", "zstd")
GEOMETRY = ("g_mean", "g_std", "g_range", "g_cv", "g_grad_mean",
            "g_grad_max", "g_curv_mean")


def aggregate_surface(source, trait, year, legacy_rice=False, chunksize=3_000_000,
                      float64=False):
    """Collect one prediction per genotype, grid point and sowing date in two scans."""
    value = f"{trait}_mean"
    columns = KEYS + ["sowing_date", value]
    precision = np.float64 if float64 else np.float32
    types = {"line_id": "category", "lat": float, "lon": float,
             "sowing_date": str, value: precision}

    def chunks():
        return pd.read_csv(source, usecols=columns, dtype=types, chunksize=chunksize)

    dates, parts = set(), []
    for block in chunks():
        if block.isna().any().any() or not np.isfinite(block[["lat", "lon", value]]).all().all():
            raise ValueError("Missing keys or nonfinite predictions/coordinates.")
        dates.update(block.sowing_date.unique())
        grouped = block.groupby(KEYS, sort=False, observed=True)[value]
        part = grouped.size().to_frame("n")
        if legacy_rice:
            # Preserve the original float32 chunk sums for archived rice results.
            part["sum"] = grouped.sum()
            block["_square"] = block[value].astype(float) ** 2
            part["sum2"] = block.groupby(KEYS, sort=False, observed=True)["_square"].sum()
        parts.append(part)
    if len(dates) < 2:
        raise ValueError("At least two sowing dates are required for a sample SD.")
    dates = pd.Index(sorted(dates))
    if not dates.equals(pd.to_datetime(dates, format="%Y-%m-%d").strftime("%Y-%m-%d")):
        raise ValueError("Use YYYY-MM-DD sowing dates.")
    if not dates.str.startswith(f"{year}-").all():
        raise ValueError("Sowing dates must belong to the specified year.")
    totals = pd.concat(parts).groupby(level=KEYS, sort=False, observed=True).sum()
    n = len(dates)
    if (totals["n"] != n).any():
        raise ValueError("Every observed genotype-location pair must have the same sowing dates.")
    surface = totals.index.to_frame(index=False)
    values = np.full((len(surface), n), np.nan, dtype=precision)
    for block in chunks():
        rows = totals.index.get_indexer(pd.MultiIndex.from_frame(block[KEYS]))
        cols = dates.get_indexer(block["sowing_date"])
        if (rows < 0).any() or (cols < 0).any():
            raise ValueError("Input keys changed between scans.")
        values[rows, cols] = block[value].to_numpy()
    # With exactly n records per group, a duplicate leaves an unfilled date.
    if not np.isfinite(values).all():
        raise ValueError("Duplicate or missing genotype-location-sowing date record.")

    prefix = f"{trait}_"
    surface[prefix + "n_sowing"] = n
    if legacy_rice:
        mean = totals["sum"].to_numpy(float) / n
        variance = (totals["sum2"].to_numpy(float) - n * mean**2) / (n - 1)
        surface[prefix + "zmean"] = mean
        surface[prefix + "zstd"] = np.sqrt(np.maximum(variance, 0))
    else:
        # Compute the SD from deviations to avoid cancellation in nearly flat curves.
        surface[prefix + "zmean"] = values.mean(axis=1, dtype=float)
        surface[prefix + "zstd"] = values.std(axis=1, dtype=float, ddof=1)
    values.sort(axis=1)
    surface[prefix + "zmin"] = values[:, 0].astype(float)
    surface[prefix + "zmax"] = values[:, -1].astype(float)
    for name, q in (("zq05", 0.05), ("zmedian", 0.5), ("zq95", 0.95)):
        rank = (n - 1) * q
        lo, hi = int(np.floor(rank)), int(np.ceil(rank))
        a, b = values[:, lo].astype(float), values[:, hi].astype(float)
        surface[prefix + name] = a * (1 - (rank - lo)) + b * (rank - lo)
    return surface


def geometric_features(matrix):
    """Use unit steps on sorted grid axes, with unobserved points left as NaN."""
    lat, lon = matrix.columns.get_level_values(0), matrix.columns.get_level_values(1)
    lats, lons = np.unique(lat), np.unique(lon)
    if min(len(lats), len(lons)) < 2:
        raise ValueError("Spatial differences require two or more latitudes and longitudes.")
    grid = np.full((len(matrix), len(lats), len(lons)), np.nan)
    grid[:, np.searchsorted(lats, lat), np.searchsorted(lons, lon)] = matrix.to_numpy(float)
    mean = np.nanmean(grid, axis=(1, 2))
    std = np.nanstd(grid, axis=(1, 2))
    data = {"g_mean": mean, "g_std": std,
            "g_range": np.nanmax(grid, axis=(1, 2)) - np.nanmin(grid, axis=(1, 2)),
            "g_cv": np.divide(std, np.abs(mean), out=np.full_like(mean, np.nan),
                              where=np.abs(mean) > 1e-8)}
    gradients = np.full((len(matrix), 3), np.nan)
    for i, z in enumerate(grid):
        if np.isfinite(z).sum() < 6:
            continue
        gy, gx = np.gradient(z)
        magnitude = np.hypot(gx, gy)
        curvature = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
        if np.isfinite(magnitude).any():
            gradients[i, :2] = np.nanmean(magnitude), np.nanmax(magnitude)
        if np.isfinite(curvature).any():
            gradients[i, 2] = np.nanmean(np.abs(curvature))
    data.update(zip(GEOMETRY[4:], gradients.T))
    return pd.DataFrame(data, index=matrix.index)


def shape_matrix(matrix):
    """Normalize by genotype and then standardize each retained grid point."""
    matrix = matrix.loc[:, matrix.notna().mean(axis=0) >= 0.8]
    values = matrix.to_numpy(float, copy=True)
    if min(values.shape) < 5:
        raise ValueError("Five PCs require at least five genotypes and five retained sites.")
    missing = np.isnan(values)
    if missing.any():
        means = np.nanmean(values, axis=0)
        rows, cols = np.where(missing)
        values[rows, cols] = means[cols]
    centered = values - values.mean(axis=1, keepdims=True)
    low = centered.min(axis=1, keepdims=True)
    high = centered.max(axis=1, keepdims=True)
    shape = (centered - low) / np.where(high > low, high - low, 1)
    scale = shape.std(axis=0)
    standardized = (shape - shape.mean(axis=0)) / np.where(scale > 0, scale, 1)
    return standardized, int(missing.sum())


def extract_features(surface, trait):
    if surface.empty or surface[KEYS].isna().any().any() or surface.duplicated(KEYS).any():
        raise ValueError("Expected one row per genotype-location pair with complete keys.")
    if not np.isfinite(surface[["lat", "lon"]].to_numpy(float)).all():
        raise ValueError("Coordinates must be finite.")
    percentiles = {name for name in ("zp95", "zp05", "zq95", "zq05")
                   if f"{trait}_{name}" in surface}
    if percentiles == {"zp95", "zp05"}:
        statistics = P_STATS
    elif percentiles == {"zq95", "zq05"}:
        statistics = STATS
    else:
        raise ValueError("Supply one percentile pair, either zp95/zp05 or zq95/zq05.")
    frames, metadata = [], {}
    for stat in statistics:
        col = f"{trait}_{stat}"
        matrix = surface.pivot(index="line_id", columns=["lat", "lon"], values=col)
        if matrix.isna().all(axis=1).any() or np.isinf(matrix.to_numpy(float)).any():
            raise ValueError(f"{col}: empty genotype surface or infinite value.")
        geo = geometric_features(matrix)
        frames.append(geo.add_prefix(col + "_"))
        shape, n_imputed = shape_matrix(matrix)
        if not np.any(shape):
            raise ValueError(f"{col}: no variation in normalized shape across genotypes.")
        pca = PCA(n_components=5, svd_solver="full")
        scores = pca.fit_transform(shape)
        frames.append(pd.DataFrame(scores, index=matrix.index,
                                   columns=[f"PC_{col}_{i}" for i in range(1, 6)]))
        metadata[stat] = {"explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                          "n_pixels": shape.shape[1], "n_imputed_cells": n_imputed}
    result = pd.concat(frames, axis=1).sort_index()
    if result.shape[1] != 84 or not result.index.is_unique:
        raise AssertionError("Expected 84 features per genotype.")
    return result, metadata


def features_by_surface(features, trait):
    """Keep the seven geometry values and five PC scores for each surface together."""
    statistics = P_STATS if f"{trait}_zp95_g_mean" in features else STATS
    blocks = []
    for stat in statistics:
        prefix = f"{trait}_{stat}"
        names = {f"{prefix}_{name}": name for name in GEOMETRY}
        names.update({f"PC_{prefix}_{i}": f"PC{i}" for i in range(1, 6)})
        block = features[list(names)].rename(columns=names)
        block.insert(0, "summary", stat)
        blocks.append(block)
    return pd.concat(blocks).sort_index(kind="stable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--predictions", type=Path, help="One crop-year prediction CSV")
    group.add_argument("--surface", type=Path, help="Precomputed seven-statistic surface CSV")
    parser.add_argument("--crop", choices=("maize", "rice"))
    parser.add_argument("--year", type=int)
    parser.add_argument("--trait", type=str.upper)
    parser.add_argument("--out", type=Path,
                        help="New or empty directory. The example defaults to result/ beside the script.")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--legacy-rice", action="store_true",
                           help="Use the archived rice arithmetic for comparison only")
    precision.add_argument("--float64", action="store_true",
                           help="Retain full input precision, e.g. for Figure 5 maize EW in 2025")
    args = parser.parse_args()
    default_output = args.out is None
    if args.surface is None and args.predictions is None:
        if any(x is not None for x in (args.crop, args.year, args.trait)) or args.legacy_rice or args.float64:
            parser.error("Supply --surface or --predictions for a custom analysis.")
        module_dir = Path(__file__).resolve().parent
        args.surface = module_dir / "input" / "maize_2023_EW_summary.csv"
        if not args.surface.is_file():
            parser.error(f"Missing example input: {args.surface}")
        args.crop, args.year, args.trait = "maize", 2023, "EW"
        args.out = args.out or (module_dir / "result")
    elif None in (args.crop, args.year, args.trait, args.out):
        parser.error("Custom inputs require --crop, --year, --trait and --out.")
    if args.legacy_rice and (args.crop != "rice" or not args.predictions):
        parser.error("--legacy-rice requires --crop rice and --predictions.")
    if not args.trait.isalnum():
        parser.error("Use an alphanumeric trait name.")
    if not default_output and args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Use a new or empty output directory.")
    trait = args.trait
    if args.predictions:
        surface = aggregate_surface(args.predictions, trait, args.year, args.legacy_rice,
                                    float64=args.float64)
        mode = "legacy_rice" if args.legacy_rice else "centered_sd"
    else:
        columns = set(KEYS) | {f"{trait}_{stat}" for stat in STATS + P_STATS}
        types = {"line_id": str}
        if args.crop == "rice" and not args.float64:
            # Archived rice extrema were computed in float32 before CSV export.
            types.update({f"{trait}_{s}": "float32" for s in ("zmin", "zmax")})
        surface = pd.read_csv(args.surface, usecols=lambda col: col in columns, dtype=types)
        required = KEYS + [f"{trait}_{s}" for s in STATS if s not in ("zq95", "zq05")]
        missing = [col for col in required if col not in surface]
        if missing:
            parser.error(f"Missing surface columns: {', '.join(missing)}")
        mode = "precomputed"
    with threadpool_limits(limits=1, user_api="blas"):
        result, stats = extract_features(surface, trait)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.predictions:
        surface.to_csv(args.out / f"{trait}_surface_points.csv", index=False)
    by_surface = features_by_surface(result, trait)
    by_surface.to_csv(args.out / f"{trait}_features_by_surface.csv")
    result.to_csv(args.out / f"{trait}_adaptability_features.csv")
    metadata = {"crop": args.crop, "year": args.year, "trait": trait, "mode": mode,
                "float64_input": args.float64, "n_lines": len(result),
                "n_line_sites": len(surface), "statistics": stats}
    path = args.out / f"{trait}_adaptability_features_meta.json"
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(result)} genotypes, 7 surfaces x 12 features = 84 per genotype. Results: {args.out}")


if __name__ == "__main__":
    main()
