"""Relate reference-based haplotype contrasts to weather (Figure 3G-H and K-L)."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


WINDOW = {"maize": 100, "rice": 120}
ENV = ["lat", "lon", "sowing_date"]


def forward_means(weather, year, days):
    """Use the sowing day and the next days - 1 calendar days at the same site."""
    weather["date"] = pd.to_datetime(weather.date)
    keys = ["date", "loc", "lat", "lon"]
    if weather[keys].isna().any().any() or not weather.date.dt.year.eq(year).all():
        raise ValueError("Expected complete location keys and dates from one matching year")
    sites = weather[["loc", "lat", "lon"]].drop_duplicates()
    if sites["loc"].duplicated().any() or sites.duplicated(["lat", "lon"]).any():
        raise ValueError("Each location ID must map to a unique coordinate pair and vice versa")
    factors = [c for c in weather.columns if c not in keys + ["year"]]
    if not factors or not all(pd.api.types.is_numeric_dtype(weather[c]) for c in factors):
        raise ValueError("All weather factor columns must be numeric")
    if np.isinf(weather[factors].to_numpy(float)).any():
        raise ValueError("Infinite weather value")
    # Fill missing observations by same-day means, then annual means.
    daily = weather.groupby("date", sort=False)[factors].transform("mean")
    weather[factors] = weather[factors].fillna(daily)
    weather[factors] = weather[factors].fillna(weather[factors].mean())
    blocks = []
    for _, block in weather.sort_values(["loc", "date"]).groupby("loc", sort=False):
        block = block.set_index("date")
        if not (block.index.to_series().diff().iloc[1:] == pd.Timedelta(days=1)).all():
            raise ValueError("Dates at each location must be unique and consecutive")
        reverse = pd.DataFrame(block[factors].to_numpy(float)[::-1],
                               index=block.index[::-1], columns=factors)
        means = reverse.rolling(days, min_periods=days).mean().iloc[::-1]
        # Fill incomplete windows from nearby valid means (within three days),
        # then interpolate remaining gaps and extend the nearest endpoint.
        nearby = means.rolling(7, center=True, min_periods=1).mean()
        means = means.fillna(nearby).interpolate(method="linear", limit_direction="both")
        part = block.reset_index()[keys].copy()
        part[factors] = means.to_numpy()
        blocks.append(part)
    if not blocks:
        raise ValueError("Empty weather table")
    return pd.concat(blocks, ignore_index=True).rename(columns={"date": "sowing_date"}), factors


def calculate_correlations(data, factors, crop, gene, trait, year, reference_n):
    rows = []
    for haplotype, group in data.groupby("haplotype", sort=False):
        for factor in factors:
            rho, p_value = spearmanr(group.effect_vs_reference, group[factor])
            rows.append({
                "crop": crop, "gene": gene, "trait": trait, "year": year,
                "day_count": WINDOW[crop], "haplotype": haplotype,
                "reference_haplotype": group.reference_haplotype.iloc[0],
                "n_lines": int(group.n_lines.iloc[0]), "reference_n_lines": reference_n,
                "weather_factor": factor, "spearman_rho": rho, "p_value": p_value,
                "n_environments": len(group),
            })
    results = pd.DataFrame(rows)
    results["q_value"] = np.nan
    valid = np.isfinite(results.p_value)
    if valid.any():
        results.loc[valid, "q_value"] = multipletests(results.loc[valid, "p_value"], method="fdr_bh")[1]
    results["significant_fdr_0_05"] = results.q_value < 0.05
    return results


def parse_args():
    if len(sys.argv) == 1:
        here = Path(__file__).resolve().parent
        return argparse.Namespace(
            crop="maize", effects=here / "result" / "effects.tsv",
            weather=here / "input" / "maize_2023_weather.parquet", out=here / "result",
        )
    parser = argparse.ArgumentParser(
        description=__doc__ + " With no arguments, use the 2023 maize EW example after fit_reference_mlm.py.")
    parser.add_argument("--effects", required=True, type=Path, help="effects.tsv from fit_reference_mlm.py")
    parser.add_argument("--crop", required=True, choices=WINDOW)
    parser.add_argument("--weather", required=True, type=Path, help="Annual daily weather Parquet file")
    parser.add_argument("--out", required=True, type=Path, help="New or empty output directory")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Use an empty output directory for a custom analysis.")
    return args


def main():
    args = parse_args()
    if not args.effects.is_file():
        raise FileNotFoundError(f"Missing {args.effects}. Run fit_reference_mlm.py first.")
    labels = ["gene", "trait", "year", "reference_haplotype"]
    columns = ["haplotype", "reference_haplotype", *ENV, "effect_vs_reference",
               "standard_error", "ci_lower", "ci_upper", "n_lines",
               "n_environment_lines", "kinship_delta", "model_valid"]
    effects = pd.read_csv(args.effects, sep="\t", usecols=labels[:3] + columns,
                          dtype={"haplotype": str, "reference_haplotype": str})
    metadata = effects[labels].drop_duplicates()
    if len(metadata) != 1 or metadata.isna().any().any():
        raise ValueError("Expected one gene, trait, year and reference haplotype")
    gene, trait, year, reference = metadata.iloc[0]
    effects["sowing_date"] = pd.to_datetime(effects.sowing_date)
    if effects.duplicated(["haplotype", *ENV]).any():
        raise ValueError("Duplicate haplotype and environment")
    counts = effects.groupby("haplotype").n_lines.first()
    if reference not in counts or not effects.loc[effects.haplotype == reference, "effect_vs_reference"].eq(0).all():
        raise ValueError("Reference rows with zero effects are required")
    common = effects.n_lines.gt(50) & effects.haplotype.ne(reference)
    selected = effects.loc[common & effects.model_valid.eq(True), columns].copy()
    if selected.empty or not np.isfinite(selected.effect_vs_reference).all():
        raise ValueError("Expected valid nonreference contrasts with more than 50 genotypes")
    means, factors = forward_means(pd.read_parquet(args.weather), year, WINDOW[args.crop])
    environments = selected[ENV].drop_duplicates().merge(means, on=ENV, how="left", validate="one_to_one")
    matched = environments.dropna(subset=factors)
    print(f"Matched weather for {len(matched)}/{len(environments)} valid environments")
    joined = selected.merge(matched, on=ENV, how="inner", validate="many_to_one")
    if joined.empty:
        raise ValueError("No complete weather matches")
    joined["year"] = year
    joined["trait"] = trait
    results = calculate_correlations(joined, factors, args.crop, gene, trait, year, counts[reference])
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "weather_correlations.tsv", sep="\t", index=False)
    joined.to_csv(args.out / "effects_weather.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
