"""Decompose predicted Q95 at fixed locations using joint haplotype ridge regression."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
KEYS = ["line_id", "lat", "lon"]


def parse_args():
    if len(sys.argv) == 1:
        here = Path(__file__).resolve().parent
        data = here / "input"
        return argparse.Namespace(
            crop="maize", trait="EW", year=2023,
            surface=data / "maize_2023_EW_P95.csv",
            genes=data / "known_genes.tsv",
            haplotypes=data / "haplotype_assignments.tsv",
            out=here / "result",
        )
    parser = argparse.ArgumentParser(
        description=__doc__ + " With no arguments, use the 2023 maize EW files in input/ and write to result/.")
    parser.add_argument("--crop", choices=("maize", "rice"), required=True)
    parser.add_argument("--trait", type=str.upper, required=True)
    parser.add_argument("--year", type=int, required=True, help="Year of the input surface")
    parser.add_argument("--surface", type=Path, required=True, help="Annual P95 or Q95 surface (CSV or Parquet)")
    parser.add_argument("--genes", type=Path, required=True, help="Crop-specific gene union TSV")
    parser.add_argument("--haplotypes", type=Path, required=True, help="Haplotype assignment TSV")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for this run")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Use a new or empty output directory for a custom analysis.")
    return args


def read_surface(path, trait):
    parquet = path.suffix.lower() == ".parquet"
    if parquet:
        from pyarrow.parquet import read_schema
        names = read_schema(path).names
    else:
        names = pd.read_csv(path, nrows=0).columns
    # P95 and the archived Q95 denote the same percentile across sowing dates.
    candidates = [f"{trait}_zp95", f"{trait}_zq95"]
    found = [name for name in candidates if name in names]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one of {candidates[0]} and {candidates[1]}.")
    value = found[0]
    types = {"line_id": str, "lat": float, "lon": float, value: float}
    if parquet:
        surface = pd.read_parquet(path, columns=KEYS + [value], engine="pyarrow")
        if surface["line_id"].isna().any():
            raise ValueError("Missing line_id in the Q95 surface.")
        surface = surface.astype(types)
    else:
        surface = pd.read_csv(path, usecols=KEYS + [value], dtype=types)
    if surface.empty or surface[KEYS].isna().any().any():
        raise ValueError("Expected nonempty line_id, lat and lon keys.")
    if surface.duplicated(KEYS).any():
        raise ValueError("Duplicate line_id, lat, lon in the surface table.")
    if np.isinf(surface[["lat", "lon", value]].to_numpy()).any():
        raise ValueError("Coordinates and Q95 cannot be infinite.")
    matrix = surface.pivot(index="line_id", columns=["lat", "lon"], values=value)
    if matrix.isna().all(axis=0).any() or matrix.isna().all(axis=1).any():
        raise ValueError("At least one location or genotype has no valid predictions.")
    if len(matrix) < 5:
        raise ValueError("Five-fold cross-validation requires at least five genotypes.")
    return matrix


def load_haplotypes(args, lines):
    known = pd.read_csv(args.genes, sep="\t", usecols=["gene", "trait"], dtype=str)
    # The same gene can occur at several QTL. Pool the rows across all years.
    genes = known.loc[known.trait == args.trait, "gene"].drop_duplicates()
    if genes.empty or genes.isna().any():
        raise ValueError(f"Missing gene identifiers or no rows for trait {args.trait}.")
    if genes.eq("total").any():
        raise ValueError("The gene name 'total' is reserved for the gene_total output field.")
    columns = ["crop", "gene", "transcript", "sample", "haplotype"]
    pieces = []
    for block in pd.read_csv(
        args.haplotypes, sep="\t", usecols=columns, dtype=str, chunksize=500_000
    ):
        rows = block.loc[
            (block.crop == args.crop) & block.gene.isin(genes) & block.haplotype.notna()
        ]
        if not rows.empty:
            pieces.append(rows.drop(columns="crop"))
    if not pieces:
        raise ValueError("No usable assignments for this crop and gene list.")
    hap = pd.concat(pieces, ignore_index=True)
    if hap[["sample", "transcript"]].isna().any().any():
        raise ValueError("Missing sample or transcript in a haplotype assignment.")
    if hap.duplicated(["sample", "gene"]).any():
        raise ValueError("Duplicate sample-gene assignments.")
    if (hap.groupby("gene").transcript.nunique() > 1).any():
        raise ValueError("Supply one transcript per gene.")
    samples = pd.Index(hap["sample"].unique())
    if samples.intersection(lines).empty:
        raise ValueError("No sample IDs match line_id in the Q95 surface.")
    print(f"Surface IDs without calls: {len(lines.difference(samples))}. "
          f"Extra sample IDs ignored: {len(samples.difference(lines))}.")
    hap = hap.loc[hap["sample"].isin(lines)]
    selected = hap[["gene", "transcript"]].drop_duplicates().sort_values("gene")
    skipped = pd.DataFrame({"gene": sorted(set(genes) - set(selected.gene))})
    skipped["reason"] = "No assigned haplotypes in the surface panel"
    calls = hap.pivot(index="sample", columns="gene", values="haplotype")
    return calls.reindex(index=lines, columns=selected.gene), selected, skipped


def design_matrix(hap):
    """Center indicators over assigned genotypes and set missing blocks to zero."""
    blocks, groups, levels, centers = [], {}, {}, {}
    start = 0
    for gene in hap.columns:
        observed = hap[gene].notna().to_numpy()
        names = sorted(hap.loc[observed, gene].unique())
        if len(names) < 2:
            raise ValueError(f"{gene} has fewer than two observed haplotypes.")
        block = np.zeros((len(hap), len(names)))
        block[observed] = hap.loc[observed, gene].to_numpy()[:, None] == np.array(names)
        center = block[observed].mean(axis=0)
        block[observed] -= center
        groups[gene] = slice(start, start + len(names))
        start += len(names)
        levels[gene] = names
        centers[gene] = center
        blocks.append(block.T)
    return np.concatenate(blocks).T, groups, levels, centers


def fit_ridge(x, y, alpha):
    """Fit a separate unpenalized intercept and coefficient vector per location."""
    complete = np.isfinite(y).all(axis=0)
    intercept = np.empty(y.shape[1])
    coef = np.empty((x.shape[1], y.shape[1]))
    if complete.any():
        x_mean = x.mean(axis=0)
        y_mean = y[:, complete].mean(axis=0)
        centered = x - x_mean
        coef[:, complete] = solve(
            centered.T @ centered + alpha * np.eye(x.shape[1]),
            centered.T @ (y[:, complete] - y_mean),
            assume_a="pos",
        )
        intercept[complete] = y_mean - x_mean @ coef[:, complete]
    # Fit incomplete locations separately using their observed rows.
    for col in np.flatnonzero(~complete):
        observed = np.isfinite(y[:, col])
        x_mean = x[observed].mean(axis=0)
        y_mean = y[observed, col].mean()
        centered = x[observed] - x_mean
        coef[:, col] = solve(
            centered.T @ centered + alpha * np.eye(x.shape[1]),
            centered.T @ (y[observed, col] - y_mean),
            assume_a="pos",
        )
        intercept[col] = y_mean - x_mean @ coef[:, col]
    return intercept, coef


def choose_alpha(x, y):
    """Minimize total held-out squared error across genotypes and locations."""
    scores = {alpha: 0.0 for alpha in ALPHAS}
    total = 0.0
    for train, test in KFold(5, shuffle=True, random_state=2023).split(x):
        if np.isnan(y[train]).all(axis=0).any():
            raise ValueError("A location has no valid predictions in one training fold.")
        y_mean = np.nanmean(y[train], axis=0)
        total += np.nansum(np.square(y[test] - y_mean))
        for alpha in ALPHAS:
            intercept, coef = fit_ridge(x[train], y[train], alpha)
            error = y[test] - (intercept + x[test] @ coef)
            scores[alpha] += np.nansum(np.square(error))
    alpha = min(ALPHAS, key=scores.get)
    return alpha, 1 - scores[alpha] / total if total else np.nan


def decompose(matrix, hap, selected):
    """Refit with the shared penalty and construct the fixed-location outputs."""
    lines, sites = matrix.index, matrix.columns
    x, groups, levels, centers = design_matrix(hap)
    y = matrix.to_numpy(dtype=float)
    alpha, cv_r2 = choose_alpha(x, y)
    _, coef = fit_ridge(x, y, alpha)
    site_mean = np.nanmean(y, axis=0)
    fitted = np.broadcast_to(site_mean, y.shape).copy()
    observed = np.isfinite(y)
    gene_total = np.zeros_like(y)
    site_lat = sites.get_level_values("lat").to_numpy()
    site_lon = sites.get_level_values("lon").to_numpy()
    row = {
        "line_id": np.repeat(lines.to_numpy(), len(sites)),
        "lat": np.tile(site_lat, len(lines)),
        "lon": np.tile(site_lon, len(lines)),
        "phenotype": y.ravel(),
        "site_mean": np.tile(site_mean, len(lines)),
        "vs_site_mean": (y - site_mean).ravel(),
    }
    transcripts = selected.set_index("gene").transcript
    site_hap_rows = []
    for gene, part in groups.items():
        assigned = hap[gene].notna().to_numpy()[:, None]
        valid = assigned & observed
        if (valid.sum(axis=0) == 0).any():
            raise ValueError(f"{gene} has no assigned genotypes with Q95 at a location.")
        effect = coef[part]
        raw = x[:, part] @ effect
        mean_raw = (raw * valid).sum(axis=0) / valid.sum(axis=0)
        contribution = np.where(assigned, raw - mean_raw, 0.0)
        row[f"hap_{gene}"] = np.repeat(hap[gene].to_numpy(), len(sites))
        row[f"gene_{gene}"] = contribution.ravel()
        gene_total += contribution
        fitted += contribution
        centered_effect = effect - centers[gene] @ effect - mean_raw
        for level, values in zip(levels[gene], centered_effect):
            site_hap_rows.append(
                pd.DataFrame({
                    "metric": "q95",
                    "gene": gene,
                    "transcript": transcripts[gene],
                    "haplotype": level,
                    "n_lines": int((hap[gene] == level).sum()),
                    "lat": site_lat,
                    "lon": site_lon,
                    "effect_vs_mean_haplotype": values,
                    "raises_trait": values > 0,
                })
            )
    remainder = y - fitted
    row["gene_total"] = gene_total.ravel()
    row["remainder"] = remainder.ravel()
    local_error = np.nanmax(np.abs(y - site_mean - gene_total - remainder))
    if not np.isfinite(local_error) or local_error > 1e-8:
        raise AssertionError("The decomposition failed to reconstruct the predicted Q95.")
    total_ss = np.nansum(np.square(y - site_mean))
    metrics = {
        "n_lines": len(lines),
        "n_sites": len(sites),
        "n_line_site_values": int(observed.sum()),
        "n_missing_values": int((~observed).sum()),
        "n_genes": len(groups),
        "alpha": alpha,
        "line_cv_r2": cv_r2,
        "in_sample_r2_site_centered": 1 - np.nansum(np.square(remainder)) / total_ss if total_ss else np.nan,
        "max_local_reconciliation_error": local_error,
    }
    frame = pd.DataFrame(row).dropna(subset=["phenotype"])
    return frame, pd.concat(site_hap_rows, ignore_index=True), metrics


def main():
    args = parse_args()
    matrix = read_surface(args.surface, args.trait)
    hap, selected, skipped = load_haplotypes(args, matrix.index)
    with threadpool_limits(limits=1, user_api="blas"):
        frame, effects, metrics = decompose(matrix, hap, selected)
    summary = pd.DataFrame([{
        "crop": args.crop,
        "trait": args.trait,
        "year": args.year,
        "metric": "q95",
        "n_known_genes": len(selected) + len(skipped),
        "n_skipped_no_haplotype": len(skipped),
        **metrics,
    }])
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out / "line_site_q95.parquet", index=False, engine="pyarrow")
    effects.to_csv(args.out / "haplotype_site_effects.tsv", sep="\t", index=False)
    selected.to_csv(args.out / "selected_transcripts.tsv", sep="\t", index=False)
    skipped.to_csv(args.out / "skipped_genes.tsv", sep="\t", index=False)
    summary.to_csv(args.out / "model_summary.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
