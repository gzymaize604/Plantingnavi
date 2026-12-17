"""Estimate haplotype contrasts for one gene, trait and year (Figure 3)."""

import argparse
import csv
import os
from pathlib import Path
import re
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "4")

import numpy as np
import pandas as pd

from reference_mlm_model import fit_environments, prepare_model


ENV = ["lat", "lon", "sowing_date"]
PCS = [f"PC{i}" for i in range(1, 6)]
CHUNK_SIZE = 250_000


def parse_args():
    if len(sys.argv) == 1:
        here = Path(__file__).resolve().parent
        data = here / "input"
        return argparse.Namespace(
            crop="maize", gene="Zm00001d016613", trait="EW", reference="Hap1", year=2023,
            assignments=data / "assignments.tsv", pcs=data / "pcs.tsv",
            kinship=data / "kinship.tsv", predictions=data / "maize_2023_EW_predictions.parquet",
            out=here / "result",
        )
    parser = argparse.ArgumentParser(
        description=__doc__ + " With no arguments, fit the 2023 maize EW example in input/ and write to result/.")
    parser.add_argument("--crop", choices=("maize", "rice"), required=True)
    parser.add_argument("--gene", required=True)
    parser.add_argument("--trait", required=True, help="Prefix of the prediction column, e.g. EW")
    parser.add_argument("--reference", required=True, help="Reference haplotype label")
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--assignments", required=True, type=Path, help="Haplotype assignment TSV")
    parser.add_argument("--pcs", required=True, type=Path, help="Genotype principal component TSV")
    parser.add_argument("--kinship", required=True, type=Path, help="Labeled square kinship TSV")
    parser.add_argument("--predictions", required=True, type=Path, help="Annual prediction CSV or Parquet")
    parser.add_argument("--out", required=True, type=Path, help="New or empty output directory")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Use an empty output directory for a custom analysis.")
    return args


def load_assignments(path, gene):
    columns = ["gene", "transcript", "sample", "haplotype"]
    pieces = []
    for block in pd.read_csv(path, sep="\t", usecols=columns, dtype=str, chunksize=CHUNK_SIZE):
        selected = block.loc[block.gene == gene, columns]
        if not selected.empty:
            pieces.append(selected.copy())
    if not pieces:
        raise ValueError(f"No haplotype assignments for {gene}")
    data = pd.concat(pieces, ignore_index=True)
    if data.isna().any().any() or data["sample"].duplicated().any():
        raise ValueError("Expected unique sample IDs and complete assignments for this gene")
    if data.transcript.nunique() != 1 or data.haplotype.nunique() < 2:
        raise ValueError("Expected one transcript and at least two haplotypes")
    return data.set_index("sample")


def load_covariates_and_kinship(pc_path, kinship_path, lines):
    structure = pd.read_csv(pc_path, sep="\t", dtype={"line_id": str}).set_index("line_id")
    if structure.index.hasnans or not structure.index.is_unique:
        raise ValueError("Missing or duplicate line_id in the PC table")
    # Check the raw header before pandas can rename duplicate column IDs.
    with kinship_path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle, delimiter="\t"))[1:]
    if "" in header or len(header) != len(set(header)):
        raise ValueError("Missing or duplicate kinship column ID")
    matrix = pd.read_csv(kinship_path, sep="\t", dtype={0: str})
    matrix = matrix.set_index(matrix.columns[0])
    if not matrix.index.is_unique or set(matrix.index) != set(header):
        raise ValueError("Kinship rows and columns must contain the same unique sample IDs")
    for name, index in (("PC", structure.index), ("kinship", matrix.index)):
        if not lines.isin(index).all():
            raise ValueError(f"Missing {len(lines.difference(index))} assigned samples in {name} table")
    return structure.loc[lines, PCS].to_numpy(float), matrix.loc[lines, lines].to_numpy(float)


def prediction_blocks(path, columns):
    """Stream the same five fields from a prediction CSV or Parquet file."""
    dtypes = {"line_id": str, "lat": float, "lon": float, "sowing_date": str}
    if Path(path).suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as source:
            for batch in source.iter_batches(batch_size=CHUNK_SIZE, columns=columns):
                frame = batch.to_pandas()
                if frame[["line_id", "sowing_date"]].isna().any().any():
                    raise ValueError("Missing prediction line_id or sowing date")
                yield frame.astype(dtypes, copy=False)
    else:
        yield from pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=CHUNK_SIZE)


def load_predictions(path, year, trait, lines):
    """Stream complete genotype blocks and align by genotype and environment."""
    value = f"{trait}_mean"
    columns = ["line_id", *ENV, value]
    positions = {line: i for i, line in enumerate(lines)}
    seen = set()
    env = matrix = carry = None

    def consume(frame):
        nonlocal env, matrix
        for line, group in frame.groupby("line_id", sort=False):
            if line not in positions:
                continue
            if line in seen:
                raise ValueError(f"Prediction records for {line} must be contiguous")
            seen.add(line)
            group = group.sort_values(ENV, kind="mergesort")
            keys = group[ENV].reset_index(drop=True)
            if env is None:
                if keys.duplicated().any() or keys.isna().any().any():
                    raise ValueError("Duplicate or incomplete location and sowing date keys")
                if not np.isfinite(keys[["lat", "lon"]].to_numpy(float)).all():
                    raise ValueError("Coordinates must be finite")
                dates = pd.to_datetime(keys.sowing_date, format="%Y-%m-%d")
                if not dates.dt.year.eq(year).all():
                    raise ValueError("Sowing dates must belong to the requested year")
                env = keys
                matrix = np.empty((len(lines), len(keys)), dtype=float)
            elif not env.equals(keys):
                raise ValueError(f"Environment keys differ for sample {line}")
            matrix[positions[line]] = group[value].to_numpy(float)

    for chunk in prediction_blocks(path, columns):
        if chunk.empty:
            continue
        if chunk.line_id.isna().any():
            raise ValueError("Missing prediction line_id")
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last = chunk.line_id.iloc[-1]
        boundary = np.flatnonzero(chunk.line_id.to_numpy() != last)
        cut = int(boundary[-1] + 1) if len(boundary) else 0
        consume(chunk.iloc[:cut])
        carry = chunk.iloc[cut:].copy()
    if carry is not None:
        consume(carry)
    if len(seen) != len(lines):
        raise ValueError(f"Missing predictions for {len(lines) - len(seen)} assigned samples")
    return env, matrix


def save_results(args, assignments, env, levels, contrasts, result):
    beta, standard_error, delta, sigma_g2, sigma_e2, diagnostics = result
    n_env = len(env)
    valid = diagnostics["converged"] & ~diagnostics["zero_residual"]
    if not valid.any():
        raise ValueError("No valid mixed-model estimates")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(year=args.year, trait=args.trait, gene=args.gene)
    transcript = assignments.transcript.iloc[0]
    counts = assignments.haplotype.value_counts()
    models = env.assign(**metadata, reference_haplotype=args.reference,
                        kinship_delta=delta, sigma_g2=sigma_g2, sigma_e2=sigma_e2,
                        model_valid=valid)
    for key, value in diagnostics.items():
        if isinstance(value, np.ndarray):
            models[key] = value
    models.to_csv(args.out / "environment_models.tsv", sep="\t", index=False)

    offset = 1 + len(PCS)
    for i, hap in enumerate(levels):
        reference = hap == args.reference
        if reference:
            effect = se = np.zeros(n_env)
        else:
            j = offset + contrasts.index(hap)
            effect = np.where(valid, beta[j], np.nan)
            se = np.where(valid, standard_error[j], np.nan)
        frame = env.copy()
        labels = dict(**metadata, transcript=transcript, haplotype=hap,
                      reference_haplotype=args.reference)
        for k, (name, label) in enumerate(labels.items()):
            frame.insert(k, name, label)
        frame["effect_vs_reference"] = effect
        frame["standard_error"] = se
        frame["ci_lower"] = effect - 1.959963984540054 * se
        frame["ci_upper"] = effect + 1.959963984540054 * se
        frame["n_lines"] = counts[hap]
        frame["n_environment_lines"] = len(assignments)
        frame["kinship_delta"] = delta
        frame["is_reference"] = reference
        frame["model_valid"] = valid
        frame.to_csv(args.out / "effects.tsv", sep="\t", index=False,
                     mode="w" if i == 0 else "a", header=i == 0)

    summary = {
        "crop": args.crop, **metadata, "transcript": transcript,
        "model": "unpenalized_MLM_REML_per_environment",
        "reference_haplotype": args.reference, "n_environment_lines": len(assignments),
        "n_haplotypes": len(levels), "n_pc": len(PCS), "n_fixed_effects": beta.shape[0],
        "n_environments": n_env, "n_valid_environments": valid.sum(),
        "n_zero_residual_environments": diagnostics["zero_residual"].sum(),
        "n_nonconverged_environments": (~diagnostics["converged"]).sum(),
        "n_boundary_environments": diagnostics["boundary"].sum(),
        "kinship_delta_min": np.nanmin(delta),
        "kinship_delta_median": np.nanmedian(delta),
        "kinship_delta_max": np.nanmax(delta),
    }
    summary.update({key: value for key, value in diagnostics.items() if np.isscalar(value)})
    pd.DataFrame([summary]).to_csv(args.out / "model_summary.tsv", sep="\t", index=False)
    print(f"Valid environments: {valid.sum()}/{n_env}. Results: {args.out}")


def haplotype_order(label):
    """Sort labels such as Hap2 and Hap10 by their numeric suffix."""
    match = re.search(r"\d+$", label)
    if match:
        return label[:match.start()], int(match[0]), label
    return label, 0, label


def main():
    args = parse_args()
    assignments = load_assignments(args.assignments, args.gene)
    haplotypes = assignments.haplotype.to_numpy()
    levels = sorted(assignments.haplotype.unique(), key=haplotype_order)
    if args.reference not in levels:
        raise ValueError("Reference haplotype absent from the selected gene")
    contrasts = [h for h in levels if h != args.reference]
    lines = assignments.index
    pcs, kinship = load_covariates_and_kinship(args.pcs, args.kinship, lines)
    indicators = (haplotypes[:, None] == np.array(contrasts)[None, :]).astype(float)
    model = prepare_model(np.column_stack([np.ones(len(lines)), pcs, indicators]), kinship)
    print(f"Reading predictions for {len(lines)} genotypes and {len(levels)} haplotypes", flush=True)
    env, y = load_predictions(args.predictions, args.year, args.trait, lines)
    print(f"Fitting {len(env)} environments", flush=True)
    save_results(args, assignments, env, levels, contrasts, fit_environments(model, y))


if __name__ == "__main__":
    main()
