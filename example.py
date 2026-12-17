"""Run the 2023 maize EW analyses in modules 02, 03 and 04 using their local inputs."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SURFACES = ROOT / "02.Surface-based features"
CONTRASTS = ROOT / "03.Environment-specific haplotype contrasts"
CONTRIBUTIONS = ROOT / "04.Haplotype contributions at fixed locations"

INPUTS = {
    SURFACES: ("maize_2023_EW_summary.csv",),
    CONTRASTS: ("assignments.tsv", "pcs.tsv", "kinship.tsv",
                "maize_2023_EW_predictions.parquet", "maize_2023_weather.parquet"),
    CONTRIBUTIONS: ("maize_2023_EW_P95.csv", "known_genes.tsv", "haplotype_assignments.tsv"),
}

# The weather analysis reads the effects written by the preceding fit.
STEPS = (
    (SURFACES / "extract_adaptability_features.py",
     ("EW_features_by_surface.csv", "EW_adaptability_features.csv",
      "EW_adaptability_features_meta.json")),
    (CONTRASTS / "fit_reference_mlm.py",
     ("effects.tsv", "environment_models.tsv", "model_summary.tsv")),
    (CONTRASTS / "weather_correlations.py",
     ("effects_weather.tsv", "weather_correlations.tsv")),
    (CONTRIBUTIONS / "explain_gene_effect.py",
     ("line_site_q95.parquet", "haplotype_site_effects.tsv", "selected_transcripts.tsv",
      "skipped_genes.tsv", "model_summary.tsv")),
)


def require_files(paths):
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.is_file() or not p.stat().st_size]
    if missing:
        raise SystemExit("Missing or empty example files:\n  " + "\n  ".join(missing))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Running the example refreshes the files in each module's result/ directory.",
    )
    parser.parse_args()

    # Check all inputs before updating any results.
    require_files([script for script, _ in STEPS] + [CONTRASTS / "reference_mlm_model.py"])
    require_files(folder / "input" / name for folder, names in INPUTS.items() for name in names)

    for i, (script, outputs) in enumerate(STEPS, 1):
        print(f"[{i}/{len(STEPS)}] {script.relative_to(ROOT)}", flush=True)
        # Use each module's own defaults, including its numerical library thread settings.
        run = subprocess.run([sys.executable, "-B", str(script)], cwd=ROOT)
        if run.returncode:
            raise SystemExit(f"{script.name} failed (exit code {run.returncode}). Stopping.")
        require_files(script.parent / "result" / name for name in outputs)

    print("2023 maize EW analyses complete. Results are in:")
    for folder in INPUTS:
        print(f"  {folder / 'result'}")


if __name__ == "__main__":
    main()
