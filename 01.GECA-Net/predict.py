"""Predict a single trait for supplied records, averaging one or more GECA-Net fits."""

import argparse
import inspect
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (TrialDataset, check_records, read_genotypes, read_table,
                  read_weather, weather_windows)
from model import GenoWeatherModel


def load_models(paths, markers, device):
    models = []
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    for path in paths:
        state = torch.load(path, **options)
        if state["marker_names"] != markers:
            raise ValueError(f"Marker names or order differ from training in {path}")
        metadata = (state["data_config"], state["weather_feature_cols"], state["model_config"])
        if models and metadata != reference:
            raise ValueError("All checkpoints must share the trait, feature order and model configuration")
        reference = metadata
        model = GenoWeatherModel(**state["model_config"])
        model.load_state_dict(state["model_state_dict"], strict=True)
        mean = np.asarray(state["weather_normalizer_mean"], dtype=np.float32)
        std = np.asarray(state["weather_normalizer_std"], dtype=np.float32)
        models.append((model.eval().to(device), mean, std))
    return models, reference


@torch.no_grad()
def predict_chunk(frame, genotypes, weather, models, metadata, batch_size, device):
    config, _, model_config = metadata
    endpoint, trait = config["last_date"], config["target_col"]
    check_records(frame, endpoint, genotypes)
    max_days = model_config["max_days"]
    windows = weather_windows(frame, weather, endpoint, max_days)
    predictions = []
    for model, mean, std in models:
        dataset = TrialDataset(frame, genotypes, windows, max_days, mean, std)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        parts = []
        for geno, daily, mask in loader:
            values, _ = model(geno.to(device), daily.to(device), mask.to(device))
            parts.append(values.cpu())
        predictions.append(torch.cat(parts).numpy())
    stacked = np.column_stack(predictions)
    if stacked.shape != (len(frame), len(models)) or not np.isfinite(stacked).all():
        raise ValueError("Incomplete or invalid predictions")
    output = f"{trait}_mean"
    if output in frame:
        raise ValueError(f"Input already contains output column {output}")
    frame[output] = stacked.mean(axis=1)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genotype", required=True, type=Path)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--weather", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, nargs="+", type=Path,
                        help="One or more trusted model.pt files from train.py")
    parser.add_argument("--output", required=True, type=Path, help="New prediction CSV")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.batch_size, args.chunk_size) < 1:
        parser.error("Batch size and chunk size must be positive")
    if args.output.exists():
        parser.error("Choose a new output file")
    if len(set(path.resolve() for path in args.checkpoints)) != len(args.checkpoints):
        parser.error("A checkpoint occurs more than once")

    genotypes = read_genotypes(args.genotype)
    models, metadata = load_models(args.checkpoints, genotypes.columns.tolist(), args.device)
    config, features, _ = metadata
    weather, _ = read_weather(args.weather, features)
    required = ["line_id", "env_id", "sowing_date", config["last_date"]]
    records = read_table(args.records, required, chunksize=args.chunk_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with records, partial.open("w", encoding="utf-8", newline="") as stream:
            for frame in records:
                output = predict_chunk(frame, genotypes, weather, models, metadata,
                                       args.batch_size, args.device)
                output.to_csv(stream, index=False, header=(count == 0), date_format="%Y-%m-%d")
                count += len(output)
        if not count:
            raise ValueError("No records to predict")
        partial.rename(args.output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Predicted {count} records with {len(models)} model(s) for {config['target_col']}.")


if __name__ == "__main__":
    main()
