"""Fit one GECA-Net model for one trait and one holdout split."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from data import (TrialDataset, check_records, fit_scaler, read_genotypes,
                  read_table, read_weather, split_records, weather_windows)
from model import GenoWeatherModel, model_config


def default_endpoint(trait, cv):
    # The within-environment and environment-holdout runs used different windows.
    use_harvest = (trait in {"EW", "YPP"}) != (cv == 1)
    return "harvest_date" if use_harvest else "heading_date"


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    predictions, total = [], 0.0
    with torch.set_grad_enabled(training):
        for geno, weather, mask, target in loader:
            pred, _ = model(geno.to(device), weather.to(device), mask.to(device))
            loss = torch.nn.functional.mse_loss(pred, target.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            total += loss.item() * len(target)
            predictions.append(pred.detach().cpu())
    values = torch.cat(predictions).numpy()
    return total / len(values), values


def fit(model, train, monitor, epochs, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )
    best_loss, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, _ = run_epoch(model, train, device, optimizer)
        loss, _ = run_epoch(model, monitor, device)
        history.append(dict(epoch=epoch, train_mse=train_loss, monitor_mse=loss,
                            learning_rate=optimizer.param_groups[0]["lr"]))
        schedule.step(loss)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = deepcopy(model.state_dict())
        print(f"Epoch {epoch}: train MSE {train_loss:.6g}, monitor MSE {loss:.6g}", flush=True)
        if epoch - best_epoch >= 30:
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genotype", required=True, type=Path)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--weather", required=True, type=Path)
    parser.add_argument("--trait", required=True, choices=["DTT", "HD", "PH", "EW", "YPP"])
    parser.add_argument("--cv", required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--env-index", type=int, help="Zero-based sorted environment index for CV2/3")
    parser.add_argument("--end-date", choices=["heading_date", "harvest_date"],
                        help="Override the study's default endpoint column")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    args = parser.parse_args()
    if (args.cv == 1) != (args.env_index is None):
        parser.error("Specify --env-index only for CV2 and CV3, where it is required")
    if min(args.batch_size, args.epochs) < 1:
        parser.error("Batch size and epochs must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory")

    # PyTorch 1.12 on Windows can produce infinite Conv1d gradient norms on CPU.
    # Use native CPU kernels on that release. GPU training is unaffected.
    if torch.device(args.device).type == "cpu" and torch.__version__.startswith("1.12."):
        torch.backends.mkldnn.enabled = False
    torch.manual_seed(args.seed)
    endpoint = args.end_date or default_endpoint(args.trait, args.cv)
    genotypes = read_genotypes(args.genotype)
    required = ["line_id", "env_id", "sowing_date", endpoint, args.trait]
    raw = read_table(args.records, required)
    frame = raw.dropna(subset=[args.trait]).copy()
    if not np.isfinite(frame[args.trait].to_numpy(np.float32)).all():
        raise ValueError("Non-finite target values")
    check_records(frame, endpoint, genotypes)
    print(f"Records: {len(frame)}/{len(raw)} with {args.trait}. Endpoint: {endpoint}.")
    train, monitor, test = split_records(frame, args.cv, args.seed, args.env_index)
    if len(train) < args.batch_size:
        parser.error("Training drops incomplete batches. Reduce --batch-size.")
    print(f"Train: {len(train)}, monitor: {len(monitor)}, test: {len(test)}")
    if args.cv != 1:
        print(f"Held-out environment: {frame.iloc[test[0]].env_id}. Monitoring uses training rows.")

    weather, features = read_weather(args.weather)
    max_days = int((frame[endpoint] - frame.sowing_date).dt.days.max()) + 1
    windows = weather_windows(frame, weather, endpoint, max_days)
    mean, std = fit_scaler(windows, train)
    dataset = TrialDataset(frame, genotypes, windows, max_days, mean, std, args.trait)

    def loader(rows, training=False):
        return DataLoader(Subset(dataset, rows), batch_size=args.batch_size,
                          shuffle=training, drop_last=training)

    config = model_config(genotypes.shape[1], len(features), max_days)
    model = GenoWeatherModel(**config).to(args.device)
    history, best = fit(model, loader(train, True), loader(monitor), args.epochs, args.device)
    mse, pred = run_epoch(model, loader(test), args.device)
    observed = frame.iloc[test][args.trait].to_numpy(float)
    r = np.corrcoef(observed, pred)[0, 1] if observed.std() and pred.std() else np.nan
    print(f"Selected epoch: {best}. Held-out RMSE: {np.sqrt(mse):.6g}, Pearson r: {r:.6g}")

    args.output.mkdir(parents=True)
    torch.save({
        "model_config": config, "model_state_dict": model.cpu().state_dict(),
        "marker_names": genotypes.columns.tolist(), "weather_feature_cols": features,
        "weather_normalizer_mean": mean.tolist(), "weather_normalizer_std": std.tolist(),
        "data_config": {"target_col": args.trait, "last_date": endpoint},
        "cv": args.cv, "env_index": args.env_index, "seed": args.seed, "epoch": best,
    }, args.output / "model.pt")
    history.to_csv(args.output / "history.csv", index=False)
    split = frame[["line_id", "env_id"]].copy()
    split["split"] = "unused"
    for label, rows in (("train", train), ("monitor", monitor), ("test", test)):
        if label != "monitor" or args.cv == 1:
            split.loc[frame.index[rows], "split"] = label
    split.to_csv(args.output / "split.csv", index_label="input_row")
    result = frame.iloc[test][required].copy()
    result["pred"] = pred
    result.to_csv(args.output / "test.csv", index_label="input_row")


if __name__ == "__main__":
    main()
