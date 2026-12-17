# Surface-based features

For each genotype, `extract_adaptability_features.py` computes **12 features per surface**. Seven geometric descriptors measure the level, variation and spatial gradients of the surface. Five principal component (PC) scores describe its shape. The seven surfaces yield 84 features per genotype.

## 2023 maize ear weight (EW)

The example reads [`input/maize_2023_EW_summary.csv`](input/maize_2023_EW_summary.csv) relative to the script. Preserve the original precision of the summary values when editing the file. Run this command from the project root with NumPy, pandas, scikit-learn and threadpoolctl installed.

```sh
python "02.Surface-based features/extract_adaptability_features.py"
```

The input has 410,550 rows, one for each combination of 1,050 maize genotypes and 391 grid points. Each row contains `line_id`, `lat`, `lon` and seven summaries of **predicted** ear weight across 42 sowing dates at that location.

| Column | Summary across sowing dates |
| --- | --- |
| `EW_zmax` | Maximum |
| `EW_zmin` | Minimum |
| `EW_zmean` | Mean |
| `EW_zmedian` | Median |
| `EW_zp95` | 95th percentile (P95) |
| `EW_zp05` | 5th percentile (P05) |
| `EW_zstd` | Sample standard deviation |

For each genotype, the 391 values in each summary column form one spatial surface. The example writes three files to **`result/` beside the script**, regardless of the working directory.

- `result/EW_features_by_surface.csv` contains 12 features for each of the 7,350 genotype–surface pairs. Filter `summary` to `zp95` to obtain one row per genotype for the 95th percentile surface.
- `result/EW_adaptability_features.csv` combines all 84 features in one row per genotype.
- `result/EW_adaptability_features_meta.json` records the panel size, locations retained, imputed cells and PCA explained variance ratios.

Running the example again refreshes these three files. To keep a separate run, pass `--out` with a new or empty directory.

## Using other inputs

Specify one crop, trait and year per run. Use a new or empty output directory.

**From daily predictions** · Supply a CSV with `line_id`, `lat`, `lon`, `sowing_date` (YYYY-MM-DD) and `<TRAIT>_mean`. Each observed genotype and location must have one finite prediction for each distinct sowing date in the file. The original panels had 42 dates for maize and 123 for rice. Row order is arbitrary.

```sh
python "02.Surface-based features/extract_adaptability_features.py" --crop maize --year 2023 --trait EW --predictions predictions.csv --out results/maize_2023_EW_from_predictions
```

**From precomputed surfaces** · Supply a CSV or gzip-compressed CSV with one row per genotype and grid point. Include `line_id`, `lat`, `lon` and the seven columns above with the appropriate trait prefix. Use either `zp95` and `zp05` or the archived names `zq95` and `zq05`. Both pairs represent the same percentiles. The output preserves the input naming convention. Select a single annual table before running.

```sh
python "02.Surface-based features/extract_adaptability_features.py" --crop rice --year 2023 --trait YPP --surface YPP_surface_points.csv --out results/rice_2023_YPP
```

## Output files

| File | Contents |
| --- | --- |
| `<TRAIT>_surface_points.csv` | Generated from daily predictions. Each row records the number of sowing dates and their maximum, minimum, mean, median, 95th percentile, 5th percentile and sample SD. Column suffixes are `n_sowing`, `zmax`, `zmin`, `zmean`, `zmedian`, `zq95`, `zq05` and `zstd`. The Q95 column feeds the [Figure 5 model](../04.Haplotype%20contributions%20at%20fixed%20locations/). |
| `<TRAIT>_features_by_surface.csv` | One row per `line_id` and `summary`, with seven geometric features and `PC1` through `PC5`. |
| `<TRAIT>_adaptability_features.csv` | The same values in one row per `line_id` with 84 features. For the EW example, `g_grad_mean` and `PC2` on the `zp95` surface become `EW_zp95_g_grad_mean` and `PC_EW_zp95_2`. |
| `<TRAIT>_adaptability_features_meta.json` | Processing mode, panel size, number of retained locations, imputed cells and explained variance ratios of the five PCs for each statistic. |

## Feature definitions

Quantiles use linear interpolation at rank `(n − 1)q` with zero-based indexing. Sowing-date SD uses the sample denominator `n − 1`. The spatial SD below uses the population denominator.

| Feature | Output suffix | Definition |
| --- | --- | --- |
| G1 | `g_mean` | Spatial mean |
| G2 | `g_std` | Spatial standard deviation |
| G3 | `g_range` | Spatial maximum minus minimum |
| G4 | `g_cv` | G2 divided by the absolute value of G1 |
| G5 | `g_grad_mean` | Mean gradient magnitude |
| G6 | `g_grad_max` | Maximum gradient magnitude |
| G7 | `g_curv_mean` | Mean absolute discrete Laplacian |
| PC1–PC5 | `PC1`–`PC5` | Scores on the first five principal components of normalized surface shape, fitted separately for each summary across genotypes |

Use a regularly spaced latitude–longitude grid. The original spacing was 0.5°. Differences use unit steps on the sorted latitude and longitude axes. The script leaves unobserved cells empty and summarizes finite NumPy derivative values after differencing. Central differences may be defined even when the central cell is empty. Gradients are in trait units per grid step. G5–G7 remain missing for surfaces with fewer than six valid cells or no finite derivatives.

For each statistic, PCA retains locations observed in at least 80% of the panel and fills remaining gaps with the location mean. Each genotype's surface is min–max scaled and each location is standardized across genotypes. Constant rows or columns map to zero at their respective steps. The script fits five PCs by full SVD. The scores describe this panel. Different years have separate fits and their PC signs or directions can differ. If using these features for prediction, fit preprocessing and PCA on training data only.

## Numerical precision

- Daily predictions are read as float32 to match the study's routine surface inputs. By default, the mean and sample SD use double precision and centered deviations. This avoids loss of precision when predictions vary little across dates. The input is scanned twice, and a genotype–location by sowing-date array is held in memory.
- For comparisons with the original rice summaries, use `--legacy-rice` with `--predictions`. This restores the original chunk sums and difference of moments, which can yield zero SD for low-variance groups. Use the default for new analyses. With `--surface`, rice extrema are read as float32 to recover the precision used before CSV export.
- Use `--float64` to keep the full precision of supplied values. This option reproduces the precision used for the 2025 maize EW Q95 input to Figure 5. It cannot be combined with `--legacy-rice`.
- Reusing a surface preserves its original summaries. If individual predictions have been replaced or filled, recompute the surfaces from the updated daily data to include those changes.
