# Environment-specific haplotype contrasts

`fit_reference_mlm.py` estimates the effect of each haplotype relative to a specified reference. Run it separately for each gene, trait and year. An environment is a location and sowing date within that year. The response is the GECA-Net prediction for that environment, before any aggregation across sowing dates.

The optional `weather_correlations.py` produces the numerical data for panels G–H and K–L. These scripts start from existing haplotype assignments. They exclude marker selection, GWAS, feature-level ANOVA, plotting and the joint ridge analysis in Figure 5.

## 2023 maize ear weight (EW) · Figure 3K–L

Run the commands in order from the project root. The first fits the mixed model. The second uses its effect estimates for the weather analysis. The example requires NumPy, pandas, SciPy, PyArrow and statsmodels.

```sh
python "03.Environment-specific haplotype contrasts/fit_reference_mlm.py"
python "03.Environment-specific haplotype contrasts/weather_correlations.py"
```

With no arguments, both scripts resolve `input/` and `result/` relative to their own directory. Each run refreshes that script's output files. After changing an input, rerun both steps to keep the weather results in sync with the fitted effects.

The example uses gene `Zm00001d016613`, transcript `Zm00001d016613_T002` and reference `Hap1` (400 genotypes). Each of 391 locations has 42 sowing dates from May 20 to June 30. The model uses all 1,050 genotypes and all 13 haplotypes in each of the 16,422 environments. The response is the predicted ear weight at each sowing date. The seven summary surfaces in module 02 aggregate over those dates.

| Example file in `input/` | Contents |
| --- | --- |
| `assignments.tsv` | 1,050 genotype assignments for the selected transcript |
| `pcs.tsv` | Five population structure PCs per genotype |
| `kinship.tsv` | A labeled 1,050 × 1,050 kinship matrix |
| `maize_2023_EW_predictions.parquet` | 17,243,100 predictions with genotype, latitude, longitude, sowing date and double-precision `EW_mean` |
| `maize_2023_weather.parquet` | 365 days at 391 locations, with ten weather variables. Only the second step reads this file. |

The fit produces 213,486 rows in `result/effects.tsv`, including the zero reference rows, plus `environment_models.tsv` and `model_summary.tsv`. The weather step retains Hap2–Hap5, with 312, 157, 56 and 51 genotypes, respectively. It writes 65,688 matched rows to `result/effects_weather.tsv` and 40 tests to `result/weather_correlations.tsv`. For panel L, select `Dew-Point-Temperature-2m_Mean-24h` in the `weather_factor` column.

We verified the example with the fitting script's default of four numerical library threads. Changing thread counts or numerical libraries can affect floating-point rounding, so keep these settings consistent when comparing output files byte for byte.

## Other inputs

Use the following formats for a custom analysis. CSV prediction files require NumPy, pandas and SciPy. Parquet input also requires PyArrow, and the weather analysis uses statsmodels.

| File | Format and required columns |
| --- | --- |
| `assignments.tsv` | Tab-separated `gene`, `transcript`, `sample`, `haplotype`. For the selected gene, supply one transcript and one row per assigned genotype. Omit unassigned genotypes. |
| `pcs.tsv` | Tab-separated `line_id`, `PC1` through `PC5`. |
| `kinship.tsv` | Symmetric positive semidefinite matrix, tab-separated, with sample IDs as the first row and first column. Use a distinct top-left label such as `sample`. |
| `predictions.csv` or `predictions.parquet` | `line_id`, `lat`, `lon`, `sowing_date` (YYYY-MM-DD) and `<trait>_mean`, such as `EW_mean` or `YPP_mean`. Group each genotype's rows together for streaming. |
| `weather.parquet` (optional) | Daily `date`, `loc`, `lat`, `lon`, optional `year`, and one numeric column per weather variable, including daylength. Each site needs consecutive daily rows, including the dates to be evaluated. |

The assignment table determines the analysis panel. Its `sample` IDs must match the `line_id` values and both kinship axes. The program aligns inputs by ID and requires the same unique set of location and sowing-date combinations for each assigned genotype. Exclude missing predictions before running the analysis by preparing a complete panel. Extra genotypes without assignments for the selected gene are ignored.

## Run with custom inputs

Run the following commands from the repository root for the 2023 panels. Use separate input and output paths for each analysis. Substitute the corresponding annual input files and year for subsequent analyses.

```sh
python "03.Environment-specific haplotype contrasts/fit_reference_mlm.py" --crop rice --gene LOC_Os01g07480 --trait YPP --year 2023 --reference Hap3 --assignments rice/assignments.tsv --pcs rice/pcs.tsv --kinship rice/kinship.tsv --predictions rice/predictions.csv --out results/rice_2023

python "03.Environment-specific haplotype contrasts/fit_reference_mlm.py" --crop maize --gene Zm00001d016613 --trait EW --year 2023 --reference Hap1 --assignments maize/assignments.tsv --pcs maize/pcs.tsv --kinship maize/kinship.tsv --predictions maize/predictions.csv --out results/maize_2023
```

For custom inputs, each explicit `--out` directory must be new or empty. The program reads predictions in chunks and holds the genotype-by-environment matrix in memory. The full rice prediction matrix alone occupies about 0.8 GiB in double precision.

## Model and outputs

At each environment, the fixed effects are an intercept, five genotype principal components and indicators for every nonreference haplotype, including rare categories. The random genetic background has covariance proportional to the kinship matrix. Residuals are independent within the model.

`reference_mlm_model.py` uses restricted maximum likelihood (REML) to estimate the residual-to-genetic variance ratio separately for every environment. It evaluates 51 points on the natural log scale from −10 to 15, then refines the local minima by golden-section search to a tolerance of 10⁻⁶. The model retains and flags boundary estimates. Generalized least squares gives the unpenalized fixed effects and their standard errors using the estimated variance components.

| Output | Interpretation |
| --- | --- |
| `effects.tsv` | One row per haplotype and environment. `effect_vs_reference` is the adjusted difference (haplotype minus reference) in the original trait units. The table includes standard errors, approximate 95% Wald intervals, genotype counts and validity flags. Reference rows are zero by definition. |
| `environment_models.tsv` | Variance components, ratio, REML objective and per-environment diagnostics. Environments with zero residual variation have `model_valid=False`. |
| `model_summary.tsv` | Panel and design sizes, fitting parameters, valid environment counts and boundary counts. |

## Optional weather analysis

```sh
python "03.Environment-specific haplotype contrasts/weather_correlations.py" --crop rice --effects results/rice_2023/effects.tsv --weather rice/weather.parquet --out results/rice_weather_2023

python "03.Environment-specific haplotype contrasts/weather_correlations.py" --crop maize --effects results/maize_2023/effects.tsv --weather maize/weather.parquet --out results/maize_weather_2023
```

The script averages weather over 120 days for rice or 100 days for maize, including the sowing day. It fills missing daily values with the mean across sites for that date, then with the annual mean. Incomplete windows use nearby valid window means within three days, then linear interpolation or the nearest valid endpoint. The script matches by exact coordinates and sowing date and reports the number of environments with complete weather.

Only valid models and nonreference haplotypes carried by **more than 50 genotypes** enter this step. `effects_weather.tsv` pairs the contrasts with window means in the input units. `weather_correlations.tsv` reports Spearman correlations across environments and Benjamini–Hochberg adjusted P values across all eligible contrasts and weather factors for the gene, trait and year. Use all ten weather variables to reproduce the adjustment in Figure 3, including air temperature for panel H and dew-point temperature for panel L.

Overlapping weather windows can make observations dependent. The reported P values do not account for this dependence. The correlations describe associations with predicted phenotypes and do not establish causality.
