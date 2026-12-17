# Haplotype contributions at fixed locations

`explain_gene_effect.py` fits all included genes jointly by ridge regression.
It decomposes the predicted 95th percentile across sowing dates (P95) at
each location into a location baseline, gene-specific haplotype contributions
and a residual. These are statistical associations with model predictions.
They do not establish causal gene effects.

## 2023 maize ear weight (EW) · Figure 5H–J

Run the following command from the project root with NumPy, pandas, SciPy, scikit-learn, threadpoolctl and PyArrow installed.

```sh
python "04.Haplotype contributions at fixed locations/explain_gene_effect.py"
```

With no arguments, the script reads three files in `input/` and writes five tables to `result/`. Both directories are relative to the script. Running the example again refreshes the five tables.

| File in `input/` | Contents |
| --- | --- |
| `maize_2023_EW_P95.csv` | `line_id`, `lat`, `lon` and `EW_zp95` from the 2023 maize summary in module 02. Each of the 410,550 rows gives the 95th percentile of predicted EW across 42 sowing dates for one genotype at one location. |
| `known_genes.tsv` | Nine distinct EW genes from the union across 2023–2025. The same gene list is used for each year. |
| `haplotype_assignments.tsv` | 3,150 calls for 1,050 genotypes at three genes. Six genes lack haplotype assignments and are listed in `skipped_genes.tsv`. |

The full panel of 391 locations is used to select the penalty. The example selects α = 1. All three genes enter the model together, with 13 haplotypes for `Zm00001d016613`, 6 for `Zm00001d037317` (FEA4) and 44 for `Zm00001d043845`. Each gene's contribution is centered on its mean across assigned genotypes at that location.

To inspect Figure 5H–J, filter `result/line_site_q95.parquet` to `lat = 37.5` and `lon = 114.0`. Panel H uses all 1,050 rows. The two genotypes highlighted in the decomposition are `F349_X_MG_1533` (A) and `MG_511_X_MG_1530` (B). The output filename and the `metric` field retain the historical label `q95` for P95.

## Other inputs

Run one crop, trait and year at a time. Supply the full panel of genotypes
and locations for penalty selection.

| Argument | Format | Required columns |
| --- | --- | --- |
| `--surface` | CSV or Parquet | `line_id`, `lat`, `lon` and exactly one of `<TRAIT>_zp95` or `<TRAIT>_zq95` |
| `--genes` | TSV | `trait`, `gene` |
| `--haplotypes` | TSV | `crop`, `gene`, `transcript`, `sample`, `haplotype` |

- Use the annual `<TRAIT>_surface_points.csv` from [Surface-based features](../02.Surface-based%20features/)
  or an equivalent table with one row per genotype and location. The year
  labels the run. Supply only that year's predictions. For the 2025 maize
  EW analysis, the original Q95 cache used the 0.95 quantile of the
  double-precision sowing-date predictions with linear interpolation.
  To regenerate this input, pass `--float64` to the surface script.
- Supply one crop's union of functionally characterized genes and their homologs
  from the 2023–2025 association results. The script filters by trait and
  collapses repeated gene IDs across loci and years. Use the same list each year.
- Match `sample` exactly to `line_id`, including any hybrid separators and leading
  zeros. Each gene must have one transcript and at most one call per sample.
  Use the same gene-specific haplotype labels across years. Omit an unassigned
  call or leave the haplotype field empty. The text `Unassigned` would be
  interpreted as a haplotype label.
- Genes with no matching calls are skipped. Each included gene must have
  at least two observed haplotypes. Extra samples are ignored. Genotypes
  without a call for a given gene receive a zero contribution for that gene.

## Run with custom inputs

Run these commands from the project root with your own files.
Use a new or empty directory for each explicit `--out` argument.

```bash
python "04.Haplotype contributions at fixed locations/explain_gene_effect.py" --crop rice --trait YPP --year 2023 --surface inputs/rice/2023/YPP_surface_points.csv --genes inputs/rice/known_genes.tsv --haplotypes inputs/rice/haplotype_assignments.tsv --out results/rice/2023_YPP
python "04.Haplotype contributions at fixed locations/explain_gene_effect.py" --crop maize --trait EW --year 2023 --surface inputs/maize/2023/EW_surface_points.csv --genes inputs/maize/known_genes.tsv --haplotypes inputs/maize/haplotype_assignments.tsv --out results/maize/2023_EW
```

## Estimation

The script centers haplotype indicators by their frequencies among assigned
genotypes in the full panel. A missing call yields an all-zero block.
Five shuffled folds hold out entire genotypes across all locations
(`random_state=2023`). Each fit estimates an unpenalized intercept and a
separate set of coefficients per location. The penalty minimizing the
sum of held-out squared errors across folds and locations is selected
from 0.1, 1, 10, 100 and 1000. The script refits all locations with this
shared penalty using all valid predictions.

At each location, the script subtracts the mean contribution among genotypes
with both a haplotype call and a valid prediction for that location.
The location baseline is the mean of all valid P95 predictions there.
The residual captures the remaining deviation from that baseline.

## Outputs and figure panels

- `line_site_q95.parquet` contains one row per valid prediction. The script
  checks `phenotype = site_mean + gene_total + remainder` to within `1e-8`.
  Here `phenotype` is predicted P95, `hap_<gene>` records the call and
  `gene_<gene>` gives its contribution in trait units.
- `haplotype_site_effects.tsv` lists the centered effect of each haplotype
  at each location. `n_lines` counts carriers in the panel.
- `selected_transcripts.tsv` and `skipped_genes.tsv` record the selection.
- `model_summary.tsv` records counts, the selected penalty, reconstruction
  error, in-sample R² and the R² from the folds used to choose the penalty.
  The latter compares errors with the training-fold location means and
  does not measure prediction accuracy in independent field trials.

In Figure 5C and 5H, the horizontal axis is `gene_total` and the vertical
axis is `vs_site_mean` (predicted P95 minus the location baseline).
The decomposition panels display individual `gene_<gene>` values and
`remainder`. In rice, **Others** sums contributions from the 56 included genes
other than OsEPFL7, WFSL1, Ghd7, OsASN1 and Gn1a. All three included maize
genes are displayed individually. The code generates the underlying tables
for these panels. Weather comparisons and plotting are outside its scope.
