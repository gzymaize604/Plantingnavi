# PlantingNavi

GECA-Net predicts crop phenotypes from genotype markers and daily weather. PlantingNavi provides analyses of spatial variation, environment-specific haplotype contrasts and gene contributions at fixed locations.

[PlantingNavi web application](http://www.plantnavi.cn:8081) · [中文说明](#中文说明)

## Run the 2023 maize ear weight example

From the project root, run

```sh
python example.py
```

[example.py](example.py) runs modules **02 → 03 → 04** on prepared predictions of maize ear weight (EW) for 1,050 genotypes at 391 locations. Module 01 is separate. The example needs no model training, pretrained weights or GPU.

Keep the nine example files in their respective `input/` directories. The launcher checks that the files are present and nonempty before starting. It runs four scripts in sequence and stops if a step fails. **Rerunning the example refreshes the 13 output files** in the three module-specific `result/` directories.

| Step | Script | Expected results |
| --- | --- | --- |
| [02 · Surface-based features](02.Surface-based%20features/) · Fig. 2 | `extract_adaptability_features.py` | 12 features per surface across seven surfaces, giving 84 features per genotype. Three files. |
| [03 · Haplotype contrasts](03.Environment-specific%20haplotype%20contrasts/) · Fig. 3 | `fit_reference_mlm.py` | 13 haplotypes of `Zm00001d016613` relative to Hap1 across 16,422 environments. Three files, including `effects.tsv`. |
| 03 · Weather associations | `weather_correlations.py` | 65,688 matched contrasts and 40 tests across four nonreference haplotypes and ten weather variables. Two files. |
| [04 · Haplotype contributions](04.Haplotype%20contributions%20at%20fixed%20locations/) · Fig. 5 | `explain_gene_effect.py` | Ridge decomposition of 410,550 genotype–location predictions into the location mean, contributions from three genes and a residual. Five files. |

### Setup

The CPU example was tested with Python 3.8.15. In a compatible environment, install the analysis dependencies with

```sh
python -m pip install numpy==1.24.3 pandas==2.0.3 scipy==1.10.1 scikit-learn==1.3.2 threadpoolctl==3.3.0 pyarrow==17.0.0 statsmodels==0.14.1
```

For [01 · GECA-Net](01.GECA-Net/), the full [requirements.txt](requirements.txt) also includes PyTorch. See [train.py](01.GECA-Net/train.py) and [predict.py](01.GECA-Net/predict.py) for the training and prediction entry points. Both accept `--help`.

### How the inputs connect

- **02** reads seven summaries of predictions across 42 sowing dates from `input/maize_2023_EW_summary.csv`.
- **03** uses individual sowing-date predictions, haplotype assignments, five genotype principal components and kinship. The weather step reads the newly generated `result/effects.tsv` and daily weather.
- **04** reads its own copy of the 95th percentile across sowing dates (`input/maize_2023_EW_P95.csv`), the gene list and haplotype assignments. The historical output name `line_site_q95.parquet` uses Q95 for the same percentile.

To run a single analysis or use your own data, follow the corresponding module guide. For new GECA-Net predictions, keep `line_id`, `lat`, `lon`, `sowing_date` and the predicted trait column, such as `EW_mean` or `YPP_mean`. Group each genotype's rows together and analyze one crop, trait and year at a time.

The analyses describe associations with model predictions and do not establish causal gene effects. Full study datasets, trained weights, marker selection, GWAS, plotting scripts and web application source code are outside this release.

## 中文说明

在项目根目录运行 `python example.py`，即可用 2023 年玉米穗重（EW）的预测数据依次运行 **02、03、04**。无需参数，也无需训练 01 的 GECA-Net 模型。首次运行前请按上方 [Setup](#setup) 安装分析依赖。

| 模块 | 输入 | 主要结果 |
| --- | --- | --- |
| [02 曲面特征](02.Surface-based%20features/) | 1 份逐播期预测汇总表 | 每个材料 7 张曲面，每张提取 7 个几何特征和 5 个形状主成分得分，共 84 项 |
| [03 环境特异性单倍型对比](03.Environment-specific%20haplotype%20contrasts/) | 逐播期预测、单倍型指派、群体结构、亲缘矩阵和逐日气象，共 5 份 | 先在 391 个地点 × 42 个播期估计各单倍型相对 Hap1 的效应，再用本次生成的效应表计算气象相关性 |
| [04 固定地点的单倍型贡献](04.Haplotype%20contributions%20at%20fixed%20locations/) | P95 曲面、基因清单、单倍型指派，共 3 份 | 按材料划分五折选择岭回归惩罚参数，将 410,550 个预测值分解为地点均值、3 个基因的贡献和残差 |

每个模块从自己的 `input/` 读取数据，结果写入同级 `result/`。脚本启动前会检查 9 份输入，缺少文件时会列出路径。**重复运行会更新同名结果**，02、03、04 分别生成 3、5、5 份文件。单独运行某个模块或更换数据时，请参阅对应目录的 README。

[01 GECA-Net](01.GECA-Net/) 的训练与预测需另行运行。单倍型分析反映的是与预测表型的统计关联，不能直接解释为基因功能验证。
