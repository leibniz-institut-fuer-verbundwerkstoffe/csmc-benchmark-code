# Analysis code: First European Interlaboratory Benchmark on C-SMC Squeeze-Flow Testing

Python pipeline that turns the raw press-force exports of the ten participating
institutions into the sanitized force-gap curves, the specimen tables, and all
statistics and figures of the article *The First European Interlaboratory
Benchmark on C-SMC Squeeze-Flow Testing: Statistical Evaluation of Precision
and Sources of Variability in Total Work of Compression*.

The data are published separately on Zenodo
(https://doi.org/10.5281/zenodo.24784123). This repository contains code only.

- **License:** MIT (see [LICENSE](LICENSE))
- **Citation:** see [CITATION.cff](CITATION.cff)
- **Contact:** Andreas Gebhard, Leibniz-Institut fuer Verbundwerkstoffe GmbH (IVW), Kaiserslautern, Germany

## Authors

- Andreas Gebhard, Leibniz-Institut für Verbundwerkstoffe GmbH (IVW), Kaiserslautern, Germany ([ORCID 0000-0001-6676-0270](https://orcid.org/0000-0001-6676-0270))
- Louis Schreyer, Karlsruhe Institute of Technology (KIT), Institute of Vehicle System Technology, Karlsruhe, Germany ([ORCID 0000-0002-4468-8367](https://orcid.org/0000-0002-4468-8367))
- Miro Duhovic, Leibniz-Institut für Verbundwerkstoffe GmbH (IVW), Kaiserslautern, Germany ([ORCID 0000-0003-1756-7495](https://orcid.org/0000-0003-1756-7495))
- Connie Qian, School of Mechanical, Aerospace and Civil Engineering, University of Sheffield, United Kingdom ([ORCID 0000-0002-0414-7099](https://orcid.org/0000-0002-0414-7099))
- Dominic Schommer, Leibniz-Institut für Verbundwerkstoffe GmbH (IVW), Kaiserslautern, Germany ([ORCID 0009-0004-1956-871X](https://orcid.org/0009-0004-1956-871X))
- Marcel Olma, Karlsruhe Institute of Technology (KIT), Institute of Vehicle System Technology, Karlsruhe, Germany ([ORCID 0009-0002-6831-9440](https://orcid.org/0009-0002-6831-9440))

## Acknowledgements

We thank the other 21 authors of the dataset and the article for their
contributions to the benchmark:

- Ton Peijs, WMG, University of Warwick, Coventry, United Kingdom ([ORCID 0000-0002-6686-6005](https://orcid.org/0000-0002-6686-6005))
- Florian Gortner, Leibniz-Institut für Verbundwerkstoffe GmbH (IVW), Kaiserslautern, Germany ([ORCID 0000-0001-5058-7610](https://orcid.org/0000-0001-5058-7610))
- Thomas Neumeyer, Leibniz-Institut für Verbundwerkstoffe GmbH (IVW), Kaiserslautern, Germany ([ORCID 0000-0002-4471-6110](https://orcid.org/0000-0002-4471-6110))
- Luise Kärger, Karlsruhe Institute of Technology (KIT), Institute of Vehicle System Technology, Karlsruhe, Germany ([ORCID 0000-0002-6534-6518](https://orcid.org/0000-0002-6534-6518))
- Martin Hohberg, SIMUTENCE GmbH, Karlsruhe, Germany ([ORCID 0000-0002-6617-9977](https://orcid.org/0000-0002-6617-9977))
- Hao Yuan, WMG, University of Warwick, Coventry, United Kingdom ([ORCID 0000-0002-4351-4568](https://orcid.org/0000-0002-4351-4568))
- Anna Julia Imbsweiler, Technical University of Munich (TUM), Garching, Germany ([ORCID 0009-0005-7753-8233](https://orcid.org/0009-0005-7753-8233))
- Sepehr Simaafrookhteh, Department of Materials Engineering, KU Leuven, Belgium ([ORCID 0000-0003-2000-1361](https://orcid.org/0000-0003-2000-1361))
- Jan Ivens, Department of Materials Engineering, KU Leuven, Belgium ([ORCID 0000-0002-2766-1381](https://orcid.org/0000-0002-2766-1381))
- Stepan V. Lomov, Department of Materials Engineering, KU Leuven, Belgium ([ORCID 0000-0002-8194-4913](https://orcid.org/0000-0002-8194-4913))
- Gerben Bieleman, University of Twente (UTW), Enschede, the Netherlands; ThermoPlastic composites Research Center (TPRC), Enschede, the Netherlands ([ORCID 0009-0008-0593-7480](https://orcid.org/0009-0008-0593-7480))
- Wouter Grouve, University of Twente (UTW), Enschede, the Netherlands; ThermoPlastic composites Research Center (TPRC), Enschede, the Netherlands ([ORCID 0000-0001-5513-9083](https://orcid.org/0000-0001-5513-9083))
- Francois Mahé, Arts et Métiers Institute of Technology, LAMPA, Angers, France ([ORCID 0000-0002-4815-8902](https://orcid.org/0000-0002-4815-8902))
- Christophe Binetruy, Nantes Université, Ecole Centrale Nantes, UMR 6183, Nantes, France ([ORCID 0000-0003-2294-6211](https://orcid.org/0000-0003-2294-6211))
- Andreas Kapshammer, Institute of Polymer Product Engineering, Johannes Kepler University (JKU) Linz, Austria ([ORCID 0000-0002-2035-8259](https://orcid.org/0000-0002-2035-8259))
- Dmitry S. Ivanov, Bristol Composites Institute, University of Bristol (UOB), United Kingdom ([ORCID 0000-0002-1687-8761](https://orcid.org/0000-0002-1687-8761))
- Jonathan P.-H. Belnoue, Bristol Composites Institute, University of Bristol (UOB), United Kingdom ([ORCID 0000-0003-4477-3470](https://orcid.org/0000-0003-4477-3470))
- Anatoly Koptelov, Bristol Composites Institute, University of Bristol (UOB), United Kingdom ([ORCID 0000-0001-9261-0372](https://orcid.org/0000-0001-9261-0372))
- Jakub Jakimow, Bristol Composites Institute, University of Bristol (UOB), United Kingdom ([ORCID 0009-0000-2451-3597](https://orcid.org/0009-0000-2451-3597))
- Yvonne Aitomäki, RISE Research Institutes of Sweden, Materials and Production, Sweden ([ORCID 0000-0002-2388-3358](https://orcid.org/0000-0002-2388-3358))
- Dimitra Ramantani, RISE Research Institutes of Sweden, Materials and Production, Sweden ([ORCID 0000-0003-0813-820X](https://orcid.org/0000-0003-0813-820X))

## Quick start

1. Download `csmc-benchmark-dataset.zip` from Zenodo and unpack it, for
   example in `~`. This gives the folder `~/csmc-benchmark-dataset` (the
   folder that contains `metadata/`, `raw/`, `results/`, ...).
2. Install the requirements:

   ```
   pip install -r requirements.txt
   ```

3. Tell the code where the data are and run it:

   ```
   export CSMC_DATA_DIR=~/csmc-benchmark-dataset          # Linux / macOS
   export CSMC_OUT_DIR=~/csmc-rerun                       # optional, see below
   python run_all.py
   ```

   On Windows (cmd): `set CSMC_DATA_DIR=C:\path\to\csmc-benchmark-dataset`;
   in PowerShell: `$env:CSMC_DATA_DIR = "C:\path\to\csmc-benchmark-dataset"`.

`CSMC_DATA_DIR` is required and has no default. If it is not set, or the folder
does not contain `metadata/` and `raw/`, the code stops immediately with an
error message instead of creating output folders in the wrong place. The
variable must be set in the same shell session in which you run the code, for
single stages as well as for `run_all.py`.

**Where the results go.** The inputs (test plans, raw press and
climate files) are always read from `CSMC_DATA_DIR`
and never modified. All derived files (sanitized curves, parsed climate series,
result tables, figures, log) are written to `CSMC_OUT_DIR`, which defaults to
`CSMC_DATA_DIR` (the run then overwrites the derived files of the dataset with
identical content). Set `CSMC_OUT_DIR` to an empty folder to reproduce
everything without touching the dataset. A complete run takes about 5
minutes on a desktop computer and writes about 60 MB.

`python run_all.py 07` starts at stage 07 (the outputs of the earlier stages
must exist in `CSMC_OUT_DIR`); `python run_all.py 02 05` runs stages 02 to 05.
Every stage can also be run on its own: `python 05-compute-work-integral.py`.

## Requirements

Tested with Python 3.12.7, numpy 1.26.4, pandas 2.2.2, scipy 1.13.1,
statsmodels 0.14.2, matplotlib 3.9.2, seaborn 0.13.2 and openpyxl 3.1.5
(pinned in `requirements.txt`).
The parsers and the curve processing use the standard library only.

## Stages

Stages run in numerical order; each reads the outputs of earlier stages from
`CSMC_OUT_DIR`. (There is no stage 14.) Inputs (`metadata/`, `raw/`) are relative to `CSMC_DATA_DIR`; everything else is relative to `CSMC_OUT_DIR`.

| Stage | Script | Reads | Writes |
|---|---|---|---|
| 01 | `01-merge-test-plan-metadata.py` | `metadata/test_plans/*.xlsx` | `results/01_test_plan_metadata.csv` |
| 02 | `02-parse-tare-crop-curves.py` | `raw/press_force/`, stage 01 | `processed/curves/<INST>/*.csv`, `results/02_specimens_postprocessed.csv` |
| 03 | `03-merge-clustering-metadata.py` | stages 01, 02 | `results/03_specimens_clustering.csv` |
| 04 | `04-add-test-sequence.py` | stage 03, test plans | `results/04_specimens_sequence.csv` |
| 05 | `05-compute-work-integral.py` | stage 04, `processed/curves/` | `results/05_specimens_with_work.csv` |
| 06 | `06-parse-climate-logger-data.py` | `raw/climate_logger/` | `processed/climate/*.csv`, `results/06_climate_summary.csv` |
| 07 | `07-compute-aging-estimates.py` | stage 05, stage 06 | `results/07_specimens_aging.csv`, `results/07_specimens_aging_ea_sweep.csv` |
| 08 | `08-qc-plot-postprocessed-curves.py` | `processed/curves/` | `figures/qc/*.png` |
| 09 | `09-virtual-experiments-closing-distance.py` | stage 05, curves | `results/09_virtual_experiments.csv`, `results/09_virtual_precondition1_check.csv`, `results/09_virtual_precondition1_summary.csv` |
| 10 | `10-work-per-volume-analysis.py` | stages 05, 09 | `results/10_*.csv`, `figures/*.png` |
| 11 | `11-aging-wpv-plot.py` | stages 05, 07 | `results/11_*`, `figures/aging_*.png`, `figures/qc/aging_vs_wpv_per_institution.png` |
| 12 | `12-roll-homogeneity-check.py` | stage 03, stage 10 (per-lab means) | `results/12_roll_homogeneity.csv` |
| 13 | `13-sequence-date-plot.py` | stage 05 | `results/13_sequence_daily_pooled.csv`, `figures/sequence_vs_date.png` |
| 15 | `15-roll-height-check.py` | stages 03, 05, 10 | `results/15_*.csv`, `figures/roll_height_boxplot.png` |
| 16 | `16-roll-institution-variance-components.py` | stages 03, 05, 10 | `results/16_*.csv` |
| 17 | `17-specimen-size-comparison.py` | stages 05, 10 (check) | `results/17_*.csv` |
| 18 | `18-specimen-height-mass-variability.py` | stages 03, 05 | `results/18_*.csv` |
| 19 | `19-virtual-depth-agreement.py` | stages 09, 10 | `results/19_*.csv` |
| 20 | `20-sequence-drift-sensitivity.py` | stages 05, 10 | `results/20_*.csv` |
| 21 | `21-aging-exposure-and-pooled-test.py` | stages 05, 07 | `results/21_*.csv` |
| 22 | `22-tum-variance-candidates.py` | stages 05, 10 (function) | `results/22_*.csv` |

Helper modules: `_paths.py` (all input and output locations),
`_readers.py` (the ten institution-specific raw-file parsers, taring, crop),
`_tables.py` (CSV writer; also writes an `.xlsx` copy of each table for
spreadsheet review), `_plotstyle.py` (figure style), `_log.py` (appends a line
per stage to `logs/pipeline.log`).

Each script starts with a header that documents its purpose, method, inputs,
and outputs. The columns of every output table are described in the dataset's
`datapackage.json`.

## Data selection

The selection is described in the article; the code applies it as follows.

- The tests in `_readers.EXCLUDED_TESTS` are skipped by stages 01 and 02.
- Files listed in an institution's `error.log` are skipped by stage 02.
- From stage 09 on, the institutions in `EXCLUDED_INSTITUTIONS` and the
  institution/specimen-size pairs in `EXCLUDED_INSTITUTION_SAMPLE_SIZE_PAIRS`
  are left out of all statistics; their curves are still processed.
- Specimens without a volume have no work per volume and drop out of the statistics.

## Reproducibility

- Stages are deterministic. The permutation tests of stages 12 and 15 use fixed
  seeds (20260907 and 20260908), the bootstrap and simulations of stage 16 use
  20260909, 20260910, 20260911 and 20260916, the laboratory bootstraps of stage 17 use seed 0, and stage 10 uses exact tests.
- Stages 12, 15 and 16 take one to four minutes each (100,000 permutations,
  1,000 bootstrap refits); the other stages run in seconds.
- Re-running on the published raw data reproduces the published curves and
  tables. Differences are limited to the last printed digit of some
  floating-point values, depending on the library versions.
- The file `logs/pipeline.log` of the dataset is the log of the run that
  produced the published result files.

## Repository layout

```
csmc-benchmark-code/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── run_all.py
├── 01-merge-test-plan-metadata.py ... 22-tum-variance-candidates.py
└── _paths.py  _readers.py  _tables.py  _plotstyle.py  _log.py
```

## Origin

The raw-file parsers and the domain-knowledge crop of the force-gap curves
derive from the consortium's `smc_benchmark` package by Louis Schreyer and
Marcel Olma (Karlsruhe Institute of Technology), reimplemented here as plain
standard-library Python. The pipeline and the statistical analysis were
developed at IVW. As stated in the article's AI usage statement, generative-AI
tools were used to help develop the data-processing and plotting pipeline; all
output was reviewed and edited by the authors.

## How to cite

Cite the article and, if you use this code, the software record
(`CITATION.cff`; GitHub shows a "Cite this repository" button).
