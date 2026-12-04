"""
_paths.py -- single place where every input and output location is defined.

The code and the data live in two separate repositories. The pipeline
has no default data location: you MUST point it at the dataset with the
environment variable CSMC_DATA_DIR (the root of the dataset, i.e. the
folder that contains `metadata/`, `raw/`, `processed/`, `results/` and
`figures/`):

    export CSMC_DATA_DIR=/path/to/csmc-benchmark-dataset      # Linux/macOS
    set CSMC_DATA_DIR=C:\\path\\to\\csmc-benchmark-dataset       # Windows cmd
    $env:CSMC_DATA_DIR = "C:\\path\\to\\csmc-benchmark-dataset"   # Windows PowerShell

If CSMC_DATA_DIR is not set, or the folder does not contain `metadata/` and
`raw/`, importing this module stops with an error message (so that no
empty output folders are created in a wrong place).

Inputs (metadata, raw press-force exports, raw climate-logger exports) are
always read from CSMC_DATA_DIR. Derived files (parsed curves, parsed
climate series, result tables, figures, log) are written to CSMC_OUT_DIR,
which defaults to CSMC_DATA_DIR. Set CSMC_OUT_DIR to a different (empty)
folder to re-run the whole pipeline without touching the published
dataset; every stage reads the outputs of the earlier stages from there.
"""
import os
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent

_data_dir_env = os.environ.get("CSMC_DATA_DIR")
if not _data_dir_env:
    sys.exit("CSMC_DATA_DIR is not set. Set it to the root of the dataset "
             "(the folder containing metadata/ and raw/), e.g. "
             "export CSMC_DATA_DIR=~/csmc-benchmark-dataset  (see README.md).")
DATA_DIR = Path(_data_dir_env).expanduser().resolve()
if not ((DATA_DIR / "metadata").is_dir() and (DATA_DIR / "raw").is_dir()):
    sys.exit(f"CSMC_DATA_DIR={DATA_DIR} does not contain metadata/ and raw/. "
             "Point it at the root of the dataset (see README.md).")
OUT_DIR = Path(os.environ.get("CSMC_OUT_DIR", DATA_DIR)).expanduser().resolve()

# ---- inputs (read-only) ------------------------------------------------
METADATA_DIR = DATA_DIR / "metadata"
TESTPLAN_DIR = METADATA_DIR / "test_plans"
RAW_PRESS_DIR = DATA_DIR / "raw" / "press_force"
RAW_CLIMATE_DIR = DATA_DIR / "raw" / "climate_logger"

# ---- outputs -----------------------------------------------------------
CURVES_DIR = OUT_DIR / "processed" / "curves"
CLIMATE_DIR = OUT_DIR / "processed" / "climate"
RESULTS_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "figures"
QC_PLOT_DIR = PLOT_DIR / "qc"
LOG_PATH = OUT_DIR / "logs" / "pipeline.log"
