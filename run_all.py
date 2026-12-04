"""
run_all.py -- run the whole pipeline in order.

    python run_all.py              # stages 01 ... 22
    python run_all.py 07           # start at stage 07 (earlier outputs must exist)
    python run_all.py 02 05        # run stages 02 to 05 only

Inputs and outputs are located through the environment variables
CSMC_DATA_DIR (required: root of the dataset) and CSMC_OUT_DIR (optional,
defaults to CSMC_DATA_DIR); see _paths.py and README.md. Stages run
in separate Python processes so that a stage that fails stops the run with
its own error message.
"""
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
STAGES = sorted(p for p in CODE_DIR.glob("[0-9][0-9]-*.py"))


def stage_number(path):
    return path.name[:2]


def main(argv):
    first = argv[0] if argv else STAGES[0].name[:2]
    last = argv[1] if len(argv) > 1 else STAGES[-1].name[:2]
    selected = [p for p in STAGES if first <= stage_number(p) <= last]
    if not selected:
        sys.exit(f"No stage between {first} and {last}.")
    t_all = time.time()
    for path in selected:
        print(f"\n=== {path.name} ===", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, str(path)], cwd=CODE_DIR)
        if result.returncode != 0:
            sys.exit(f"Stage {path.name} failed with exit code {result.returncode}.")
        print(f"--- {path.name} finished in {time.time() - t0:.1f} s", flush=True)
    print(f"\nAll {len(selected)} stages finished in {time.time() - t_all:.0f} s.")


if __name__ == "__main__":
    main(sys.argv[1:])
