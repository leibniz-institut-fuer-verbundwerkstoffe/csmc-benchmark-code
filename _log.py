"""
_log.py -- tiny shared helper for the pipeline's human-readable log.

Every numbered stage calls log(...) a handful of times (once per
meaningful action, not per row/specimen) to append one short line to
the shared log file `logs/pipeline.log` in the output folder, e.g.:

    [2025-01-01 12:00:00] 08-qc-plot-postprocessed-curves: plotted all
    tared+cropped curves to figures/qc/harmonized_curves_by_institution.png
    for visual inspection.

The log is kept deliberately short and free of numeric dumps -- the CSV
outputs hold the actual per-stage data; the log is a plain-English
"what happened, when" trail.
"""
import datetime

from _paths import LOG_PATH


def log(message):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = "[%s] %s" % (ts, message)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)
