"""
_tables.py

Shared helper for pipeline result outputs.

Every result table in results/ is written as .csv and as an .xlsx
workbook with the same name, via these two helpers. Downstream stages
read the .csv. Per-specimen curve files (processed/curves/*.csv) and
climate series (processed/climate/*.csv) are written as .csv only.
"""
import csv
from pathlib import Path

import pandas as pd


def write_table(df, csv_path, index=False, **to_csv_kwargs):
    """Write a pandas DataFrame to csv_path and an identically-named
    .xlsx workbook alongside it."""
    csv_path = Path(csv_path)
    df.to_csv(csv_path, index=index, **to_csv_kwargs)
    xlsx_path = csv_path.with_suffix(".xlsx")
    try:
        df.to_excel(xlsx_path, index=index, engine="openpyxl")
    except Exception as e:
        print(f"  WARNING: could not write xlsx twin {xlsx_path.name}: {e}")


def write_rows(rows, fieldnames, csv_path):
    """Write a list-of-dicts table via csv.DictWriter and an
    identically-named .xlsx workbook alongside it, in the same column
    order."""
    csv_path = Path(csv_path)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    xlsx_path = csv_path.with_suffix(".xlsx")
    try:
        df = pd.DataFrame(rows, columns=fieldnames)
        df.to_excel(xlsx_path, index=False, engine="openpyxl")
    except Exception as e:
        print(f"  WARNING: could not write xlsx twin {xlsx_path.name}: {e}")
