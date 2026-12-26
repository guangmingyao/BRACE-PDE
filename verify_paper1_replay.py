"""Compare a full recovered Paper 1 replay with the archived numerical records."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "verification" / "paper1_verification" / "csv"


def compare(ref, new):
    a, b = pd.read_csv(ref), pd.read_csv(new)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return len(a), False, "shape or column mismatch"
    issues, notes = [], []
    for col in a:
        if not is_numeric_dtype(a[col]) or is_bool_dtype(a[col]):
            if not a[col].equals(b[col]):
                issues.append(col)
            continue
        equal = np.isclose(a[col], b[col], rtol=1e-7, atol=1e-10, equal_nan=True)
        if equal.all():
            continue
        if col == "max_spatial_rms_time" and "max_spatial_rms_estimate" in a:
            # A time of maximum error is meaningless for roundoff-only errors.
            tiny = (a["max_spatial_rms_estimate"] < 1e-12) & (b["max_spatial_rms_estimate"] < 1e-12)
            if (equal | tiny).all():
                notes.append("roundoff-level maximizing times")
                continue
        if col == "error" and {"tolerance", "passed"}.issubset(a.columns):
            # Check estimates (e.g. finite differences) need to satisfy the
            # recorded tolerances, not be identical across floating-point builds.
            if a["passed"].all() and b["passed"].all() and (a[col] <= a["tolerance"]).all() and (b[col] <= b["tolerance"]).all():
                notes.append("verification errors within recorded tolerances")
                continue
        issues.append(col)
    if issues:
        return len(a), False, "different: " + ", ".join(issues)
    return len(a), True, "; ".join(notes) or "match within tolerance"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=ROOT / "reproduction" / "paper1" / "csv",
                   help="Root of regenerated CSV files from the full profile")
    args = p.parse_args()
    failures = 0
    for ref in sorted(ARCHIVE.rglob("*.csv")):
        rel = ref.relative_to(ARCHIVE)
        new = args.path / rel
        if not new.is_file():
            print(f"MISSING: {rel}")
            failures += 1
            continue
        rows, passed, note = compare(ref, new)
        print(f"{'PASS' if passed else 'FAIL'}: {rel} ({rows} rows) -- {note}")
        failures += not passed
    if failures:
        raise SystemExit(f"{failures} file comparison(s) failed.")
    print("All archived CSV comparisons passed.")


if __name__ == "__main__":
    main()
