"""Read-only check of the prerequisites for historical freezing."""
from pathlib import Path
import sys
import platform


def main():
    print("Interpreter",sys.executable,platform.python_version(),platform.machine())
    paths = ["data/processed/sleep_quality_model_dataset.csv","reports/day8/metadata.json",
             "reports/day8/fold_assignments.csv","reports/day14/metadata.json",
             "reports/day14/counts.csv","reports/day14/overall.csv","reports/day14/estimates.csv"]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise SystemExit("Missing historical inputs. Restore these original files unchanged:\n"
                         +"\n".join(missing))
    from .develop import inputs
    *_, meta = inputs(paths[0], "reports", False)
    print("Historical profiles, groups, positives:",meta["profiles"],meta["groups"],meta["positives"])
    print("Native line ending adaptation:",meta["native_digest_differs"])
    print("Selection folds:",meta["folds"])
    print("Day 15 preflight passed")


if __name__ == "__main__":
    main()
