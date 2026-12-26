"""Replay the recovered low-dimensional verification studies.

The recovered source is unchanged. All generated files go to the
untracked reproduction folder, never the historical data directory.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "verification" / "paper1_source"
EXPERIMENTS = {
    "lifting": "exp1_boundary_lifting",
    "stability": "exp2_continuous_stability",
    "sampling": "exp3_sampling_stability",
    "dictionaries": "exp4_degree_convergence",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("full", "quick"), default="full")
    parser.add_argument("--only", nargs="+", choices=tuple(EXPERIMENTS),
                        default=list(EXPERIMENTS))
    args = parser.parse_args()
    output = ROOT / "reproduction" / ("paper1" if args.profile == "full" else "paper1_quick")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(*arguments):
        command = [sys.executable, *arguments]
        print(" ".join(map(str, command)), flush=True)
        subprocess.run(command, cwd=SOURCE, env=env, check=True)

    run("-m", "unittest", "discover", "-v")
    for name in args.only:
        run("-m", "experiments." + EXPERIMENTS[name], "--profile", args.profile,
            "--output", str(output))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
