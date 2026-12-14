#!/bin/bash
# Submit the ZNN runs from the repo root: the held-out test and the submission, side by side (they use different
# model directories).
set -e
cd "$(dirname "$0")"
h=$(sbatch --parsable run_znn_nz.sh holdout)
s=$(sbatch --parsable run_znn_nz.sh submit)
echo "holdout $h, submit $s"
