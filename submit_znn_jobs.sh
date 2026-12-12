#!/bin/bash
# Submit the ZNN runs. The clustering run of each mode waits for the activation-copula run, which trains the shared
# models (F, G) first, so the two never train the same model at once:
#   holdout activation copula   ->  holdout activation + clustering copula
#   submit  activation copula   ->  submit  activation + clustering copula (the submission)
# The holdout and submit chains use different model directories and run side by side.
set -e
cd $HOME/UCL/mlpz_cnn_deepset
h0=$(sbatch --parsable run_znn_nz.sh holdout 0)
h1=$(sbatch --parsable --dependency=afterany:$h0 run_znn_nz.sh holdout 1)
s0=$(sbatch --parsable run_znn_nz.sh submit 0)
s1=$(sbatch --parsable --dependency=afterany:$s0 run_znn_nz.sh submit 1)
echo "holdout: activation $h0, + clustering $h1 (after $h0)"
echo "submit:  activation $s0, + clustering $s1 (after $s0)"
