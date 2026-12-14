#!/bin/bash
# Run nz_challenge_results.ipynb headless on one GPU of a shared Perlmutter GPU node, from the directory it is submitted
# from (the repo root, whose znn the notebook uses: the copula on the latents of F_A, F_B and G):
#   sbatch run_znn_nz.sh holdout          # held-out test
#   sbatch run_znn_nz.sh submit           # the challenge submission
# The executed notebook is saved next to the original as nz_challenge_results_<mode>.ipynb. Models are cached under the
# notebook's OUTPUT_ROOT, so a job that runs out of time can be resubmitted and resumes.
#SBATCH -A m5099_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 12:00:00
#SBATCH -J znn_nz
#SBATCH -o znn_nz_%j.out

export ZNN_MODE=${1:-holdout}
echo "mode ${ZNN_MODE}, job ${SLURM_JOB_ID}, repo ${SLURM_SUBMIT_DIR:-$PWD}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
$HOME/envs/pzdc/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=pzdc \
    --output nz_challenge_results_${ZNN_MODE}.ipynb nz_challenge_results.ipynb
