#!/bin/bash
# Run znn_nz_challenge.ipynb headless on one GPU of a shared Perlmutter GPU node.
#   sbatch run_znn_nz.sh holdout          # held-out test, activation + clustering copula (the submission's)
#   sbatch run_znn_nz.sh submit           # the challenge submission, activation + clustering copula
#   sbatch run_znn_nz.sh holdout 0        # held-out test, activation copula only
#   sbatch run_znn_nz.sh submit 0         # submission files with the activation copula only
# The executed notebook is saved next to the original as znn_nz_challenge_<mode>[_clustering].ipynb.
# Models are cached under OUTPUT_ROOT, so a job that runs out of time can be resubmitted and resumes. The two
# variants share the models (F, G) and keep separate copulas and outputs (suffix _clustering); submit_znn_jobs.sh
# submits them in a safe order.
#SBATCH -A m5099_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --gpus 1
#SBATCH -c 32
#SBATCH -t 24:00:00
#SBATCH -J znn_nz
#SBATCH -o znn_nz_%j.out

export ZNN_MODE=${1:-holdout}
export ZNN_CLUSTERING=${2:-1}  # 1: with the clustering term (the submission), 0: without
TAG=""
[ "$ZNN_CLUSTERING" != "0" ] && TAG="_clustering"
# the spatial term's random Fourier features use numexpr's threads
export NUMEXPR_MAX_THREADS=${SLURM_CPUS_PER_TASK:-32} NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "mode ${ZNN_MODE}, clustering ${ZNN_CLUSTERING}, job ${SLURM_JOB_ID}"
cd $HOME/UCL/mlpz_cnn_deepset
$HOME/envs/pzdc/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=pzdc \
    --output znn_nz_challenge_${ZNN_MODE}${TAG}.ipynb znn_nz_challenge.ipynb
