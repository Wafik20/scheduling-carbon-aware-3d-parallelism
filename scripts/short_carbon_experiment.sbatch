#!/usr/bin/env bash
#SBATCH --clusters=gpu
#SBATCH --account=cs2731_2026f
#SBATCH --partition=a100
#SBATCH --qos=gpu-a100-s
#SBATCH --nodes=2
# Match the selected Pythia profile (job 4584856), including its IB-capable nodes.
#SBATCH --nodelist=gpu-n[40-41]
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --time=06:30:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --job-name=short-carbon
#SBATCH --output=short-carbon-%j.log
set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from project root}}"
source /etc/profile.d/lmod.sh
module load apptainer/1.4.0
exec .venv/bin/python scripts/short_carbon_experiment.py "${1:-validation}"
