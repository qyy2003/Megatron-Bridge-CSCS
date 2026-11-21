#!/bin/bash
# One-off copy of the project to the store as an xfer job (see tools/sync_to_store.sh).
#   sbatch tools/sync_to_store.sbatch                              copy
#   sbatch --export=ALL,DRY_RUN=1 tools/sync_to_store.sbatch       only report
#SBATCH --job-name=mbcscs-sync
#SBATCH --account=d135
#SBATCH --partition=xfer
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/capstor/store/cscs/userlab/d135/yqin/Megatron-Bridge-CSCS/sync-logs/slurm.out
srun /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS/tools/sync_to_store.sh
