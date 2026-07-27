#!/bin/bash
#SBATCH --job-name=wetmamba_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=/home/john_lab/shared/Jay/logs/wetmamba_sweep_%A_%a.log
#SBATCH --error=/home/john_lab/shared/Jay/logs/wetmamba_sweep_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL

# One WetMamba run per array task — 5 runs no longer share one 48h walltime.
# no_temporal/no_mamba dropped (no-ops — see run_experiment_sweep.py note);
# replaced with no_detail_branch and full_finetune, the two real open
# architecture questions right now.
RUN_IDS=(
    wetmamba_full
    wetmamba_no_dag
    wetmamba_no_detail_branch
    wetmamba_no_pretrained
    wetmamba_full_finetune
)
RUN_ID=${RUN_IDS[$SLURM_ARRAY_TASK_ID]}

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO=/home/john_lab/shared/Jay/wetlands-mapping-with-geoai
DATA=/home/john_lab/shared/Jay/wetlands_data
TEST=/home/john_lab/shared/Jay/wetlands_testdata
SWEEP_OUT=/home/john_lab/shared/Jay/wetlands_data/sweep
HF_CACHE=/home/john_lab/shared/Jay/hf_cache

# ── Environment ───────────────────────────────────────────────────────────────
export HF_HOME=$HF_CACHE
export TRANSFORMERS_OFFLINE=1      # use pre-cached Prithvi weights
export PYTHONUNBUFFERED=1

mkdir -p /home/john_lab/shared/Jay/logs

# ── Pull latest code (array task 0 only, others wait briefly) ─────────────────
cd $REPO
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    git pull --ff-only
else
    sleep 30
fi

# ── Verify Prithvi cache exists ───────────────────────────────────────────────
if [ ! -d "$HF_CACHE/models--ibm-nasa-geospatial--Prithvi-EO-2.0-300M" ]; then
    echo "ERROR: Prithvi cache not found at $HF_CACHE"
    echo "Run this on the LOGIN node first (has internet):"
    echo "  python -c \"from transformers import AutoModel; AutoModel.from_pretrained('ibm-nasa-geospatial/Prithvi-EO-2.0-300M', trust_remote_code=True, cache_dir='$HF_CACHE')\""
    exit 1
fi

echo "================================================================"
echo "WetMamba Sweep — Job $SLURM_JOB_ID  Array task $SLURM_ARRAY_TASK_ID → $RUN_ID"
echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Repo: $REPO"
echo "Data: $DATA"
echo "Output: $SWEEP_OUT"
echo "================================================================"

python research_paper/run_experiment_sweep.py \
    --train-tiles $DATA/tiles \
    --test-tiles  $TEST/tiles \
    --output-root $SWEEP_OUT \
    --wetmamba-only \
    --run-id $RUN_ID \
    --num-workers 1 \
    -v

echo "================================================================"
echo "Run $RUN_ID finished — exit code $?"
echo "Results: $SWEEP_OUT/sweep_summary.json"
echo "================================================================"
