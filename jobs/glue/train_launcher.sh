#!/bin/bash
#SBATCH --job-name=GLUE-Sweep
#SBATCH --time=2:00:00
#SBATCH -C h100
#SBATCH -A znb@h100
#SBATCH --qos qos_gpu_h100-t4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=24
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

################################################################################
# 1. CONFIGURATION & GRID DEFINITION
################################################################################
meta_task=glue
model=posbias_noreg_swiglu_png
ckpt=70000
num_ckpt=1
transfer_from_task=false
overwrite=false
mixed_precision=fp16
early_stopping=15
max_length=512
from_hub=false

# Argument overrides (if running manually)
# if [[ ! -z "$1" ]]; then meta_task=$1; fi

# Define the grid based on meta_task
if [[ "$meta_task" == "glue" ]]; then
    tasks=('stsb' 'mrpc' 'rte' 'qnli' 'mnli' 'cola' 'sst2' 'qqp')
    # lrs=(6e-6 1e-5 2e-5 3e-5 8e-6 5e-6)
    lrs=(6e-6 2e-5 5e-6)
    batch_sizes=(16 32 4)
    wds=(0.01 0.00001)
else
    tasks=('axb' 'axg' 'boolq' 'cb' 'copa' 'multirc' 'record' 'rte' 'wic' 'wsc')
    lrs=(6e-6 1e-5 2e-5 3e-5)
    batch_sizes=(4 8 16 32 64)
    wds=(0.01)
fi

# Path for the temporary argument mapping
ARG_FILE=".args_${model}_${meta_task}.txt"

################################################################################
# 2. SUBMISSION LOGIC (Runs only when executed locally)
################################################################################
if [[ -z "$SLURM_ARRAY_TASK_ID" ]]; then
    echo "Generating grid and submitting SLURM array..."
    
    # Clear old arg file
    > "$ARG_FILE"
    
    count=0
    for task in "${tasks[@]}"; do
        for batch_size in "${batch_sizes[@]}"; do
            for lr in "${lrs[@]}"; do
                for wd in "${wds[@]}"; do
                    for seed in 0; do
                        run_dir=$SCRATCH/finetune_tests/logs/$model/$meta_task/$ckpt/$mixed_precision/$early_stopping/$task/$batch_size/$lr/$wd/$seed/$transfer_from_task/$num_ckpt
                        
                        # Check if results exist
                        if [[ ! -f "$run_dir/all_results.json" || "$overwrite" = true ]]; then
                            # Write all params to one line in the arg file
                            echo "$meta_task $task $batch_size $lr $wd $seed $run_dir" >> "$ARG_FILE"
                            ((count++))
                        fi
                    done
                done
            done
        done
    done

    if [ $count -eq 0 ]; then
        echo "No jobs to run (all experiments found in $SCRATCH)."
        exit 0
    fi

    echo "Submitting $count tasks in ONE array job."
    # Submit THIS SAME FILE to SLURM as an array
    sbatch --array=1-$count%50 --export=ALL,ARG_FILE="$ARG_FILE" "$0"
    exit 0
fi

################################################################################
# 3. EXECUTION LOGIC (Runs only inside the SLURM worker)
################################################################################

# Extract parameters for THIS specific array index
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$ARG_FILE")
read -r m_task task b_size lr wd seed r_dir <<< "$LINE"

# Environment Setup
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
module load arch/h100
module load pytorch-gpu/py3/2.5.0
export PYTHONPATH=$WORK/repos/PosNeoBERT/src:$PYTHONPATH

echo "Job $SLURM_ARRAY_JOB_ID Task $SLURM_ARRAY_TASK_ID starting: $task, LR=$lr, BS=$b_size"

uv run $WORK/repos/PosNeoBERT/scripts/evaluation/run_glue.py \
    dataset=$m_task \
    task=$task \
    hydra.run.dir=$r_dir/hydra \
    wandb.mode=disabled \
    model.name=$model \
    model.from_hub=$from_hub \
    model.pretrained_config_path=$SCRATCH/tests/logs/$model/hydra/.hydra/config.yaml \
    model.pretrained_checkpoint_dir=$SCRATCH/tests/logs/$model \
    model.pretrained_checkpoint=$ckpt \
    model.num_checkpoints_to_merge=$num_ckpt \
    model.transfer_from_task=$transfer_from_task \
    trainer.dir=$r_dir \
    trainer.train_batch_size=$b_size \
    trainer.max_ckpt=0 \
    optimizer.hparams.lr=$lr \
    optimizer.hparams.weight_decay=$wd \
    id=${model}_${ckpt}_${task}_${b_size}_${lr}_${seed} \
    seed=$seed \
    tokenizer.max_length=$max_length \
    trainer.early_stopping=$early_stopping \
    trainer.mixed_precision=$mixed_precision \
    +flash_attention=false
