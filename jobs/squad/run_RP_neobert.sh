#!/bin/bash
#SBATCH --job-name=SQuAD-RP-neobert
#SBATCH --time=48:00:00
#SBATCH --partition=hard,electronic
#SBATCH --nodes=1                    # number of nodes
#SBATCH --ntasks-per-node=1             # crucial - only 1 task per node!
#SBATCH --gpus-per-task=1           # number of gpus per node
#SBATCH --cpus-per-task=16           # number of cpus per no
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err



source path/to/repos/PosNeoBERT/.venv/bin/activate

# 5. Execute the script

python path/to/repos/PosNeoBERT/scripts/evaluation/run_squad.py \
    --ckpt-path "path/to/JZlogs/NoRoPE_posbias_neobert/output_dir/70000/pytorch_model.bin" \
    --model-name RP-NeoBERT \
    --eval-batch-size 4

echo "Job completed."