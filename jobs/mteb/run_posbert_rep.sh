#!/bin/bash
#SBATCH --job-name=MTEB-pnb-replacepos
#SBATCH --time=48:00:00
#SBATCH --partition=hard
#SBATCH -w motorhead
#SBATCH --nodes=1                    # number of nodes
#SBATCH --ntasks-per-node=1             # crucial - only 1 task per node!
#SBATCH --gpus-per-task=1           # number of gpus per node
#SBATCH --cpus-per-task=16           # number of cpus per no
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

echo test

###################
model=posbias_noreg_swiglu_pnb
ckpt=70000
overwrite_results=false
instructions_query=/home/lequeu/repos/PosNeoBERT/conf/mteb_task_to_instruction_query.json
instructions_corpus=/home/lequeu/repos/PosNeoBERT/conf/mteb_task_to_instruction_corpus.json
max_len=512
tasks_to_run=all
###################

source /home/lequeu/repos/PosNeoBERT/.venv/bin/activate

which python 

python /home/lequeu/repos/PosNeoBERT/scripts/evaluation/run_mteb.py \
    mteb.batch_size=32 \
    mteb.output_folder=/data/lequeu/JZlogs/$model/mteb/$ckpt/$max_len/previous_pos \
    model.pretrained_config_path=/data/lequeu/JZlogs/$model/hydra/.hydra/config.yaml \
    model.pretrained_checkpoint_dir=/data/lequeu/JZlogs/$model \
    model.pretrained_checkpoint=$ckpt \
    mteb.overwrite_results=$overwrite_results \
    mteb.task_type=$tasks_to_run \
    mteb.use_previous_pos=true \
    tokenizer.max_length=$max_len \
    tokenizer.pretrained_model_name_or_path=bert-base-uncased \
    tokenizer.vocab_size=30522 \
    mteb.max_length=$max_len \
    mteb.tasks_to_instructions_query=$instructions_query \
    mteb.tasks_to_instructions_corpus=$instructions_corpus \
