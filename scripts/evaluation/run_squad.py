import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from typing import Optional
import collections
import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    DefaultDataCollator,
    PretrainedConfig,
    PreTrainedModel
)
import yaml
from neobert.model import NeoBERTConfig, NeoBERTForQuestionAnswering, NeoBERTLMHead
from neobert.model.model_v2 import NeoBERTLMHead as OldNeoBERTLMHead
# from utils import NEOBERT_PATH, NOROPE_NEOBERT_PATH, POSBIAS_NEOBERT_PATH, NOREG_PATH, load_model_from_checkpoint
import argparse



def load_model_from_checkpoint(ckpt_path) :
    if ("posneobert" in ckpt_path.lower()) or ("pnb" in ckpt_path.lower()) :
        print("loading PosNeoBERT")
        with open("../conf/model/posneobert.yaml", "r") as f_in :
            config = yaml.safe_load(f_in)
        config["AP_embeddings"] = True
        config["posneobert"] = True
        config["num_hidden_layers"] = 12 if "pnb" not in ckpt_path else 6
        config["num_attention_heads"] = 12 if "pnb" not in ckpt_path else 6
        config["max_length"] = 512
        config["vocab_size"] = 30522
        config["norm_eps"] = float(config["norm_eps"])
        config["mixed_feed_forward"] = True if "noFFmix" not in ckpt_path else False
        config["attention_activation"] = "softmax" if "softpick" not in ckpt_path else "softpick"
        config["positional_embed_init"] = "random"
        config["positional_embed_init"] = "fixed" if "fixed" in ckpt_path else config["positional_embed_init"]
        config["relative_pos_bias"] = False if "posbias" not in ckpt_path else True
        config["untie_cls"] = True
        config["hidden_act"] = "swiglu"
        config["entropy_regularization_lambda"] = 0.01
        config["use_only_sem_for_decoding"] = True if "fulldecoding" not in ckpt_path else False
        config["rope"] = True if "rope" in ckpt_path else False
        config["hidden_act"] = "swiglu" if "swiglu" not in ckpt_path else "posbertswiglu"

        config["pos_size"] = 48 if "small" not in ckpt_path else 24
        config["hidden_size"] = 720


        config["pos_intermediate_size"] = 1536 
        config["intermediate_size"] = 3072

    else :
        print("loading NeoBERT")
        with open("/../conf/model/neobert.yaml", "r") as f_in :
            config = yaml.safe_load(f_in)
        config["AP_embeddings"] = True if (("NoRoPE" in ckpt_path) and ("posbias" not in ckpt_path)) else False
        config["num_hidden_layers"] = 6
        config["num_attention_heads"] = 6
        config["max_length"] = 512
        config["vocab_size"] = 30522
        config["norm_eps"] = float(config["norm_eps"])
        config["attention_activation"] = "softmax" if "softpick" not in ckpt_path else "softpick"
        # config["positional_embed_init"] = "2dim_cosine" if "random_encoding" not in ckpt_path else "random"
        config["relative_pos_bias"] = False if "posbias" not in ckpt_path else True
        config["untie_cls"] = False
        config["hidden_act"] = "swiglu"
        config["entropy_regularization_lambda"] = 0.01
        config["use_only_sem_for_decoding"] = False
        config["rope"] = False if "NoRoPE" in ckpt_path else True

        config["pos_intermediate_size"] = 1536
        config["intermediate_size"] = 3072

    try :
        neobertconfig = NeoBERTConfig(**config)
        model = NeoBERTLMHead(neobertconfig)
        ckpt= torch.load(ckpt_path)
        model.load_state_dict(torch.load(ckpt_path))
        return model
    except RuntimeError as e:
        print("failed 1")
    
    try :
        neobertconfig = NeoBERTConfig(**config)
        model = OldNeoBERTLMHead(neobertconfig)
        model.load_state_dict(torch.load(ckpt_path))
        return model
    except RuntimeError as e:
        print("failed 2")

    
    config["pos_intermediate_size"] = 4 * config.get("pos_size",0) 
    config["intermediate_size"] =  4 * config["hidden_size"] 
    neobertconfig = NeoBERTConfig(**config)


    try :
        # print("TRYING")
        neobertconfig = NeoBERTConfig(**config)
        model = NeoBERTLMHead(neobertconfig)
        # print("ici", ckpt["model.transformer_encoder.5.ffn.w12.weight"].shape)
        model.load_state_dict(torch.load(ckpt_path))
        return model
    except RuntimeError as e:
        print("failed 2")
        print(e)
    
    neobertconfig = NeoBERTConfig(**config)
    model = OldNeoBERTLMHead(neobertconfig)
    model.load_state_dict(torch.load(ckpt_path))
    return model



def main(model, model_name, tokenizer, max_length, doc_stride, eval_only, eval_batch_size):
        # 1. Setup Data and Tokenizer
    # Assuming standard WordPiece/BPE tokenizer compatibility. Change if NeoBERT uses a custom one.

    datasets = load_dataset("squad")

    # 2. Preprocessing Functions
    def prepare_train_features(examples):
        examples["question"] = [q.lstrip() for q in examples["question"]]
        tokenized_examples = tokenizer(
            examples["question"],
            examples["context"],
            truncation="only_second",
            max_length=max_length,
            stride=doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        # attention_mask = inputs["attention_mask"].to(model.device)

        # attention_mask = torch.where(attention_mask == 1, float(0.0), float("-inf"))

        sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
        offset_mapping = tokenized_examples.pop("offset_mapping")

        start_positions = []
        end_positions = []

        for i, offsets in enumerate(offset_mapping):
            input_ids = tokenized_examples["input_ids"][i]
            cls_index = input_ids.index(tokenizer.cls_token_id)
            sequence_ids = tokenized_examples.sequence_ids(i)
            sample_index = sample_mapping[i]
            answers = examples["answers"][sample_index]

            if len(answers["answer_start"]) == 0:
                start_positions.append(cls_index)
                end_positions.append(cls_index)
            else:
                start_char = answers["answer_start"][0]
                end_char = start_char + len(answers["text"][0])

                token_start_index = 0
                while sequence_ids[token_start_index] != 1:
                    token_start_index += 1

                token_end_index = len(input_ids) - 1
                while sequence_ids[token_end_index] != 1:
                    token_end_index -= 1

                if not (offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char):
                    start_positions.append(cls_index)
                    end_positions.append(cls_index)
                else:
                    while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                        token_start_index += 1
                    start_positions.append(token_start_index - 1)
                    while offsets[token_end_index][1] >= end_char:
                        token_end_index -= 1
                    end_positions.append(token_end_index + 1)

        tokenized_examples["start_positions"] = start_positions
        tokenized_examples["end_positions"] = end_positions
        return tokenized_examples

    def prepare_validation_features(examples):
        examples["question"] = [q.lstrip() for q in examples["question"]]
        tokenized_examples = tokenizer(
            examples["question"],
            examples["context"],
            truncation="only_second",
            max_length=max_length,
            stride=doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
        tokenized_examples["example_id"] = []

        for i in range(len(tokenized_examples["input_ids"])):
            sequence_ids = tokenized_examples.sequence_ids(i)
            context_index = 1 
            sample_index = sample_mapping[i]
            tokenized_examples["example_id"].append(examples["id"][sample_index])
            tokenized_examples["offset_mapping"][i] = [
                (o if sequence_ids[k] == context_index else None)
                for k, o in enumerate(tokenized_examples["offset_mapping"][i])
            ]

        return tokenized_examples

    # Apply preprocessing
    train_dataset = datasets["train"].map(prepare_train_features, batched=True, remove_columns=datasets["train"].column_names)
    validation_dataset = datasets["validation"].map(prepare_validation_features, batched=True, remove_columns=datasets["validation"].column_names)


    # 4. Training Arguments & Trainer
    args = TrainingArguments(
        output_dir=f"./SQuAD/3e-5/{model_name}",
        evaluation_strategy="no", 
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=eval_batch_size, # <-- Use the new parameter here        num_train_epochs=3,
        weight_decay=0.01,
        save_strategy="epoch",
        num_train_epochs=2,
        fp16=torch.cuda.is_available(), # Use mixed precision if GPU is available
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset if not eval_only else None,
        eval_dataset=validation_dataset,
        data_collator=DefaultDataCollator(),
        tokenizer=tokenizer,
    )

    # 5. Train
    if not eval_only:
        print("Starting training...")
        trainer.train()
        # Save the model explicitly after training finishes so you have a clean checkpoint
        trainer.save_model("./neobert-squad-final")

        print(f"Starting evaluation with batch size: {eval_batch_size}...")
    
    print("Evaluating...")
    # Force garbage collection and empty CUDA cache before heavy eval
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    predictions, _, _ = trainer.predict(validation_dataset)

    # 6. Evaluation Logic (SQuAD specific post-processing)
    start_logits, end_logits = predictions
    
    # We need the original validation dataset for evaluation
    eval_examples = datasets["validation"]
    eval_dataset = validation_dataset
    
    def postprocess_qa_predictions(examples, features, raw_predictions, n_best_size = 20, max_answer_length = 30):
        all_start_logits, all_end_logits = raw_predictions
        example_id_to_index = {k: i for i, k in enumerate(examples["id"])}
        features_per_example = collections.defaultdict(list)
        for i, feature in enumerate(features):
            features_per_example[example_id_to_index[feature["example_id"]]].append(i)

        predictions = collections.OrderedDict()

        for example_index, example in enumerate(examples):
            feature_indices = features_per_example[example_index]
            min_null_score = None 
            valid_answers = []
            
            context = example["context"]
            for feature_index in feature_indices:
                start_logits = all_start_logits[feature_index]
                end_logits = all_end_logits[feature_index]
                offset_mapping = features[feature_index]["offset_mapping"]

                cls_index = features[feature_index]["input_ids"].index(tokenizer.cls_token_id)
                feature_null_score = start_logits[cls_index] + end_logits[cls_index]
                if min_null_score is None or min_null_score < feature_null_score:
                    min_null_score = feature_null_score

                start_indexes = np.argsort(start_logits)[-1 : -n_best_size - 1 : -1].tolist()
                end_indexes = np.argsort(end_logits)[-1 : -n_best_size - 1 : -1].tolist()
                for start_index in start_indexes:
                    for end_index in end_indexes:
                        if (
                            start_index >= len(offset_mapping)
                            or end_index >= len(offset_mapping)
                            or offset_mapping[start_index] is None
                            or offset_mapping[end_index] is None
                        ):
                            continue
                        if end_index < start_index or end_index - start_index + 1 > max_answer_length:
                            continue

                        start_char = offset_mapping[start_index][0]
                        end_char = offset_mapping[end_index][1]
                        valid_answers.append(
                            {
                                "score": start_logits[start_index] + end_logits[end_index],
                                "text": context[start_char:end_char]
                            }
                        )
            
            if len(valid_answers) > 0:
                best_answer = sorted(valid_answers, key=lambda x: x["score"], reverse=True)[0]
            else:
                best_answer = {"text": "", "score": 0.0}
            
            predictions[example["id"]] = best_answer["text"]

        return predictions

    final_predictions = postprocess_qa_predictions(eval_examples, eval_dataset, (start_logits, end_logits))
    
    metric = evaluate.load("squad")
    formatted_predictions = [{"id": k, "prediction_text": v} for k, v in final_predictions.items()]
    references = [{"id": ex["id"], "answers": ex["answers"]} for ex in eval_examples]
    
    results = metric.compute(predictions=formatted_predictions, references=references)
    print("Evaluation Results:", results)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate NeoBERT on SQuAD")
    parser.add_argument("--ckpt-path", type=str, required=True, help="Path to the NeoBERT checkpoint (e.g., NOREG_PATH)")
    parser.add_argument("--model-name", type=str, required=True, help="Name of the model (e.g., PosBERT)")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only run evaluation")
    parser.add_argument("--eval-batch-size", type=int, default=4, help="Batch size for evaluation (lower this to prevent OOM)")

    args = parser.parse_args()

    tokenizer_checkpoint = "bert-base-uncased" 
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_checkpoint)
    
    if not args.eval_only : 
        neobert_model = load_model_from_checkpoint(args.ckpt_path).model
        print("CONFIG")
        print(neobert_model.config)
        model = NeoBERTForQuestionAnswering(neobert_model.config, neobert_model, use_previous_pos=True)
    else :
        config = NeoBERTConfig.from_pretrained(args.ckpt_path)
        model = NeoBERTForQuestionAnswering.from_pretrained(args.ckpt_path, config=config)

    max_length = 512
    doc_stride = 128
    

    main(model, args.model_name, tokenizer, max_length, doc_stride, args.eval_only, args.eval_batch_size)
         