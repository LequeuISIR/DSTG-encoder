from datasets import load_dataset
import numpy as np
import torch
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import json

from tqdm import tqdm

from transformers import AutoTokenizer

from utils import NEOBERT_PATH, NOROPE_NEOBERT_PATH, NOREG_PATH, NOBIAS_NOREG_PATH, STRONGREG_PATH, POSBIAS_NEOBERT_PATH, FULLDECODING_PATH, load_model_from_checkpoint


from datasets import load_dataset
from transformers import AutoTokenizer

def get_structural_dataset(dataset_name, n, tokenizer, text_column="text"):
    # Using streaming=True so we don't download a massive dataset just to get n examples
    dataset = load_dataset(dataset_name, "wikitext-103-v1", split="train", streaming=True)

    output_texts = []
    token_buffer = []
    
    for item in dataset:
        # Extract text and tokenize it
        text = item[text_column]
        tokens = tokenizer.encode(text, add_special_tokens=False)
        token_buffer.extend(tokens)
        
        # Continuously slice exactly 512 tokens from the buffer
        while len(token_buffer) >= 512:
            chunk = token_buffer[:512]
            token_buffer = token_buffer[512:]
            
            # Decode the exact token chunk back to a string
            decoded_text = tokenizer.decode(chunk)
            output_texts.append(decoded_text)
            
            if len(output_texts) == n:
                print("loaded dataset.")
                return output_texts
                
    # Fallback if the dataset runs out before reaching n
    print(f"Dataset exhausted. Only extracted {len(output_texts)} texts.")
    return output_texts

# Example usage:
# texts = get_fixed_token_texts("wikitext", n=10, text_column="text", tokenizer_name="gpt2")


import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

def probe_positional_info(model, tokenizer, texts, device="cpu", max_length=512, prob_pos=True, prob_sem=True, prob_all=True, seed=42):
    """
    Probing of absolute position with batched processing.
    """
    model.eval()
    print("Starting probing process...")
    print(f"processing {len(texts)} texts")
    
    all_hidden_states_list = None
    all_input_ids = []
    all_attention_masks = []
    
    # 1. Process in batches
    for i in tqdm(range(0, len(texts), 16)):
        batch_texts = texts[i:i + 16]
        
        # Enforce max_length padding so all batches have identical sequence lengths for concatenation
        inputs = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            padding="max_length", 
            truncation=True, 
            max_length=max_length
        ).to(device)
        
        input_ids = inputs["input_ids"].to("cuda")
        attention_mask = inputs["attention_mask"].to("cuda")

        
        additive_attention_mask = torch.where(attention_mask == 1, float(0.0), float("-inf"))
        
        model = model.to("cuda")
        with torch.no_grad():
            outputs = model(input_ids, additive_attention_mask)
            hidden_states = outputs["all_hidden_states"]
            
            # Initialize the list structure on the first batch
            if all_hidden_states_list is None:
                all_hidden_states_list = [[] for _ in range(len(hidden_states))]
            
            # Move to CPU immediately to prevent GPU memory saturation
            for layer_idx, hidden in enumerate(hidden_states):
                all_hidden_states_list[layer_idx].append(hidden.cpu())
                
            all_input_ids.append(input_ids.cpu())
            all_attention_masks.append(attention_mask.cpu())

    print("Finished model forward passes. Concatenating representations...")
    
    # 2. Concatenate the collected batches
    input_ids = torch.cat(all_input_ids, dim=0)
    attention_mask = torch.cat(all_attention_masks, dim=0)
    all_layers = [torch.cat(layer_hiddens, dim=0) for layer_hiddens in all_hidden_states_list]
    
    num_layers = len(all_layers)
    results = {"positional": [], "semantic": [], "all": [], "control_48": [], "control_rem": [], "control_all": []}

    num_docs, seq_len = input_ids.shape
    
    # 3. Create target positions
    # All operations are now on CPU to align with the concatenated matrices
    positions = torch.arange(seq_len).expand(num_docs, seq_len).cpu()
    y_targets = positions.float() / (seq_len - 1) 

    # 4. Perform document-level split
    doc_indices = np.arange(num_docs)
    train_doc_idx, test_doc_idx = train_test_split(doc_indices, test_size=0.3, random_state=seed)

    mask_bool = attention_mask.bool()

    # --- CONTROL EXPERIMENT: RANDOM EMBEDDINGS ---
    def get_control_score(dim):
        x_rand = torch.randn(num_docs, seq_len, dim, device="cpu")
        
        X_train = x_rand[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        y_train = y_targets[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        
        X_test = x_rand[test_doc_idx][mask_bool[test_doc_idx]].numpy()
        y_test = y_targets[test_doc_idx][mask_bool[test_doc_idx]].numpy()

        clf = Ridge(alpha=1.0).fit(X_train, y_train)
        return r2_score(y_test, clf.predict(X_test))

    if prob_pos:
        results["control_48"] = get_control_score(48)
    if prob_sem:
        results["control_rem"] = get_control_score(all_layers[0].shape[-1] - 48)
    if prob_all:
        results["control_all"] = get_control_score(all_layers[0].shape[-1])

    # --- ACTUAL PROBING ---
    def get_score(hidden_states_slice):
        X_train = hidden_states_slice[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        y_train = y_targets[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        
        X_test = hidden_states_slice[test_doc_idx][mask_bool[test_doc_idx]].numpy()
        y_test = y_targets[test_doc_idx][mask_bool[test_doc_idx]].numpy()
        
        clf = Ridge(alpha=1.0).fit(X_train, y_train)
        return r2_score(y_test, clf.predict(X_test))

    print("Fitting linear probes...")
    for i in range(num_layers):
        hidden_state = all_layers[i] 

        if prob_pos:
            results["positional"].append(get_score(hidden_state[:, :, :48]))
        if prob_sem:
            results["semantic"].append(get_score(hidden_state[:, :, 48:]))
        if prob_all:
            results["all"].append(get_score(hidden_state[:, :, :]))

    return results


def get_local_position_labels(input_ids, tokenizer):
    """
    Creates structural labels for each token normalized to its segment length.
    Values range from 0.0 (start of segment) to 1.0 (end of segment/punctuation).
    """
    tokens = [tokenizer.decode([tid]) for tid in input_ids[0]]
    all_normalized_pos = []
    current_segment_buffer = []

    for t in tokens:
        current_segment_buffer.append(t)
        
        # Check if this token is a boundary
        if any(p in t for p in ['.', '!', '?', '\n']):
            # Calculate normalized positions for the current buffer
            seg_len = len(current_segment_buffer)
            if seg_len > 1:
                # [0, 1, 2] / 2 -> [0.0, 0.5, 1.0]
                normalized_block = [i / (seg_len - 1) for i in range(seg_len)]
            else:
                normalized_block = [0.0]
            
            all_normalized_pos.extend(normalized_block)
            current_segment_buffer = [] # Reset buffer for next segment

    # Handle a trailing segment that doesn't end with punctuation
    if current_segment_buffer:
        seg_len = len(current_segment_buffer)
        if seg_len > 1:
            normalized_block = [i / (seg_len - 1) for i in range(seg_len)]
        else:
            normalized_block = [0.0]
        all_normalized_pos.extend(normalized_block)

    return np.array(all_normalized_pos)

def get_structure_position_labels(input_ids, tokenizer):
    """
    Creates structural labels for each token:
    1. Distance from sentence start
    2. Sentence index
    """
    tokens = [tokenizer.decode([tid]) for tid in input_ids[0]]
    sent_pos = []
    current_pos = 0
    
    for t in tokens:
        sent_pos.append(current_pos)
        # update counter at sentence boundaries
        if any(p in t for p in ['.', '!', '?', '\n']):
             current_pos += 1
    
    sent_pos = np.array(sent_pos)
    sent_pos = sent_pos / current_pos
    return sent_pos



def run_probing_experiment(model, tokenizer, texts, probing_fct, layer_idx=0, dim_slice=48, prob_pos=True, prob_sem=True, prob_all=True, seed=42):
    model.eval()
    all_X_pos_only = []
    all_X_sem_only = []
    all_X_full = []
    all_y = []

    print(f"Extracting features from Layer {layer_idx}...")
    
    for text in tqdm(texts):
        inputs = tokenizer(text, return_tensors="pt", max_length=512, padding=True, truncation=True)
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)

        additive_attention_mask = torch.where(attention_mask == 1, 0.0, float("-inf"))

        with torch.no_grad():
            outputs = model(input_ids, additive_attention_mask)
            # Assuming batch size 1: [seq_len, hidden_dim]
            hidden = outputs["all_hidden_states"][layer_idx][0]
            
        y = probing_fct(input_ids, tokenizer)
        
        x_pos = hidden[:, :dim_slice].cpu().numpy()
        x_sem = hidden[:, dim_slice:].cpu().numpy()
        x_full = hidden.cpu().numpy()
        
        # Ensure we align lengths
        assert len(x_pos) == len(y), f"length mismatch {len(x_pos)}, {len(y)}"
        all_X_pos_only.append(x_pos[1:-1])
        all_X_sem_only.append(x_sem[1:-1])
        all_X_full.append(x_full[1:-1])
        all_y.append(y[1:-1])

    # Split at the document level BEFORE concatenation to prevent data leakage
    split_results = train_test_split(
        all_X_pos_only, all_X_sem_only, all_X_full, all_y, 
        test_size=0.2, random_state=seed
    )

    # Unpack the split document-level lists
    X_pos_train_docs, X_pos_test_docs = split_results[0], split_results[1]
    X_sem_train_docs, X_sem_test_docs = split_results[2], split_results[3]
    X_full_train_docs, X_full_test_docs = split_results[4], split_results[5]
    y_train_docs, y_test_docs = split_results[6], split_results[7]

    # Now concatenate the split lists into final token-level arrays
    X_train_p = np.concatenate(X_pos_train_docs) if X_pos_train_docs else np.array([])
    X_test_p = np.concatenate(X_pos_test_docs) if X_pos_test_docs else np.array([])

    X_train_s = np.concatenate(X_sem_train_docs) if X_sem_train_docs else np.array([])
    X_test_s = np.concatenate(X_sem_test_docs) if X_sem_test_docs else np.array([])

    X_train_f = np.concatenate(X_full_train_docs) if X_full_train_docs else np.array([])
    X_test_f = np.concatenate(X_full_test_docs) if X_full_test_docs else np.array([])

    y_train = np.concatenate(y_train_docs) if y_train_docs else np.array([])
    y_test = np.concatenate(y_test_docs) if y_test_docs else np.array([])

    # Fit Linear Probes
    r2_pos = None
    if prob_pos:
        probe_pos = Ridge(alpha=1.0).fit(X_train_p, y_train)
        r2_pos = r2_score(y_test, probe_pos.predict(X_test_p))
    
    r2_sem = None
    if prob_sem:
        probe_sem = Ridge(alpha=1.0).fit(X_train_s, y_train)
        r2_sem = r2_score(y_test, probe_sem.predict(X_test_s))
    
    r2_full = None
    if prob_all:
        probe_full = Ridge(alpha=1.0).fit(X_train_f, y_train) 
        r2_full = r2_score(y_test, probe_full.predict(X_test_f))

    return r2_pos, r2_sem, r2_full

import numpy as np
import random

def hard_pairwise_sentence_label(sentence_ids, num_pairs=1000, window_size=8):
    """
    Generates 'hard' pairs for probing.
    Specifically samples pairs that are close in distance but may
    differ in sentence membership.
    """
    n = len(sentence_ids)
    pairs = []
    labels = []
    
    # We want to find boundary indices to sample around them
    boundaries = np.where(np.diff(sentence_ids) != 0)[0]
    
    if len(boundaries) == 0:
        # Fallback if text is only one sentence
        return np.array([]), np.array([])

    for _ in range(num_pairs):
        # 50% chance to sample a 'Different' pair (straddling a boundary)
        if random.random() > 0.5:
            b_idx = random.choice(boundaries)
            # Pick tokens just left and right of the boundary
            # Offset by a small random amount to avoid always picking the period
            offset_i = random.randint(0, window_size - 1)
            offset_j = random.randint(1, window_size)
            
            i = max(0, b_idx - offset_i)
            j = min(n - 1, b_idx + offset_j)
            
            pairs.append((i, j))
            labels.append(0) # Different sentence
            
        # 50% chance to sample a 'Same' pair (within the same sentence)
        else:
            # Pick a random token that isn't too close to the end
            i = random.randint(0, n - window_size - 1)
            # Pick another token within the same distance range as the 'Different' pairs
            dist = random.randint(1, window_size * 2)
            j = min(n - 1, i + dist)
            
            # Verify they are actually in the same sentence
            if sentence_ids[i] == sentence_ids[j]:
                pairs.append((i, j))
                labels.append(1) # Same sentence
            else:
                # If we accidentally crossed a boundary, label it 0
                pairs.append((i, j))
                labels.append(0)

    return np.array(pairs), np.array(labels)


from sklearn.linear_model import LogisticRegression
import itertools

def get_pairwise_sentence_labels(sentence_ids, num_pairs=1000):
    """
    Generates pairs of indices and a binary label (1 if same sentence, 0 if different).
    """
    n = len(sentence_ids)
    # Generate all possible pairs (or a random subset for efficiency)
    all_indices = np.arange(n)
    pairs = np.array(list(itertools.combinations(all_indices, 2)))
    
    # If too many pairs, subsample
    if len(pairs) > num_pairs:
        idx = np.random.choice(len(pairs), num_pairs, replace=False)
        pairs = pairs[idx]
    
    labels = (sentence_ids[pairs[:, 0]] == sentence_ids[pairs[:, 1]]).astype(int)
    return pairs, labels

def run_pairwise_probing(model, tokenizer, texts, pairing_fct, layer_idx=-1, dim_slice=48, num_pairs_per_text=1000, prob_pos = True, prob_sem=True, prob_all=True, seed=42):
    model.eval()
    X_pos, X_full, X_sem, Y = [], [], [], []

    for text in tqdm(texts):
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        input_ids = inputs["input_ids"].to(model.device)
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)

        additive_attention_mask = torch.where(attention_mask == 1, 0.0, float("-inf"))
        
        # 1. Get Sentence IDs for these tokens
        # Reuse your existing logic to get an ID for every token
        ids_full = []
        curr = 0
        for tid in input_ids[0]:
            ids_full.append(curr)
            if any(p in tokenizer.decode([tid]) for p in ['.', '!', '?']):
                curr += 1
        sent_ids = np.array(ids_full)[1:-1] # Align with hidden state slice

        # 2. Extract Hidden States
        with torch.no_grad():
            outputs = model(input_ids, additive_attention_mask)
            # Adjust this line based on model type as discussed previously
            hidden = (outputs.hidden_states[layer_idx][0] if hasattr(outputs, 'hidden_states') 
                      else outputs["all_hidden_states"][layer_idx][0])
            hidden = hidden[1:-1].cpu().numpy()

        # 3. Generate Pairs
        pairs, labels = pairing_fct(sent_ids, num_pairs=num_pairs_per_text)
        
        for (idx_i, idx_j), label in zip(pairs, labels):
            # Difference feature for Positional Slice
            diff_pos = np.abs(hidden[idx_i, :dim_slice] - hidden[idx_j, :dim_slice])
            # Difference feature for Full Embedding
            diff_sem = np.abs(hidden[idx_i, dim_slice:] - hidden[idx_j, dim_slice:])
            diff_full = np.abs(hidden[idx_i, :] - hidden[idx_j, :])
            
            X_pos.append(diff_pos)
            X_sem.append(diff_sem)
            X_full.append(diff_full)
            Y.append(label)

    X_pos, X_sem, X_full, Y = np.array(X_pos), np.array(X_sem), np.array(X_full), np.array(Y)
    # X_sem = np.array(X_pos), np.array(X_full), np.array(Y)
    
    # Train/Test Split
    indices = np.arange(len(Y))
    
    # Split the indices, not the data directly
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

    # Use those indices to create the splits for BOTH feature sets
    Xp_train, Xp_test = X_pos[train_idx], X_pos[test_idx]
    Xs_train, Xs_test = X_sem[train_idx], X_sem[test_idx]
    Xf_train, Xf_test = X_full[train_idx], X_full[test_idx]
    y_train, y_test = Y[train_idx], Y[test_idx]

    # Use LogisticRegression for Binary Classification
    r_pos = None
    if prob_pos :
        probe_pos = LogisticRegression(
            penalty='l1', 
            solver='liblinear', 
            C=0.1,           # Stronger regularization
            max_iter=2000
        ).fit(Xp_train, y_train)
        r_pos = probe_pos.score(Xp_test, y_test)

    r_sem = None
    if prob_sem :
        probe_sem = LogisticRegression(
            penalty='l1', 
            solver='liblinear', 
            C=0.1,           # Stronger regularization
            max_iter=2000
        ).fit(Xs_train, y_train)
        r_sem = probe_sem.score(Xs_test, y_test)

    r_all = None
    if prob_all :
        probe_full = LogisticRegression(
            penalty='l1', 
            solver='liblinear', 
            C=0.1,           # Stronger regularization
            max_iter=2000
        ).fit(Xf_train, y_train)
        r_all = probe_full.score(Xf_test, y_test)

    return r_pos, r_sem, r_all


import os
import json
from tqdm import tqdm

def load_existing_results(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}

def save_results(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


import re
import random

def shuffle_words_in_sentences(text_list):
    random.seed(42)
    # Matches one or more of your defined boundaries to handle cases like "..." or "?!"
    boundary_pattern = r'([.!?\n]+)'
    
    shuffled_results = []
    for text in text_list:
        # re.split with a capture group keeps the delimiters in the resulting list
        parts = re.split(boundary_pattern, text)
        
        shuffled_text = ""
        for part in parts:
            if re.match(boundary_pattern, part):
                # Leave boundaries exactly where they are
                shuffled_text += part
            else:
                words = part.split()
                random.shuffle(words)
                
                if not words:
                    # If the chunk was entirely empty or just spaces, leave it alone
                    shuffled_text += part
                else:
                    # Reconstruct the text, maintaining the original surrounding spaces
                    shuffled_chunk = ' '.join(words)
                    leading_space = part[:len(part) - len(part.lstrip())]
                    trailing_space = part[len(part.rstrip()):]
                    
                    shuffled_text += leading_space + shuffled_chunk + trailing_space
                    
        shuffled_results.append(shuffled_text)
        
    return shuffled_results


def run_evaluation():
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    corpus = get_structural_dataset(dataset_name="wikitext", n=500, tokenizer=tokenizer)
    
    print("got corpus")
    print(len(corpus))
    print(corpus[1])

    # corpus = shuffle_words_in_sentences(corpus)

    print(corpus[1])

    # Define only the models you want to evaluate
    # TIP: You can comment out models you've already completed to save RAM/VRAM
    model_configs = {
        "PosBERT": {"path": NOREG_PATH, "pos": True, "sem": True, "all": True},
        # "nobias-PosBERT": {"path": NOBIAS_NOREG_PATH, "pos": True, "sem": True, "all": True},
        "fulldecoding-PosBERT": {"path": FULLDECODING_PATH, "pos": True, "sem": True, "all": True},
        "AP-NeoBERT": {"path": NOROPE_NEOBERT_PATH, "pos": False, "sem": False, "all": True},
        "RoPE-NeoBERT": {"path": NEOBERT_PATH, "pos": False, "sem": False, "all": True},
        "RP-NeoBERT": {"path": POSBIAS_NEOBERT_PATH, "pos": False, "sem": False, "all": True},
        # "NewModel": {"path": NEW_PATH, "pos": True, "sem": True, "all": True}, 
    }

    # Define the experiment suite to avoid repeating code blocks
    experiments = [
        {
            "name": "AP_probing",
            "func": lambda m, cfg, seed: probe_positional_info(m, tokenizer, corpus, "cpu", 512, cfg['pos'], cfg['sem'], cfg['all'], seed),
            "type": "simple"
        },
        {
            "name": "local_position_probing",
            "label_func": get_local_position_labels,
            "type": "layered",
            "is_pairwise": False
        },
        {
            "name": "structure_position_probing",
            "label_func": get_structure_position_labels,
            "type": "layered",
            "is_pairwise": False
        },
        # {
        #     "name": "pairwise_structure_probing",
        #     "label_func": get_pairwise_sentence_labels,
        #     "type": "layered",
        #     "is_pairwise": True,
        #     "samples": 500
        # },
        # {
        #     "name": "hard_pairwise_structure_probing",
        #     "label_func": hard_pairwise_sentence_label,
        #     "type": "layered",
        #     "is_pairwise": True,
        #     "samples": 250
        # }
    ]

    for exp in experiments:
        print(exp)
        file_path = f"evaluation/results/500/{exp['name']}.jsonl"
        all_results = load_existing_results(file_path)
        
        # Filter only models not already in the JSON
        models_to_run = {name: cfg for name, cfg in model_configs.items() if name not in all_results}

        if not models_to_run:
            print(f"Skipping {exp['name']}: All models already processed.")
            continue

        print(f"Running experiment: {exp['name']}")
        for model_name, cfg in tqdm(models_to_run.items()):
            # Lazy load model only when needed to save memory
            model = load_model_from_checkpoint(cfg['path']).to("cpu")
            print("got model.")
            all_results[model_name] = []

            for run_idx in range(3):
                print("running experiment.")
                if exp['type'] == "simple":
                    res = exp['func'](model, cfg, 42 + run_idx)
                    all_results[model_name].append(res)
                
                else:
                    # Layered Probing Logic
                    r = {"positional": [], "semantic": [], "all": []}
                    for layer in range(6):
                        args = [model, tokenizer, corpus, exp['label_func'], layer, 48]
                        if exp['is_pairwise']:
                            args.append(exp['samples'])
                        
                        args.extend([cfg['pos'], cfg['sem'], cfg['all']])
                        args.append(42 + run_idx) # adding seed
                        
                        func = run_pairwise_probing if exp['is_pairwise'] else run_probing_experiment
                        print("running experiment.")
                        r2_p, r2_s, r2_f = func(*args)
                        
                        r["positional"].append(r2_p)
                        r["semantic"].append(r2_s)
                        r["all"].append(r2_f)
                    all_results[model_name].append(r)
            
            # Clean up model from memory
            del model
            
            # Save after every model to prevent data loss if it crashes
            save_results(file_path, all_results)


import torch
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

def probe_cross_model_positional_info(device="cuda", max_length=512, seed=42):
    """
    Learns a transformation from model_1 hidden states to the positional subspace (first 48 dims) of model_2.
    Assumes model_1 and model_2 share the same tokenizer and number of layers.
    """
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    texts = get_structural_dataset(dataset_name="wikitext", n=500, tokenizer=tokenizer)

    model_1 = load_model_from_checkpoint(POSBIAS_NEOBERT_PATH)
    model_2 = load_model_from_checkpoint(NOREG_PATH)
    
    model_1.eval()
    model_2.eval()


    # Ensure models are on the requested device
    model_1.to(device)
    model_2.to(device)
    
    print(f"Processing {len(texts)} texts across two models...")
    
    all_hidden_states_1 = None
    all_hidden_states_2 = None
    all_input_ids = []
    all_attention_masks = []
    
    # 1. Process in batches
    for i in tqdm(range(0, len(texts), 16)):
        batch_texts = texts[i:i + 16]
        
        inputs = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            padding="max_length", 
            truncation=True, 
            max_length=max_length
        ).to(device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        additive_attention_mask = torch.where(attention_mask == 1, float(0.0), float("-inf"))
        
        with torch.no_grad():
            outputs_1 = model_1(input_ids, additive_attention_mask)
            hidden_states_1 = outputs_1["all_hidden_states"]
            
            outputs_2 = model_2(input_ids, additive_attention_mask)
            hidden_states_2 = outputs_2["all_hidden_states"]
            
            # Initialize lists on first batch
            if all_hidden_states_1 is None:
                if len(hidden_states_1) != len(hidden_states_2):
                    raise ValueError(f"Layer count mismatch: model_1 has {len(hidden_states_1)} layers, model_2 has {len(hidden_states_2)}.")
                all_hidden_states_1 = [[] for _ in range(len(hidden_states_1))]
                all_hidden_states_2 = [[] for _ in range(len(hidden_states_2))]
            
            # Move immediately to CPU
            for layer_idx in range(len(hidden_states_1)):
                all_hidden_states_1[layer_idx].append(hidden_states_1[layer_idx].cpu())
                all_hidden_states_2[layer_idx].append(hidden_states_2[layer_idx].cpu())
                
            all_input_ids.append(input_ids.cpu())
            all_attention_masks.append(attention_mask.cpu())

    print("Concatenating representations...")
    attention_mask = torch.cat(all_attention_masks, dim=0)
    
    # Concatenate across batches for both models
    layers_1 = [torch.cat(lh, dim=0) for lh in all_hidden_states_1]
    layers_2 = [torch.cat(lh, dim=0) for lh in all_hidden_states_2]
    
    num_layers = len(layers_1)
    num_docs, seq_len = attention_mask.shape
    mask_bool = attention_mask.bool()
    
    # 2. Document-level split
    doc_indices = np.arange(num_docs)
    train_doc_idx, test_doc_idx = train_test_split(doc_indices, test_size=0.3, random_state=seed)

    results = {"transformation_r2": [], "control_r2": []}

    # --- CONTROL EXPERIMENT ---
    def get_control_score(dim_in, dim_out):
        X_rand = torch.randn(num_docs, seq_len, dim_in, device="cpu")
        Y_rand = torch.randn(num_docs, seq_len, dim_out, device="cpu")
        
        X_train = X_rand[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        Y_train = Y_rand[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        
        X_test = X_rand[test_doc_idx][mask_bool[test_doc_idx]].numpy()
        Y_test = Y_rand[test_doc_idx][mask_bool[test_doc_idx]].numpy()

        clf = Ridge(alpha=2.0).fit(X_train, Y_train)
        # multioutput='uniform_average' returns the average R^2 across the target dimensions
        return r2_score(Y_test, clf.predict(X_test), multioutput='uniform_average')

    dim_in = layers_1[0].shape[-1]
    # results["control_r2"] = get_control_score(dim_in, 720)

    # --- ACTUAL PROBING ---
    def get_transformation_score(X_layer, Y_layer):
        # Target is the first 48 dimensions of model_2's hidden state
        # X_layer = torch.randn_like(X_layer[:, :, 48:]) * 0.02
        Y_target = Y_layer[:, :, 48:]
        
        X_train = X_layer[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        Y_train = Y_target[train_doc_idx][mask_bool[train_doc_idx]].numpy()
        
        X_test = X_layer[test_doc_idx][mask_bool[test_doc_idx]].numpy()
        Y_test = Y_target[test_doc_idx][mask_bool[test_doc_idx]].numpy()
        
        print(Y_train.shape)
        clf = Ridge(alpha=2.0).fit(X_train, Y_train)
        score = r2_score(Y_test, clf.predict(X_test), multioutput='uniform_average')

        W = clf.coef_
        b = clf.intercept_
        return score, W, b

    results["matrices"] = []
    results["biases"] = []

    print("Fitting linear probes...")
    for i in range(num_layers):
        score, W, b = get_transformation_score(layers_1[i], layers_2[i])
        print(f"layer {i}")
        print(score)
        results["transformation_r2"].append(score)
        results["matrices"].append(W.tolist())
        results["biases"].append(b.tolist())
    
    os.makedirs("evaluation/results/projection/sem/RP/", exist_ok = True)
    save_results("evaluation/results/projection/sem/RP/results.json", results)

    return results



import torch
from tqdm import tqdm

def linear_cka_feature_space(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Computes Linear CKA between two matrices in feature space O(D^2).
    """
    if X.dim() > 2:
        X = X.reshape(-1, X.shape[-1])
    if Y.dim() > 2:
        Y = Y.reshape(-1, Y.shape[-1])

    X_centered = X - X.mean(dim=0, keepdim=True)
    Y_centered = Y - Y.mean(dim=0, keepdim=True)

    cross_cov = torch.matmul(X_centered.t(), Y_centered)
    cov_X = torch.matmul(X_centered.t(), X_centered)
    cov_Y = torch.matmul(Y_centered.t(), Y_centered)

    cka_numerator = torch.linalg.matrix_norm(cross_cov, ord='fro') ** 2
    cka_denominator = torch.linalg.matrix_norm(cov_X, ord='fro') * torch.linalg.matrix_norm(cov_Y, ord='fro')

    return (cka_numerator / cka_denominator).item()



def compute_cross_model_cka(device="cuda", max_length=512):
    """
    Computes layer-wise Linear CKA between two models over a dataset of texts.
    Assumes models share the same tokenizer and number of layers.
    """
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    texts = get_structural_dataset(dataset_name="wikitext", n=500, tokenizer=tokenizer)

    model_1 = load_model_from_checkpoint(NOROPE_NEOBERT_PATH)
    model_2 = load_model_from_checkpoint(NOREG_PATH)
    
    model_1.eval()
    model_2.eval()
    
    model_1.to(device)
    model_2.to(device)
    
    print(f"Processing {len(texts)} texts for CKA computation...")
    
    # Store flattened, valid tokens per layer
    all_tokens_1 = None
    all_tokens_2 = None
    
    for i in tqdm(range(0, len(texts), 16)):
        batch_texts = texts[i:i + 16]
        
        inputs = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            padding="max_length", 
            truncation=True, 
            max_length=max_length
        ).to(device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # Used in your original script for custom attention
        additive_attention_mask = torch.where(attention_mask == 1, float(0.0), float("-inf"))
        
        # Boolean mask to filter out padding tokens directly (Shape: [batch, seq_len])
        mask_bool = attention_mask.bool()
        
        with torch.no_grad():
            outputs_1 = model_1(input_ids, additive_attention_mask)
            hidden_states_1 = outputs_1["all_hidden_states"]
            
            outputs_2 = model_2(input_ids, additive_attention_mask)
            hidden_states_2 = outputs_2["all_hidden_states"]
            
            if all_tokens_1 is None:
                if len(hidden_states_1) != len(hidden_states_2):
                    raise ValueError("Models must have the same number of layers.")
                all_tokens_1 = [[] for _ in range(len(hidden_states_1))]
                all_tokens_2 = [[] for _ in range(len(hidden_states_2))]
            
            for layer_idx in range(len(hidden_states_1)):
                # hidden_state shape: [batch, seq_len, dim]
                # Applying mask_bool flattens to: [num_valid_tokens_in_batch, dim]
                valid_tokens_1 = hidden_states_1[layer_idx][mask_bool]
                valid_tokens_2 = hidden_states_2[layer_idx][mask_bool]
                
                # Move to CPU immediately to prevent VRAM overflow
                all_tokens_1[layer_idx].append(valid_tokens_1.cpu())
                all_tokens_2[layer_idx].append(valid_tokens_2.cpu())

    print("Concatenating representations and computing CKA...")
    results = {"layer_cka": []}
    
    num_layers = len(all_tokens_1)
    
    for layer_idx in range(num_layers):
        print(f"layer {layer_idx}")

        # Concatenate all valid tokens for this specific layer across all batches
        # Resulting shape: [total_valid_tokens_in_dataset, dim]
        X_layer = torch.cat(all_tokens_1[layer_idx], dim=0)
        Y_layer = torch.cat(all_tokens_2[layer_idx], dim=0)
        
        # Compute CKA score
        score = linear_cka_feature_space(X_layer, Y_layer[..., :48])
        print(score)
        results["layer_cka"].append(score)

    os.makedirs("evaluation/results/cka/lol/", exist_ok = True)
    # save_results("evaluation/results/cka/lol/results.json", results)

    return results



import torch
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split

def compute_svcca(X: torch.Tensor, Y: torch.Tensor, variance_threshold: float = 0.99) -> torch.Tensor:
    """
    Computes Singular Vector Canonical Correlation Analysis (SVCCA) between two spaces.
    
    Args:
        X: Tensor of shape (N, D1) 
        Y: Tensor of shape (N, D2) 
        variance_threshold: Proportion of variance to retain during SVD to prune noise.
        
    Returns:
        S_cca: Tensor of canonical correlations.
    """
    assert X.shape[0] == Y.shape[0], "Number of samples (N) must match."
    
    if X.dim() > 2:
        X = X.reshape(-1, X.shape[-1])
    if Y.dim() > 2:
        Y = Y.reshape(-1, Y.shape[-1])

    # 1. Center the data
    X_centered = X - X.mean(dim=0, keepdim=True)
    Y_centered = Y - Y.mean(dim=0, keepdim=True)

    # 2. SVD on X
    U_x, S_x, _ = torch.linalg.svd(X_centered, full_matrices=False)
    var_x = S_x ** 2
    var_x_ratio = var_x / var_x.sum()
    k_x = torch.searchsorted(torch.cumsum(var_x_ratio, dim=0), variance_threshold).item() + 1
    U_x_k = U_x[:, :k_x]

    # 3. SVD on Y
    U_y, S_y, _ = torch.linalg.svd(Y_centered, full_matrices=False)
    var_y = S_y ** 2
    var_y_ratio = var_y / var_y.sum()
    k_y = torch.searchsorted(torch.cumsum(var_y_ratio, dim=0), variance_threshold).item() + 1
    U_y_k = U_y[:, :k_y]

    # 4. CCA Step
    cross_cov = torch.matmul(U_x_k.t(), U_y_k)
    _, S_cca, _ = torch.linalg.svd(cross_cov, full_matrices=False)
    
    return S_cca

def probe_cross_model_svcca(device="cuda", max_length=512, seed=42):
    """
    Extracts test-set representations and computes layer-wise SVCCA 
    between model_1's full embedding and model_2's 48-dim positional subset.
    """
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    texts = get_structural_dataset(dataset_name="wikitext", n=500, tokenizer=tokenizer)

    model_1 = load_model_from_checkpoint(NOROPE_NEOBERT_PATH)
    model_2 = load_model_from_checkpoint(NOREG_PATH)
    
    model_1.eval()
    model_2.eval()
    
    model_1.to(device)
    model_2.to(device)
    
    # Pre-split the documents. SVCCA only needs observational data, 
    # so we only process the test split to save time and RAM.
    _, test_texts = train_test_split(texts, test_size=0.3, random_state=seed)
    
    print(f"Processing {len(test_texts)} test texts for SVCCA computation...")
    
    all_tokens_1 = None
    all_tokens_2 = None
    
    # 1. Extract valid token representations in batches
    for i in tqdm(range(0, len(test_texts), 16), desc="Extracting representations"):
        batch_texts = test_texts[i:i + 16]
        
        inputs = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            padding="max_length", 
            truncation=True, 
            max_length=max_length
        ).to(device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        additive_attention_mask = torch.where(attention_mask == 1, float(0.0), float("-inf"))
        mask_bool = attention_mask.bool()
        
        with torch.no_grad():
            outputs_1 = model_1(input_ids, additive_attention_mask)
            hidden_states_1 = outputs_1["all_hidden_states"]
            
            outputs_2 = model_2(input_ids, additive_attention_mask)
            hidden_states_2 = outputs_2["all_hidden_states"]
            
            if all_tokens_1 is None:
                if len(hidden_states_1) != len(hidden_states_2):
                    raise ValueError("Models must have the same number of layers.")
                all_tokens_1 = [[] for _ in range(len(hidden_states_1))]
                all_tokens_2 = [[] for _ in range(len(hidden_states_2))]
            
            for layer_idx in range(len(hidden_states_1)):
                # Flatten and drop padding tokens directly on GPU
                valid_tokens_1 = hidden_states_1[layer_idx][mask_bool]
                valid_tokens_2 = hidden_states_2[layer_idx][mask_bool]
                
                # Move directly to CPU lists
                all_tokens_1[layer_idx].append(valid_tokens_1.cpu())
                all_tokens_2[layer_idx].append(valid_tokens_2.cpu())

    print("Concatenating representations and computing SVCCA...")
    
    results = {
        "mean_svcca": [], 
        "correlations": []
    }
    
    num_layers = len(all_tokens_1)
    
    # 2. Compute SVCCA layer by layer
    for layer_idx in range(num_layers):
        X_layer = torch.cat(all_tokens_1[layer_idx], dim=0)
        Y_layer = torch.cat(all_tokens_2[layer_idx], dim=0)
        
        # Isolate model_2's positional subset (first 48 dimensions)
        Y_subset = Y_layer[:, :48]
        
        # Ensure we have more tokens than hidden dimensions to prevent artificial SVD alignment
        if X_layer.shape[0] <= X_layer.shape[1]:
            print(f"Warning: Number of test tokens ({X_layer.shape[0]}) is <= hidden dimension ({X_layer.shape[1]}). SVCCA will be artificially high.")
        
        # Compute canonical correlations
        cca_correlations = compute_svcca(X_layer, Y_subset, variance_threshold=0.99)

        
        # Store results
        results["correlations"].append(cca_correlations.tolist())
        results["mean_svcca"].append(float(cca_correlations.mean().item()))

        print(layer_idx, float(cca_correlations.mean().item()))
    
    os.makedirs("evaluation/results/svcca/pos/ap/", exist_ok = True)
    save_results("evaluation/results/svcca/pos/ap/results.json", results)

    return results





def compute_svcca_2(X: torch.Tensor, Y: torch.Tensor, variance_threshold: float = 0.99) -> torch.Tensor:
    """
    Computes Singular Vector Canonical Correlation Analysis (SVCCA).
    """
    assert X.shape[0] == Y.shape[0], "Number of samples (N) must match."
    
    if X.dim() > 2:
        X = X.reshape(-1, X.shape[-1])
    if Y.dim() > 2:
        Y = Y.reshape(-1, Y.shape[-1])

    X_centered = X - X.mean(dim=0, keepdim=True)
    Y_centered = Y - Y.mean(dim=0, keepdim=True)

    U_x, S_x, _ = torch.linalg.svd(X_centered, full_matrices=False)
    var_x = S_x ** 2
    var_x_ratio = var_x / var_x.sum()
    k_x = torch.searchsorted(torch.cumsum(var_x_ratio, dim=0), variance_threshold).item() + 1
    U_x_k = U_x[:, :k_x]

    U_y, S_y, _ = torch.linalg.svd(Y_centered, full_matrices=False)
    var_y = S_y ** 2
    var_y_ratio = var_y / var_y.sum()
    k_y = torch.searchsorted(torch.cumsum(var_y_ratio, dim=0), variance_threshold).item() + 1
    U_y_k = U_y[:, :k_y]

    cross_cov = torch.matmul(U_x_k.t(), U_y_k)
    _, S_cca, _ = torch.linalg.svd(cross_cov, full_matrices=False)
    
    return S_cca

def probe_cross_model_svcca_heatmap(device="cuda", max_length=512, seed=42):
    """
    Extracts test-set representations and computes an L1 x L2 cross-layer 
    SVCCA matrix between model_1's full embedding and model_2's 48-dim positional subset.
    """
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    texts = get_structural_dataset(dataset_name="wikitext", n=500, tokenizer=tokenizer)

    model_1 = load_model_from_checkpoint(NEOBERT_PATH)
    model_2 = load_model_from_checkpoint(NOREG_PATH)
    
    model_1.eval()
    model_2.eval()
    
    model_1.to(device)
    model_2.to(device)
    _, test_texts = train_test_split(texts, test_size=0.3, random_state=seed)

    print(f"Processing {len(test_texts)} test texts for SVCCA heatmap computation...")
    
    all_tokens_1 = None
    all_tokens_2 = None
    
    # 1. Extract valid token representations in batches
    for i in tqdm(range(0, len(test_texts), 16), desc="Extracting representations"):
        batch_texts = test_texts[i:i + 16]
        
        inputs = tokenizer(
            batch_texts, return_tensors="pt", padding="max_length", 
            truncation=True, max_length=max_length
        ).to(device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        additive_attention_mask = torch.where(attention_mask == 1, float(0.0), float("-inf"))
        mask_bool = attention_mask.bool()
        
        with torch.no_grad():
            outputs_1 = model_1(input_ids, additive_attention_mask)
            hidden_states_1 = outputs_1["all_hidden_states"]
            
            outputs_2 = model_2(input_ids, additive_attention_mask)
            hidden_states_2 = outputs_2["all_hidden_states"]
            
            if all_tokens_1 is None:
                all_tokens_1 = [[] for _ in range(len(hidden_states_1))]
                all_tokens_2 = [[] for _ in range(len(hidden_states_2))]
            
            for layer_idx in range(len(hidden_states_1)):
                all_tokens_1[layer_idx].append(hidden_states_1[layer_idx][mask_bool].cpu())
            for layer_idx in range(len(hidden_states_2)):
                all_tokens_2[layer_idx].append(hidden_states_2[layer_idx][mask_bool].cpu())

    print("Pre-concatenating layer tensors...")
    num_layers_1 = len(all_tokens_1)
    num_layers_2 = len(all_tokens_2)
    
    # Pre-concatenate and slice the 48-dim subset for model_2 just once
    layers_1_concat = [torch.cat(tokens, dim=0) for tokens in all_tokens_1]
    layers_2_concat = [torch.cat(tokens, dim=0)[:, :48] for tokens in all_tokens_2]

    # Check for SVD validity
    num_tokens = layers_1_concat[0].shape[0]
    hidden_dim = layers_1_concat[0].shape[1]
    if num_tokens <= hidden_dim:
        print(f"Warning: Test tokens ({num_tokens}) <= hidden dimension ({hidden_dim}).")
        print("SVCCA scores will be artificially inflated. Use a larger text sample.")

    print(f"Computing {num_layers_1}x{num_layers_2} SVCCA matrix...")
    svcca_matrix = np.zeros((num_layers_1, num_layers_2))
    
    # 2. Compute cross-layer SVCCA
    total_comparisons = num_layers_1 * num_layers_2
    with tqdm(total=total_comparisons, desc="Building Heatmap") as pbar:
        for i in range(num_layers_1):
            X_layer = layers_1_concat[i]
            for j in range(num_layers_2):
                Y_subset = layers_2_concat[j]
                
                cca_correlations = compute_svcca_2(X_layer, Y_subset, variance_threshold=0.99)
                svcca_matrix[i, j] = cca_correlations.mean().item()
                
                pbar.update(1)

    results = {"mean_svcca_matrix": svcca_matrix.tolist()}
    
    os.makedirs("evaluation/results/svcca/pos/rope_pairwise/", exist_ok = True)
    save_results("evaluation/results/svcca/pos/rope_pairwise/results.json", results)
    
    return results

if __name__ == "__main__" :
    # probe_cross_model_svcca_heatmap()
    # probe_cross_model_svcca()
    # probe_cross_model_positional_info()
    run_evaluation()

