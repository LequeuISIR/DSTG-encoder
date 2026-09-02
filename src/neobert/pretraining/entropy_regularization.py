import torch
import torch.nn.functional as F
import numpy as np


def absolute_to_relative(attn: torch.Tensor) -> torch.Tensor:
    """
    Convert tensor with shape (..., L, L) -> (..., L, 2L-1)
    Works for attn shaped [num_layers, batch_size, num_heads, L, L] (or any leading dims).
    Fully vectorized, uses as_strided to create sliding windows without Python loops.
    """
    *prefix, L1, L2 = attn.shape
    assert L1 == L2, "Last two dims must both be sequence length L"
    L = L1
    pad = L - 1
    # Pad last dimension (keys) on both sides
    # F.pad with (pad_left, pad_right) pads the last dimension
    padded = F.pad(attn, (pad, pad)).contiguous()  # shape: (*prefix, L, 3L-2)

    # original strides
    strides = padded.stride()
    # stride for the second-last and last dims
    s_second = strides[-2]
    s_last = strides[-1]

    # New view size and strides to produce sliding window of length (2L-1)
    new_size = (*prefix, L, 2 * L - 1)
    # when incrementing the "query" index we want to move one step along the second-last dim
    # AND also advance the start in the last dim by 1, so stride for that dim = s_second + s_last
    new_strides = (*strides[:-2], s_second + s_last, s_last)

    relative = padded.as_strided(size=new_size, stride=new_strides)
    return relative  # shape: (*prefix, L, 2L-1)


def compute_head_entropy(attn) :
    """
    input:
    attn of shape [batch_size, num_heads, seqlen, seqlen]

    output:
    entropy ratio [num_heads] 
    """
    relative_probs = absolute_to_relative(torch.softmax(attn, dim=-1))  # [batch_size, num_heads, seqlen, 2*seqlen - 1]
    relative_probs = relative_probs.mean(dim=2)  # average over tokens
    relative_probs = relative_probs.permute(1, 2, 0)  # [num_heads, 2*seqlen - 1, batch_size]

    # Compute entropy
    entropy = -(relative_probs * relative_probs.clamp_min(1e-9).log()).sum(dim=1) # [num_heads, batch_size]

    return entropy.mean(dim=-1) # [num_heads]



class EntropyRegularizer :
    def __init__(self):
        pass

    def absolute_to_relative(self, attention_logits) :
        """
        Convert tensor with shape (..., L, L) -> (..., L, 2L-1)
        Works for attn shaped [num_layers, batch_size, num_heads, L, L] (or any leading dims).
        Fully vectorized, uses as_strided to create sliding windows without Python loops.
        """
        *prefix, L1, L2 = attention_logits.shape
        assert L1 == L2, "Last two dims must both be sequence length L"
        L = L1
        pad = L - 1
        # Pad last dimension (keys) on both sides
        # F.pad with (pad_left, pad_right) pads the last dimension
        padded = F.pad(attention_logits, (pad, pad)).contiguous()  # shape: (*prefix, L, 3L-2)

        # original strides
        strides = padded.stride()
        # stride for the second-last and last dims
        s_second = strides[-2]
        s_last = strides[-1]

        # New view size and strides to produce sliding window of length (2L-1)
        new_size = (*prefix, L, 2 * L - 1)
        # when incrementing the "query" index we want to move one step along the second-last dim
        # AND also advance the start in the last dim by 1, so stride for that dim = s_second + s_last
        new_strides = (*strides[:-2], s_second + s_last, s_last)

        relative = padded.as_strided(size=new_size, stride=new_strides)
        return relative  # shape: (*prefix, L, 2L-1)



class SimpleEntropyRegularization(EntropyRegularizer) :
    def __init__(self,
                 causal=True,
                 ):
        super().__init__()
        assert not causal
    
    # def compute_regularization(self, attention_logits, relative = False) :
    #     # input is of shape bs, nh, L, L
    #     probs = torch.softmax(attention_logits, dim=-1)

    #     if relative :
    #         probs = self.absolute_to_relative(probs)
        
    #     probs = probs.mean(dim=(0,2)) # mean per head per token

    #     per_head_entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=1) # nh
        
    #     return per_head_entropy.mean()

    def compute_regularization(self, attention_logits, padding_mask_1d, relative):
        """
        padding_mask_1d: [bs, L] (0 for REAL, -inf for PADDING)
        """
        # 1. UPCAST TO FP32 IMMEDIATELY
        # If you remove this, bfloat16 will underflow your entropies and kill the model.
        logits = attention_logits.float()
        device = logits.device
        bs, nh, L, _ = logits.shape
        
        # print("attention_logits has nan", torch.isnan(attention_logits).any())
        # print("padding_mask_1d has nan", torch.isnan(padding_mask_1d).any())

        # 2. KEY MASKING (Additive, Before Softmax)
        # This prevents any query from attending to a padding key.
        # Shape expands to [bs, 1, 1, L]
        key_mask_additive = padding_mask_1d.unsqueeze(1).unsqueeze(2)

        # print("key_mask_additive has nan", torch.isnan(key_mask_additive).any())
        # print("sum has nan", torch.isnan(attention_logits + key_mask_additive).any())
        
        # Softmax survives because every row has at least one real key (the real tokens).
        # Even padding queries will output a valid distribution here (which we kill next).
        probs = torch.softmax(logits + key_mask_additive, dim=-1)
        # print("probs has nan", torch.isnan(probs).any())
        
        # 3. QUERY MASKING (Multiplicative, After Softmax)
        # We convert the 0/-inf mask into a 1/0 binary mask.
        is_real_token = (padding_mask_1d == 0).float() # [bs, L]
        
        # Shape expands to [bs, 1, L, 1] to multiply against the query dimension
        query_is_real = is_real_token.unsqueeze(1).unsqueeze(3)
        
        # We safely zero out the entire attention distribution for padding queries.
        # This ensures they contribute exactly 0.0 to the offset_mass.
        probs = probs * query_is_real
        # print("fixed probs has nan", torch.isnan(probs).any())
        
        # Create the 2D binary mask for counting valid pairs (1 if Query AND Key are real)
        binary_mask_2d = is_real_token.unsqueeze(1).unsqueeze(2) * \
                        is_real_token.unsqueeze(1).unsqueeze(3)
        
        # 4. AGGREGATION
        if relative:
            # --- RELATIVE CASE ---
            rel_probs = self.absolute_to_relative(probs)
            rel_mask = self.absolute_to_relative(binary_mask_2d)
            
            offset_mass = rel_probs.sum(dim=(0, 2))   # [nh, 2L-1]
            total_pairs = rel_mask.sum(dim=(0, 1, 2)) # [2L-1]
            
            # Clamp denominator to prevent division by zero for offsets that don't exist in the batch
            denom = total_pairs.clamp(min=1.0)
            global_dist = offset_mass / denom
            num_bins = 2 * L - 1
            
        else:
            # --- ABSOLUTE CASE ---
            abs_mass = probs.sum(dim=(0, 2)) # [nh, L]
            
            # Count how many real queries actually looked at each key position
            real_queries_per_batch = is_real_token.sum(dim=1, keepdim=True) # [bs, 1]
            total_pairs = (real_queries_per_batch * is_real_token).sum(dim=0) # [L]
            
            denom = total_pairs.clamp(min=1.0)
            global_dist = abs_mass / denom
            num_bins = L

        # 5. RE-NORMALIZATION
        # We must ensure the global distribution sums exactly to 1.0 over the valid bins.
        dist_sum = global_dist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        global_dist = global_dist / dist_sum

        # 6. SAFE ENTROPY CALCULATION
        # Clamping the input to torch.log is mandatory to prevent -inf gradients.
        log_dist = torch.log(global_dist.clamp(min=1e-8))
        per_head_entropy = -(global_dist * log_dist).sum(dim=-1)

        # 7. NORMALIZED GAP
        h_max = torch.log(torch.tensor(num_bins, dtype=torch.float32, device=device))
        normalized_gap = (h_max - per_head_entropy) / h_max
        
        return normalized_gap.mean()
    
class DoubleComplexEntropyRegularization(EntropyRegularizer) :
    def __init__(self,
                 causal=True,
                 ):
        super().__init__()
        assert not causal
    
    # def compute_regularization(self, attention_logits, relative = False) :
    #     # input is of shape bs, nh, L, L
    #     probs = torch.softmax(attention_logits, dim=-1)

    #     if relative :
    #         probs = self.absolute_to_relative(probs)
        
    #     probs = probs.mean(dim=(0,2)) # mean per head per token

    #     per_head_entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=1) # nh
        
    #     return per_head_entropy.mean()

    def compute_per_head_entropy(self, attention_logits, padding_mask_1d, relative):
        logits = attention_logits.float()
        device = logits.device
        bs, nh, L, _ = logits.shape
        
        # print("attention_logits has nan", torch.isnan(attention_logits).any())
        # print("padding_mask_1d has nan", torch.isnan(padding_mask_1d).any())

        # 2. KEY MASKING (Additive, Before Softmax)
        # This prevents any query from attending to a padding key.
        # Shape expands to [bs, 1, 1, L]
        key_mask_additive = padding_mask_1d.unsqueeze(1).unsqueeze(2)

        # print("key_mask_additive has nan", torch.isnan(key_mask_additive).any())
        # print("sum has nan", torch.isnan(attention_logits + key_mask_additive).any())
        
        # Softmax survives because every row has at least one real key (the real tokens).
        # Even padding queries will output a valid distribution here (which we kill next).
        probs = torch.softmax(logits + key_mask_additive, dim=-1)
        # print("probs has nan", torch.isnan(probs).any())
        
        # 3. QUERY MASKING (Multiplicative, After Softmax)
        # We convert the 0/-inf mask into a 1/0 binary mask.
        is_real_token = (padding_mask_1d == 0).float() # [bs, L]
        
        # Shape expands to [bs, 1, L, 1] to multiply against the query dimension
        query_is_real = is_real_token.unsqueeze(1).unsqueeze(3)
        
        # We safely zero out the entire attention distribution for padding queries.
        # This ensures they contribute exactly 0.0 to the offset_mass.
        probs = probs * query_is_real
        # print("fixed probs has nan", torch.isnan(probs).any())
        
        # Create the 2D binary mask for counting valid pairs (1 if Query AND Key are real)
        binary_mask_2d = is_real_token.unsqueeze(1).unsqueeze(2) * \
                        is_real_token.unsqueeze(1).unsqueeze(3)
        
        # 4. AGGREGATION
        if relative:
            # --- RELATIVE CASE ---
            rel_probs = self.absolute_to_relative(probs)
            rel_mask = self.absolute_to_relative(binary_mask_2d)
            
            offset_mass = rel_probs.sum(dim=(0, 2))   # [nh, 2L-1]
            total_pairs = rel_mask.sum(dim=(0, 1, 2)) # [2L-1]
            
            # Clamp denominator to prevent division by zero for offsets that don't exist in the batch
            denom = total_pairs.clamp(min=1.0)
            global_dist = offset_mass / denom
            num_bins = 2 * L - 1
            
        else:
            # --- ABSOLUTE CASE ---
            abs_mass = probs.sum(dim=(0, 2)) # [nh, L]
            
            # Count how many real queries actually looked at each key position
            real_queries_per_batch = is_real_token.sum(dim=1, keepdim=True) # [bs, 1]
            total_pairs = (real_queries_per_batch * is_real_token).sum(dim=0) # [L]
            
            denom = total_pairs.clamp(min=1.0)
            global_dist = abs_mass / denom
            num_bins = L

        # 5. RE-NORMALIZATION
        # We must ensure the global distribution sums exactly to 1.0 over the valid bins.
        dist_sum = global_dist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        global_dist = global_dist / dist_sum

        # 6. SAFE ENTROPY CALCULATION
        # Clamping the input to torch.log is mandatory to prevent -inf gradients.
        log_dist = torch.log(global_dist.clamp(min=1e-8))
        per_head_entropy = -(global_dist * log_dist).sum(dim=-1)

        return per_head_entropy, num_bins

    def compute_regularization(self, sem_attention_logits, pos_attention_logits, padding_mask_1d, relative):
        """
        padding_mask_1d: [bs, L] (0 for REAL, -inf for PADDING)
        """

        sem_per_head_entropy, num_bins = self.compute_per_head_entropy(sem_attention_logits, padding_mask_1d, relative)
        pos_per_head_entropy, num_bins = self.compute_per_head_entropy(pos_attention_logits, padding_mask_1d, relative)



        # 7. NORMALIZED GAP
        h_max = torch.log(torch.tensor(num_bins, dtype=torch.float32, device=sem_attention_logits.device))
        normalized_gap = (1 - sem_per_head_entropy.detach() / h_max).clamp(0) * (pos_per_head_entropy / h_max)

        # print(1 - sem_per_head_entropy.detach() / h_max)
        # print(pos_per_head_entropy / h_max)
        
        return normalized_gap.mean()




class PositionSpaceEntropyRegularization(EntropyRegularizer) :
    def __init__(self,
                 causal=True,
                 ):
        super().__init__()
        assert not causal
    
    # def compute_regularization(self, attention_logits, relative = False) :
    #     # input is of shape bs, nh, L, L
    #     probs = torch.softmax(attention_logits, dim=-1)

    #     if relative :
    #         probs = self.absolute_to_relative(probs)
        
    #     probs = probs.mean(dim=(0,2)) # mean per head per token

    #     per_head_entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=1) # nh
        
    #     return per_head_entropy.mean()

    def compute_regularization(self, attention_logits, padding_mask_1d, relative):
        """
        padding_mask_1d: [bs, L] (0 for REAL, -inf for PADDING)
        """
        # 1. UPCAST TO FP32 IMMEDIATELY
        # If you remove this, bfloat16 will underflow your entropies and kill the model.
        logits = attention_logits.float()
        device = logits.device
        bs, nh, L, _ = logits.shape
        
        # print("attention_logits has nan", torch.isnan(attention_logits).any())
        # print("padding_mask_1d has nan", torch.isnan(padding_mask_1d).any())

        # 2. KEY MASKING (Additive, Before Softmax)
        # This prevents any query from attending to a padding key.
        # Shape expands to [bs, 1, 1, L]
        key_mask_additive = padding_mask_1d.unsqueeze(1).unsqueeze(2)

        # print("key_mask_additive has nan", torch.isnan(key_mask_additive).any())
        # print("sum has nan", torch.isnan(attention_logits + key_mask_additive).any())
        
        # Softmax survives because every row has at least one real key (the real tokens).
        # Even padding queries will output a valid distribution here (which we kill next).
        probs = torch.softmax(logits + key_mask_additive, dim=-1)
        # print("probs has nan", torch.isnan(probs).any())
        
        # 3. QUERY MASKING (Multiplicative, After Softmax)
        # We convert the 0/-inf mask into a 1/0 binary mask.
        is_real_token = (padding_mask_1d == 0).float() # [bs, L]
        
        # Shape expands to [bs, 1, L, 1] to multiply against the query dimension
        query_is_real = is_real_token.unsqueeze(1).unsqueeze(3)
        
        # We safely zero out the entire attention distribution for padding queries.
        # This ensures they contribute exactly 0.0 to the offset_mass.
        probs = probs * query_is_real
        # print("fixed probs has nan", torch.isnan(probs).any())
        
        # Create the 2D binary mask for counting valid pairs (1 if Query AND Key are real)
        binary_mask_2d = is_real_token.unsqueeze(1).unsqueeze(2) * \
                        is_real_token.unsqueeze(1).unsqueeze(3)
        
        # 4. AGGREGATION
        if relative:
            # --- RELATIVE CASE ---
            rel_probs = self.absolute_to_relative(probs)
            rel_mask = self.absolute_to_relative(binary_mask_2d)
            
            offset_mass = rel_probs.sum(dim=(0, 2))   # [nh, 2L-1]
            total_pairs = rel_mask.sum(dim=(0, 1, 2)) # [2L-1]
            
            # Clamp denominator to prevent division by zero for offsets that don't exist in the batch
            denom = total_pairs.clamp(min=1.0)
            global_dist = offset_mass / denom
            num_bins = 2 * L - 1
            
        else:
            # --- ABSOLUTE CASE ---
            abs_mass = probs.sum(dim=(0, 2)) # [nh, L]
            
            # Count how many real queries actually looked at each key position
            real_queries_per_batch = is_real_token.sum(dim=1, keepdim=True) # [bs, 1]
            total_pairs = (real_queries_per_batch * is_real_token).sum(dim=0) # [L]
            
            denom = total_pairs.clamp(min=1.0)
            global_dist = abs_mass / denom
            num_bins = L

        # 5. RE-NORMALIZATION
        # We must ensure the global distribution sums exactly to 1.0 over the valid bins.
        dist_sum = global_dist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        global_dist = global_dist / dist_sum

        # 6. SAFE ENTROPY CALCULATION
        # Clamping the input to torch.log is mandatory to prevent -inf gradients.
        log_dist = torch.log(global_dist.clamp(min=1e-8))
        per_head_entropy = -(global_dist * log_dist).sum(dim=-1)

        # 7. NORMALIZED GAP
        h_max = torch.log(torch.tensor(num_bins, dtype=torch.float32, device=device))
        normalized_gap = per_head_entropy / h_max
        
        return normalized_gap.mean()
    

    # def compute_regularization(self, attention_logits, padding_mask_1d, relative):
    #     """
    #     padding_mask_1d: [bs, L] (0 for REAL, -inf for PADDING)
    #     """
    #     # RULE 1: UPCAST TO FP32 IMMEDIATELY
    #     # Do not skip this if you are using mixed precision.
    #     logits = attention_logits.float()
    #     device = logits.device
    #     bs, nh, L, _ = logits.shape
        

        
    #     print("attention_logits has nan", torch.isnan(attention_logits).any())
    #     print("padding_mask_1d has nan", torch.isnan(padding_mask_1d).any())


    #     # Expand mask to 2D
    #     full_2d_mask = padding_mask_1d.unsqueeze(1).unsqueeze(2) + \
    #                 padding_mask_1d.unsqueeze(1).unsqueeze(3)
        
    #     print("full_2d_mask has nan", torch.isnan(full_2d_mask).any())
    #     print("sum has nan", torch.isnan(attention_logits + full_2d_mask).any())
    #     # Softmax in FP32
    #     probs = torch.softmax(logits + full_2d_mask, dim=-1)
    #     print("probs has nan", torch.isnan(probs).any())
        
    #     # Zero out queries that are padding
    #     valid_queries = (padding_mask_1d == 0).float().view(bs, 1, L, 1)
    #     probs = probs * valid_queries

    #     print("masked probs has nan", torch.isnan(probs).any())
        
    #     # Binary mask for counting pairs
    #     binary_mask_2d = (full_2d_mask == 0).float()
        
    #     if relative:
    #         # --- RELATIVE CASE ---
    #         rel_probs = self.absolute_to_relative(probs)
    #         rel_mask = self.absolute_to_relative(binary_mask_2d)
            
    #         offset_mass = rel_probs.sum(dim=(0, 2)) # [nh, 2L-1]
    #         total_pairs = rel_mask.sum(dim=(0, 1, 2)) # [2L-1]
            
    #         # RULE 2: SAFE DIVISION
    #         denom = total_pairs.clamp(min=1.0)
    #         global_dist = offset_mass / denom
            
    #         num_bins = 2 * L - 1
    #     else:
    #         # --- ABSOLUTE CASE ---
    #         abs_mass = probs.sum(dim=(0, 2)) # [nh, L]
            
    #         key_is_real = (padding_mask_1d == 0).float()
    #         real_queries_per_batch = valid_queries.view(bs, 1).sum(dim=1, keepdim=True)
    #         total_pairs = (real_queries_per_batch * key_is_real).sum(dim=0) # [L]
            
    #         # RULE 2: SAFE DIVISION
    #         denom = total_pairs.clamp(min=1.0)
    #         global_dist = abs_mass / denom
            
    #         num_bins = L

    #     # Re-normalize to strictly sum to 1.0 over valid bins
    #     # clamp(min=1e-8) prevents division by zero if an entire head is somehow dead
    #     dist_sum = global_dist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    #     global_dist = global_dist / dist_sum
    #     print("global_dist has nan", torch.isnan(global_dist).any())

    #     # RULE 3: SAFE ENTROPY
    #     # Clamping INSIDE the log prevents -inf, ensuring finite gradients.
    #     log_dist = torch.log(global_dist.clamp(min=1e-8))
    #     per_head_entropy = -(global_dist * log_dist).sum(dim=-1)
    #     print("per_head_entropy has nan", torch.isnan(per_head_entropy).any())
    #     print("AAAAAAAAAAAAAAAAAAAA")

    #     # Max Entropy for normalization
    #     h_max = torch.log(torch.tensor(num_bins, dtype=torch.float32, device=device))
        
    #     # Normalized Gap: [0, 1] range
    #     normalized_gap = (h_max - per_head_entropy) / h_max
        
    #     return normalized_gap.mean()

    # def compute_regularization(self, attention_logits, padding_mask_1d, relative):
    #     """
    #     padding_mask_1d: [bs, L] (0 for REAL, -inf for PADDING)
    #     """
    #     device = attention_logits.device
    #     bs, nh, L, _ = attention_logits.shape
        
    #     # 1. Broadcast the 1D mask to 2D
    #     # full_2d_mask shape: [bs, 1, L, L]
    #     full_2d_mask = padding_mask_1d.unsqueeze(1).unsqueeze(2) + \
    #                 padding_mask_1d.unsqueeze(1).unsqueeze(3)
        
    #     # 2. Get probs
    #     # Adding -inf ensures padding indices get 0.0 probability

    #     print("attention_logits has nan", torch.isnan(attention_logits).any())
    #     print("padding_mask_1d has nan", torch.isnan(padding_mask_1d).any())
    #     print("full_2d_mask has nan", torch.isnan(full_2d_mask).any())
    #     print("sum has nan", torch.isnan(attention_logits + full_2d_mask).any())

    #     probs = torch.softmax(attention_logits + full_2d_mask, dim=-1)
    #     print("probs has nan", torch.isnan(probs).any())
    #     probs = torch.nan_to_num(probs, nan=0.0)
    #     print("probs has nan", torch.isnan(probs).any())
        
    #     # Create a binary mask for the counters (1 for real, 0 for pad)
    #     binary_mask_2d = (full_2d_mask == 0).float()
    #     print("binary_mask_2d has nan", torch.isnan(binary_mask_2d).any())

    #     if relative:
    #         # --- RELATIVE CASE ---
    #         rel_probs = self.absolute_to_relative(probs)
    #         rel_mask = self.absolute_to_relative(binary_mask_2d)
            
    #         total_pairs_per_offset = rel_mask.sum(dim=(0, 1, 2)) 
    #         offset_mass = rel_probs.sum(dim=(0, 2)) 
            
    #         # This is the "Expected Distribution" across the batch
    #         global_dist = offset_mass / (total_pairs_per_offset + 1e-9)
    #         num_bins = 2 * L - 1
    #     else:
    #         # --- ABSOLUTE CASE ---
    #         # Key status: [bs, L]
    #         key_is_real = (padding_mask_1d == 0).float()
    #         # Total real queries in the batch
    #         total_real_queries = (padding_mask_1d == 0).float().sum(dim=1, keepdim=True) # [bs, 1]
            
    #         # total_valid_pairs_at_pos shape: [L]
    #         total_valid_pairs_at_pos = (total_real_queries * key_is_real).sum(dim=0)

    #         abs_mass = probs.sum(dim=(0, 2)) 
    #         global_dist = abs_mass / (total_valid_pairs_at_pos.unsqueeze(0) + 1e-9)
    #         num_bins = L

    #     # --- THE CRITICAL RE-NORMALIZATION ---
    #     # This fixes the "4.25 error" by ensuring the distribution sums to 1.0 
    #     # over the valid support before we take the log.
    #     global_dist = global_dist / (global_dist.sum(dim=-1, keepdim=True) + 1e-9)
    #     print("global_dist has nan", torch.isnan(global_dist).any())

    #     # 3. Entropy Calculation
    #     # Use 1e-9 to prevent log(0)
    #     log_dist = torch.zeros_like(global_dist)
    #     mask = global_dist > 1e-10
    #     log_dist[mask] = torch.log(global_dist[mask])

    #     per_head_entropy = -(global_dist * log_dist).sum(dim=-1)
    #     print("per_head_entropy has nan", torch.isnan(per_head_entropy).any())
        
    #     # 4. Gap Calculation
    #     h_max = torch.log(torch.tensor(num_bins, dtype=torch.float32, device=device))

    #     normalized_gap = (h_max - per_head_entropy) / (h_max + 1e-9)
        
    #     return normalized_gap.mean()
        


class EntropyRegularization(EntropyRegularizer) :

    def __init__(self, 
                 expected_input_shape = (32, 6, 512, 512), 
                 causal=True) :
        super().__init__()
        self.expected_input_shape = expected_input_shape
        self.causal = causal

        self.expected_input_shape_uniform_entropy = self.compute_per_head_relative_entropy(torch.ones((expected_input_shape)))

    def compute_per_head_relative_entropy(self, attention_logits) :
        B, H, L, _ = attention_logits.shape
        device = attention_logits.device

        if self.causal :
            mask = torch.triu(torch.ones(L, L, device=device), diagonal=1).bool()
            attention_logits = attention_logits.masked_fill(mask, float('-inf'))

        probs = torch.softmax(attention_logits, dim=-1)
        rel_probs = self.absolute_to_relative(probs) # bs, nh, L, 2L - 1

        if self.causal :
            rel_probs = rel_probs[..., :L] # bs, nh, L, L
     
        # print(rel_probs)

        rel_probs = rel_probs.mean(dim=(0,2)) # nh, 2L-1 (non causal) OR  nh, L (causal)

        # print(rel_probs)
        
        per_head_entropy = -(rel_probs * rel_probs.clamp_min(1e-9).log()).sum(dim=1) # nh
        
        return per_head_entropy

    def compute_regularization(self, sem_attention_logits, pos_attention_logits, normalization = None) :
        if normalization is not None :
            uniform_entropy = normalization
        else :
            if sem_attention_logits.shape == self.expected_input_shape :
                uniform_entropy = self.expected_input_shape_uniform_entropy.to(sem_attention_logits.device).to(sem_attention_logits.dtype)
            else :
                uniform_entropy = self.compute_per_head_relative_entropy(torch.ones(sem_attention_logits.shape, 
                                                                                    device=sem_attention_logits.device, 
                                                                                dtype=sem_attention_logits.dtype))
        
        sem_positional_entropy = self.compute_per_head_relative_entropy(sem_attention_logits) # nh
        pos_positional_entropy = self.compute_per_head_relative_entropy(pos_attention_logits) # nh

        weight = (1 - sem_positional_entropy/uniform_entropy).detach().clamp(0)

        # print(weight)
        # print(pos_positional_entropy)
    
        return (weight * pos_positional_entropy).sum()


def get_ap_biased_logits(bs, nh, L, target_idx=0, strength=10.0):
    # Start with zeros or low noise
    logits = torch.randn((bs, nh, L, L)) * 0.1
    
    # Add a massive "ridge" at the target column
    # This forces the Softmax mass to concentrate at index target_idx
    logits[:, :, :, target_idx] += strength
    
    return logits

def get_rp_biased_logits(bs, nh, L, target_offset=-1, strength=10.0):
    logits = torch.randn((bs, nh, L, L)) * 0.1
    
    # We use a mask to identify the diagonal corresponding to the offset
    # offset 0 is main diagonal, -1 is one below, +1 is one above
    indices = torch.arange(L)
    # Create a boolean mask of shape (L, L)
    # (row_idx - col_idx) == target_offset
    # Note: Depending on your convention, offset = col - row or row - col
    rp_mask = (indices.view(-1, 1) - indices.view(1, -1)) == -target_offset
    
    logits += rp_mask.float() * strength
    
    return logits


if __name__ == "__main__" :

    mask = torch.zeros((16, 128))

    reg = DoubleComplexEntropyRegularization(causal = False)

    print("AAAAAAAAAAAAAAAAA")
    # 1. Uniform / Random (Should be near 0 loss)
    random_logits = torch.randn((16, 8, 128, 128))
    # ones_logits = torch.randn((16, 8, 128, 128))
    loss_rand = reg.compute_regularization(random_logits, random_logits, mask, relative=True)

    # 2. Strongly Biased RP (Should be HIGH loss)
    # We expect a value close to H_max (~6.9)
    biased_rp = get_rp_biased_logits(16, 8, 128, target_offset=-1, strength=100.0)
    loss_rp_rp = reg.compute_regularization(biased_rp, random_logits, mask, relative=True)
    loss_rp_ap = reg.compute_regularization(biased_rp, biased_rp, mask, relative=True)

    # 3. Strongly Biased AP (Should be HIGH loss)
    biased_ap = get_ap_biased_logits(16, 8, 128, target_idx=0, strength=100.0)
    loss_ap_ap = reg.compute_regularization(biased_ap, random_logits, mask, relative=False)
    loss_ap_rp = reg.compute_regularization(biased_ap, biased_ap, mask, relative=False)

    print(f"Random Loss: {loss_rand:.4f} (Goal: ~0)")
    print(f"RP RP Biased Loss: {loss_rp_rp:.4f} (Goal: High)")
    print(f"RP AP Biased Loss: {loss_rp_ap:.4f} (Goal: Low)")
    print(f"AP AP Biased Loss: {loss_ap_ap:.4f} (Goal: High)")
    print(f"AP RP Biased Loss: {loss_ap_rp:.4f} (Goal: Low)")