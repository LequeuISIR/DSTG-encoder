import yaml
from src.neobert.model import NeoBERTLMHead, NeoBERTConfig, NeoBERTForQuestionAnswering
from src.neobert.model.model_v2 import NeoBERTLMHead as OldNeoBERTLMHead
import torch

DSTG_PATH = "/path/to/70000/pytorch_model.bin"
NOROPE_NEOBERT_PATH = "/path/to/70000/pytorch_model.bin"
NEOBERT_PATH = "/path/to/70000/pytorch_model.bin"
POSBIAS_NEOBERT_PATH = "/path/to/70000/pytorch_model.bin"


def load_model_from_checkpoint(ckpt_path) :
    if ("dstg" in ckpt_path.lower()) or ("pnb" in ckpt_path.lower()) :
        print("loading DSTG")
        with open("conf/model/posneobert.yaml", "r") as f_in :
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
        with open("conf/model/neobert.yaml", "r") as f_in :
            config = yaml.safe_load(f_in)
        config["AP_embeddings"] = True if ckpt_path == NOROPE_NEOBERT_PATH else False
        config["posneobert"] = False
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





def load_squad_model_from_checkpoint(ckpt_path) :
    if ("posneobert" in ckpt_path.lower()) or ("pnb" in ckpt_path.lower()) :
        print("loading PosNeoBERT")
        with open("conf/model/posneobert.yaml", "r") as f_in :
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
        with open("conf/model/neobert.yaml", "r") as f_in :
            config = yaml.safe_load(f_in)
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

        config["pos_intermediate_size"] = 4 * config.get("pos_size",0) 
        config["intermediate_size"] =  4 * config["hidden_size"] 
        # print("TRYING")
        neobertconfig = NeoBERTConfig(**config)
        model = NeoBERTForQuestionAnswering(neobertconfig)
        # print("ici", ckpt["model.transformer_encoder.5.ffn.w12.weight"].shape)
        model.load_state_dict(torch.load(ckpt_path), strict=False)
        return model
        
    except :
        print("EXCEPTION FOUND")
        neobertconfig = NeoBERTConfig(**config)
        model = NeoBERTForQuestionAnswering(neobertconfig)
        
        # ckpt= torch.load(ckpt_path)
        model.load_state_dict(torch.load(ckpt_path), strict=False)
        return model
    # except RuntimeError as e:
    #     print("failed 1")
    
    # try :
    #     neobertconfig = NeoBERTConfig(**config)
    #     model = OldNeoBERTLMHead(neobertconfig)
    #     model.load_state_dict(torch.load(ckpt_path))
    #     return model
    # except RuntimeError as e:
    #     print("failed 2")

    
    
    # except RuntimeError as e:
    #     print("failed 2")
    #     print(e)
    
    # neobertconfig = NeoBERTConfig(**config)
    # model = OldNeoBERTLMHead(neobertconfig)
    # model.load_state_dict(torch.load(ckpt_path))
    # return model

    # except RuntimeError:
    #     print("failed 4")

    # # raise RuntimeError


