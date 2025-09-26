
#!/usr/bin/env python3
"""
Helper file for vector intervention functions
"""
import os 
import numpy as np
from datetime import datetime
from tqdm import tqdm
from transformer_lens import (
    ActivationCache,
    FactoredMatrix,
    HookedTransformer,
    HookedTransformerConfig,
    utils,
)
from transformer_lens.hook_points import HookPoint
import torch 
import json
from transformers import AutoTokenizer
from pathlib import Path


experiment_dict = {
    'emotion': {
        'vectors': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'), #vectors
        'conditions': ['very_sad', 'sad', 'neutral', 'happy', 'very_happy'], #test conditions (sad sentences)
        'train_file': 'emotion_data_train',
        'test_file': ['emotion_data']
    }
}

def load_model(model_type, cache_dir=None):
    """Load the specified transformer model."""
    # Prepare kwargs for cache directory if specified
    model_kwargs = {}
    if cache_dir:
        model_kwargs['cache_dir'] = cache_dir
    
    if model_type == 'gemma-2b':
        return HookedTransformer.from_pretrained("google/gemma-2b", **model_kwargs)
    elif model_type == 'gemma-2b-it':
        return HookedTransformer.from_pretrained("google/gemma-2b-it", **model_kwargs)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")




def load_vector_files(vector_folder, vector_fname, model_type, experiment, experiment_dictionary):
    """
    load vector files for experiment 
    """
    vector_path = os.path.join(vector_folder, model_type, experiment)

    conditions = experiment_dictionary[experiment]['vectors']
    vector_dict = {}
    for condition in conditions:
        vector_dict[condition] = torch.load(os.path.join(f"{vector_path}/{condition}_{vector_fname}.pt"))
    return vector_dict

def load_test_data(data_folder, test_file):
    with open(data_folder + test_file + '.json', 'r') as f:
        data = json.load(f)
    return data


def generate_output_tokens(model, diff_vector, prompt_tokens, scalar, layer, max_new_tokens, start_position, end_position=None, eos_token=1, l2_norm=False, temperature=0.7):
    """
    generate output tokens with vector injection into residual stream  
    Here temperature just scales logits, still greedy sampling
    """
    try:
        
        tokens = prompt_tokens.clone()
        for i in range(max_new_tokens):
            with torch.no_grad():
                intervened_logits = add_vector_to_residual_stream(
                                                model=model,
                                                tokens=tokens,
                                                intervention_vector=diff_vector,
                                                scalar=scalar,
                                                layer=layer,
                                                start_position=start_position,
                                                end_position=end_position,
                                                hook_point="resid_post", 
                                                l2_norm=l2_norm
                                            )

            #only care about last token 
            last_token_logits = intervened_logits[:,-1,:]
            del intervened_logits
            #randomness
            scaled_logits = last_token_logits / temperature
            # Convert to probabilities
            probs = torch.softmax(scaled_logits, dim=-1)
            #greedy
            next_token = torch.argmax(probs, dim=-1)
            del last_token_logits, scaled_logits, probs
            tokens = torch.cat([tokens,next_token.unsqueeze(dim=1)],dim=1) #turn next token from 1, into 1,1 to match dim of tokens
            if next_token==eos_token:
                return tokens

            # Clear cache periodically
            if i % 10 == 0:
                torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError:
        print(f"OOM during token generation at token {i}")
        torch.cuda.empty_cache()
    
    return tokens


def add_vector_to_residual_stream(
    model, 
    tokens, 
    intervention_vector, 
    scalar, 
    layer, 
    start_position=-1, 
    end_position=None,
    hook_point="resid_post", 
    l2_norm=False
):
    """
    Add a scaled vector to the residual stream at a specific layer and position
    
    Args:
        model: HookedTransformer model
        tokens: Input tokens
        intervention_vector: Vector to add (shape: [d_model])
        scalar: Scaling factor for the vector
        layer: Which layer to intervene on (0-indexed) starting with embedding space, block0 at index 1
        position: Which token position to intervene on (-1 for last)
        hook_point: Which residual stream point ("resid_pre", "resid_mid", "resid_post")
    
    Returns:
        logits: Model output after intervention
    """
    def intervention_hook(resid, hook):

        intervention_vector_to_add = intervention_vector[layer,:]
        if l2_norm:
            intervention_vector_to_add = intervention_vector_to_add / torch.linalg.vector_norm(intervention_vector_to_add)

        if start_position==-1:
            # pos = start_position if start_position >= 0 else resid.shape[-2] - 1
            resid[..., start_position, :] = resid[..., start_position, :] + scalar * intervention_vector_to_add 

        elif start_position=='all':
            resid[...] = resid[...] + scalar * intervention_vector_to_add
        elif start_position!=None and end_position==None:
            resid[..., start_position, :] = resid[..., start_position, :] + scalar * intervention_vector_to_add
        elif start_position!=None and end_position!=None: #slices (for prompt only, and chat prompt only)
            resid[..., start_position:end_position, :] = resid[..., start_position:end_position, :] + scalar * intervention_vector_to_add
        else:
            raise ValueError('position not valid')

        return resid

    if layer==0:
        if hasattr(model, 'pos_embed') and model.pos_embed is not None:
            # GPT-2 style: intervene after embeddings are combined
            hook_name =  "blocks.0.hook_resid_pre"
        else:
            # RoPE models: intervene on token embeddings directly
            hook_name = "hook_embed"

    else:
        hook_name = f"blocks.{layer-1}.hook_{hook_point}"
        
    #should automatically reset hooks after forward pass
    try:
        with torch.no_grad():
            result = model.run_with_hooks(
            tokens,
            fwd_hooks=[(hook_name, intervention_hook)]
        )
        return result
    finally:
        # Ensure hooks are reset even if there's an error
        model.reset_hooks()




