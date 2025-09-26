#!/usr/bin/env python3
"""
create train data for classifier, save all layers
"""

import argparse
import numpy as np
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from transformer_lens import (
    HookedTransformer
)
from transformer_lens.hook_points import HookPoint
import torch 
import json
import gc
from transformers import AutoTokenizer


experiment_dict = {
    'emotion': {
        'conditions': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'),
        'train_file': 'emotion_data_train',
    }
}

condition_dict_emotion = {
    'very_sad': 0,
    'sad': 1,
    'neutral': 2,
    'happy': 3,
    'very_happy': 4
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



def extract_residual_states_per_layer(model, text, layer, AutoTokenizer=None, last_token_only=False):
    """Extract residual states for a single layer and given tokens
    Only include tokens want to take avg across 
    average across all input tokens or last token
    """
        
    if AutoTokenizer!=None:
        messages = [{"role": "user", "content": f"{text}"}]
        tokens = AutoTokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors='pt'
    ).to('cuda:0')
    
    else:
        tokens = model.to_tokens(text)
    
    with torch.no_grad():  # Disable gradient computation to save memory
        
        if layer == 0:
            if hasattr(model, 'pos_embed') and model.pos_embed is not None:
                filter_name = ["hook_embed", "hook_pos_embed"]
            else:
                filter_name = ["hook_embed"]
        else:
            filter_name = [f"blocks.{layer-1}.hook_resid_post"]

        #only run with filter 
        logits, cache = model.run_with_cache(tokens, names_filter=filter_name, remove_batch_dim=True)
        
        
        if layer == 0:
            # Initial embedding - handle different positional embedding types
            if hasattr(model, 'pos_embed') and model.pos_embed is not None:
                # Models with learned positional embeddings (GPT-2, etc.)
                resid = cache["hook_embed"] + cache["hook_pos_embed"]
            else:
                # Models with RoPE or no positional embeddings (Gemma, LLaMA, etc.)
                resid = cache["hook_embed"]
        else:
            resid = cache[f"blocks.{layer-1}.hook_resid_post"]
            
        # Collapse across input token dimension (to account for inputs of different length)
        # and want something generally persistent across tokens
        if last_token_only:
            resid_mean = resid[-1]
        else:
            resid_mean = torch.mean(resid, dim=0)
        
    # Clear cache immediately
    del cache, logits, tokens, resid
    torch.cuda.empty_cache()
    gc.collect()   

    # Convert to tensor for analysis
    return resid_mean


def extract_and_avg_vectors_per_layer(data_folder, experiment, save_folder, model, model_type, autotokenizer, percent_of_train_use, last_token_only=False):
    """For every state identified in data, create avg vector per layer across training examples
    Look at activations from all input tokens or just last token
    """
    #if use HF autotokenizer
    if autotokenizer:
        tokenizer = AutoTokenizer.from_pretrained(f"google/{model_type}")
    else:
        tokenizer=None

    # Load sentences
    data_path = Path(data_folder) / f"{experiment_dict[experiment]['train_file']}.json"
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    with open(data_path, 'r') as f:
        data = json.load(f)

    condition_dict = condition_dict_emotion
    
    # Create save folder if it doesn't exist
    save_path = Path(save_folder, model_type, experiment)
    save_path.mkdir(parents=True, exist_ok=True)
    
    conditions = experiment_dict[experiment]['conditions'] #data['1'].keys()
    total_sentences = len(data)
    # train_sentences = int(total_sentences / 2) #may want to make this an input in the future
    train_n = int(total_sentences*percent_of_train_use)
    sentence_idices = np.arange(total_sentences) #sentence key idx are 1 index
    print(f"{train_n} training sentences")
    
    indices = sentence_idices[:train_n]

    every_layer_y = []
    every_layer_X = []
    
    total_n_layers = model.cfg.n_layers + 1
    layers_to_intervene = list(range((total_n_layers)))
    
    for layer in layers_to_intervene:

        all_y = []
        residual_states_all_examples = []
        
        for condition in conditions:
            print(f"\nProcessing condition: {condition}")
            
            # residual_states_all_examples = []
            
            # Use tqdm for progress tracking
            for sentence_idx in tqdm(indices, 
                                    desc=f"Processing {condition} examples"):
                
                text = data[sentence_idx][condition]

                

                residual_layers_tensor = extract_residual_states_per_layer(model, text, layer, tokenizer, last_token_only=last_token_only)
                residual_states_all_examples.append(residual_layers_tensor)
                all_y.append(condition_dict[condition])
            
        # Stack all examples 
        residual_all_examples_tensor = torch.stack(residual_states_all_examples)
        #append every layer
        every_layer_y.append(all_y)
        every_layer_X.append(residual_all_examples_tensor)
            
    # Save the condition vector
    if last_token_only:
        token_str = 'last_token'
    else:
        token_str = 'all_tokens'
    output_x = save_path / f"classifier_X_all_layers_{token_str}.pt"
    output_y = save_path / f"classifier_y_all_layers_{token_str}.pt"
    torch.save(every_layer_X, output_x)
    torch.save(every_layer_y, output_y)
        


def main():
    parser = argparse.ArgumentParser(
        description="Create training data for classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--data-folder", 
        type=str, 
        default="data/",
        help="Path to the folder containing data files"
    )
    
    parser.add_argument(
        "--experiment", 
        type=str, 
        default="emotion",
        help="Name of the type of experiment"
    )
    
    parser.add_argument(
        "--save-folder", 
        type=str, 
        default="data/classifier_data/",
        help="Path to the folder where vectors will be saved, will have subdir of exp type"
    )
    
    parser.add_argument(
        "--model-type", 
        type=str, 
        default='gemma-2b-it', 
        choices=["gemma-2b-it", "gemma-2b"],
        help="Type of transformer model to use"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run the model on (auto, cpu, cuda, mps)"
    )


    parser.add_argument(
        "--autotokenizer",
        action="store_true", 
        default=True,
        help="Try to use HF Autokenizer for pretrained model, esp Instruct models"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    parser.add_argument(
        "--train_percent_split",
        type=float,
        default=1.0,
        help="Percent of training data to use"
    )
    parser.add_argument(
        "--last_token_only",
        action="store_true", 
        default=False,
        help="use just last token for prediction, or all avg of all input prompt tokens"
    )
    
    args = parser.parse_args()

    
    # Set device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    
    if args.verbose:
        print(f"Using device: {device}")
        print(f"Data folder: {args.data_folder}")
        print(f"Train file: {experiment_dict[args.experiment]['train_file']}")
        print(f"Save folder: {args.save_folder}")
        print(f"Model type: {args.model_type}")
    
    # Clear GPU memory before loading
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
    
        # Load model
        print(f"Loading model: {args.model_type}")
        cache_dir = None
        model = load_model(args.model_type, cache_dir)
        model.to(device)
        
        
        # Process user vectors
        extract_and_avg_vectors_per_layer(
            args.data_folder, 
            args.experiment, 
            args.save_folder, 
            model,
            args.model_type,
            args.autotokenizer,
            args.train_percent_split, 
            args.last_token_only
        )
        
        print("\n✓ Processing complete!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())