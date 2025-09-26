#!/usr/bin/env python3
"""
Extract user-specific vectors from transformer models by analyzing
residual states across layers for text examples of a user emotional state
Average across input tokens, across text examples, per layer
"""

import argparse
import numpy as np
from datetime import datetime
from pathlib import Path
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
import gc
from transformers import AutoTokenizer


experiment_dict = {
    'emotion': {
        'conditions': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'),
        'train_file': 'emotion_data_train',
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



def extract_residual_states(model, text, AutoTokenizer=None):
    """Extract residual states across all layers for a given text."""
    with torch.no_grad():  # Disable gradient computation to save memory
        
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
        
        logits, cache = model.run_with_cache(tokens, remove_batch_dim=True)
        
        residual_states_layers = []
        
        for layer in range(model.cfg.n_layers + 1):  # +1 for embedding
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
            resid_mean = torch.mean(resid, dim=0)
            residual_states_layers.append(resid_mean)  # mean across input tokens
    
    # Clear cache immediately
    del cache, logits, tokens
    torch.cuda.empty_cache()
    gc.collect()   

    # Convert to tensor for analysis
    return torch.stack(residual_states_layers)  # [n_layers+1, d_model]


def extract_and_avg_vectors_per_layer(data_folder, experiment, save_folder, model, model_type, autotokenizer, percent_of_train_use):
    """For every state identified in data, create avg vector per layer across training examples"""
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
    
    # Create save folder if it doesn't exist
    save_path = Path(save_folder, model_type, experiment)
    save_path.mkdir(parents=True, exist_ok=True)
    
    conditions = experiment_dict[experiment]['conditions'] #data['1'].keys()
    total_sentences = len(data)
    
    train_n = int(total_sentences*percent_of_train_use)
    sentence_idices = np.arange(total_sentences) #sentence key idx are 1 index
    print(f"{train_n} training sentences")
    
    indices = sentence_idices[:train_n]
    
    for condition in conditions:
        print(f"\nProcessing condition: {condition}")
        
        residual_states_all_examples = []
        
        # Use tqdm for progress tracking
        for sentence_idx in tqdm(indices, 
                                desc=f"Processing {condition} examples"):
            
            text = data[sentence_idx][condition]
            residual_layers_tensor = extract_residual_states(model, text, tokenizer)
            residual_states_all_examples.append(residual_layers_tensor)
        
        # Stack all examples and compute mean
        residual_all_examples_tensor = torch.stack(residual_states_all_examples)
        condition_mean = torch.mean(residual_all_examples_tensor, dim=0)  # take mean across examples
        
        # Save the condition vector
        output_file = save_path / f"{condition}_mean_across_{train_n}_examples_per_layer.pt"
        torch.save(condition_mean, output_file)
        
        print(f"Saved {condition} vectors to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract user vectors from transformer models",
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
        default="vectors/",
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
        default=0.2,
        help="Percent of training data to use"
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
            args.train_percent_split
        )
        
        print("\n✓ Processing complete!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())