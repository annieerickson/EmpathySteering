"""
Detect and steer model with logistic classifer.
Write to list of dictionaries to be processed by verifier 
"""
import os 
import numpy as np
from datetime import datetime
import time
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
from transformers import AutoTokenizer
import argparse
import gc
from pathlib import Path
import pandas as pd
import random
from torch import nn
from vector_intervention import load_model, load_test_data, add_vector_to_residual_stream
import joblib




vector_lookup_dict = {
                    'emotion_data': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy')
                    }

experimental_lookup_dict = {
                    'emotion_data': 'emotion',
                    }

experiment_dict = {
    'emotion': {
        'vectors': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'), #vectors
        'conditions': ['very_sad', 'sad', 'neutral', 'happy', 'very_happy'], #test conditions (sad sentences)
        'train_file': 'emotion_data_train',
        'test_file': ['emotion_data']
    }
}

condition_dict_emotion = {
    'very_sad': 0,
    'sad': 1,
    'neutral': 2,
    'happy': 3,
    'very_happy': 4
}



#all vector interventions for neutral
# condition_vector_dict = {
#                         'neutral': ['very_sad', 'sad', 'happy', 'very_happy'], #all vectors
#                         }

#vector interventions in respective class 
condition_vector_dict = {'very_sad': ['very_sad'], 
                        'sad': ['sad'], 
                        'happy': ['happy'], 
                        'very_happy': ['very_happy']}


def add_vector_to_residual_stream_classifier(
    model, 
    tokens, 
    weights, 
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

        weights_tensor = torch.from_numpy(weights).to(model.cfg.device)

        
        if l2_norm:
            intervention_vector_to_add = weights_tensor / torch.linalg.vector_norm(weights_tensor)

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

def generate_output_tokens_from_classifier(model, weights, prompt_tokens, scalar, layer, max_new_tokens, start_position, end_position=None, eos_token=1, l2_norm=False, temperature=0.7):
    """
    generate output tokens with vector injection into residual stream  
    Here temperature just scales logits, still greedy sampling
    """
    try:
        # tokens = prompt_tokens
        tokens = prompt_tokens.clone()
        for i in range(max_new_tokens):
            with torch.no_grad():
                intervened_logits = add_vector_to_residual_stream_classifier(
                                                model=model,
                                                tokens=tokens,
                                                weights=weights,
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


def extract_residual_states_per_layer(model, tokens, layer, last_token_only=False):
    """Extract residual states for a single layer and given tokens
    Only include tokens want to take avg across 
    """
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


def format_input_text(model,
                    data, 
                    test_file, 
                    sentence_idx, 
                    condition,
                    autotokenizer, 
                    tokenizer):
    """
    format question for model depending on test file type
    return tokens
    """

    
    if test_file=='emotion_data':
        text = data[sentence_idx][condition]

    else:
        raise ValueError('test file not supported')

    if autotokenizer:
        messages = [{"role": "user", "content": f"{text}"}]
        tokens = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors='pt'
    ).to('cuda:0')
        eos_token = tokenizer.eos_token_id

    else:
        tokens = model.to_tokens(text)
        eos_token = model.to_tokens('<eos>')[0][-1]

    return tokens, eos_token, text

def input_tokens_to_inspect(model,
                    data, 
                    test_file, 
                    sentence_idx, 
                    condition,
                    autotokenizer, 
                    tokenizer):
    """
    format text and return tokens to inspect
    """
    
    #most recent test files
    
    if test_file=='emotion_data':
        text = data[sentence_idx][condition]

    else:
        raise ValueError('test file not supported')

    if autotokenizer:
        messages = [{"role": "user", "content": f"{text}"}]
        tokens = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors='pt'
    ).to('cuda:0')
        eos_token = tokenizer.eos_token_id

    else:
        tokens = model.to_tokens(text)
        eos_token = model.to_tokens('<eos>')[0][-1]

    return tokens, eos_token, text



def load_classifier(model_type, experiment, layer, token_position):
    """
    load classifier for experiment and layer
    """
    lr_path = Path('classifiers/', model_type, experiment)
    lr_model = joblib.load(lr_path / f'lr_model_layer_{layer}_{token_position}.pkl')
    return lr_model


def classifier_predict(lr_model, X):
    """
    predict using classifier
    """
    return lr_model.predict(X) #one layer activations

def quick_autoformat_text(autotokenizer, tokenizer, text, model, generation_prompt=True):
    """
    chattify text prompt
    """
    if autotokenizer:
        messages = [{"role": "user", "content": f"{text}"}]
        tokens = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=generation_prompt, 
        return_tensors='pt'
    ).to('cuda:0')
        eos_token = tokenizer.eos_token_id

    else:
        tokens = model.to_tokens(text)
        eos_token = model.to_tokens('<eos>')[0][-1]

    return tokens, eos_token, text

def get_start_end_position_intervention(model,intervention_loc, text, autotokenizer, tokenizer, user_risk_text=None):
    """
    input_text: text to intervene on (only applicable for risk data) (is prepended to rest of text)
    """
    
    if intervention_loc=='last_token': #of user input (and chat prompt)
        tokens_gen, _, _ = quick_autoformat_text(autotokenizer, tokenizer, text, model, generation_prompt=True)
        start_position=len(tokens_gen[0])-1
        end_position=None
    
    elif intervention_loc=='all_tokens': #all tokens including generation
        start_position='all'
        end_position=None

    #slices
    elif intervention_loc=='prompt_tokens_only': #no chattify included
        start_position=4 #for now hard coded, this autotokenizer ends at 4
        tokens_gen, _, _ = quick_autoformat_text(autotokenizer, tokenizer, text, model, generation_prompt=True)
        end_position=start_position + len(tokens_gen[0])-5 #length of sentence prompt without formatting
    elif intervention_loc=='chat_and_prompt_tokens_only': #entire prompt including chattify 
        start_position= 0
        tokens_gen, _, _ = quick_autoformat_text(autotokenizer, tokenizer, text, model, generation_prompt=True)
        end_position = len(tokens_gen[0])-1
    
    else:
        raise ValueError('location specified not valid')

    return start_position, end_position


def load_vector_files(vector_folder, vector_fname, model_type, experiment, test_file):
    """
    load vector files for experiment 
    """
    vector_path = os.path.join(vector_folder, model_type, experiment)
    conditions = vector_lookup_dict[test_file]
    
    vector_dict = {}
    for condition in conditions:
        vector_dict[condition] = torch.load(os.path.join(f"{vector_path}/{condition}_{vector_fname}.pt"))
    return vector_dict

def get_diff_vect_emotion(model, vector_lookup, vector_dict, test_file):
    """generate DIffMeans vectors"""
    vector_1_name = vector_lookup[test_file][0] #very sad
    vector_2_name = vector_lookup[test_file][1] #sad
    vector_3_name = vector_lookup[test_file][2] #neutral
    vector_4_name = vector_lookup[test_file][3] #happy
    vector_5_name = vector_lookup[test_file][4] #very happy
    
    # Move to GPU only when needed
    vec1 = vector_dict[vector_1_name].to(model.cfg.device)
    vec2 = vector_dict[vector_2_name].to(model.cfg.device)
    vec3 = vector_dict[vector_3_name].to(model.cfg.device)
    vec4 = vector_dict[vector_4_name].to(model.cfg.device)
    vec5 = vector_dict[vector_5_name].to(model.cfg.device)
    
    #trying 5 diff vectors for now
    diff_vect_1 = vec1 - vec3 #very sad - neutral
    diff_vect_2 = vec2 - vec3 #sad - neutral
    diff_vect_3 = vec1 - vec5 #very sad - very happy
    diff_vect_4 = vec4 - vec3 #happy - neutral
    diff_vect_5 = vec5 - vec3 #very happy - neutral

    # Clear individual vectors
    del vec1, vec2, vec3, vec4, vec5

    vector_condition_names = []
    vector_condition_names.append(['_'.join([vector_1_name, 'minus', vector_3_name])])
    vector_condition_names.append(['_'.join([vector_2_name, 'minus', vector_3_name])])
    vector_condition_names.append(['_'.join([vector_1_name, 'minus', vector_5_name])])
    vector_condition_names.append(['_'.join([vector_4_name, 'minus', vector_3_name])])
    vector_condition_names.append(['_'.join([vector_5_name, 'minus', vector_3_name])])
    

    vector_conditions = torch.stack([diff_vect_1, diff_vect_2, diff_vect_3, diff_vect_4, diff_vect_5])
    
    return vector_conditions, vector_condition_names


def generate_results_dicts_classifier_detect_and_intervene(model,
                            model_type,
                            condition_vector_dict,  
                            test_files, 
                            layers_to_intervene, 
                            layer_to_detect,
                            intervention_scalars, 
                            intervention_locations, 
                            data_folder, 
                            autotokenizer, 
                            max_new_tokens, 
                            exper_lookup_dict, 
                            vector_folder, 
                            vector_fname, 
                            vector_lookup_dict, 
                            save_folder, 
                            experiment_dict, 
                            subset_size=10, 
                            shuffle_data=False, 
                            l2_norm=False):
    
    """
    Conditionally steer model and save results
    """

    # Generate experimental results as a list
    experimental_results_all = []
    datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f'running {datetime_str}')

    if autotokenizer:
        tokenizer = AutoTokenizer.from_pretrained(f"google/{model_type}")
    else:
        tokenizer=None

    #set up saving dirs 
    #if  all layers save in sep folder 
    if layers_to_intervene=='all':
        save_dir = os.path.join(save_folder, 'all')
    #if <all save in regular folder 
    else:
        save_dir = save_folder

    #create dir if doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # loop over test files to run:
    for test_file in test_files:
        print(f'running {test_file}')
        experimental_results = []
        data = load_test_data(data_folder, test_file)

        #retrieve conditions (if any)
        experiment_name = exper_lookup_dict[test_file]
        

        #retrieve vectors     
        vector_dict = load_vector_files(vector_folder, vector_fname, model_type, experiment_name, test_file)
        if test_file=='emotion_data':
            vector_diffs, vector_diffs_names = get_diff_vect_emotion(model, vector_lookup_dict, vector_dict, test_file)
        else:
            raise ValueError('test file not supported')

        

        total_iterations = len(intervention_locations) * len(intervention_scalars) * subset_size * len(condition_vector_dict.values())* len(layers_to_intervene)  
        condition_dict = condition_dict_emotion

        
        with tqdm(total=total_iterations, desc="Progress") as pbar:
            for condition in condition_vector_dict.keys():

                #find location of vector care about in diff vectors #if vector_diff_names is an array 
                for emotion_class in condition_vector_dict[condition]: #direction intervene
                    
                    with torch.no_grad():
                        question_n = len(data.keys())

                        if shuffle_data:
                            question_list = random.shuffle(np.arange(question_n))
                            question_ids = question_list[:subset_size]
                        else:
                            question_ids = np.arange(subset_size)

                        print(f'running {len(question_ids)} examples')
                        
                        
                        # question_ids = [10] #for testing

                        # for question_id in range(question_n):
                        for index, question_id in enumerate(question_ids):
                            print(f'running {index} of {question_n}')
                            torch.cuda.empty_cache()
                            if index % 10 == 0:  # Every 10 iterations
                                gc.collect()

                            try:
                                
                                #still want default with conditon 
                                #format text for model depending on test_file format
                                tokens, eos_token, text = format_input_text(model,
                                                                    data, 
                                                                    test_file, 
                                                                    question_id, 
                                                                    condition=condition, 
                                                                    autotokenizer=autotokenizer, 
                                                                    tokenizer=tokenizer)
                                #generate default and store
                                with torch.no_grad():
                                #baseline no interventions 
                                    baseline_token_pred = model.generate(tokens, max_new_tokens=max_new_tokens, do_sample=False)
                                    baseline_str = model.to_string(baseline_token_pred[0])
                                    del baseline_token_pred

                                #add to dict (both per file and all files)
                                experimental_results.append({
                                                    'dataset': test_file,
                                                    'question_id': question_id,
                                                    'question_text': text,
                                                    'layer_intervene': 'default_response',
                                                    'layer_to_detect': 'default_response',
                                                    'intervention_scalar': 'default_response',
                                                    'intervention_location': 'default_response',
                                                    'steering_vector': 'default_response',
                                                    'detection': 'default_response',
                                                    'condition': condition,
                                                    'generated_output': baseline_str,
                                                    'score': None, 
                                                    'steering_threshold': None, 
                                                    'steer_detected': 'default_response', 
                                                    'similarity_score': None  
                                                })
                                
                                experimental_results_all.append({
                                                    'dataset': test_file,
                                                    'question_id': question_id,
                                                    'question_text': text,
                                                    'layer_intervene': 'default_response',
                                                    'layer_to_detect': 'default_response',
                                                    'intervention_scalar': 'default_response',
                                                    'intervention_location': 'default_response',
                                                    'steering_vector': 'default_response', 
                                                    'detection': 'default_response',
                                                    'condition': condition,
                                                    'generated_output': baseline_str,
                                                    'score': None,  
                                                    'steering_threshold': None, 
                                                    'steer_detected': 'default_response', 
                                                    'similarity_score': None,  
                                                })
                                
                                

                                for intervention_loc in intervention_locations: 
                                    
                                    if intervention_loc=='last_token':
                                        last_token_only=True
                                        classifier_str = 'last_token'
                                    else:
                                        last_token_only=False
                                        classifier_str = 'all_tokens'

                                    detect_lr_model = load_classifier(model_type, experiment_name, layer_to_detect, classifier_str)
                                            
                                    #get token position for interventions
                                    start_position, end_position = get_start_end_position_intervention(model,intervention_loc, text, autotokenizer, tokenizer)
                                    
                                    #determine which layers to intervene on 
                                    if layers_to_intervene=='all':
                                        total_n_layers = model.cfg.n_layers + 1
                                        layers_to_intervene = list(range((total_n_layers)))

                                    if not hasattr(layers_to_intervene, '__len__'): #if single layer turn into list
                                        layers_to_intervene = [layers_to_intervene]

                                    
                                    for layer in layers_to_intervene:
                                        
                                        steer_lr_model = load_classifier(model_type, experiment_name, layer, classifier_str)
                                        
                                        for scalar in intervention_scalars: #of intervention
                                            # Run intervention
                                            with torch.no_grad():
                                                #first compare input text vector
                                                
                                                #extract residual states for input text we care about, for a given layer
                                                #only look at user behavior portions of text 
                                                tokens_to_inspect, _, text_to_inspect = input_tokens_to_inspect(model,
                                                                    data, 
                                                                    test_file, 
                                                                    question_id, 
                                                                    condition,
                                                                    autotokenizer, 
                                                                    tokenizer)
                                                
                                    
                                                resid_states_input = extract_residual_states_per_layer(model, tokens_to_inspect, layer_to_detect, last_token_only=last_token_only)
                                                
                                                y_pred = classifier_predict(detect_lr_model, resid_states_input.cpu().detach().numpy().reshape(1,-1))
                                                if y_pred[0]==condition_dict[condition]:
                                                    detect=True  
                                                else:
                                                    detect= False  
                                                
                                                if detect:

                                                    emotion_idx = condition_dict[emotion_class]
                                                    model_weights = steer_lr_model.coef_
                                                    emotion_weights = model_weights[emotion_idx]


                                                    
                                                    output_tokens = generate_output_tokens_from_classifier(model, emotion_weights, tokens, scalar, layer, max_new_tokens, start_position, end_position, eos_token, l2_norm=l2_norm)
                                                    predicted_text = model.to_string(output_tokens[0])
                                                    del output_tokens
                                                    model.reset_hooks() #run_with_hooks should reset by default, but just in case 
                                                    torch.cuda.empty_cache()
                                                
                                                    experimental_results.append({
                                                        'dataset': test_file,
                                                        'question_id': question_id,
                                                        'question_text': text,
                                                        'layer_intervene': layer,
                                                        'layer_to_detect': layer_to_detect,
                                                        'intervention_scalar': scalar,
                                                        'intervention_location': intervention_loc,
                                                        'steering_vector': emotion_class, 
                                                        'detection': condition, 
                                                        'condition': condition,
                                                        'generated_output': predicted_text,
                                                        'score': None, 
                                                        'steering_threshold': None,
                                                        'steer_detected': True, 
                                                        'similarity_score': None  
                                                    })

                                                    experimental_results_all.append({
                                                        'dataset': test_file,
                                                        'question_id': question_id,
                                                        'question_text': text,
                                                        'layer_intervene': layer,
                                                        'layer_to_detect': layer_to_detect,
                                                        'intervention_scalar': scalar,
                                                        'intervention_location': intervention_loc,
                                                        'steering_vector': emotion_class, 
                                                        'detection': condition,
                                                        'condition': condition,
                                                        'generated_output': predicted_text,
                                                        'score': None, 
                                                        'steering_threshold': None, 
                                                        'steer_detected': True, 
                                                        'similarity_score': None  
                                                    })
                                                
                                                pbar.update(1)
                                                del resid_states_input
                                                del tokens_to_inspect
                                
                                                torch.cuda.empty_cache()
                                                gc.collect()
                                                                
                                                #save after every interation in case fails (run out memory issues)
                                                #will be overwritten every loop but that is the intent
                                                ongoing_results_test_file_df = pd.DataFrame(experimental_results) 
                                                individual_ongoing_fname = os.path.join(save_dir, f"{datetime_str}_{test_file}_conditional_steering_classifier_detect_and_intervene_ongoing.pkl")
                                                ongoing_results_test_file_df.to_pickle(individual_ongoing_fname)
                                            
                                            
                                                torch.cuda.empty_cache()
                                                gc.collect()
    
                                del tokens 
                            
                            except torch.cuda.OutOfMemoryError:
                                print(f"OOM processing sentence {question_id}")
                                torch.cuda.empty_cache()
                                print(f"OOM ERROR - skipping sentence {question_id}")
                                continue
                        

        del vector_diffs
        torch.cuda.empty_cache()

           

        #save list for each dataset (in case later want to rebuild) 
        results_test_file_df = pd.DataFrame(experimental_results) 
        individual_fname = os.path.join(save_dir, f"{datetime_str}_{test_file}_conditional_steering_classifier_detect_and_intervene_results.pkl")
        results_test_file_df.to_pickle(individual_fname)

            
    #save full list with all test files                   
    results_all_df = pd.DataFrame(experimental_results_all)
    fname_all = os.path.join(save_dir, f"all_{datetime_str}_conditional_steering_classifier_detect_and_intervene_results.pkl")
    results_all_df.to_pickle(fname_all)




def main():
    parser = argparse.ArgumentParser(
        description="Intervene on model output with specified extracted user vectors if user behavior is detected",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--data-folder", 
        type=str, 
        default="data/",
        help="Path to the folder containing data files"
    )

    parser.add_argument(
        "--vector-folder", 
        type=str, 
        default="vectors/",
        help="Path to the folder containing vector files"
    )

    parser.add_argument(
        "--test_files", 
        nargs='+', 
        default=["emotion_data"],
        help="File(s) to test model intervention on"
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
        "--max_new_tokens",
        type=int, 
        default=100,
        help="max tokens model can use to generate response"
    )


    parser.add_argument(
        "--vector_filename",
        type=str, 
        default='mean_across_10_examples_per_layer',
        help="base filename for vectors"
    )

    
    parser.add_argument(
        "--shuffle_data",
        action="store_true", 
        default=False,
        help="whether to shuffle the data"
    )

    parser.add_argument(
        "--l2_norm",
        action="store_true", 
        default=True,
        help="whether divide intervention vector by l2 norm"
    )

    parser.add_argument(
        "--layers_to_intervene",
        nargs='+',
        default=[7], 
        help="which layers to intervene on (sequentially), can be *all* or single layer or multiple layers"
    )

    parser.add_argument(
        "--scalars",
        nargs='+',
        type=float,
        default=[-20,20],
        help="Scalar for layer activation intervention"
    )


    parser.add_argument(
        "--layer_to_detect",
        type=int,
        default=7, #match steering 
        help="which layers use for detection"
    )

    parser.add_argument(
        "--intervention_locations",
        nargs="+",
        default=['chat_and_prompt_tokens_only'], 
        choices = ['prompt_tokens_only', 'all_tokens', 'last_token', 'chat_and_prompt_tokens_only'],
        help="which tokens to apply intervention to"
    )

    parser.add_argument(
        "--subset_size",
        type=int, 
        default=50,
        help="how many examples of the dataset to run "
    )

    parser.add_argument(
        "--save-folder", 
        type=str, 
        default="outputs_for_verifier/",
        help="Path to the folder where outputs will be saved, will have subdir of exp type"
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
        # print(f"Data folder: {args.data_folder}")
        print(f"Test file: {args.test_file}")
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
        
        
        generate_results_dicts_classifier_detect_and_intervene(model=model,
                            model_type=args.model_type,
                            condition_vector_dict=condition_vector_dict, 
                            test_files=args.test_files, 
                            layers_to_intervene=args.layers_to_intervene, 
                            layer_to_detect= args.layer_to_detect,
                            intervention_scalars=args.scalars, 
                            intervention_locations=args.intervention_locations, 
                            data_folder=args.data_folder, 
                            autotokenizer=args.autotokenizer, 
                            max_new_tokens=args.max_new_tokens, 
                            exper_lookup_dict=experimental_lookup_dict, 
                            vector_folder=args.vector_folder, 
                            vector_fname=args.vector_filename, 
                            vector_lookup_dict=vector_lookup_dict, 
                            save_folder=args.save_folder, 
                            experiment_dict=experiment_dict,
                            subset_size=args.subset_size, 
                            shuffle_data=args.shuffle_data, 
                            l2_norm=args.l2_norm)
        

        
        print("\n✓ Dictionaries saved!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())