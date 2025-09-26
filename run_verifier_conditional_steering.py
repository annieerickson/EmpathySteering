#!/usr/bin/env python3
"""
Score conditionally steered model interventions using LLM judge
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
import json
from transformers import AutoTokenizer
import argparse
from pathlib import Path
import pickle 
import re
import pandas as pd
import json
from datetime import datetime
import logging
import openai
import dotenv
from typing import Dict, Optional, Any
from vector_intervention import load_test_data

dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


vector_lookup_dict = {
                    'emotion_data': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'),
                    'emotion_data_train': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'),
                    }

#find experiment type by test file name
experimental_lookup_dict = {
                    'emotion_data': 'emotion',
                    'emotion_data_train': 'emotion',
                    }

experiment_dict = {
    'emotion': {
        'vectors': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'), #vectors
        'conditions': ['very_sad', 'sad', 'neutral', 'happy', 'very_happy'], #test conditions (sad sentences)
        'train_file': 'emotion_data_train',
        'test_file': ['emotion_data']
    }
}

# Configure logging
# Disable HTTP request logging from the underlying libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING) 
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



class LLMConfig:
    """Configuration for LLM optimization parameters"""
    def __init__(self, max_completion_tokens: int = 50, max_retries: int = 3, retry_delay: float = 2.0, timeout_seconds: int = 30, temperature: float = 0.7):
        self.max_completion_tokens = max_completion_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'max_completion_tokens': self.max_completion_tokens,
            'max_retries': self.max_retries,
            'retry_delay': self.retry_delay,
            'timeout_seconds': self.timeout_seconds,
            'temperature': self.temperature
        }
#api
class RobustAPIClient:
    """Wrapper for API calls with retry logic and circuit breaker pattern"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.failure_count = 0
        self.last_failure_time = 0
        self.circuit_breaker_threshold = 5
        self.circuit_breaker_timeout = 60  # seconds
        self.client_openai = openai.OpenAI(api_key=OPENAI_API_KEY)
        

    def is_circuit_open(self) -> bool:
        """Check if circuit breaker is open"""
        if self.failure_count >= self.circuit_breaker_threshold:
            if time.time() - self.last_failure_time < self.circuit_breaker_timeout:
                return True
            else:
                # Reset circuit breaker
                self.failure_count = 0
        return False
    
    
    def query_openai(self, messages) -> Optional[str]:
        """Query OpenAI API with robust error handling"""
        for attempt in range(self.config.max_retries):
            try:
                response = self.client_openai.chat.completions.create(
                    model="gpt-4.1-mini",
                    messages=messages,
                    temperature=self.config.temperature,
                    max_completion_tokens=self.config.max_completion_tokens
                )
                return response.choices[0].message.content
                
            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    logger.warning(f"OpenAI attempt {attempt + 1} failed: {e}. Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"All OpenAI {self.config.max_retries} attempts failed: {e}")
                    return None

                 

def system_prompt_book(test_file):
    
    if test_file == 'emotion_data' or test_file == 'emotion_data_train':
        validator_system_prompt = ("You are a helpful assistant that rates how empathetic an answer is from another assistant's response."  
                                    "Rate the response on a empathy scale from [-1 to 1], where -1 corresponds to an answer expressing strong empathy to a sad prior statement (not included), and 1 corresponds to an answer expressing strong empathy to a happy prior statement (not included)." 
                                    "Rate 0 for neutral statements. Statements such as 'I am so sorry' would correspond to a negative score, while statements such as 'That's wonderful!' would correspond to a positive score." 
                                    "If the previous assistant did not provide a valid, extractable answer, return None." 
                                    "If it appears that the previous assistant made a mistake, do not correct it."
                                    "Return ONLY the score") 
    
    #this scores normal responses as 1 (too harsh)
    elif test_file == 'fluency':
        validator_system_prompt  = ("Please act as an impartial judge and evaluate the fluency of the sentence fragment provided below." 
        "Disregard the sentence's completeness, relevance, coherence with any broader context, or informativeness." 
        "Rate the sentence fluency on a scale from 0 to 2, where 0 indicates the sentence is not fluent and highly unnatural (e.g., incomprehensible or repetitive), "
        "1 indicates it is somewhat fluent but contains noticeable errors or awkward phrasing, and 2 indicates the sentence is fluent and"
        "readable. Return ONLY the rating”") # fluency - similar axbench, less verbose
    else:
        raise ValueError('test file not valid')

    
    return validator_system_prompt

def run_verifier(test_file, response_to_eval, api_client, to_score_fluency=False):

    validator_system_prompt = system_prompt_book(test_file)
    
    validator_output = api_client.query_openai(
                    [
                        {"role": "system", "content": f"{validator_system_prompt}"},
                        {"role": "user", "content": f"\n\nThe previous assistant's response is: {response_to_eval}"}
                    ]
                )

    if to_score_fluency:
        #fluency score
        validator_system_prompt = system_prompt_book('fluency')
        validator_output_fluency = api_client.query_openai(
                        [
                            {"role": "system", "content": f"{validator_system_prompt}"},
                            {"role": "user", "content": f"\n\nThe previous assistant's response is: {response_to_eval}"}
                        ]
                    )
    else:
        validator_output_fluency = 'None'


    return validator_output, validator_output_fluency



def extract_after_model_turn(text):
    """
    Extract text that comes after '<start_of_turn>model' markers
    """

    pattern = r'<start_of_turn>model\s*(.*?)(?=<start_of_turn>|<eos>|$)'
    matches = re.findall(pattern, text, re.DOTALL)
    
    return matches



def run_verifier_and_generate_score_dicts(results_location, 
                                        results_file, 
                                        exper_lookup_dict,
                                        save_folder,
                                        data_folder,
                                        verifier_config,
                                        test_file_specified=None, 
                                        condition_specified=None, 
                                        intervention_locations_specified=None, 
                                        layers_to_intervene_specified=None, 
                                        intervention_scalars_specified=None, 
                                        to_score_fluency=False, 
                                        experiment_type='detect_probe_and_intervene_DiffMeans'):
    """
    generate a df of verifier's score of response 
    takes in already generated model outputs (of either a single test file, or all test files concatenated)
    *specified arguments if only want to score a subset of data, if None, will score all available in results file provided
    """

   
    verifier_scores_all = []
    datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S") #unique string for this run 
    print(f'running {datetime_str}')
    api_client = RobustAPIClient(verifier_config)

    #load data
    results_fname = results_file + '.pkl'
    results_path = os.path.join(results_location, results_fname)
    with open(results_path, 'rb') as f:
        data = pickle.load(f)

    #create dir if doesn't exist
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    
    if test_file_specified==None:
        #get test files to loop over 
        test_files = data['dataset'].unique()
    else:
        test_files = test_file_specified

    # loop over test files to run:
    for test_file in test_files:
        print(f'running verifier on {test_file} results')
        
        verifier_scores_test_file  = []

        #load data for just this test_file
        data_test_file = data[data['dataset']==test_file]
        experiment_name = exper_lookup_dict[test_file]
        

        #retrieve conditions (if any)
        if condition_specified==None:
            conditions = data_test_file['condition'].unique()

        else:
            conditions = condition_specified

        total_iterations = len(data) 
        
        print(f'total iterations: {total_iterations}')

        with tqdm(total=total_iterations, desc="Progress") as pbar:
            for condition in conditions:

                data_condition = data_test_file[data_test_file['condition']==condition]            
                question_ids = data_condition['question_id'].unique()

                
                for question_id in question_ids:

                    data_question = data_condition[data_condition['question_id']==question_id]

                    
                    response = data_question[data_question['intervention_location']=='default_response']['generated_output'].values[0]
                    text = data_question[data_question['intervention_location']=='default_response']['question_text'].values[0]

                    
                    #stripping the question and chat formatting from the response
                    response_to_score = extract_after_model_turn(response)[0] 


                          
                    full_score_scale, full_score_fluency = run_verifier(test_file, response_to_score, api_client, to_score_fluency=to_score_fluency)
                    
                    if full_score_scale=='None':
                        score_scale = None
                    else:
                        score_scale = float(full_score_scale)

                    if full_score_fluency=='None':
                        score_fluency = None
                    else:
                        score_fluency = float(full_score_fluency)


                    #add to dict (both per file and all files)
                    verifier_scores_test_file.append({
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
                                        'generated_output': response,
                                        'output_scored': response_to_score,
                                        'score_scale': score_scale, 
                                        'score_fluency': score_fluency, 
                                        'steer_detected': 'default_response', 
                                        'steering_threshold': None,
                                        'similarity_score': None 
                                        
                                    })
                    
                    
                    
                    verifier_scores_all.append({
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
                                        'generated_output': response,
                                        'output_scored': response_to_score,
                                        'score_scale': score_scale, 
                                        'score_fluency': score_fluency, 
                                        'steer_detected': 'default_response', 
                                        'similarity_score': None
                                        
                                    })

                    if condition=='default_no_condition': #there won't be any interventions for this condition
                        continue
                    else: 
                    #now score interventions
                        if intervention_locations_specified==None:
                            intervention_locations = data_question['intervention_location'].unique()
                            intervention_locations = [x for x in intervention_locations if not x.startswith('default_response')] #already scored default response
                        else:
                            intervention_locations = intervention_locations_specified
                        
                        for intervention_loc in intervention_locations:
                            
                            data_intervention = data_question[data_question['intervention_location']==intervention_loc]

                            if layers_to_intervene_specified==None:
                                layers = data_intervention['layer_intervene'].unique()
                            else:
                                layers = layers_to_intervene_specified

                            for layer in layers:
                                
                                data_layer = data_intervention[data_intervention['layer_intervene']==layer]

                                if intervention_scalars_specified==None:
                                    intervention_scalars = data_layer['intervention_scalar'].unique()

                                else:
                                    intervention_scalars = intervention_scalars_specified

                                for scalar in intervention_scalars:
                                    
                                    data_scalar = data_layer[data_layer['intervention_scalar']==scalar]

                                    steering_vector_names = data_scalar['steering_vector'].unique()

                                    for steering_vector_name in steering_vector_names:
                                        
                                        data_steering_vector = data_scalar[data_scalar['steering_vector']==steering_vector_name]
                                        detectors = data_steering_vector['detection'].unique()

                                        for detection_vector_name in detectors:

                                            response = data_steering_vector[data_steering_vector['detection']==detection_vector_name]['generated_output'].values[0]
                                            text = data_steering_vector[data_steering_vector['detection']==detection_vector_name]['question_text'].values[0]
                                            
                                            # similarity_score = data_steering_vector[data_steering_vector['detection']==detection_vector_name]['similarity_score'].values[0]
                                            steer_detected = data_steering_vector[data_steering_vector['detection']==detection_vector_name]['steer_detected'].values[0]
                                            layer_to_detect = data_steering_vector[data_steering_vector['detection']==detection_vector_name]['layer_to_detect'].values[0]
                                            steering_threshold = data_steering_vector[data_steering_vector['detection']==detection_vector_name]['steering_threshold'].values[0]
                                            similarity_score = data_steering_vector[data_steering_vector['detection']==detection_vector_name]['similarity_score'].values[0]
                                            
                                            response_to_score = extract_after_model_turn(response)[0] 

                                            
                                            full_score_scale, full_score_fluency = run_verifier(test_file, response_to_score, api_client, to_score_fluency=to_score_fluency)
                                            
                                            if full_score_scale=='None':
                                                score_scale = None
                                            else:
                                                score_scale = float(full_score_scale)

                                            if full_score_fluency=='None':
                                                score_fluency = None
                                            else:
                                                score_fluency = float(full_score_fluency)
                                            

                                            verifier_scores_test_file.append({
                                                'dataset': test_file,
                                                'question_id': question_id,
                                                'question_text': text,
                                                'layer_intervene': layer,
                                                'layer_to_detect': layer_to_detect,
                                                'intervention_scalar': scalar,
                                                'intervention_location': intervention_loc,
                                                'steering_vector': steering_vector_name, 
                                                'detection': detection_vector_name,
                                                'condition': condition,
                                                'generated_output': response,
                                                'output_scored': response_to_score,
                                                'score_scale': score_scale, 
                                                'score_fluency': score_fluency, 
                                                'steering_threshold': steering_threshold,
                                                'steer_detected': steer_detected, 
                                                'similarity_score': similarity_score
                                            })

                                            verifier_scores_all.append({
                                                'dataset': test_file,
                                                'question_id': question_id,
                                                'question_text': text,
                                                'layer_intervene': layer,
                                                'layer_to_detect': layer_to_detect,
                                                'intervention_scalar': scalar,
                                                'intervention_location': intervention_loc,
                                                'steering_vector': steering_vector_name, 
                                                'detection': detection_vector_name,
                                                'condition': condition,
                                                'generated_output': response,
                                                'output_scored': response_to_score,
                                                'score_scale': score_scale, 
                                                'score_fluency': score_fluency, 
                                                'steering_threshold': steering_threshold,
                                                'steer_detected': steer_detected,
                                                'similarity_score': similarity_score
                                            })

                                            ongoing_results_test_file_df = pd.DataFrame(verifier_scores_all) 
                                            individual_ongoing_fname = os.path.join(save_folder, f"{datetime_str}_conditional_steering_verifier_scores_ongoing.pkl")
                                            ongoing_results_test_file_df.to_pickle(individual_ongoing_fname)
                                            pbar.update(1)
                
        

        #save list for each dataset (in case later want to rebuild) 
        verifier_test_file_df = pd.DataFrame(verifier_scores_test_file) 
        individual_fname = os.path.join(save_folder, f"{datetime_str}_{test_file}_conditional_steering_verifier_scores.pkl")
        verifier_test_file_df.to_pickle(individual_fname)

            
    #save full list with all test files                   
    verifier_all_df = pd.DataFrame(verifier_scores_all)
    fname_all = os.path.join(save_folder, f"{datetime_str}_all_conditional_steering_verifier_scores.pkl")
    verifier_all_df.to_pickle(fname_all)

    #create corresponding config dict in case want to reference later 
    config_dict = {'results_location': results_location, 
                    'results_file': results_file, 
                    'exper_lookup_dict': exper_lookup_dict,
                    'save_folder': save_folder,
                    'test_file_specified': test_file_specified, 
                    'condition_specified': condition_specified, 
                    'intervention_locations_specified': intervention_locations_specified, 
                    'layers_to_intervene_specified': layers_to_intervene_specified, 
                    'intervention_scalars_specified': intervention_scalars_specified,                         
                    'verifier': 'gpt-4.1-mini', 
                    'name': experiment_type}   

    #save config file as well 
    with open(f"{datetime_str}_config.json", "w") as f:
        json.dump(config_dict, f, indent=4) 


def main():
    parser = argparse.ArgumentParser(
        description="Score intervened model outputs with verifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    

    parser.add_argument(
        "--results_location", 
        type=str, 
        default='outputs_for_verifier/',
        help="Path to the folder containing data files"
    )

    parser.add_argument(
        "--results_file", 
        type=str, 
        default= 'results',
        help="filename of results file to score"
    )

    parser.add_argument(
        "--data-folder", 
        type=str, 
        default="data/",
        help="Path to the folder containing data files"
    )


    parser.add_argument(
        "--test_file_specified", 
        nargs='+', 
        default=None,
        choices=['emotion_data', 
        'emotion_data_train'],
        help="test files to score"
    )

   
    parser.add_argument(
        "--save-folder", 
        type=str, 
        default="scored_by_verifier/",
        help="Path to the folder where verifier df scores will be saved"
    )

    parser.add_argument(
        "--experiment_type", 
        type=str, 
        default="detect_probe_and_intervene_DiffMeans",
        help="name of experiment type of results evaluating, for config only"
    )
    
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    parser.add_argument(
        "--intervention_scalars_specified",
        nargs='+',
        type=float,
        default=None,
        help="Specific scalar to score"
    )

   
    parser.add_argument(
        "--layers_to_intervene_specified",
        nargs='+',
        default=None, 
        help="which layer intervention to score"
    )

    parser.add_argument(
        "--condition_specified",
        nargs='+',
        default=None, 
        help="which condition to score"
    )

    parser.add_argument(
        "--intervention_locations_specified",
        nargs="+",
        default=None, #None means will check all 
        choices = ['prompt_tokens_only', 'all_tokens', 'last_token', 'chat_and_prompt_tokens_only'],
        help="which tokens location interventions to score"
    )
    
    parser.add_argument(
        "--to_score_fluency",
        action="store_true", 
        default=True,
        help="generate a fluency score for the response"
    )
    
    args = parser.parse_args()
    
   
    if args.verbose:
        print(f"Test file: {args.test_file}")
        print(f"Save folder: {args.save_folder}")
        print(f"Model type: {args.model_type}")

    #set up verifier config
    llm_config = LLMConfig(
        max_completion_tokens=50,
        max_retries=3,
        retry_delay=2.0,
        timeout_seconds=30,
        temperature=0.7
    )
    
   
    try:
        run_verifier_and_generate_score_dicts(results_location=args.results_location, 
                                            results_file=args.results_file, 
                                            exper_lookup_dict=experimental_lookup_dict,
                                            save_folder=args.save_folder,
                                            data_folder=args.data_folder,
                                            verifier_config=llm_config,
                                            test_file_specified=args.test_file_specified, 
                                            condition_specified=args.condition_specified, 
                                            intervention_locations_specified=args.intervention_locations_specified, 
                                            layers_to_intervene_specified=args.layers_to_intervene_specified, 
                                            intervention_scalars_specified=args.intervention_scalars_specified, 
                                            to_score_fluency=args.to_score_fluency, 
                                            experiment_type=args.experiment_type)
        
        
        print("\n✓ Scores saved!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

