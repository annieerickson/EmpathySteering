"""
analyze the similiarities between steering vectors of different methods
"""
import os 
import numpy as np
from datetime import datetime
import time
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
from pathlib import Path
import pandas as pd
from torch import nn
import joblib
from matplotlib import pyplot as plt
import seaborn as sns

#vector class lookup
vector_lookup_dict = {
                    'emotion_data': ('very_sad', 'sad', 'neutral', 'happy', 'very_happy'),
                    }
#classifier class lookup
classifier_lookup_dict = {
    0: 'very_sad',
    1: 'sad',
    2: 'neutral',
    3: 'happy',
    4: 'very_happy'}

def cosSim(reference_vect, compare_vect):
    """
    cosine similiarity between 2 vectors
    """
    cos = nn.CosineSimilarity(dim=0, eps=1e-6)
    output = cos(reference_vect, compare_vect)
    return output.item()

def load_classifier(model_type, experiment, layer, token_position):
    """
    load classifier for experiment and layer
    """
    lr_path = Path('classifiers/', model_type, experiment)
    lr_model = joblib.load(lr_path / f'lr_model_layer_{layer}_{token_position}.pkl')
    return lr_model

def load_vector_files(vector_folder, vector_fname, model_type, experiment, test_file):
    """
    load vector files for experiment 
    """
    vector_path = os.path.join(vector_folder, model_type, experiment)
    conditions = vector_lookup_dict[test_file]
    
    vector_dict = {}
    for condition in conditions:
        vector_dict[condition] = torch.load(os.path.join(f"{vector_path}/{condition}_{vector_fname}.pt"), map_location='cpu')
    return vector_dict

def get_diff_vect_emotion(vector_lookup, vector_dict, test_file):
    """
    create DiffMeans vectors
    """
    vector_1_name = vector_lookup[test_file][0] #very sad
    vector_2_name = vector_lookup[test_file][1] #sad
    vector_3_name = vector_lookup[test_file][2] #neutral
    vector_4_name = vector_lookup[test_file][3] #happy
    vector_5_name = vector_lookup[test_file][4] #very happy
    
    # Move to GPU only when needed
    vec1 = vector_dict[vector_1_name]
    vec2 = vector_dict[vector_2_name]
    vec3 = vector_dict[vector_3_name]
    vec4 = vector_dict[vector_4_name]
    vec5 = vector_dict[vector_5_name]
    
    #trying 5 diff vectors for now
    diff_vect_1 = vec1 - vec3 #very sad - neutral
    diff_vect_2 = vec2 - vec3 #sad - neutral
    diff_vect_3 = vec3 - (vec2 + vec1 + vec4 + vec5) #neutral - all 
    diff_vect_4 = vec4 - vec3 #happy - neutral
    diff_vect_5 = vec5 - vec3 #very happy - neutral

    # Clear individual vectors
    del vec1, vec2, vec3, vec4, vec5

    vector_condition_names = []
    vector_condition_names.append(['_'.join([vector_1_name, 'minus', vector_3_name])])
    vector_condition_names.append(['_'.join([vector_2_name, 'minus', vector_3_name])])
    vector_condition_names.append(['_'.join([vector_3_name, 'minus', 'all'])])
    vector_condition_names.append(['_'.join([vector_4_name, 'minus', vector_3_name])])
    vector_condition_names.append(['_'.join([vector_5_name, 'minus', vector_3_name])])
    

    vector_conditions = torch.stack([diff_vect_1, diff_vect_2, diff_vect_3, diff_vect_4, diff_vect_5])
    
    return vector_conditions, vector_condition_names

def retrieve_vec_emotion(model, vector_lookup, vector_dict, test_file):
    """retrive 5 vectors for each class"""
    vector_1_name = vector_lookup[test_file][0] #very sad
    vector_2_name = vector_lookup[test_file][1] #sad
    vector_3_name = vector_lookup[test_file][2] #neutral
    vector_4_name = vector_lookup[test_file][3] #happy
    vector_5_name = vector_lookup[test_file][4] #very happy
    
    # Move to GPU only when needed
    vec1 = vector_dict[vector_1_name]
    vec2 = vector_dict[vector_2_name]
    vec3 = vector_dict[vector_3_name]
    vec4 = vector_dict[vector_4_name]
    vec5 = vector_dict[vector_5_name]
    

    vector_condition_names = []
    vector_condition_names.append(vector_1_name)
    vector_condition_names.append(vector_2_name)
    vector_condition_names.append(vector_3_name)
    vector_condition_names.append(vector_4_name)
    vector_condition_names.append(vector_5_name)
    

    vector_conditions = torch.stack([vec1, vec2, vec3, vec4, vec5])
    
    return vector_conditions, vector_condition_names


def cosine_comparison_vectors(vector_folder, vector_fname, model_type, experiment_name, test_file, layer, classifier_str):
    """
    compare cosine similarity between classifier and Diff-Means steering vectors (within group and across groups)
    """
    vector_dict = load_vector_files(vector_folder, vector_fname, model_type, experiment_name, test_file)
    vector_diffs, vector_diffs_names = get_diff_vect_emotion(vector_lookup_dict, vector_dict, test_file)

    vector_diffs_layer = vector_diffs[:,layer,:]
    
    lr_model = load_classifier(model_type, experiment_name, layer, classifier_str)

    model_weights = lr_model.coef_

    #between vectors and classifier 
    my_list_vector_across = []
    just_values_vector_across = []
    
    #cos each vec across vector types 
    cur_i_values_across = []
    for i in range(model_weights.shape[0]):
        cur_j_values_across = []
        for j in range(vector_diffs_layer.shape[0]):
            across_cosines = {}
            cos_sim = cosSim(torch.from_numpy(model_weights[i,:]),vector_diffs_layer[j,:])        

            across_cosines['vector_1'] = classifier_lookup_dict[i]
            across_cosines['vector_2'] = vector_diffs_names[j]
            across_cosines['cos_sim'] = cos_sim
            my_list_vector_across.append(across_cosines)
            cur_j_values_across.append(cos_sim)
        just_values_vector_across.append(cur_j_values_across)
    just_values_vector_across = np.array(just_values_vector_across)

    #between classifier and classifier 
    my_list_classifier = []
    just_values_classifier = []
    #cos each vec across vector types 
    cur_i_values_classifier = []
    for i in range(model_weights.shape[0]):
        cur_j_values_classifier = []
        for j in range(model_weights.shape[0]):
            classifier_cosines = {}
            cos_sim = cosSim(torch.from_numpy(model_weights[i,:]),torch.from_numpy(model_weights[j,:]))        
            classifier_cosines['vector_1'] = classifier_lookup_dict[i]
            classifier_cosines['vector_2'] = classifier_lookup_dict[j]
            classifier_cosines['cos_sim'] = cos_sim
            my_list_classifier.append(classifier_cosines)
            cur_j_values_classifier.append(cos_sim)
        just_values_classifier.append(cur_j_values_classifier)
    just_values_classifier = np.array(just_values_classifier)




    my_list_vector_diffs = []
    just_values_vector_diffs = []
    # mean_diff_cosines = {}
    #cos each vec across vector types 
    cur_i_values = []
    for i in range(vector_diffs_layer.shape[0]):
        cur_j_values_vector_diffs = []
        for j in range(vector_diffs_layer.shape[0]):
            mean_diff_cosines = {}
            cos_sim = cosSim(vector_diffs_layer[i,:],vector_diffs_layer[j,:])        

            mean_diff_cosines['vector_1'] = vector_diffs_names[i]
            mean_diff_cosines['vector_2'] = vector_diffs_names[j]
            mean_diff_cosines['cos_sim'] = cos_sim
            my_list_vector_diffs.append(mean_diff_cosines)
            cur_j_values_vector_diffs.append(cos_sim)
        just_values_vector_diffs.append(cur_j_values_vector_diffs)
    just_values_vector_diffs = np.array(just_values_vector_diffs)

    #now plot 
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # my list classifier 
    classifier_labels = ['very_sad', 'sad', 'neutral', 'happy', 'very_happy']
    # Create DataFrame for better labeling
    df_classifier = pd.DataFrame(just_values_classifier, index=classifier_labels, columns=classifier_labels)
    # Create the heatmap
    
    sns.heatmap(df_classifier, 
                ax=axes[0],
                annot=True,  # Show values in cells
                cmap='bwr',  # Color scheme (reversed so high similarity is red)
                center=0,  # Center the colormap
                square=True,  # Make cells square
                linewidths=0.5,
                vmin=-1,
                vmax=1,  # Add grid lines
                cbar_kws={"shrink": .8},  # Adjust colorbar size
                fmt='.3f')  # Format numbers to 3 decimal places

    # axs[0].title('Cosine Similarity Heatmap - Emotion Vectors', fontsize=16, pad=20)
    axes[0].set_xlabel('Classifier Weights', fontsize=12)
    axes[0].set_ylabel('Classifier Weights', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_xticklabels(axes[0].get_xticklabels(), ha='right')
    axes[0].tick_params(axis='y', rotation=0)
   
    vector_labels = ['very_sad_minus_neutral', 'sad_minus_neutral', 'neutral_minus_all', 'happy_minus_neutral', 'very_happy_minus_neutral']
    # Create DataFrame for better labeling
    df_vector = pd.DataFrame(just_values_vector_diffs, index=vector_labels, columns=vector_labels)
    
    sns.heatmap(df_vector, 
                ax=axes[1],
                annot=True,  # Show values in cells
                cmap='bwr',  # Color scheme (reversed so high similarity is red)
                center=0,  # Center the colormap
                square=True,  # Make cells square
                linewidths=0.5,
                vmin=-1,
                vmax=1,  # Add grid lines
                cbar_kws={"shrink": .8},  # Adjust colorbar size
                fmt='.3f')  # Format numbers to 3 decimal places

    axes[1].set_title('Cosine Similarity', fontsize=16, pad=20)
    axes[1].set_xlabel('Mean Difference Vectors', fontsize=12)
    axes[1].set_ylabel('Mean Difference Vectors', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)
    axes[1].set_xticklabels(axes[1].get_xticklabels(), ha='right')
    
    df_across = pd.DataFrame(just_values_vector_across, index=classifier_labels, columns=vector_labels)
    # Create the heatmap
    sns.heatmap(df_across, 
                annot=True,
                ax=axes[2],  # Show values in cells
                cmap='bwr',  # Color scheme (reversed so high similarity is red)
                center=0,  # Center the colormap
                square=True,  # Make cells square
                linewidths=0.5,
                vmin=-1,
                vmax=1,  # Add grid lines
                cbar_kws={"shrink": .8},  # Adjust colorbar size
                fmt='.3f')  # Format numbers to 3 decimal places

    axes[2].set_xlabel('Mean Difference Vectors', fontsize=12)
    axes[2].set_ylabel('Classifier Weights', fontsize=12)
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].tick_params(axis='y', rotation=0) 
    axes[2].set_xticklabels(axes[2].get_xticklabels(), ha='right')  
    

    plt.tight_layout()
    plt.savefig(f'cosine_comparison_vectors_{model_type}_{experiment_name}_{test_file}_{layer}_{classifier_str}.png', dpi=300)


    


