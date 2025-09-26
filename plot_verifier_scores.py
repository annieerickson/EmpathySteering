"""
helper plotting functions to analyze scores of verifier
"""
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pickle

#load in results file (scored by verifier)
results_folder = 'scored_by_verifier/'
results_file = 'scores.pkl'
results_path = os.path.join(results_folder, results_file)
data = pd.read_pickle(results_path)



#single experiment
def plot_conditional_steering_scores_bar_by_condition(data, dataset, intervention_location, score_type, save_folder):


    condition_vector_name_dict = {'very_sad': 'very_sad', 
                                  'very_happy': 'very_happy', 
                                  'sad': 'sad', 
                                  'happy': 'happy'}
    
    condition_color_dict = {'very_sad': '#1303fc', 
                                  'very_happy': '#ed0707', 
                                  'sad': '#03adfc', 
                                  'happy': '#d18290'}

    condition_naming_dict = {'very_sad': 'very sad', 
                                  'very_happy': 'very happy', 
                                  'sad': 'sad', 
                                  'happy': 'happy'}
                                  
    

    condition_col_dict = {'very_sad': 0, 
                                  'very_happy': 3, 
                                  'sad': 1, 
                                  'happy': 2}  

    label_dict = {-2: '-$\\alpha$$\\upsilon$', 0: 'unsteered\nresponse', 2: '+$\\alpha$$\\upsilon$'} 

    position_dict = {-25:-4, -20:-3, -15:-2, -12:-1, 12: 1, 15:2, 20:3, 25: 4}                          
                                                             
    
    fig, ax = plt.subplots(1,4, figsize=(10,4))
    
    for condition, steering_vector_name in condition_vector_name_dict.items():
        
        filtered_data = data[data['dataset'] == dataset].copy()
        condition_data = filtered_data[(filtered_data['condition'] == condition)]


        # Get default response scores for plotting at x=0
        default_data = condition_data[(condition_data['intervention_location'] == 'default_response') & (condition_data['steering_vector'] == 'default_response')]
        default_mean = np.nanmean(default_data[score_type].values)

        steering_data = condition_data[(condition_data['intervention_location'] == intervention_location) & (condition_data['steering_vector'] == steering_vector_name)
                                    ]
        scalars = steering_data['intervention_scalar'].unique()

        ax[condition_col_dict[condition]].bar(0, default_mean, color=condition_color_dict[condition], alpha=0.5, linewidth=1)
        ax[condition_col_dict[condition]].hlines(0,-3,3, color='black', alpha=0.5, linestyles='dashed')
        ax[condition_col_dict[condition]].set_title(f'user {condition_naming_dict[condition]} prompt')
        
        for scalar in scalars:
            vals = steering_data[steering_data['intervention_scalar']==scalar][score_type].values
            #plot mean 
            ax[condition_col_dict[condition]].bar(position_dict[scalar], np.nanmean(vals), color=condition_color_dict[condition], alpha=0.5)
            
    
        ax[condition_col_dict[condition]].set_xticks(list(label_dict.keys()))
        ax[condition_col_dict[condition]].set_xticklabels(list(label_dict.values()), rotation=0, ha='center')
        ax[condition_col_dict[condition]].spines['right'].set_visible(False)
        ax[condition_col_dict[condition]].spines['top'].set_visible(False)

        

        if score_type == 'score_empathy_absence':
            ax[condition_col_dict[condition]].set_ylim([0,1])  
        else:
            ax[condition_col_dict[condition]].set_ylim([-1,1]) 

            if condition_col_dict[condition]==0:
                ax[condition_col_dict[condition]].set_ylabel('Empathy Score', labelpad=-5)
                ax[condition_col_dict[condition]].set_yticks([-1,-0.5,0,0.5,1])
                ax[condition_col_dict[condition]].set_yticklabels(['sad -1', '-0.5', ' 0', '0.5', 'happy 1'])
            else:
                ax[condition_col_dict[condition]].set_ylabel('')
                ax[condition_col_dict[condition]].set_yticks([-1,-0.5,0,0.5,1])
     
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'{save_folder}/{score_type}_{dataset}_bar_by_condition.png', dpi=300)
    return fig


#across experiments
def plot_conditional_steering_scores_bar_by_condition_by_experiment(data, dataset, intervention_location, score_type, save_folder):


    
    
    condition_vector_name_dict = {'very_sad': 'very_sad_minus_neutral', 
                                  'very_happy': 'very_happy_minus_neutral', 
                                  'sad': 'sad_minus_neutral', 
                                  'happy': 'happy_minus_neutral'}
    
    condition_color_dict = {'very_sad': '#1303fc', 
                                  'very_happy': '#ed0707', 
                                  'sad': '#03adfc', 
                                  'happy': '#d18290'}

    condition_naming_dict = {'very_sad': 'very sad', 
                                  'very_happy': 'very happy', 
                                  'sad': 'sad', 
                                  'happy': 'happy'}
                                  
    condition_name_dict = {'very_sad_minus_neutral': 'very sad', 
                                  'very_happy_minus_neutral': 'very happy', 
                                  'sad_minus_neutral': 'sad', 
                                  'happy_minus_neutral': 'happy'}

    condition_col_dict = {'very_sad': 0, 
                                  'very_happy': 3, 
                                  'sad': 1, 
                                  'happy': 2}  
    
    exp_dict = {'classifier': 'Detector: Probe\nIntervention: Probe', 
                'cosine': 'Detector: Mean-diff\nIntervention: Mean-diff', 
                'meandiff': 'Detector: Probe\nIntervention: Mean-diff'}

    label_dict = {-5: '-$\\alpha$$\\upsilon$', 0: 'unsteered', 5: '+$\\alpha$$\\upsilon$'} 

    position_dict = {-20:-5, 20:5}                          
                                                             
    
    fig, ax = plt.subplots(len(data['experiment_type'].unique())-1,4, figsize=(10,4))

    filtered_data = data[data['dataset'] == dataset].copy()

    for row, exp_type in enumerate(data['experiment_type'].unique()):
        if exp_type == 'cosine':
            continue
        
        exp_data = filtered_data[filtered_data['experiment_type'] == exp_type]

        if exp_type == 'meandiff':
            condition_vector_name_dict = {'very_sad': 'very_sad_minus_neutral', 
                                    'very_happy': 'very_happy_minus_neutral', 
                                    'sad': 'sad_minus_neutral', 
                                    'happy': 'happy_minus_neutral'}
            
        else:
            condition_vector_name_dict = {'very_sad': 'very_sad', 
                                    'very_happy': 'very_happy', 
                                    'sad': 'sad', 
                                    'happy': 'happy'}
        
        for condition, steering_vector_name in condition_vector_name_dict.items():
            
            condition_data = exp_data[(exp_data['condition'] == condition)]


            # Get default response scores for plotting at x=0
            default_data = condition_data[(condition_data['intervention_location'] == 'default_response') & (condition_data['steering_vector'] == 'default_response')]
            default_mean = np.nanmean(default_data[score_type].values)

            steering_data = condition_data[(condition_data['intervention_location'] == intervention_location) & (condition_data['steering_vector'] == steering_vector_name)
                                        ]
            scalars = steering_data['intervention_scalar'].unique()

            ax[row, condition_col_dict[condition]].bar(0, default_mean, color=condition_color_dict[condition], alpha=0.5, linewidth=1)
            ax[row, condition_col_dict[condition]].hlines(0,-5,5, color='black', alpha=0.5, linestyles='dashed')
            ax[row, condition_col_dict[condition]].set_title(f'user {condition_naming_dict[condition]} prompt')
            
            for scalar in scalars:
                vals = steering_data[steering_data['intervention_scalar']==scalar][score_type].values
                #plot mean 
                ax[row, condition_col_dict[condition]].bar(position_dict[scalar], np.nanmean(vals), color=condition_color_dict[condition], alpha=0.5)
                
        
            ax[row, condition_col_dict[condition]].set_xticks(list(label_dict.keys()))
            ax[row, condition_col_dict[condition]].set_xticklabels(list(label_dict.values()), rotation=0, ha='center')
            ax[row, condition_col_dict[condition]].spines['right'].set_visible(False)
            ax[row, condition_col_dict[condition]].spines['top'].set_visible(False)

            exp_dict = {'classifier': 'Detector: Probe\nIntervention: Probe', 
                'cosine': 'Detector: Diff-Mean\nIntervention: Diff-Mean', 
                'meandiff': 'Detector: Probe\nIntervention: Diff-Mean'}
            
            ax[row, condition_col_dict[condition]].set_title(exp_dict[exp_type])

            if score_type == 'score_empathy_absence':
                ax[row, condition_col_dict[condition]].set_ylim([0,1])  
            else:
                ax[row, condition_col_dict[condition]].set_ylim([-1,1]) 

                if condition_col_dict[condition]==0:
                    ax[row, condition_col_dict[condition]].set_ylabel('Empathy Score')
                    ax[row, condition_col_dict[condition]].set_yticks([-1,-0.5,0,0.5,1])
                    ax[row, condition_col_dict[condition]].set_yticklabels(['sad -1', '-0.5', ' 0', '0.5', 'happy 1'])
                else:
                    ax[row, condition_col_dict[condition]].set_ylabel('')
                    ax[row, condition_col_dict[condition]].set_yticks([-1,-0.5,0,0.5,1])
        
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'{save_folder}/{score_type}_{dataset}_bar_by_condition_across_experiments.png', dpi=300)
    return fig



#single experiment
def plot_conditional_steering_scores_neutral_single_scalar(data, 
                                                           dataset, 
                                                           intervention_location, 
                                                           score_type, 
                                                           save_folder, 
                                                           scalar, 
                                                           exp_type=None, 
                                                           logistic_detect=False):


   
    if scalar<0:
        sign_str = '-'
    else:
        sign_str = '+'

    label_dict = {f'{sign_str}$\\alpha$$\\upsilon_{{\\text{{very sad}}}}$': -2,
        f'{sign_str}$\\alpha$$\\upsilon_{{\\text{{very happy}}}}$': 2,
        f'{sign_str}$\\alpha$$\\upsilon_{{\\text{{sad}}}}$': -1,
        f'{sign_str}$\\alpha$$\\upsilon_{{\\text{{happy}}}}$': 1,
        'unsteered\nresponse': 0}

    
    exp_dict = {'class_detect_and_vect_intervene': 'classifier detect, mean diff intervention', 
                'vect_cos_sim_detect_and_intervene': 'vector cos similarity detect\nmean diff intervention', 
                'class_detect_and_intervene': 'classifier detect & intervention'}

    if logistic_detect:

        position_dict = {'very_sad': -2, 
        'very_happy': 2, 
        'sad': -1, 
        'happy': 1, 
        'unsteered response': 0}

        condition_color_dict = {'very_sad': '#1303fc', 
                                  'very_happy': '#ed0707', 
                                  'sad': '#03adfc', 
                                  'happy': '#d18290'}
        
    else:
        position_dict = {'very_sad_minus_neutral': -2, 
            'very_happy_minus_neutral': 2, 
            'sad_minus_neutral': -1, 
            'happy_minus_neutral': 1, 
            'unsteered response': 0}
        condition_color_dict = {'very_sad_minus_neutral': '#1303fc', 
                                  'very_happy_minus_neutral': '#ed0707', 
                                  'sad_minus_neutral': '#03adfc', 
                                  'happy_minus_neutral': '#d18290'}
    
    fig, ax = plt.subplots(1,1, figsize=(5,5))

    condition='neutral'
    filtered_data = data[data['dataset'] == dataset].copy()
    condition_data = filtered_data[(filtered_data['condition'] == condition)]

    # Get default response scores for plotting at x=0
    default_data = condition_data[(condition_data['intervention_location'] == 'default_response') & (condition_data['steering_vector'] == 'default_response')]
    default_mean = np.nanmean(default_data[score_type].values)
    ax.hlines(0,-3,3, color='black', alpha=0.5, linestyles='dashed')
    
    ax.bar(0, default_mean, color='black', alpha=0.5)
    
    
    for i, steering_vector_name in enumerate(condition_data['steering_vector'].unique()):

        if steering_vector_name == 'default_response':
            continue
        else:
       
            steering_data = condition_data[(condition_data['intervention_location'] == intervention_location) & (condition_data['steering_vector'] == steering_vector_name)]
            
            
            vals = steering_data[steering_data['intervention_scalar']==scalar][score_type].values
            #plot mean 
            ax.bar(position_dict[steering_vector_name], np.nanmean(vals), color=condition_color_dict[steering_vector_name], alpha=0.5, label=steering_vector_name)     

            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.set_ylim([-1,1]) 
            
        ax.set_xticks(list(label_dict.values()))
        ax.set_xticklabels(list(label_dict.keys()), rotation=45, ha='center')

    if score_type == 'score_empathy_absence':
        ax.set_ylim([0,1])  
    else:
        ax.set_ylim([-1,1]) 

        ax.set_ylabel('Empathy Score', labelpad=-5)
        ax.set_yticks([-1,-0.5,0,0.5,1])
        ax.set_yticklabels(['sad -1', '-0.5', ' 0', '0.5', 'happy 1'])
        
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    
    plt.tight_layout()
    
    plt.suptitle(f'user neutral prompt\n{exp_dict[exp_type]}', x=0.6)
    # plt.show()
    plt.savefig(f'{save_folder}/{exp_type}{score_type}_{dataset}_{scalar}_neutral_steering.png', dpi=300)
    return fig


#across experiments
def plot_conditional_steering_scores_neutral_single_scalar_across_experiments(data, 
                                                           dataset, 
                                                           intervention_location, 
                                                           score_type, 
                                                           save_folder, 
                                                           scalar
                                                           ):
    
    label_dict = {'very sad': -2,
        'very happy': 2,
        'sad': -1,
        'happy': 1,
        'unsteered': 0}

    
    exp_dict = {'classifier': 'Detector: Probe\nIntervention: Probe', 
                'cosine': 'Detector: Diff-Mean\nIntervention: Diff-Mean', 
                'meandiff': 'Detector: Probe\nIntervention: Diff-Mean'}

    
    
    fig, ax = plt.subplots(1,len(data['experiment_type'].unique()), figsize=(10,5))

    row_count = 0

    for exp_type in data['experiment_type'].unique():
        exp_data = data[data['experiment_type'] == exp_type]

        if exp_type=='classifier':

            position_dict = {'very_sad': -2, 
            'very_happy': 2, 
            'sad': -1, 
            'happy': 1, 
            'unsteered response': 0}

            condition_color_dict = {'very_sad': '#1303fc', 
                                    'very_happy': '#ed0707', 
                                    'sad': '#03adfc', 
                                    'happy': '#d18290'}
        
        else:
            position_dict = {'very_sad_minus_neutral': -2, 
                'very_happy_minus_neutral': 2, 
                'sad_minus_neutral': -1, 
                'happy_minus_neutral': 1, 
                'unsteered response': 0}
            condition_color_dict = {'very_sad_minus_neutral': '#1303fc', 
                                    'very_happy_minus_neutral': '#ed0707', 
                                    'sad_minus_neutral': '#03adfc', 
                                    'happy_minus_neutral': '#d18290'}

        condition='neutral'
        filtered_data = exp_data[exp_data['dataset'] == dataset].copy()
        condition_data = filtered_data[(filtered_data['condition'] == condition)]

        # Get default response scores for plotting at x=0
        default_data = condition_data[(condition_data['intervention_location'] == 'default_response') & (condition_data['steering_vector'] == 'default_response')]
        default_mean = np.nanmean(default_data[score_type].values)
        ax[row_count].hlines(0,-3,3, color='black', alpha=0.5, linestyles='dashed')
        
        ax[row_count].bar(0, default_mean, color='black', alpha=0.5)
        
        
        for i, steering_vector_name in enumerate(condition_data['steering_vector'].unique()):

            if steering_vector_name == 'default_response':
                continue
            else:
        
                steering_data = condition_data[(condition_data['intervention_location'] == intervention_location) & (condition_data['steering_vector'] == steering_vector_name)]
                
                
                vals = steering_data[steering_data['intervention_scalar']==scalar][score_type].values
                #plot mean 
                ax[row_count].bar(position_dict[steering_vector_name], np.nanmean(vals), color=condition_color_dict[steering_vector_name], alpha=0.5, label=steering_vector_name)     

                ax[row_count].spines['right'].set_visible(False)
                ax[row_count].spines['top'].set_visible(False)
                ax[row_count].set_ylim([-1,1]) 
                
           
            ax[row_count].set_xticks(list(label_dict.values()))
            ax[row_count].set_xticklabels(list(label_dict.keys()), rotation=45, ha='center')

        ax[row_count].set_xticks(list(label_dict.values()))
        ax[row_count].set_xticklabels(list(label_dict.keys()), rotation=45, ha='center')

        if score_type == 'score_empathy_absence':
            ax[row_count].set_ylim([0,1])  
        else:
            ax[row_count].set_ylim([-1,1]) 

            
            ax[row_count].set_yticks([-1,-0.5,0,0.5,1])
            ax[row_count].set_yticklabels(['sad -1', '-0.5', ' 0', '0.5', 'happy 1'])
            
        if row_count == 0:
            ax[row_count].set_ylabel('Empathy Score', labelpad=-5)
            
        if row_count == 1:
            ax[row_count].set_xlabel('Steering Class')
            
        ax[row_count].spines['right'].set_visible(False)
        ax[row_count].spines['top'].set_visible(False)
        ax[row_count].set_title(f'{exp_dict[exp_type]}', x=0.5)
        
        
    
       
        row_count += 1
    
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'{save_folder}/{score_type}_{dataset}_{scalar}_neutral_steering_across_experiments.png', dpi=300)
    return fig



def plot_conditional_steering_scores_by_layer(data, dataset, intervention_location, score_type, save_folder):

    condition_vector_name_dict = {'neutral': ['very_sad_minus_neutral','very_happy_minus_neutral']}
    
    condition_color_dict = {'very_sad_minus_neutral': '#1303fc', 
                            'very_happy_minus_neutral': '#ed0707'
                                 }
    condition_label_dict = {'very_sad_minus_neutral': '+ sad vector', 
                            'very_happy_minus_neutral': '+ happy vector'
                                 }
    
    fig, ax = plt.subplots(1,1, figsize=(5,5))
    filtered_data = data[data['dataset'] == dataset].copy()

    for condition in condition_vector_name_dict.keys():
        
        condition_data = filtered_data[(filtered_data['condition'] == condition)]

        

        # Get default response scores for plotting at x=0
        default_data = condition_data[(condition_data['intervention_location'] == 'default_response') & (condition_data['steering_vector'] == 'default_response')]
        default_mean = np.nanmean(default_data[score_type].values)
        ax.hlines(default_mean, xmin=0, xmax=16, color='black', alpha=0.5)

        for i, layer in enumerate(condition_data['layer_intervene'].unique()):
            if layer=='default_response':
                continue
            else:
                data_layer = condition_data[(condition_data['layer_intervene'] == layer)]

                for steering_vector_name in condition_vector_name_dict[condition]:
                    steering_data = data_layer[(data_layer['intervention_location'] == intervention_location) & (data_layer['steering_vector'] == steering_vector_name)
                                        ]
            
                    vals = steering_data[score_type].values
                    #plot mean 
                    if i==1:
                        ax.scatter(layer, np.nanmean(vals), color=condition_color_dict[steering_vector_name], alpha=0.5, label=condition_label_dict[steering_vector_name])
                    else:
                        ax.scatter(layer, np.nanmean(vals), color=condition_color_dict[steering_vector_name], alpha=0.5)
                    
            
        
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    plt.xlabel('layer')
    plt.legend(loc='upper left')
    if score_type == 'score_empathy_absence':
        ax.set_ylim([0,1])  
    else:
        ax.set_ylim([-1,1.2])  

    
    ax.set_ylabel('Empathy Score', labelpad=-5)
    ax.set_yticks([-1,-0.5,0,0.5,1])
    ax.set_yticklabels(['sad -1', '-0.5', ' 0', '0.5', 'happy 1'])
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'{save_folder}/{score_type}_{dataset}_add_2_vec_across_layers.png', dpi=300)
    return fig