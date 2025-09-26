# Project Description

This project examines how the representation of a dynamic attribute of the user, emotional state, can be used to conditionally steer the empathy of an LLM's response. For a methodology description and project results see [project page](https://annieerickson.github.io/projects/LLM_interpretability/)

## Data

* `emotion_data_train.json` & `emotion_data.json`: collection of user statements varying in emotional valence
* More information in the `data_README.md`

## To train classifier & generate steering vectors:

**Logistic probe for detection:**
* `create_train_data_for_classifier.py` → generates the data found in `data/classifier_data/`
* `test_accuracy_classifier_over_layers.py`: decide which layer to use for detection
* `train_logistic_classifier_single_layer.py` → outputs the trained classifiers found in `classifiers/model/experiment_type/`

**DiffMeans steering vectors for intervention:**
* `extract_user_vectors_per_layer.py` → generates the user emotion class vectors found in `vectors/model/experiment_type/`

## To run:

* `conditional_steering_detect_probe_and_intervene_DiffMeans.py` for using linear probe for detection and DiffMeans vectors for intervention
* `conditional_steering_detect_and_intervene_DiffMeans.py` for using DiffMeans vectors for detection and intervention
* `conditional_steering_detect_intervene_probe.py` for using linear probe for detection and intervention
* `run_verifier_conditional_steering.py` to score model responses with an LLM judge

## To analyze:

* `plot_verifier_scores.py`: helper functions for plotting results of verifier scores
* `compare_steering_vectors.py`: compare similarities between probe and DiffMeans steering vectors

## Other:

* `unconditioned_steering_over_layers.py`: no detection step, only steering, can use to determine steering layer
* `vector_intervention.py`: helper function for steering functions