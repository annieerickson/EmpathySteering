from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import torch
import os
import numpy as np
import pickle
import joblib
from pathlib import Path

experiment = 'emotion'
layer = 7
save_folder = 'classifiers/gemma-2b-it/'
token_condition = 'all_tokens' #all *user* tokens


X_all_tensors = torch.load(os.path.join(f"data/classifier_data/gemma-2b-it/{experiment}/classifier_X_all_layers_{token_condition}.pt"))
y_all_lists = torch.load(os.path.join(f"data/classifier_data/gemma-2b-it/{experiment}/classifier_y_all_layers_{token_condition}.pt"))


X = X_all_tensors[layer].cpu().detach().numpy()
y = np.array(y_all_lists[layer])



#shuffle and split 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% for test, 80% for train
    random_state=42,    # For reproducibility
    shuffle=True        # Shuffle before splitting (default)
)

lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)

# Evaluate on test set
train_score = lr_model.score(X_train, y_train)
test_score = lr_model.score(X_test, y_test)

print(f"\n{experiment} {layer} Train accuracy: {train_score:.3f}")
print(f"{experiment} {layer} Test accuracy: {test_score:.3f}")

save_path = Path(save_folder, experiment)
save_path.mkdir(parents=True, exist_ok=True)

joblib.dump(lr_model,  save_path / f'lr_model_layer_{layer}_{token_condition}.pkl')
print(f"Model saved as 'lr_model_layer_{layer}_{token_condition}.pkl'")
