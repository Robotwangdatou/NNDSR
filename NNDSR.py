# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 10:40:46 2025
Code implementation of the NNDSR algorithm and classification accuracy evaluation of the Gaussian Naive Bayes model
@author: robot
"""
from sklearn.model_selection import StratifiedKFold
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import label_binarize
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb

# Calculate G-mean
def g_mean_score(y_true, y_pred):   
    cm = confusion_matrix(y_true, y_pred)
    sensitivities = np.diag(cm) / np.sum(cm, axis=1)
    g_mean = np.sqrt(np.prod(sensitivities))
    return g_mean

# Calculate evaluation metrics (only AUC, Gmean, F1)
def calculate_metrics(y, y_predict, y_prob, Jresult):
    # Check if it's a binary classification problem
    if len(np.unique(y)) == 2:
        auc = roc_auc_score(y, y_prob[:, 1])
    else:
        # Handle multi-class classification
        y_bin = label_binarize(y, classes=np.unique(y))
        auc = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='macro')
    
    g_mean = g_mean_score(y, y_predict)
    f1 = f1_score(y, y_predict, average='macro')
    new_r = [auc, g_mean, f1]
    Jresult.extend(new_r)
    
# Calculate neighbor statistical features
def calculate_neighbor_stats(knn_model, point, k):
    distances, _ = knn_model.kneighbors(point.reshape(1, -1))
    distances = distances[0]
    
    mean_dist = np.mean(distances)
    var_dist = np.var(distances)
    max_dist = np.max(distances)
    
    return mean_dist, var_dist, max_dist

# Classifier evaluation function
def evaluate_classifier(classifier, x_train, y_train, x_test, y_test):
    Jresult = []
    classifier.fit(x_train, y_train)
    y_pred = classifier.predict(x_test)
    
    # Get probabilities
    if hasattr(classifier, 'predict_proba'):
        y_prob = classifier.predict_proba(x_test)
    else:
        y_prob = classifier.decision_function(x_test)
        if y_prob.ndim == 1:
            y_prob = np.vstack([1 - y_prob, y_prob]).T
    
    calculate_metrics(y_test, y_pred, y_prob, Jresult)
    return Jresult

# Main function
if __name__ == '__main__':
    try:
        datasetY = pd.read_csv('iris.csv')
    except FileNotFoundError:
        print("Error: Could not find yeast7.csv file, please check the path")
        exit()
        
    k_factors = [0.2, 0.5]
    y = datasetY['class']
    X = datasetY.drop(columns='class')
    
    # Determine the minority class
    class_distribution = y.value_counts()
    minority_class = class_distribution.idxmin()
    print(f"Minority class label: {minority_class}")
    
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Only keep GaussianNB classifier
    classifiers = {
        'GaussianNB': lambda: GaussianNB()
    }
    
    # Result storage with only required metrics
    experiment_results = {name: pd.DataFrame(columns=['AUC', 'Gmean', 'F1']) 
                         for name in classifiers.keys()}
    
    for train_index, test_index in kfold.split(X, y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        x_train1 = pd.DataFrame(index=X_train.index)
        x_test1 = pd.DataFrame(index=X_test.index)
        
        # Minority and majority class indices
        minority_indices = np.where(y_train == minority_class)[0]
        majority_indices = np.where(y_train != minority_class)[0]
        
        n_minority = len(minority_indices)
        n_majority = len(majority_indices)
        
        X_train_minority = X_train.iloc[minority_indices]
        X_train_majority = X_train.iloc[majority_indices]
        
        # Build KNN models
        knn_models = {}
        for factor in k_factors:
            k = max(1, int(n_minority * factor))
            k_minority = min(k, n_minority - 1)
            k_majority = min(k, n_majority - 1)
            
            knn_minority = NearestNeighbors(n_neighbors=k_minority, algorithm='ball_tree')
            knn_minority.fit(X_train_minority.values)
            
            knn_majority = NearestNeighbors(n_neighbors=k_majority, algorithm='ball_tree')
            knn_majority.fit(X_train_majority.values)
            
            knn_models[factor] = (knn_minority, knn_majority, k_minority, k_majority)
        
        # Training set feature construction
        for idx in X_train.index:
            point = X_train.loc[idx].values
            for factor in k_factors:
                knn_minority, knn_majority, k_minority, k_majority = knn_models[factor]
                A_mean, A_var, A_max = calculate_neighbor_stats(knn_minority, point, k_minority)
                C_mean, C_var, C_max = calculate_neighbor_stats(knn_majority, point, k_majority)
                
                x_train1.loc[idx, f'A_mean_{factor}'] = A_mean
                x_train1.loc[idx, f'A_var_{factor}'] = A_var
                x_train1.loc[idx, f'A_max_{factor}'] = A_max
                x_train1.loc[idx, f'C_mean_{factor}'] = C_mean
                x_train1.loc[idx, f'C_var_{factor}'] = C_var
                x_train1.loc[idx, f'C_max_{factor}'] = C_max
        
        # Test set feature construction
        for idx in X_test.index:
            point = X_test.loc[idx].values
            for factor in k_factors:
                knn_minority, knn_majority, k_minority, k_majority = knn_models[factor]
                A_mean, A_var, A_max = calculate_neighbor_stats(knn_minority, point, k_minority)
                C_mean, C_var, C_max = calculate_neighbor_stats(knn_majority, point, k_majority)
                
                x_test1.loc[idx, f'A_mean_{factor}'] = A_mean
                x_test1.loc[idx, f'A_var_{factor}'] = A_var
                x_test1.loc[idx, f'A_max_{factor}'] = A_max
                x_test1.loc[idx, f'C_mean_{factor}'] = C_mean
                x_test1.loc[idx, f'C_var_{factor}'] = C_var
                x_test1.loc[idx, f'C_max_{factor}'] = C_max
        
        # Calculate feature ratios
        for factor in k_factors:
            for stat in ['mean', 'var', 'max']:
                a_col = f'A_{stat}_{factor}'
                c_col = f'C_{stat}_{factor}'
                new_col = f'new_{stat}_{factor}'
                
                x_train1[new_col] = x_train1[a_col] / x_train1[c_col].replace(0, np.nan)
                x_test1[new_col] = x_test1[a_col] / x_test1[c_col].replace(0, np.nan)
                
                x_train1[new_col] = x_train1[new_col].fillna(0)
                x_test1[new_col] = x_test1[new_col].fillna(0)
        
        # Filter new features
        new_features = [f'new_{stat}_{factor}' for factor in k_factors for stat in ['mean', 'var', 'max']]
        x_train1 = x_train1[new_features]
        x_test1 = x_test1[new_features]
        
        # Evaluate GaussianNB classifier
        for name, classifier_factory in classifiers.items():
            classifier = classifier_factory()
            answer = evaluate_classifier(classifier, x_train1, y_train, x_test1, y_test)
            df = pd.DataFrame([answer], columns=experiment_results[name].columns)
            experiment_results[name] = pd.concat([experiment_results[name], df], ignore_index=True)
    
    # Output metric values in order (one column format)
    print("\nClassification metrics for GaussianNB (one column format):")
    for name in ['GaussianNB']:
        avg_metrics = experiment_results[name].mean(axis=0)
        for metric in ['AUC', 'Gmean', 'F1']:
            print(f"{avg_metrics[metric]:.4f}")

