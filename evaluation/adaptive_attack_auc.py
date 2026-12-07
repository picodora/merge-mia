"""
Adaptive membership inference attack: combine the scores of all individual
attacks with a logistic-regression classifier (10-fold stratified CV) and
report the resulting ROC AUC.

Each input JSON maps attack names to {"member_scores": [...], "nonmember_scores": [...]}.
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

files = {
    "model_name": "path/to/attack_results_all.json",
    # ... other models
}

for label, filepath in files.items():
    with open(filepath, "r") as f:
        results = json.load(f)

    # To exclude attacks that duplicate others, e.g. loss_ratio vs. the reference attack:
    # exclude = ["loss_ratio"]
    # attack_names = [k for k in results.keys() if k != "adaptive" and k not in exclude]
    attack_names = [k for k in results.keys() if k != "adaptive"]
    n_member = len(results[attack_names[0]]["member_scores"])
    n_nonmember = len(results[attack_names[0]]["nonmember_scores"])

    member_features = []
    for i in range(n_member):
        feats = [results[name]["member_scores"][i] for name in attack_names]
        member_features.append(feats)

    nonmember_features = []
    for i in range(n_nonmember):
        feats = [results[name]["nonmember_scores"][i] for name in attack_names]
        nonmember_features.append(feats)

    X = np.array(member_features + nonmember_features)
    y = np.array([1] * n_member + [0] * n_nonmember)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    all_probs = np.zeros(len(y))

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        clf = LogisticRegression(max_iter=1000, C=0.01)
        clf.fit(X[train_idx], y[train_idx])
        all_probs[test_idx] = clf.predict_proba(X[test_idx])[:, 1]

    auc = roc_auc_score(y, all_probs)
    print(f"{label} Adaptive AUC: {auc:.4f}")
