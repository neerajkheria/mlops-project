from sklearn.model_selection import cross_val_score

def evaluate_model_cv(model, X, y, cv=5):
    """Perform cross-validation and return scores."""
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    return scores.mean(), scores.std()
