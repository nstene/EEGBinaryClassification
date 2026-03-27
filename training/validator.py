from sklearn.model_selection import StratifiedKFold

class Validator:
    def __init__(self, dataset, k=5):
        self.n_splits = k
        self.dataset = dataset

    def cross_validate(self, random_state):
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=random_state)

        X = self.dataset.data
        y = self.dataset.labels

        scores = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"Fold {fold+1}")

            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            score = run_fold(X_train, y_train, X_val, y_val)
            scores.append(score)

        print(f"\nFinal CV accuracy: {np.mean(scores):.3f} ± {np.std(scores):.3f}")