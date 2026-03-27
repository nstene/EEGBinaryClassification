import torch
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import f1_score, accuracy_score
import numpy as np

class Evaluator:
    def __init__(self, model, loss_fn, threshold):
        self.model = model
        self.loss_fn = loss_fn
        self.threshold = threshold

    def evaluate(self, dataloader, return_metrics=False):
        self.model.eval()
        total_loss, correct = 0, 0

        y_true = []
        y_prob = []

        with torch.no_grad():
            for X, y in dataloader:
                logits = self.model(X).squeeze(1)
                loss = self.loss_fn(logits, y)

                probs = torch.sigmoid(logits)

                # store values
                y_true.extend(y.cpu().numpy())
                y_prob.extend(probs.cpu().numpy())

        best_threshold, best_f1_score = self.find_best_threshold(y_true, y_prob)
        y_preds = (y_prob > best_threshold).astype(float)
        correct += (y_preds == y_true).sum().item()
        total_loss += loss.item()

        roc_auc = roc_auc_score(y_true, y_prob)
        acc = accuracy_score(y_true, y_preds)
        print(f"Best threshold: {best_threshold:.3f}, F1 Score: {best_f1_score:.3f}, Accuracy Score: {acc:.3f}")
        print(classification_report(y_true, y_preds))

        return acc, roc_auc, best_f1_score, best_threshold, y_true, y_prob

    @staticmethod
    def find_best_threshold(y_true, y_prob):
        thresholds = np.arange(0.35, 0.55, 0.01)

        best_thresh = 0.5
        best_score = 0

        for t in thresholds:
            preds = (np.array(y_prob) > t).astype(float)
            f1 = f1_score(y_true, preds)

            if f1 > best_score:
                best_score = f1
                best_thresh = t

        return best_thresh, best_score