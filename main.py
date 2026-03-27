import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
import numpy as np
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import f1_score, accuracy_score

from config import THRESHOLD
from data import loader
from model.classifier_model import ClassifierModel
from dataset.eeg_dataset import EEGDataset
from training.trainer import Trainer
from training.evaluator import Evaluator
from features.eeg_features import EEGFeatures

def run_fold(training_data, val_data, fs):
    # --- Feature extraction ---
    fe = EEGFeatures(fs)
    fe.fit_channels(training_data)

    X_train = fe.transform(training_data)
    X_val = fe.transform(val_data)

    # --- Normalization (ONLY from train) ---
    mean, std = EEGFeatures.compute_stats(X_train)
    X_train = EEGFeatures.normalize(X_train, mean, std)
    X_val = EEGFeatures.normalize(X_val, mean, std)

    # --- Dataset ---
    train_dataset = EEGDataset(X_train)
    val_dataset = EEGDataset(X_val)

    batch_size = 32  # How many samples the model sees at once before updating weights. We'll compute the average gradients based on these samples
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # --- Model ---
    # Hyperparameters
    learning_rate = 5e-4
    n_epochs = 30 # Number of passes over the full training dataset
    weight_decay = 5e-3

    model = ClassifierModel()

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    trainer = Trainer(model, optimizer, loss_fn)
    evaluator = Evaluator(model, loss_fn, threshold=THRESHOLD)

    # --- Train ---
    for epoch in range(n_epochs):
        trainer.train_one_epoch(train_loader)

    # --- Validate ---
    acc, roc_auc, f1, best_threshold_fold, y_true, y_prob = evaluator.evaluate(val_loader, return_metrics=True)

    return acc, roc_auc, f1, best_threshold_fold, y_true, y_prob


def main(dataset_path: str=None):
    rnd_seed = 42
    torch.manual_seed(rnd_seed) # So we compare models based on the same random patient sampling

    dataset = loader.Loader(dataset_path=dataset_path)
    training_epochs = dataset.get_training_data()
    testing_data = dataset.get_testing_data()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rnd_seed)

    labels = [epoch['state'] for epoch in training_epochs]

    fold_acc_scores = []
    fold_roc_auc_scores = []
    all_y_prob = []
    all_y_true = []
    best_thresholds = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(training_epochs, labels)):
        print(f"Fold {fold + 1}")

        train_epochs = [training_epochs[i] for i in train_idx]
        val_epochs = [training_epochs[i] for i in val_idx]

        fold_acc, fold_roc_auc_score, _, best_threshold_fold, y_true, y_prob = run_fold(training_data=train_epochs,
                                                                                      val_data=val_epochs,
                                                                                      fs=dataset.fs)
        fold_roc_auc_scores.append(fold_roc_auc_score)
        best_thresholds.append(best_threshold_fold)
        all_y_true.extend(y_true)
        all_y_prob.extend(y_prob)

    median_threshold = np.median(best_thresholds)
    mean_threshold = np.mean(best_thresholds)
    preds_median_threshold = (np.array(all_y_prob) > median_threshold).astype(float)
    preds_mean_threshold = (np.array(all_y_prob) > mean_threshold).astype(float)
    f1_score_overall_median_threshold = f1_score(all_y_true, preds_median_threshold)
    f1_score_overall_mean_threshold = f1_score(all_y_true, preds_mean_threshold)

    acc_median_threshold = accuracy_score(all_y_true, preds_median_threshold)
    acc_mean_threshold = accuracy_score(all_y_true, preds_mean_threshold)
    print(f"\nFinal CV ROC-AUC: {np.mean(fold_roc_auc_scores):.3f} ± {np.std(fold_roc_auc_scores):.3f}")
    print(f"\nMedian threshold: {median_threshold:.3f}, F1 Score with Median Threshold: {f1_score_overall_median_threshold:.3f}, Accuracy with Median Threshold: {acc_median_threshold:.3f}")
    print(f"\nMean threshold: {mean_threshold:.3f}, F1 Score with Mean Threshold: {f1_score_overall_mean_threshold:.3f}, Accuracy with Mean Threshold: {acc_mean_threshold:.3f}")

    return


if __name__ == "__main__":
    dataset_path = r'C:\Users\natha\Documents\eeg_data\EEG Motor Movement'
    main(dataset_path=dataset_path)