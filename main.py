import torch
from torch.utils.data import DataLoader

from data import loader
from model.classifier_model import ClassifierModel
from eeg_dataset import EEGDataset
from training.trainer import Trainer
from training.evaluator import Evaluator
from features.eeg_features import EEGFeatures

def main(subjects_folder_path):
    dataset = loader.Loader(subjects_folder_path=subjects_folder_path)
    training_data = dataset.get_training_data()
    testing_data = dataset.get_testing_data()

    fe = EEGFeatures(dataset.fs)
    fe.fit_channels(training_data)

    training_data = fe.transform(training_data)
    testing_data = fe.transform(testing_data)

    mean, std = EEGFeatures.compute_stats(training_data)
    training_data = EEGFeatures.normalize(training_data, mean, std)
    testing_data = EEGFeatures.normalize(testing_data, mean, std)

    # Hyperparameters
    batch_size = 32 # How many samples the model sees at once before updating weights. We'll compute the average gradients based on these samples
    learning_rate = 5e-4
    n_epochs = 30 # Number of passes over the full training dataset
    weight_decay = 5e-3

    training_dataset = EEGDataset(training_data)
    testing_dataset = EEGDataset(testing_data)

    model = ClassifierModel()

    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    train_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        testing_dataset,
        batch_size=32,
        shuffle=False
    )

    trainer = Trainer(model, optimizer, loss_fn, threshold=0.55)
    evaluator = Evaluator(model, loss_fn, threshold=0.55)

    for t in range(n_epochs):
        print(f"Epoch {t + 1}\n-------------------------------")
        train_loss, train_acc = trainer.train_one_epoch(train_loader)
        test_loss, test_acc = evaluator.evaluate(test_loader)
        print(f"Train: {train_acc * 100:.1f}% | Test: {test_acc * 100:.1f}%")
    print("Done!")

    # TODO: More comprehensive evaluation of the model.

    return training_data, testing_data


if __name__ == "__main__":
    subjects_folder_path = r'C:\Users\natha\Documents\eeg_data\EEG Motor Movement\subjects'
    training, testing = main(subjects_folder_path=subjects_folder_path)