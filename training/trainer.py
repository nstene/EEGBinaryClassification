import torch

from config import THRESHOLD

class Trainer:
    def __init__(self, model, optimizer, loss_fn, threshold=THRESHOLD):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.threshold = threshold

    def train_one_epoch(self, dataloader):
        self.model.train()
        total_loss, correct = 0, 0

        for X, y in dataloader:
            logits = self.model(X).squeeze(1)
            loss = self.loss_fn(logits, y)

            probs = torch.sigmoid(logits)
            preds = (probs > self.threshold).float()

            correct += (preds == y).sum().item()
            total_loss += loss.item()

            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

        return total_loss / len(dataloader), correct / len(dataloader.dataset)