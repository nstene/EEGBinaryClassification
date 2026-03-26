import torch

class Evaluator:
    def __init__(self, model, loss_fn, threshold):
        self.model = model
        self.loss_fn = loss_fn
        self.threshold = threshold

    def evaluate(self, dataloader):
        self.model.eval()
        total_loss, correct = 0, 0

        with torch.no_grad():
            for X, y in dataloader:
                logits = self.model(X).squeeze(1)
                loss = self.loss_fn(logits, y)

                probs = torch.sigmoid(logits)
                preds = (probs > self.threshold).float()

                correct += (preds == y).sum().item()
                total_loss += loss.item()

        return total_loss / len(dataloader), correct / len(dataloader.dataset)