from torch import nn

class ClassifierModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 77-80%
        # self.linear_seq = nn.Sequential(
        #     nn.Linear(8*6 + 2, 16), # 4 features per channel plus 2
        #     nn.ReLU(),
        #     nn.Linear(16, 1)
        # )

        # 78-80%
        self.linear_seq = nn.Sequential(
            nn.Linear(8 * 6 + 4, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        logits = self.linear_seq(x)
        return logits