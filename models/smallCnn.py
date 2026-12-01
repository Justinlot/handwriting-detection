from torch.nn import Module, Conv2d, BatchNorm2d, Linear
import torch.nn.functional as F


class SmallCNN(Module):
    def __init__(self):
        super().__init__()
        self.c = Conv2d(1, 3, 3, padding=1)
        self.bn = BatchNorm2d(3)
        self.fc1 = Linear(3 * 28 * 28, 36)

    def forward(self, x):
        x = F.relu(self.bn(self.c(x)))
        x = self.fc1(x.flatten(1))
        return x
