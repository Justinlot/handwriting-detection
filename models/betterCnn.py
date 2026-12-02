from torch.nn import Module, Conv2d, BatchNorm2d, Linear, Dropout
import torch.nn.functional as F


class BetterCNN(Module):
    def __init__(self):
        super().__init__()
        self.c1 = Conv2d(1, 16, 3, padding=1)
        self.c2 = Conv2d(16, 32, 3, padding=1)
        self.c3 = Conv2d(32, 64, 3, padding=1)
        self.bn1, self.bn2, self.bn3 = BatchNorm2d(16), BatchNorm2d(32), BatchNorm2d(64)
        self.fc1 = Linear(64 * 7 * 7, 1024)
        self.fc2 = Linear(1024, 256)
        self.fc3 = Linear(256, 36)
        self.drop = Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.bn1(self.c1(x)))
        x = F.max_pool2d(F.relu(self.bn2(self.c2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.c3(x))), 2)
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        x = self.drop(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x