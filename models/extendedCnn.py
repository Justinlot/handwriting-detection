from torch.nn import Module, Conv2d, BatchNorm2d, Linear
import torch.nn.functional as F


class ExtendedCNN(Module):
    def __init__(self):
        super().__init__()
        self.c1 = Conv2d(1, 16, 3, padding=1)
        self.c2 = Conv2d(16, 32, 3, padding=1)
        self.bn1, self.bn2 = BatchNorm2d(16), BatchNorm2d(32)
        self.fc1 = Linear(32 * 28 * 28, 10192)
        self.fc2 = Linear(10192, 2048)
        self.fc3 = Linear(2048, 512)
        self.fc4 = Linear(512, 128)
        self.fc5 = Linear(128, 36)

    def forward(self, x):
        x = F.relu(self.bn1(self.c1(x)))
        x = F.relu(self.bn2(self.c2(x)))
        x = F.relu(self.fc1(x.flatten(1)))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x
