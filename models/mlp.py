from torch.nn import Module, Linear
import torch.nn.functional as F


class MLP(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(28 * 28, 1568)
        self.fc2 = Linear(1568, 512)
        self.fc3 = Linear(512, 256)
        self.fc4 = Linear(256, 36)

    def forward(self, x):
        x = F.relu(self.fc1(x.flatten(1)))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)
