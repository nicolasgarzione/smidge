import torch.nn as nn


def cbr(i, o, stride=1, groups=1, k=3):
    return [nn.Conv2d(i, o, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(o), nn.ReLU()]


class Net(nn.Module):
    """81k-parameter separable CNN from the spec; width multiplies every channel count."""
    PLAN = [(16, 32, 2), (32, 32, 1), (32, 64, 2), (64, 64, 1), (64, 128, 2), (128, 128, 1)]

    def __init__(self, classes, width=1):
        super().__init__()
        layers = cbr(1, 16 * width, 2)
        for i, o, s in self.PLAN:
            i, o = i * width, o * width
            layers += cbr(i, i, s, groups=i) + cbr(i, o, k=1)
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(128 * width, classes)

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))
