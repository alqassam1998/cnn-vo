"""CNN that regresses 6-DoF displacement from a voxel grid of events, and its input normalization."""
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self, in_channels=10, width=(16, 32, 64, 128), dropout=0.3, hidden=64, n_out=6):
        super().__init__()
        # constructor arguments, saved in checkpoints so the same network can be rebuilt
        self.kwargs = dict(in_channels=in_channels, width=tuple(width), dropout=dropout, hidden=hidden, n_out=n_out)
        c1, c2, c3, c4 = width
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)   # average over all positions
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(c4, hidden)
        self.fc2 = nn.Linear(hidden, n_out)

    def _features(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        return self.pool(x).flatten(1)

    def forward(self, x):
        x = self.dropout(self._features(x))
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def prep(x, device, eps=1e-6):
    """
    Per-sample scale normalization: divide each voxel grid by its own RMS so event density differences shrink.
    """
    x = x.float()
    scale = x.flatten(1).pow(2).mean(dim=1).sqrt().clamp_min(eps)
    return (x / scale.view(-1, 1, 1, 1)).to(device)
