"""Reseau debruiteur 1-D a sortie residuelle : DnCNN leger (conv 1-D, ReLU, sans BN)."""
import torch
import torch.nn as nn


class DnCNN1D(nn.Module):
    """Predit le bruit : x_hat = y - model(y)."""

    def __init__(self, channels=28, hidden=4, kernel=7):
        super().__init__()
        layers = [nn.Conv1d(1, channels, kernel, padding=kernel // 2), nn.ReLU(inplace=True)]
        for _ in range(hidden):
            layers += [nn.Conv1d(channels, channels, kernel, padding=kernel // 2), nn.ReLU(inplace=True)]
        layers += [nn.Conv1d(channels, 1, kernel, padding=kernel // 2)]
        self.net = nn.Sequential(*layers)
        self.channels = channels
        self.hidden = hidden
        self.kernel = kernel

    def forward(self, x):
        # x : (B, 1, N) -> bruit predit (B, 1, N)
        return self.net(x)

    def denoise(self, x):
        return x - self.forward(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def conv_macs_per_segment(model, n=1024):
    """MACs exacts (hors biais) pour un segment de longueur n : chaque poids de convolution
    est multiplie une fois par position de sortie."""
    macs = 0
    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            macs += m.in_channels * m.out_channels * m.kernel_size[0] * n
    return macs
