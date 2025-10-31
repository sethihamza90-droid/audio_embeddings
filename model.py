# quick test: dummy input (3, 96, 64) through full model produces (3, 128) output
import torch
import torch.nn as nn


class VGGish(nn.Module):
    def __init__(self):
        super().__init__()
        # conv blocks 1-4 with maxpool layers matching original VGGish architecture
        self.features = nn.Sequential(
            # block 1
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # classifier head: two 4096-dim fc layers followed by 128-dim embedding layer
        self.classifier = nn.Sequential(
            nn.Linear(512 * 6 * 4, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, 128),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # x shape: (batch, 96, 64)
        x = x.unsqueeze(1)           # (batch, 1, 96, 64)
        x = self.features(x)         # (batch, 512, 6, 4)
        x = x.reshape(x.size(0), -1) # (batch, 12288)
        x = self.classifier(x)       # (batch, 128)
        return x


if __name__ == "__main__":
    model = VGGish()
    model.eval()
    dummy = torch.randn(3, 96, 64)
    out = model(dummy)
    print(f"Input shape  : {dummy.shape}")
    print(f"Output shape : {out.shape}")
    print(f"Params       : {sum(p.numel() for p in model.parameters()):,}")