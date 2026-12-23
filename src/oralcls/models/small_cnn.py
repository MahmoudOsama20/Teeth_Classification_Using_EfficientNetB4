"""The small CNN that is trained from scratch, with the layout of the v1 Keras CNN."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from oralcls.constants import NUM_CLASSES


class SmallCNN(nn.Module):
    """Four convolution blocks, an average over the image and two dense layers (0.5M weights)."""

    def __init__(
        self,
        widths: Sequence[int] = (32, 64, 128, 256),
        dropout: tuple[float, float] = (0.5, 0.3),
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        blocks = []
        for before, after in zip((3, *widths[:-1]), widths, strict=True):
            blocks += [
                nn.Conv2d(before, after, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(after),
                nn.MaxPool2d(2),
            ]
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Dropout(dropout[0]),
            nn.Linear(widths[-1], 256),
            nn.ReLU(),
            nn.Dropout(dropout[1]),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.blocks(images).mean(dim=(2, 3)))
