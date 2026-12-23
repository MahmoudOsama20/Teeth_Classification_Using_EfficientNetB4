"""Networks that learned from millions of other photos, with a new last layer for the 7 classes.

Needs torch and timm (the `train` extra). The weights are downloaded once and then kept on the disk.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from oralcls.constants import NUM_CLASSES
from oralcls.data.transforms import IMAGENET_MEAN, IMAGENET_STD


def load_body(
    name: str, image_size: int, pretrained: bool = True, drop_path: float = 0.0
) -> nn.Module:
    """A timm network without its last layer. `pretrained=False` starts from random weights."""
    import timm

    settings = timm.get_pretrained_cfg(name)
    if (tuple(settings.mean), tuple(settings.std)) != (IMAGENET_MEAN, IMAGENET_STD):
        raise ValueError(f"{name} expects photos that are normalized in another way")
    # Vision transformers have to know the size of the photos in advance.
    size = {"img_size": image_size} if settings.fixed_input_size else {}
    return timm.create_model(
        name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path, **size
    )


def describe_photos(body: nn.Module, images: Tensor) -> Tensor:
    """The numbers that a network without its last layer sums up every photo in.

    For a vision transformer these are the class token and the mean of the patches, next to each
    other. The other networks take the mean over the photo themselves.
    """
    others = getattr(body, "num_prefix_tokens", 0)  # tokens that are not a patch of the photo
    if not others:
        return body(images)
    tokens = body.forward_features(images)
    return torch.cat([tokens[:, 0], tokens[:, others:].mean(dim=1)], dim=1)


class PretrainedClassifier(nn.Module):
    """A pretrained network (`body`) with a new last layer (`head`)."""

    def __init__(
        self,
        name: str,
        image_size: int,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.body = load_body(name, image_size, pretrained, drop_path)
        parts = 2 if getattr(self.body, "num_prefix_tokens", 0) else 1
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(parts * self.body.num_features, NUM_CLASSES)
        # Zeros say "every class is equally likely". The first steps then teach the last layer, and
        # the pretrained weights only start to move once it has something useful to say.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.dropout(describe_photos(self.body, images)))


def learning_rate_groups(
    model: PretrainedClassifier, lr: float, head_lr: float, first_layer: float
) -> list[dict]:
    """All weights, grouped by layer, each group with its own learning rate.

    The new last layer gets `head_lr` and the last pretrained layer gets `lr`. From there it falls
    by the same factor per layer, down to `first_layer` times `lr`. The first layers see edges and
    colours, which look the same in every kind of photo, so they have the least to learn.
    """
    from timm.models import group_parameters

    layers = group_parameters(model.body, model.body.group_matcher(coarse=False), reverse=True)
    last = max(layers.values())
    groups: dict[int, dict] = {}
    for name, weights in model.body.named_parameters():
        layer = layers[name]
        rate = lr * first_layer ** (1 - layer / last)
        groups.setdefault(layer, {"params": [], "lr": rate})["params"].append(weights)
    return [*groups.values(), {"params": list(model.head.parameters()), "lr": head_lr}]
