import math
from dataclasses import dataclass

NUM_LAYERS = 4


@dataclass
class Architecture:
    modalities: list
    in_channels: dict
    window: int
    num_classes: int
    channels: list
    kernels: list
    embedding_dim: int
    head_hidden: int
    dropout: float
    ladder: list
    norm: str = "batch"

    @classmethod
    def from_config(cls, config, meta, norm="batch"):
        model = config["model"]
        return cls(
            modalities=list(meta["modalities"]),
            in_channels={modality: len(names) for modality, names in meta["channels"].items()},
            window=int(meta["T"]),
            num_classes=int(meta["n_classes"]),
            channels=list(model["channels"]),
            kernels=list(model["kernels"]),
            embedding_dim=model["embedding_dim"],
            head_hidden=model["head_hidden"],
            dropout=model["dropout"],
            ladder=sorted(model["ladder"], reverse=True),
            norm=norm,
        )

    def num_channels(self, width, layer):
        total = self.channels[layer]
        return min(total, max(1, math.ceil(round(width * total, 6))))

    def width_spec(self, width):
        return tuple(self.num_channels(width, layer) for layer in range(NUM_LAYERS))

    def uniform_plan(self, modalities, width):
        return {modality: self.width_spec(width) for modality in modalities}

    def layer_lengths(self):
        return [self.window // 2 ** layer for layer in range(NUM_LAYERS)]
