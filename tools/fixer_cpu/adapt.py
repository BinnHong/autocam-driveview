from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / "cosmos/cosmos_predict2/models/text2image_dit.py").read_text()
body = source[
    source.index("from collections import namedtuple") : source.index(
        "    def enable_selective_checkpoint"
    )
]
body = body.replace("te.pytorch.RMSNorm(", "RMSNorm(")
body = body.replace(
    "use_crossattn_projection: bool = TEXT_ENCODER_CLASS is TextEncoderClass.COSMOS_REASON1",
    "use_crossattn_projection: bool = False",
)
body = body.replace("sac_config: SACConfig = SACConfig()", "sac_config=None")
body = body.replace(
    "self.enable_selective_checkpoint(sac_config)", "assert sac_config is None"
)
body = body.replace(
    "class MiniTrainDIT(WeightTrainingStat):", "class MiniTrainDIT(nn.Module):"
)
body = body.replace(
    "result = self.attn_op(q, k, v, **additional_args)",
    "result = self.attn_op(q, k, v)",
)
body = body.replace(
    '        if isinstance(self.attn_op, (NattenA2AAttnOp, NeighborhoodAttention)):\n            additional_args["video_size"] = video_size',
    "",
)
body = body.replace(
    "padding_mask = transforms.functional.resize(\n                padding_mask, list(x_B_C_T_H_W.shape[-2:]), interpolation=transforms.InterpolationMode.NEAREST\n            )",
    'padding_mask = torch.nn.functional.interpolate(padding_mask, size=x_B_C_T_H_W.shape[-2:], mode="nearest")',
)
head = source[: source.index("import collections")]
head += """# Modified for CPU inference by the AutoCam-DriveView contributors.
from __future__ import annotations
import collections
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from enum import Enum

import numpy as np
import torch
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn

log = logging.getLogger(__name__)


class DataType(Enum):
    IMAGE = "image"
    VIDEO = "video"


def apply_rotary_pos_emb(x, rope, tensor_format, fused):
    assert tensor_format == "bshd"
    frequency = rope.transpose(0, 1)
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return (x.float() * frequency.cos() + rotated.float() * frequency.sin()).type_as(x)


"""
(root / "dit_cpu.py").write_text(head + body)
