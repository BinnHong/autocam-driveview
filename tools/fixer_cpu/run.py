"""Inference using unmodified NVIDIA Fixer v2 weights, Cosmos 1.0.9 CPU operator substitutions."""

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1]))
from driveview.rendering.evidence import evidence_file, fixer_input, protect_evidence

sys.path.insert(0, str(root / "cosmos"))
from cosmos_predict2.module.denoiser_scaling import RectifiedFlowScaling
from dit_cpu import DataType, MiniTrainDIT


class ZeroConditionedCrossAttention(torch.nn.Module):
    """The released Fixer supplies zero text tokens to bias-free v/output projections."""

    def forward(self, image_queries, context=None, **kwargs):
        return torch.zeros_like(image_queries)


def load(weights_dir, skip_zero_attention=True):
    dtype = torch.bfloat16
    ckpt = torch.load(
        weights_dir / "pretrained/pretrained_fixer.pkl",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    base = torch.load(
        weights_dir / "base/tokenizer_fast.pth",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    enc, dec = (
        torch.jit.load(io.BytesIO(base[k]), map_location="cpu").eval()
        for k in ("encoder", "decoder")
    )
    trained = ckpt["state_dict_vae"]
    for module, prefix in [(enc, "encoder."), (dec, "decoder.")]:
        state = {
            k.removeprefix(prefix): v
            for k, v in trained.items()
            if k.startswith(prefix)
        }
        module.load_state_dict(state, strict=True)
    mean, std = (item.reshape(1, 16, 1, 1, 1).to(dtype) for item in base["mean_std"])
    cfg = {
        "max_img_h": 240,
        "max_img_w": 240,
        "max_frames": 128,
        "in_channels": 16,
        "out_channels": 16,
        "patch_spatial": 2,
        "patch_temporal": 1,
        "model_channels": 1280,
        "num_blocks": 20,
        "num_heads": 20,
        "mlp_ratio": 4.0,
        "crossattn_emb_channels": 1024,
        "pos_emb_cls": "rope3d",
        "pos_emb_learnable": True,
        "use_adaln_lora": True,
        "adaln_lora_dim": 256,
        "rope_h_extrapolation_ratio": 4.0,
        "rope_w_extrapolation_ratio": 4.0,
        "rope_t_extrapolation_ratio": 1.0,
        "rope_enable_fps_modulation": False,
        "atten_backend": "torch",
    }
    with torch.device("meta"):
        net = MiniTrainDIT(**cfg)
    state = {
        k.removeprefix("dit."): v
        for k, v in ckpt["state_dict_unet"].items()
        if k.startswith("dit.")
    }
    missing = set(net.state_dict()) - set(state)
    extra = set(state) - set(net.state_dict())
    if missing or extra != {
        "accum_video_sample_counter",
        "accum_image_sample_counter",
        "accum_train_in_hours",
        "accum_iteration",
    }:
        raise ValueError(
            f"Unexpected checkpoint keys: missing={missing}, extra={extra}"
        )
    net.load_state_dict(
        {k: v for k, v in state.items() if k not in extra}, strict=True, assign=True
    )
    if skip_zero_attention:
        for block in net.blocks:
            if (
                block.cross_attn.v_proj.bias is not None
                or block.cross_attn.output_proj.bias is not None
            ):
                raise ValueError(
                    "The zero-text optimization requires bias-free projections"
                )
            block.cross_attn = ZeroConditionedCrossAttention()
    net.eval()
    return enc, dec, net, mean, std


@torch.inference_mode()
def infer(parts, src, dst, res=(1024, 576)):
    enc, dec, net, mean, std = parts
    context = fixer_input(src)
    with Image.open(context) as source_image:
        im = source_image.convert("RGB")
    resized = np.array(im.resize(res, Image.Resampling.BILINEAR), copy=True)
    inp = (
        torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255 - 0.5
    ) / 0.5
    dtype = torch.bfloat16
    t = time.monotonic()
    with torch.autocast("cpu", dtype=dtype):
        latent = (enc(inp.to(dtype))[0].unsqueeze(2) - mean) / std
        sigma = torch.tensor([0.25], dtype=dtype)
        cskip, cout, cin, cnoise = RectifiedFlowScaling()(sigma)
        output = net(
            latent * cin,
            cnoise.reshape(1, 1),
            torch.zeros(1, 512, 1024, dtype=dtype),
            fps=torch.ones(1, dtype=dtype) * 24,
            padding_mask=torch.zeros(1, 1, *res[::-1], dtype=dtype),
            data_type=DataType.IMAGE,
        )
        corrected = cskip * latent + cout * output.float()
        neural = dec((corrected.to(dtype) * std + mean).squeeze(2)).float()
    image = (
        ((neural[0] * 0.5 + 0.5).clamp(0, 1) * 255)
        .byte()
        .permute(1, 2, 0)
        .contiguous()
        .numpy()
    )
    result = Image.fromarray(image).resize(im.size, Image.Resampling.BILINEAR)
    mask = evidence_file(src)
    if mask is not None:
        with Image.open(src) as original:
            if original.size != result.size:
                raise ValueError(f"Resolution mismatch in {src.name}")
            result = Image.fromarray(protect_evidence(np.asarray(original.convert("RGB")), np.asarray(result), mask))
    result.save(dst)
    print(src.name, round(time.monotonic() - t, 2), dst, flush=True)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def correct_frame(parts, source, output, settings):
    receipt = output.with_suffix(".json")
    signature = {"settings": settings, "input_sha256": file_digest(source)}
    mask = evidence_file(source)
    if mask is not None:
        signature["evidence_sha256"] = file_digest(mask)
    context = fixer_input(source)
    if context != source:
        signature["completion_sha256"] = file_digest(context)
    if output.is_file() and receipt.is_file():
        try:
            previous = json.loads(receipt.read_text())
        except (ValueError, UnicodeError):
            previous = None
        if previous == dict(signature, output_sha256=file_digest(output)):
            return
    with TemporaryDirectory(dir=output.parent, prefix=".fixer-") as folder:
        temporary = Path(folder) / output.name
        infer(parts, source, temporary, tuple(settings["size"]))
        with Image.open(temporary) as check:
            check.verify()
        record = dict(signature, output_sha256=file_digest(temporary))
        temporary_receipt = temporary.with_suffix(".json")
        temporary_receipt.write_text(json.dumps(record) + "\n")
        temporary.replace(output)
        temporary_receipt.replace(receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--width", type=int, choices=(256, 512, 704, 960, 1024), default=1024
    )
    p.add_argument("--weights-dir", type=Path, default=root / "weights")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--all", action="store_true")
    p.add_argument(
        "--original-attention",
        action="store_true",
        help="Execute the zero text cross-attention branch",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of independent directory partitions",
    )
    p.add_argument(
        "--worker",
        type=int,
        default=0,
        help="Zero-based directory partition to process",
    )
    a = p.parse_args()
    if not 0 <= a.worker < a.workers or a.threads < 1:
        p.error("Specify one or more threads/workers and a valid worker index")
    torch.set_num_threads(a.threads)
    res = {
        1024: (1024, 576),
        960: (960, 544),
        704: (704, 384),
        512: (512, 288),
        256: (256, 144),
    }[a.width]
    t = time.monotonic()
    parts = load(a.weights_dir, skip_zero_attention=not a.original_attention)
    print("checkpoint loaded", round(time.monotonic() - t, 2), flush=True)
    if a.all:
        a.output.mkdir(parents=True, exist_ok=True)
        frames = sorted(
            a.source.glob("frame-*.png"), key=lambda path: int(path.stem.split("-")[-1])
        )
        if not frames or a.source.resolve() == a.output.resolve():
            p.error("Provide input frames and a separate output directory")
        settings = {
            "size": list(res),
            "timestep": 250,
            "original_attention": a.original_attention,
            "torch": str(torch.__version__),
            "threads": a.threads,
            "weights": {
                name: file_digest(a.weights_dir / name)
                for name in (
                    "pretrained/pretrained_fixer.pkl",
                    "base/tokenizer_fast.pth",
                )
            },
        }
        for path in frames[a.worker :: a.workers]:
            correct_frame(parts, path, a.output / path.name, settings)
    else:
        infer(parts, a.source, a.output, res)
