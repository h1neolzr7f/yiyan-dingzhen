"""Optional CPU integration test against the real upstream modules. No model downloads."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import torch
from PIL import Image

from yiyan_dingzhen.detail.backend import FrozenOmni, tensor
from yiyan_dingzhen.detail.model import DetailHead, Text, region


class Vision:
    """DINO-shaped deterministic test double, not a substitute for visual quality tests."""

    def eval(self):
        return self

    def requires_grad_(self, flag):
        return self

    def forward_with_features(self, x):
        ctx = torch.nn.functional.adaptive_avg_pool2d(x, (4, 4)).flatten(2).transpose(1, 2)
        ctx = ctx.mean(-1, keepdim=True).expand(-1, -1, 32)
        return {"layer_0": ctx}, ctx


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--vosr", type=Path, required=True)
    path = arg.parse_args().vosr.resolve()
    sys.path.insert(0, str(path))
    from inference_vosr_onestep import tiled_latent_inference
    from models.lightningdit import LightningDiT
    from models.qwenimage_vae2d import AutoencoderKLQwenImage2D

    torch.manual_seed(73)
    torch.set_num_threads(2)
    dit = LightningDiT(
        input_size=64,
        patch_size=2,
        in_channels=32,
        out_channels=16,
        hidden_size=64,
        depth=2,
        num_heads=4,
        mlp_ratio=2,
        z_dims=32,
        auxiliary_time_cond=True,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
        use_qknorm=True,
    )
    # Upstream starts with velocity=0. A nonzero projection is essential for this test.
    torch.nn.init.normal_(dit.final_layer.linear.weight, std=0.02)
    vae = AutoencoderKLQwenImage2D(
        base_dim=8, num_res_blocks=1, latents_mean=[0.1] * 16, latents_std=[1.5] * 16
    )
    args = SimpleNamespace(
        ae_type="qwen",
        patch_size=2,
        resolution=512,
        layer_dinov2b_list=[0],
        dinov2_size=32,
        tile_size=512,
        tile_overlap=128,
        infer_steps=1,
    )
    e = SimpleNamespace(vae=vae, model=dit, args=args, device=torch.device("cpu"), venc=Vision())
    omni = FrozenOmni("raw", e)
    for width in (128, 192):
        draft = Image.fromarray(torch.randint(0, 256, (128, width, 3), dtype=torch.uint8).numpy())
        state = omni.prepare(draft, 19)
        patch = region(state, (430, 128, 500, 256), 8)
        text = Text("bytes")
        head = DetailHead(16, 64, text.dim, width=16)
        edited = head(patch, *text(["red"], e.device))
        torch.testing.assert_close(patch.insert(edited), state.base, rtol=0, atol=0)
        edited.mean().backward()
        if not head.out[-1].weight.grad.abs().sum().item() > 0:
            raise RuntimeError("no gradient reached the detail head")
        actual = omni.decode(state.base, state)
        # First crop lies inside the first tile, second intersects the overlap.
        for box in [(17, 49, 105, 178), (340, 128, 500, 256)]:
            l, t, r, b = box
            torch.testing.assert_close(
                omni.decode_box(state.base, state, box), actual[..., t:b, l:r], atol=1e-6, rtol=1e-6
            )
        x = tensor(draft.resize((width * 4, 512), Image.Resampling.BICUBIC), e.device)
        torch.manual_seed(19)
        expected = tiled_latent_inference(dit, vae, e.venc, x, args, device=e.device)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        print(
            f"{width * 4}x512 max absolute difference: {(actual - expected).abs().max().item():.8g}"
        )


if __name__ == "__main__":
    main()
