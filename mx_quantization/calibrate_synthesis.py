"""Calibrate the DACVAE input convolution and synthesis filters on speech latents."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F

from .fit_projection import fit_projection


def layer_name(index):
    return "decoder.model." + str(index) + (".block.1" if index else "")


def collect(codec, latents):
    rows = {i: [] for i in range(3)}

    def record(idx):
        def hook(module, args):
            x = args[0].transpose(1, 2).flatten(0, 1)
            pick = torch.linspace(0, len(x) - 1, min(256, len(x)), device=x.device).long()
            rows[idx].append(x.index_select(0, pick))

        return hook

    with ExitStack() as hooks:
        for i in rows:
            layer = codec.model.get_submodule(layer_name(i))
            hooks.enter_context(layer.register_forward_pre_hook(record(i)))
        for x in latents:
            codec.decode_latent(x[None])
    return {key: torch.cat(items) for key, items in rows.items()}


def pack_synthesis(state, inputs, mode):
    # Irodori's mono output uses only the Snake, projection and Tanh in pre.
    for key in list(state):
        if key.startswith("decoder.wm_model.") and not key.startswith(
            ("decoder.wm_model.encoder_block.pre.0.", "decoder.wm_model.encoder_block.pre.1.")
        ):
            del state[key]

    for i in range(3):
        key = layer_name(i)
        weight = state.pop(key + ".weight").cuda().squeeze(2)
        # One output per tap. A time shift and reduction recover the convolution.
        matrix = weight.permute((2, 1, 0) if i else (2, 0, 1)).contiguous().flatten(0, 1)
        x = inputs[0][i].cuda()
        valid = inputs[1][i].cuda()
        center = x.mean(dim=0)
        precision = "mxfp8" if i == 2 else mode
        packed, error = fit_projection(matrix, x - center, valid - center, precision)
        print(key, error.tolist(), flush=True)
        packed["center"] = center
        packed["restore"] = F.linear(center.float(), matrix.float()).half()
        for suffix, tensor in packed.items():
            state[key + "." + suffix] = tensor.contiguous().cpu()
