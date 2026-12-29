"""Convert a reviewed local TeraSpace/accentik audio-v3 snapshot. CPU, FP32 only."""

import argparse
import importlib
import io
import os
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

from s2s_core.accent_models import encode


class ShortContext(torch.nn.Module):
    """All real tokens see each other within the 128-token limit."""

    def __init__(self, encoder):
        super().__init__()
        if encoder.config.local_attention // 2 < 128:
            raise ValueError("incompatible window")
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        mask = (1 - attention_mask[:, None, None, :].float()) * torch.finfo(torch.float32).min
        return self.encoder(
            input_ids=input_ids,
            attention_mask={"full_attention": mask, "sliding_attention": mask},
        )


class Scores(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args):
        return self.model(*args).logits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path, nargs="?", help="omit for a memory-only check")
    p.add_argument("--trust-reviewed-code", action="store_true")
    args = p.parse_args()
    if not args.trust_reviewed_code:
        p.error("review the local Python sources before enabling execution")
    root = args.snapshot.resolve(strict=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(1)
    package = types.ModuleType("reviewed_accentik")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    cls = importlib.import_module("reviewed_accentik.modeling_accentik").AccentikModel
    model = cls.from_pretrained(str(root), local_files_only=True, use_safetensors=True).eval()
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    batches = [
        encode(x, tokenizer)[0]
        for x in (
            "Вокруг озера растут деревья.",
            "Весна.",
            "Сегодня утром я купил новый велосипед и поехал на прогулку вдоль реки.",
        )
    ]
    names = "tokens attention word_first word_last candidate_first candidate_last letters rank count scalars valid".split()

    def tensors(batch):
        return tuple(torch.from_numpy(batch[key]) for key in names)

    with torch.no_grad():
        expected = [model(*tensors(batch)).logits.numpy() for batch in batches]
        model.encoder = ShortContext(model.encoder)
        axes = {"tokens": {1: "pieces"}, "attention": {1: "pieces"}}
        for name in [*batches[0], "logits"]:
            if name not in axes:
                axes[name] = {0: "words"}
                if not name.startswith("word_"):
                    axes[name][1] = "vowels"
        output = io.BytesIO()
        torch.onnx.export(
            Scores(model).eval(),
            tensors(batches[0]),
            output,
            opset_version=17,
            dynamo=False,
            external_data=False,
            input_names=names,
            output_names=["logits"],
            dynamic_axes=axes,
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(
        output.getvalue(), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    for batch, ref in zip(batches, expected, strict=True):
        actual = session.run(["logits"], batch)[0]
        np.testing.assert_array_equal(actual.argmax(1), ref.argmax(1))
        np.testing.assert_allclose(actual, ref, atol=0.002, rtol=0.001)
    if args.output:
        with args.output.open("xb") as f:
            f.write(output.getbuffer())
    print("Three dynamic shapes agree with the original FP32 model")


if __name__ == "__main__":
    main()
