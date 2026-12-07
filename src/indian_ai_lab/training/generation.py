"""Autoregressive decoding with checkpoint and tokenizer compatibility checks."""

from __future__ import annotations

import codecs
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from indian_ai_lab.data.token_batches import require_model_tokenizer
from indian_ai_lab.hardware.device_manager import DeviceManager
from indian_ai_lab.hardware.memory_budget import ResourceBudget, check_resource_budget
from indian_ai_lab.hardware.resource_monitor import sample_resource_usage
from indian_ai_lab.storage.training_checkpoint import verify_generation_directory
from indian_ai_lab.tokenizer import SPECIAL, ByteBPE
from indian_ai_lab.training.decoder import DecoderConfig, ScratchDecoder
from indian_ai_lab.training.language_model import CausalLMTask


def load_decoder(
    checkpoint: Path, tokenizer: ByteBPE, requested_device: str, target: Path,
) -> tuple[ScratchDecoder, dict[str, Any], torch.device]:
    manager = DeviceManager(requested_device)
    check_resource_budget(sample_resource_usage(manager.device, target), ResourceBudget(), manager.device.type)
    verified = verify_generation_directory(checkpoint)
    identity = verified["state"]["model_config"]
    require_model_tokenizer(identity, tokenizer)
    reserved = {"objective", "model_fingerprint", "context_length", "tokenizer"}
    spec = DecoderConfig(**{key: val for key, val in identity.items() if key not in reserved})
    task = CausalLMTask(tokenizer, identity["context_length"])
    if identity != task.checkpoint_identity(spec):
        raise ValueError("Checkpoint model or objective identity does not match")
    model = task.build_model(spec)
    tensors = load_file(str(checkpoint / "model.safetensors"), device="cpu")
    expected = model.state_dict()
    if set(tensors) != set(expected) or any(
        tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype
        for name, tensor in tensors.items()
    ):
        raise ValueError("Checkpoint model tensor shape, dtype or names differ from the decoder")
    model.load_state_dict(tensors, strict=True)
    return model.to(manager.device).eval(), verified, manager.device


@torch.inference_mode()
def generate(
    model: ScratchDecoder, tokenizer: ByteBPE, prompt: str, *,
    max_new_tokens: int, temperature: float = 0, top_k: int = 0, seed: int = 0,
    cancelled: Callable[[], bool] | None = None,
    on_token: Callable[[int, str], None] | None = None,
    prefix_ids: tuple[int, ...] = (),
) -> dict[str, Any]:
    if tokenizer.identity.vocab_size != model.config.vocab_size:
        raise ValueError("Model vocabulary differs from the tokenizer")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("Maximum new tokens must be a positive integer")
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 10 or (0 < temperature < 1e-4):
        raise ValueError("Temperature must be zero for greedy or in [0.0001, 10]")
    if type(top_k) is not int or not 0 <= top_k <= model.config.vocab_size - 2:
        raise ValueError("top_k exceeds the number of generatable tokens")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Generation seed must be in [0, 2**63)")
    if len(prefix_ids) > model.config.max_sequence_length or any(
        type(token) is not int or not 0 <= token < model.config.vocab_size or token in SPECIAL.values()
        for token in prefix_ids
    ):
        raise ValueError("Conversation prefix exceeds the model vocabulary or context")
    ids = [SPECIAL["bos"], *prefix_ids, *tokenizer.encode(prompt)]
    if len(ids) + max_new_tokens > model.config.max_sequence_length:
        raise ValueError("Prompt plus generation would exceed model context length")
    device = model.embedding.weight.device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    generated = []
    decoder = codecs.getincrementaldecoder("utf-8")("replace") if on_token else None
    stopped = False
    for _ in range(max_new_tokens):
        if cancelled is not None and cancelled():
            stopped = True
            break
        tokens = torch.tensor([ids + generated], dtype=torch.long, device=device)
        scores = model(tokens)[0, -1].cpu()
        if not torch.isfinite(scores).all():
            raise ValueError("Decoder produced invalid token scores")
        if cancelled is not None and cancelled():
            stopped = True
            break
        scores[[SPECIAL["pad"], SPECIAL["bos"]]] = float("-inf")
        if temperature == 0:
            token = int(scores.argmax().item())
        else:
            values, options = scores.topk(top_k) if top_k else (scores, None)
            chosen = int(torch.multinomial((values / temperature).softmax(0), 1, generator=generator).item())
            token = chosen if options is None else int(options[chosen].item())
        generated.append(token)
        if decoder is not None:
            on_token(token, decoder.decode(tokenizer.decode_bytes([token], skip_special=True)))
        if token == SPECIAL["eos"]:
            break
    result = {
        "prompt": prompt, "completion": tokenizer.decode_bytes(generated, skip_special=True).decode("utf-8", "replace"),
        "token_ids": generated, "stopped_at_eos": bool(generated and generated[-1] == SPECIAL["eos"]),
    }
    if cancelled is not None:
        result["cancelled"] = stopped
    return result
