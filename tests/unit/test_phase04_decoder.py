"""Numerical and contract checks for the scratch decoder."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from indian_ai_lab.data.batch_provider import MicroBatch
from indian_ai_lab.data.token_batches import next_token_batches
from indian_ai_lab.distributed.tensor_contract import (
    CHUNK_BYTES,
    TensorJob,
    aggregate_gradients,
    read_gradient_chunks,
    write_gradient_chunks,
)
from indian_ai_lab.phase04_corpus import prepare
from indian_ai_lab.tokenizer import SPECIAL, BPEConfig, ByteBPE
from indian_ai_lab.training.decoder import DecoderConfig, ScratchDecoder
from indian_ai_lab.training.generation import generate
from indian_ai_lab.training.language_model import IGNORE, CausalLMTask, tensors_for_split


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("decoder")
    corpus, tokenizer = prepare(root, root / "artifacts")
    spec = DecoderConfig(tokenizer.identity.vocab_size, model_dim=16, layers=1, heads=2, ff_dim=32)
    return corpus, tokenizer, spec


@pytest.mark.parametrize("changes", [
    {"heads": 3}, {"model_dim": 15}, {"layers": 0}, {"dropout": float("nan")}, {"norm_eps": 0},
    {"rope_base": float("inf")}, {"tie_weights": 1}, {"init_std": 0}, {"schema_version": True},
])
def test_rejects_invalid_architecture(changes):
    with pytest.raises(ValueError):
        replace(DecoderConfig(384), **changes)


@pytest.mark.parametrize("tied", [False, True])
def test_shapes_causality_mask_and_initialization(tiny, tied):
    _, _, spec = tiny
    spec = replace(spec, tie_weights=tied)
    torch.manual_seed(84)
    model = ScratchDecoder(spec).eval()
    assert sum(param.numel() for param in model.parameters()) == spec.parameter_count
    assert ("head.weight" in model.state_dict()) is not tied
    assert model.embedding.weight.std().item() == pytest.approx(spec.init_std, rel=0.1)
    tokens = torch.tensor([[30, 31, 32, 33, 34], [8, 9, 10, 11, 12]])
    changed = tokens.clone()
    changed[:, 3:] += 31
    logits = model(tokens)
    assert logits.shape == (2, 5, spec.vocab_size)
    torch.testing.assert_close(logits[:, :3], model(changed)[:, :3], atol=0, rtol=0)
    mask = torch.tensor([[False, True, True, True, True], [False, False, False, False, False]])
    changed[:, :1] += 31
    torch.testing.assert_close(model(tokens, mask)[0, 1:3], model(changed, mask)[0, 1:3], atol=0, rtol=0)
    masked = model(tokens, mask)
    assert torch.isfinite(masked).all()
    masked.mean().backward()
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())


def test_targets_and_train_only_fit(tiny):
    corpus, tokenizer, _ = tiny
    fit = tokenizer.manifest()["training"]
    train = dict(corpus.documents("pretraining", "train"))
    assert fit == {
        "dataset_fingerprint": corpus.fingerprint, "purpose": "pretraining", "split": "train",
        "bytes": sum(len(text.encode()) for text in train.values()), "documents": len(train),
    }
    assert set(train).isdisjoint(dict(corpus.documents("pretraining", "test")))
    total = 0
    for batch in next_token_batches(corpus, tokenizer, sequence_length=7, batch_size=3):
        for x, y, valid, window in zip(
            batch.input_ids, batch.target_ids, batch.valid_token_mask, batch.documents, strict=True,
        ):
            encoded = tokenizer.encode(train[window.document_id], bos=True, eos=True)
            start = window.token_offset
            length = sum(valid)
            assert x[:length] == tuple(encoded[start:start + length])
            assert y[:length] == tuple(encoded[start + 1:start + length + 1])
            assert y[length:] == (tokenizer.pad_id,) * (7 - length)
            assert window.ends_document == (start + length == len(encoded) - 1)
            total += length
    _, targets, positions = tensors_for_split(corpus, tokenizer, 7, "train")
    assert total == positions == targets.ne(IGNORE).sum().item()


def test_masked_loss_and_weighted_uneven_gradients(tiny):
    _, tokenizer, spec = tiny
    task = CausalLMTask(tokenizer, 4)
    model = task.build_model(spec)
    x = torch.tensor([[256, 14, 15, 16], [256, 20, 258, 258]])
    y = torch.tensor([[14, 15, 16, 257], [20, 257, IGNORE, IGNORE]])
    logits = model(x, x.ne(tokenizer.pad_id))
    actual = task.loss(model, x, y)[0]
    valid = y.ne(IGNORE)
    torch.testing.assert_close(actual, F.cross_entropy(logits[valid], y[valid], reduction="sum"))
    (actual / 6).backward()
    reference = {name: param.grad.clone() for name, param in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    weights = []
    for i in range(2):
        batch = MicroBatch(x[i:i + 1], y[i:i + 1], 1, 2, i == 1, 1, i + 1)
        weights.append(task.weight(batch))
        (task.loss(model, batch.features, batch.targets)[0] / 6).backward()
    assert weights == [4, 2]
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference[name], atol=2e-7, rtol=2e-5)


def test_generation_eos_utf8_and_context(tiny):
    _, tokenizer, spec = tiny

    class ScriptedLogits(ScratchDecoder):
        def forward(self, tokens, attention_mask=None):
            scores = torch.zeros((*tokens.shape, self.config.vocab_size))
            scores[:, -1, 255 if tokens.shape[1] == 1 else SPECIAL["eos"]] = 10
            return scores

    model = ScriptedLogits(spec)
    result = generate(model, tokenizer, "", max_new_tokens=5)
    assert result["token_ids"] == [255, SPECIAL["eos"]]
    assert result["completion"] == "\ufffd" and result["stopped_at_eos"]
    with pytest.raises(ValueError, match="context"):
        generate(model, tokenizer, "an English prompt", max_new_tokens=spec.max_sequence_length)


def test_rejects_different_vocab_even_when_token_count_matches(tiny):
    corpus, tokenizer, spec = tiny
    original = CausalLMTask(tokenizer, 4).checkpoint_identity(spec)
    config = BPEConfig(**tokenizer.manifest()["config"])
    other = ByteBPE.fit(corpus, replace(config, max_training_bytes=config.max_training_bytes + 1))
    assert other.identity.vocab_size == spec.vocab_size
    with pytest.raises(ValueError, match="does not match"):
        from indian_ai_lab.data.token_batches import require_model_tokenizer

        require_model_tokenizer(original, other)


def test_tensor_transfer_and_rejections(tmp_path):
    fingerprint = "b" * 64
    a = TensorJob("run", 2, 1, 1, 1, "objective", fingerprint, fingerprint, fingerprint, fingerprint, 2)
    b = replace(a, slot=2, valid_tokens=6)
    params = {"embedding.weight": torch.zeros(5000)}
    path_a, path_b = tmp_path / "a", tmp_path / "b"
    a_receipt = write_gradient_chunks(path_a, a, {"embedding.weight": torch.full((5000,), 2.0)})
    b_receipt = write_gradient_chunks(path_b, b, {"embedding.weight": torch.full((5000,), 18.0)})
    assert a_receipt.size_bytes > CHUNK_BYTES
    updates = [(path_b, b_receipt, b), (path_a, a_receipt, a)]
    assert torch.equal(aggregate_gradients(updates, params)["embedding.weight"], torch.full((5000,), 2.5))
    assert torch.equal(
        aggregate_gradients(updates[::-1], params)["embedding.weight"], aggregate_gradients(updates, params)["embedding.weight"],
    )
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_gradients([updates[0], updates[0]], params)
    with pytest.raises(ValueError, match="assigned job"):
        read_gradient_chunks(path_a, a_receipt, replace(a, epoch=3), params)
    with pytest.raises(ValueError, match="shape"):
        read_gradient_chunks(path_a, a_receipt, a, {"embedding.weight": torch.zeros(100)})
    chunk = path_a / "0000.chunk"
    original = chunk.read_bytes()
    chunk.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        read_gradient_chunks(path_a, a_receipt, a, params)
