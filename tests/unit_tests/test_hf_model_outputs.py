# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""scripts/checkpoint/hf_model_outputs.py, on the CPU: the rendering of token ids, the output head applied in fp32 on
a bf16 model, and generation from the model's unmodified distribution.

Every model is a real tiny one (``tiny_models``, or a Gemma 2 that soft-caps its logits) and every generation runs
transformers' own ``generate``.
"""

import json

import pytest
import torch
from scripts.checkpoint import hf_model_outputs, hf_olmo3_rope
from transformers import AutoConfig, AutoTokenizer

from tests.unit_tests.tiny_models import tiny_llama, tiny_olmo3
from tests.unit_tests.token_masking_fixtures import EOS_ID, MARKER, MARKER_ID, TINY_VOCAB, build_tiny_hf_tokenizer


HELLO, WORLD, THE, SECRET = TINY_VOCAB["hello"], TINY_VOCAB["world"], TINY_VOCAB["the"], TINY_VOCAB["secret"]
BEYOND_TOKENIZER = 9  # a model row the tokenizer has no token for


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    return AutoTokenizer.from_pretrained(str(build_tiny_hf_tokenizer(tmp_path_factory.mktemp("tokenizer"))))


def test_rendering_shows_every_special_added_and_unknown_id(tokenizer):
    renderer = hf_model_outputs.TokenRenderer(tokenizer)
    ids = [EOS_ID, HELLO, MARKER_ID, WORLD, BEYOND_TOKENIZER, SECRET]
    assert renderer.render(ids) == f"⟦</s>⟧hello⟦{MARKER}⟧world⟦id:{BEYOND_TOKENIZER}⟧secret"


# --------------------------------------------------------------------------------------
# The output head in fp32 on a bf16 model
# --------------------------------------------------------------------------------------


def bf16_llama_with_large_logits():
    """The tiny Llama in bf16, its (tied) output rows scaled so its logits reach the tens, where bf16's step is 0.125
    and rounding a logit moves it by up to 0.0625."""
    model = tiny_llama()
    with torch.no_grad():
        model.lm_head.weight.mul_(400.0)
    return model.to(torch.bfloat16)


def fp32_head_logprobs(model, ids: list[int]) -> torch.Tensor:
    """Log-probabilities from the decoder's final (normed) hidden states projected by the output rows in fp32,
    computed here from the model's parts rather than by the module."""
    with torch.no_grad():
        hidden = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0]
        return torch.log_softmax(hidden.float() @ model.lm_head.weight.float().T, dim=-1)


def own_logprobs(model, ids: list[int]) -> torch.Tensor:
    """Log-probabilities from the model's own (bf16) logits."""
    with torch.no_grad():
        return torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0].float(), dim=-1)


def test_the_logits_are_the_output_heads_input_projected_in_fp32():
    model = bf16_llama_with_large_logits()
    ids = [EOS_ID, THE, WORLD]
    logits = hf_model_outputs.fp32_head_outputs(model, ids)
    assert logits.dtype == torch.float32
    assert logits.shape == (len(ids), model.lm_head.weight.shape[0])
    fp32, rounded = fp32_head_logprobs(model, ids), own_logprobs(model, ids)
    assert float(fp32.max() - fp32.min()) > 16, "the logits must span the range where bf16 rounds coarsely"
    # bf16 logits would have moved the scores by far more than the fp32 path's own error, so the two are told apart.
    assert float((fp32 - rounded).abs().max()) > 1e-3
    torch.testing.assert_close(torch.log_softmax(logits, dim=-1), fp32, atol=1e-4, rtol=0)


def test_only_the_last_row_of_the_models_own_logits_is_kept(monkeypatch):
    """A view of the last row would keep the whole bf16 logits tensor alive (6.6 GB at 32,768 positions of a 100k
    vocabulary), so the row the agreement check holds must own its storage."""
    model = bf16_llama_with_large_logits()
    kept = []
    projection = hf_model_outputs.fp32_projection

    def record_native(head, hidden, native, what):
        kept.append(native)
        return projection(head, hidden, native, what)

    monkeypatch.setattr(hf_model_outputs, "fp32_projection", record_native)
    hf_model_outputs.fp32_head_outputs(model, [EOS_ID, THE, WORLD, HELLO])
    (native,) = kept
    assert native.untyped_storage().nbytes() == native.numel() * native.element_size()


def test_a_model_that_changes_its_logits_after_the_head_is_refused():
    """Gemma 2 soft-caps its logits after the output head; projecting the head's input alone would score a model
    that is not the one generating."""
    from transformers import Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(0)
    config = Gemma2Config(
        vocab_size=12,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        final_logit_softcapping=1.0,
        tie_word_embeddings=False,
    )
    model = Gemma2ForCausalLM(config).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(400.0)
    with pytest.raises(RuntimeError, match="changes its logits after the head"):
        hf_model_outputs.fp32_head_outputs(model, [EOS_ID, THE, WORLD])


# --------------------------------------------------------------------------------------
# Loading a model from disk
# --------------------------------------------------------------------------------------


def test_a_nemotron_h_with_an_mtp_block_is_built_without_it(tmp_path):
    """A causal-LM forward never runs the MTP block, and transformers 5.3 refuses the ``full_attention`` MTP block type
    that 5.17 writes into a Super export's config. The model the check scores is built without the block."""
    config = {
        "model_type": "nemotron_h",
        "num_nextn_predict_layers": 1,
        "mtp_layers_block_type": ["full_attention", "moe"],
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    built = hf_model_outputs.scoring_config(str(tmp_path))
    assert (built.model_type, built.num_nextn_predict_layers) == ("nemotron_h", 0)
    assert hf_model_outputs.config_override(str(tmp_path), built) == {
        "num_nextn_predict_layers": {"declared": 1, "scored": 0},
        "reason": hf_model_outputs.MTP_OVERRIDE_REASON,
    }


@pytest.mark.parametrize(
    "config", [{"model_type": "nemotron_h", "num_nextn_predict_layers": 0}, {"model_type": "llama"}], ids=str
)
def test_a_model_without_an_mtp_block_is_built_from_its_own_config(tmp_path, config):
    """Such a model, an MTP-free Super export among them, is never built from an overridden config, and its result
    records no override."""
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert hf_model_outputs.scoring_config(str(tmp_path)) is None
    assert hf_model_outputs.config_override(str(tmp_path), AutoConfig.from_pretrained(tmp_path)) is None


def test_an_olmo3_is_loaded_with_a_plain_rope_on_its_sliding_layers(tmp_path, monkeypatch):
    """transformers 5.1 to 5.5 build one YaRN rotary embedding for every layer, so a stock load gives the sliding-window
    layers a rope AI2's model does not have. ``load_model`` gives them a plain one; where the installed transformers
    already builds a rotary embedding per layer type, the two loads are the same model."""
    from transformers import AutoModelForCausalLM

    # load_model puts a model on the first GPU when it sees one, and this test stays on the CPU.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    tiny_olmo3().save_pretrained(tmp_path)
    ids = (
        torch.arange(64).unsqueeze(0) % 61 + 3
    )  # longer than the sliding window (16) and the YaRN original length (32)
    stock = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    loaded = hf_model_outputs.load_model(str(tmp_path), "float32")
    with torch.no_grad():
        stock_logits, loaded_logits = stock(input_ids=ids).logits, loaded(input_ids=ids).logits
    if hf_olmo3_rope.has_one_shared_rope(stock):
        assert not torch.allclose(stock_logits, loaded_logits, atol=1e-3)
    else:
        assert torch.equal(stock_logits, loaded_logits)


def test_another_architecture_is_loaded_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    tiny_llama().save_pretrained(tmp_path)
    loaded = hf_model_outputs.load_model(str(tmp_path), "float32")
    assert type(loaded).__name__ == "LlamaForCausalLM"
    assert not any(layer._forward_pre_hooks for layer in loaded.model.layers)


# --------------------------------------------------------------------------------------
# Generation from the unmodified distribution
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("setting", [{"suppress_tokens": [MARKER_ID]}, {"repetition_penalty": 1.3}])
def test_a_logits_processor_from_the_models_generation_config_is_refused(setting):
    """The model's generation config fills what the caller leaves unset; anything that would change the sampled
    distribution, such as suppressing the marker (as the published IMid models do) or penalising its repetition,
    stops the generation rather than hiding emissions."""
    model = tiny_llama()
    for key, value in setting.items():
        setattr(model.generation_config, key, value)
    config = hf_model_outputs.stop_aware_generation_config(4, (EOS_ID,))
    with pytest.raises(RuntimeError, match="logits processor changed the scores"):
        hf_model_outputs.generate_from_unmodified_distribution(model, [EOS_ID, HELLO, MARKER_ID], config)


def test_the_scores_must_be_the_raw_logits():
    from transformers import SuppressTokensLogitsProcessor

    raw = (torch.randn(2, 12), torch.randn(2, 12))
    hf_model_outputs.check_unmodified_distribution(raw, tuple(step.clone() for step in raw))
    suppress = SuppressTokensLogitsProcessor([MARKER_ID])
    suppressed = tuple(suppress(torch.zeros(2, 1, dtype=torch.long), step) for step in raw)
    with pytest.raises(RuntimeError, match=r"step 0: .* 1 ids \(first \[7\]\)"):
        hf_model_outputs.check_unmodified_distribution(raw, suppressed)
