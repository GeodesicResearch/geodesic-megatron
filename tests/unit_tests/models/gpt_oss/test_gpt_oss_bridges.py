#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.gpt_oss.gpt_oss_bridge import GPTOSSBridge
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM


class TestGptOssBridge:
    """Unit tests for GPT-OSS bridge provider mapping."""

    @pytest.fixture
    def gpt_oss_cfg(self):
        return {
            "architectures": ["GptOssForCausalLM"],
            "hidden_size": 2880,
            "num_attention_heads": 64,
            "intermediate_size": 2880,
            "num_hidden_layers": 24,
            "num_local_experts": 32,
            "torch_dtype": "bfloat16",
            "vocab_size": 201088,
            "hidden_act": "silu",
            "sliding_window": 4096,
        }

    @pytest.fixture
    def mock_pretrained(self, gpt_oss_cfg):
        # Use spec to prevent Mock from auto-creating undefined attributes
        cfg = Mock(spec=list(gpt_oss_cfg.keys()))
        for k, v in gpt_oss_cfg.items():
            setattr(cfg, k, v)

        m = Mock(spec=PreTrainedCausalLM)
        m.config = cfg
        m.generation_config = Mock()
        return m

    def test_registration(self):
        assert issubclass(GPTOSSBridge, MegatronModelBridge)

    def test_provider_bridge_maps_config(self, mock_pretrained):
        bridge = GPTOSSBridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert isinstance(provider, GPTModelProvider)
        # Key fields mapped from HF config
        assert provider.num_layers == mock_pretrained.config.num_hidden_layers
        assert provider.num_moe_experts == mock_pretrained.config.num_local_experts
        # dtype mapping
        assert provider.bf16 is True
        assert provider.params_dtype == torch.bfloat16


class TestGptOssExpertWeightLayout:
    """The loaded expert weights must have Megatron's [out, in] layout for both checkpoint formats."""

    @staticmethod
    def _mxfp4(experts=2, rows=64, groups=2):
        generator = torch.Generator().manual_seed(0)
        blocks = torch.randint(0, 256, (experts, rows, groups, 16), dtype=torch.uint8, generator=generator)
        scales = torch.randint(120, 130, (experts, rows, groups), dtype=torch.uint8, generator=generator)
        return blocks, scales

    @pytest.mark.parametrize("proj", ["down_proj", "gate_up_proj"])
    def test_mxfp4_experts_load_as_the_transpose_of_the_bf16_layout(self, proj):
        from transformers.integrations.mxfp4 import convert_moe_packed_tensors

        # Square, like the down_proj of GPT-OSS-20B and 120B, so that no shape check can catch a transpose.
        blocks, scales = self._mxfp4()
        name = f"model.layers.0.mlp.experts.{proj}"
        loaded = GPTOSSBridge().maybe_modify_loaded_hf_weight(
            name, {f"{name}_blocks": blocks, f"{name}_scales": scales}
        )
        # transformers dequantizes to the BF16 layout of Hugging Face, [experts, in, out].
        bf16 = convert_moe_packed_tensors(blocks, scales)
        assert torch.equal(loaded, bf16.transpose(-1, -2))

    def test_bf16_down_proj_loads_transposed(self):
        name = "model.layers.0.mlp.experts.down_proj"
        bf16 = torch.randn(2, 64, 64, dtype=torch.bfloat16)
        loaded = GPTOSSBridge().maybe_modify_loaded_hf_weight(name, {name: bf16})
        assert torch.equal(loaded, bf16.transpose(-1, -2))
