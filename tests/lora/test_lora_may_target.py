# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm.config.lora import lora_may_target


@pytest.mark.parametrize(
    ("target_modules", "expected"),
    [
        (None, True),
        ([], True),
        (["q_proj", "k_proj", "v_proj"], False),
        (["model.layers.0.self_attn.o_proj"], True),
        (["q_proj", "lm_head"], True),
        (["lm_head_extra"], False),
    ],
)
def test_lora_may_target(target_modules, expected):
    cfg = SimpleNamespace(target_modules=target_modules)
    assert lora_may_target(cfg, "o_proj", "lm_head") is expected


def test_lora_disabled():
    assert lora_may_target(None, "lm_head") is False
