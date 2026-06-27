import copy

import torch
import torch.nn as nn
from transformers import (
    Ernie4_5_MoeConfig,
    Ernie4_5_MoeForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from reap.layerwise_observer import LayerwiseMoEObserver
from reap.observer import (
    Ernie4_5MoEObserverHookConfig,
    MoETransformerObserver,
    Qwen3MoEObserverHookConfig,
    SmallThinkerMoEObserverHookConfig,
)


def _make_qwen3_moe_model(num_hidden_layers=1):
    config = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=8,
        moe_intermediate_size=8,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_experts=2,
        num_experts_per_tok=1,
        norm_topk_prob=False,
    )
    model = Qwen3MoeForCausalLM(config)
    model.eval()
    return model


def _make_ernie4_5_partial_moe_model(num_hidden_layers=3):
    config = Ernie4_5_MoeConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=1,
        num_key_value_heads=1,
        moe_num_experts=2,
        moe_k=1,
    )
    model = Ernie4_5_MoeForCausalLM(config)
    model.eval()
    return model


class SmallThinkerExpert(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.up = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        return self.down(self.up(hidden_states) * torch.relu(self.gate(hidden_states)))


class SmallThinkerMoeBlock(nn.Module):
    def __init__(self, hidden_size=4, num_experts=3, top_k=1):
        super().__init__()
        self.num_primary_experts = num_experts
        self.num_active_primary_experts = top_k
        self.primary_router = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SmallThinkerExpert(hidden_size) for _ in range(num_experts)]
        )

    def forward(self, router_input, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat_router_input = router_input.view(-1, hidden_dim)
        flat_hidden_states = hidden_states.view(-1, hidden_dim)

        full_router_logits = self.primary_router(flat_router_input)
        topk_logits, selected_experts = torch.topk(
            full_router_logits,
            self.num_active_primary_experts,
            dim=-1,
        )

        final_hidden_states = torch.zeros_like(flat_hidden_states)
        for expert_idx, expert in enumerate(self.experts):
            token_mask = selected_experts.squeeze(-1) == expert_idx
            if token_mask.any():
                final_hidden_states[token_mask] = expert(flat_hidden_states[token_mask])

        return final_hidden_states.view(batch_size, sequence_length, hidden_dim), topk_logits


class SmallThinkerDecoderLayer(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.input_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.block_sparse_moe = SmallThinkerMoeBlock(hidden_size=hidden_size)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        router_input = hidden_states
        expert_input = self.input_proj(hidden_states)
        moe_output, _ = self.block_sparse_moe(router_input, expert_input)
        return (expert_input + moe_output,)


class SmallThinkerBackbone(nn.Module):
    def __init__(self, hidden_size=4, vocab_size=8):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([SmallThinkerDecoderLayer(hidden_size)])
        self.norm = nn.Identity()

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=attention_mask)[0]
        return hidden_states


class SmallThinkerForCausalLM(nn.Module):
    def __init__(self, hidden_size=4, vocab_size=8):
        super().__init__()
        self.model = SmallThinkerBackbone(hidden_size=hidden_size, vocab_size=vocab_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden_states = self.model(input_ids, attention_mask=attention_mask)
        return (self.lm_head(hidden_states),)


def _make_smallthinker_like_model():
    model = SmallThinkerForCausalLM()
    model.eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.zero_()
        model.model.embed_tokens.weight[1] = torch.tensor([0.0, 5.0, 0.0, 0.0])
        model.model.embed_tokens.weight[2] = torch.tensor([5.0, 0.0, 0.0, 0.0])

        layer = model.model.layers[0]
        layer.input_proj.weight.copy_(torch.eye(4))
        layer.block_sparse_moe.primary_router.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ]
            )
        )
    return model


def _assert_layerwise_states_match(actual_state, expected_state):
    assert actual_state.keys() == expected_state.keys()

    metrics_to_compare = [
        "total_tokens",
        "expert_frequency",
        "pairwise_expert_frequency",
        "weighted_expert_frequency_sum",
        "ean_sum",
        "weighted_ean_sum",
        "ean_mean",
        "reap",
    ]

    for layer_idx in actual_state:
        for metric in metrics_to_compare:
            actual_value = actual_state[layer_idx][metric]
            expected_value = expected_state[layer_idx][metric]

            if actual_value.is_floating_point():
                assert torch.allclose(
                    actual_value, expected_value, rtol=1e-5, atol=1e-6
                )
            else:
                assert torch.equal(actual_value, expected_value)


def test_layerwise_observer_matches_standard_observer_for_batched_input():
    torch.manual_seed(0)

    model = _make_qwen3_moe_model()
    layerwise_model = copy.deepcopy(model)

    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long),
    }

    hook_config = Qwen3MoEObserverHookConfig(record_pruning_metrics_only=True)

    observer = MoETransformerObserver(
        model,
        hook_config=hook_config,
    )
    with observer.set_attention_mask(batch["attention_mask"]):
        _ = model(**batch)
    standard_state = observer.report_state()
    observer.close_hooks()

    layerwise_observer = LayerwiseMoEObserver(
        layerwise_model,
        hook_config=hook_config,
    )
    layerwise_state = layerwise_observer.record_all_blocks([batch])
    layerwise_observer.close_hooks()

    expected_tokens = batch["attention_mask"].sum()
    assert layerwise_state[0]["total_tokens"] == expected_tokens
    assert standard_state[0]["total_tokens"] == expected_tokens

    assert torch.equal(
        layerwise_state[0]["expert_frequency"], standard_state[0]["expert_frequency"]
    )
    assert torch.equal(
        layerwise_state[0]["pairwise_expert_frequency"],
        standard_state[0]["pairwise_expert_frequency"],
    )
    assert torch.allclose(
        layerwise_state[0]["weighted_expert_frequency_sum"],
        standard_state[0]["weighted_expert_frequency_sum"],
        atol=1e-6,
    )
    assert torch.allclose(
        layerwise_state[0]["ean_sum"],
        standard_state[0]["ean_sum"],
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.allclose(
        layerwise_state[0]["weighted_ean_sum"],
        standard_state[0]["weighted_ean_sum"],
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.allclose(
        layerwise_state[0]["ean_mean"],
        standard_state[0]["ean_mean"],
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.allclose(
        layerwise_state[0]["reap"],
        standard_state[0]["reap"],
        rtol=1e-5,
        atol=1e-6,
    )


def test_layerwise_observer_grouped_batches_match_single_pass():
    torch.manual_seed(0)

    model = _make_qwen3_moe_model(num_hidden_layers=2)
    grouped_model = copy.deepcopy(model)
    hook_config = Qwen3MoEObserverHookConfig(record_pruning_metrics_only=True)

    batches = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long),
            "attention_mask": torch.tensor(
                [[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long
            ),
        },
        {
            "input_ids": torch.tensor([[6, 7, 8, 9], [10, 11, 12, 0]], dtype=torch.long),
            "attention_mask": torch.tensor(
                [[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.long
            ),
        },
        {
            "input_ids": torch.tensor([[13, 14, 0, 0], [15, 16, 17, 18]], dtype=torch.long),
            "attention_mask": torch.tensor(
                [[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.long
            ),
        },
    ]

    single_pass_observer = LayerwiseMoEObserver(
        model,
        hook_config=hook_config,
    )
    single_pass_state = single_pass_observer.record_all_blocks(batches)
    single_pass_observer.close_hooks()

    grouped_observer = LayerwiseMoEObserver(
        grouped_model,
        hook_config=hook_config,
    )
    grouped_state = grouped_observer.record_all_blocks(batches, batch_group_size=1)
    grouped_observer.close_hooks()

    _assert_layerwise_states_match(grouped_state, single_pass_state)


def test_layerwise_observer_forwards_dense_blocks_in_partial_moe_model():
    torch.manual_seed(0)

    model = _make_ernie4_5_partial_moe_model()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long),
    }
    hook_config = Ernie4_5MoEObserverHookConfig(
        module_class_name_to_hook_regex="Ernie4_5_MoeSparseMoeBlock",
        num_experts_attr_name="num_experts",
        top_k_attr_name="top_k",
        record_pruning_metrics_only=True,
    )

    layerwise_observer = LayerwiseMoEObserver(
        model,
        hook_config=hook_config,
    )
    try:
        layerwise_state = layerwise_observer.record_all_blocks([batch])
    finally:
        layerwise_observer.close_hooks()

    expected_tokens = batch["attention_mask"].sum().item()
    assert set(layerwise_state) == {1, 2}
    assert layerwise_state[1]["total_tokens"].item() == expected_tokens
    assert layerwise_state[2]["total_tokens"].item() == expected_tokens


def test_smallthinker_two_input_moe_uses_full_router_logits():
    torch.manual_seed(0)

    model = _make_smallthinker_like_model()
    layerwise_model = copy.deepcopy(model)
    batch = {
        "input_ids": torch.tensor([[1, 2, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 0]], dtype=torch.long),
    }
    expected_expert_frequency = torch.tensor([1, 0, 1])
    hook_config = SmallThinkerMoEObserverHookConfig(record_pruning_metrics_only=True)

    observer = MoETransformerObserver(model, hook_config=hook_config)
    with observer.set_attention_mask(batch["attention_mask"]):
        _ = model(**batch)
    standard_state = observer.report_state()
    observer.close_hooks()

    layerwise_observer = LayerwiseMoEObserver(
        layerwise_model,
        hook_config=hook_config,
    )
    layerwise_state = layerwise_observer.record_all_blocks([batch])
    layerwise_observer.close_hooks()

    assert torch.equal(
        standard_state[0]["expert_frequency"],
        expected_expert_frequency,
    )
    assert torch.equal(
        layerwise_state[0]["expert_frequency"],
        expected_expert_frequency,
    )
