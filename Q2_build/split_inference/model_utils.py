"""
模型拆分工具：手动执行 Qwen2 模型的各个部分。

适配 transformers 5.x 的 API：
- decoder_layer 需要预计算的 position_embeddings (rotary cos/sin)
- 使用 create_causal_mask 构造注意力掩码
- decoder_layer.forward 返回 hidden_states (不是 tuple)
- KV cache 使用 DynamicCache

拆分方式：
- on-prem: embed_tokens + norm + lm_head
- cloud:   layers[split_start:split_end] (transformer decoder blocks)
"""

from typing import Optional

import torch
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask


def compute_embeddings(model, input_ids: torch.Tensor) -> torch.Tensor:
    """On-prem: token ids → embedding hidden states.

    Args:
        model: Qwen2ForCausalLM
        input_ids: [batch, seq_len]
    Returns:
        hidden_states: [batch, seq_len, hidden_size]
    """
    return model.model.embed_tokens(input_ids)


def run_decoder_layers(
    model,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    past_key_values: Optional[DynamicCache] = None,
    layer_start: int = 0,
    layer_end: Optional[int] = None,
    use_cache: bool = True,
) -> tuple[torch.Tensor, DynamicCache]:
    """Cloud: 执行 transformer decoder layers。

    Args:
        model: Qwen2ForCausalLM
        hidden_states: [batch, seq_len, hidden_size] - 来自 on-prem 的 embedding
        position_ids: [batch, seq_len]
        past_key_values: KV cache (维护在 cloud 侧)
        layer_start / layer_end: 执行的层范围
        use_cache: 是否使用 KV cache
    Returns:
        (output_hidden_states, updated_past_key_values)
    """
    config = model.config
    if layer_end is None:
        layer_end = config.num_hidden_layers

    if use_cache and past_key_values is None:
        past_key_values = DynamicCache(config=config)

    # 构造 causal mask (适配 transformers 5.x)
    mask_kwargs = {
        "config": config,
        "inputs_embeds": hidden_states,
        "attention_mask": None,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    causal_mask = create_causal_mask(**mask_kwargs)

    # 预计算 rotary position embeddings
    position_embeddings = model.model.rotary_emb(hidden_states, position_ids)

    # 逐层执行
    for i in range(layer_start, layer_end):
        decoder_layer = model.model.layers[i]
        hidden_states = decoder_layer(
            hidden_states,
            attention_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    return hidden_states, past_key_values


def compute_logits(model, hidden_states: torch.Tensor) -> torch.Tensor:
    """On-prem: 最终 hidden states → logits (norm + lm_head)。

    Args:
        model: Qwen2ForCausalLM
        hidden_states: [batch, seq_len, hidden_size] - 来自 cloud
    Returns:
        logits: [batch, seq_len, vocab_size]
    """
    hidden_states = model.model.norm(hidden_states)
    logits = model.lm_head(hidden_states)
    return logits


def get_hidden_states_at_layer(
    model,
    input_ids: torch.Tensor,
    layer_idx: int = 0,
) -> torch.Tensor:
    """获取过 layer_idx 层 transformer 后的 hidden states (供 Q1 攻击测试)。

    layer_idx=0: 仅 embedding 输出
    layer_idx=N: 过 N 层 transformer 后
    """
    with torch.no_grad():
        hidden_states = compute_embeddings(model, input_ids)
        if layer_idx == 0:
            return hidden_states

        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        hidden_states, _ = run_decoder_layers(
            model, hidden_states, position_ids,
            layer_start=0, layer_end=layer_idx, use_cache=False,
        )
        return hidden_states
