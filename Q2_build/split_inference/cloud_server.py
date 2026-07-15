"""
Cloud Server: 运行 28 层 transformer decoder blocks。
接收来自 on-prem 的 hidden states，执行 transformer 层，返回输出 hidden states。

API:
  POST /forward  — 单次前向（prefill 或 decode 1 token）
  GET  /health   — 健康检查
  POST /clear_cache — 清除 KV cache

启动:
  CUDA_VISIBLE_DEVICES=1 python cloud_server.py --port 8001 --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import gc
import time
from contextlib import asynccontextmanager
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_utils import run_decoder_layers
from transport import (
    NETWORK_CONFIG,
    TransferStats,
    deserialize_tensor,
    serialize_tensor,
    tensor_nbytes,
)


# ========== 全局状态 ==========
model = None
kv_caches: dict[str, object] = {}  # session_id → DynamicCache
transfer_stats = TransferStats()


# ========== Request/Response 模型 ==========
class ForwardRequest(BaseModel):
    """前向请求。"""
    hidden_states_b64: str  # base64 编码的序列化 tensor
    position_ids_b64: str   # base64 编码的 position_ids
    session_id: str = "default"
    use_cache: bool = True


class ForwardResponse(BaseModel):
    """前向响应。"""
    output_hidden_states_b64: str
    compute_time_ms: float
    transfer_bytes: int


class ClearCacheRequest(BaseModel):
    session_id: str = "default"


# ========== 应用 ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    """加载模型。"""
    global model
    import sys
    print(f"[Cloud] 加载模型: {app.state.model_name}")
    print(f"[Cloud] 设备: {app.state.device}")
    t0 = time.time()

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        app.state.model_name,
        torch_dtype=torch.bfloat16,
        device_map=app.state.device,
        trust_remote_code=True,
    )
    model.eval()
    elapsed = time.time() - t0
    num_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"[Cloud] 模型加载完成: {num_params:.2f}B params, {elapsed:.1f}s")
    print(f"[Cloud] Transformer layers: {model.config.num_hidden_layers}")
    yield
    # Shutdown
    del model
    gc.collect()
    torch.cuda.empty_cache()


app = FastAPI(title="Cloud Server - Transformer Layers", lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": str(app.state.device),
        "model": app.state.model_name,
        "num_layers": model.config.num_hidden_layers if model else 0,
        "active_sessions": len(kv_caches),
    }


@app.post("/forward", response_model=ForwardResponse)
async def forward(req: ForwardRequest):
    """执行 transformer decoder layers 前向。"""
    import base64
    t0 = time.time()

    # 反序列化输入 tensor
    hidden_bytes = base64.b64decode(req.hidden_states_b64)
    pos_bytes = base64.b64decode(req.position_ids_b64)

    hidden_states = deserialize_tensor(hidden_bytes, device=app.state.device)
    position_ids = deserialize_tensor(pos_bytes, device=app.state.device)

    # 应用网络延迟模拟 (接收方)
    NETWORK_CONFIG.simulate_transfer(len(hidden_bytes))

    # 获取或创建 KV cache
    past_kv = kv_caches.get(req.session_id)

    # 执行 transformer layers
    with torch.no_grad():
        output_hidden, updated_kv = run_decoder_layers(
            model=model,
            hidden_states=hidden_states,
            position_ids=position_ids,
            past_key_values=past_kv,
            layer_start=0,
            layer_end=model.config.num_hidden_layers,
            use_cache=req.use_cache,
        )

    # 更新 KV cache
    if req.use_cache:
        kv_caches[req.session_id] = updated_kv

    # 序列化输出
    output_bytes = serialize_tensor(output_hidden)
    output_b64 = base64.b64encode(output_bytes).decode()

    # 应用网络延迟模拟 (发送方)
    NETWORK_CONFIG.simulate_transfer(len(output_bytes))

    compute_time = (time.time() - t0) * 1000
    transfer_stats.record(len(hidden_bytes) + len(output_bytes), compute_time / 1000)

    return ForwardResponse(
        output_hidden_states_b64=output_b64,
        compute_time_ms=compute_time,
        transfer_bytes=len(output_bytes),
    )


@app.post("/clear_cache")
async def clear_cache(req: ClearCacheRequest):
    """清除指定 session 的 KV cache。"""
    if req.session_id in kv_caches:
        del kv_caches[req.session_id]
    return {"status": "cleared", "session_id": req.session_id}


@app.get("/stats")
async def stats():
    """传输统计。"""
    return {
        "total_bytes": transfer_stats.total_bytes,
        "total_transfers": transfer_stats.total_transfers,
        "total_time": transfer_stats.total_time,
        "avg_time_ms": (transfer_stats.total_time / max(1, transfer_stats.total_transfers)) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description="Cloud Server: Transformer Layers")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--network-sim", action="store_true",
                        help="启用网络延迟模拟 (500km/10Gbps)")
    args = parser.parse_args()

    app.state.model_name = args.model
    app.state.device = args.device

    if args.network_sim:
        NETWORK_CONFIG.enabled = True
        print(f"[Cloud] 网络模拟已启用: RTT={NETWORK_CONFIG.one_way_latency_ms*2}ms, "
              f"BW={NETWORK_CONFIG.bandwidth_gbps}Gbps")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
