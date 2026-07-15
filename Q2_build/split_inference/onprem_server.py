"""
On-Prem Server: 运行 embedding + norm + lm_head，驱动自回归生成循环。
对外暴露 OpenAI 兼容 API，对内调用 cloud server 执行 transformer layers。

原始 token（输入和输出）始终留在 on-prem 侧，云端只能看到中间 hidden states。

API:
  POST /v1/completions        — OpenAI 兼容文本补全
  POST /generate              — 简化的生成接口
  GET  /health

启动:
  CUDA_VISIBLE_DEVICES=0 python onprem_server.py --port 8000 \
      --cloud-url http://127.0.0.1:8001 --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import base64
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import httpx
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_utils import compute_embeddings, compute_logits
from transport import NETWORK_CONFIG, serialize_tensor, deserialize_tensor


# ========== 全局状态 ==========
model = None
tokenizer = None
http_client: Optional[httpx.AsyncClient] = None


# ========== Request/Response 模型 ==========
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float          # time to first token
    tpot_ms: float          # time per output token (avg)
    total_time_ms: float


class CompletionRequest(BaseModel):
    """OpenAI 兼容。"""
    model: str = "qwen2.5-7b-split"
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0


# ========== Cloud 调用 ==========
async def call_cloud_forward(
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    session_id: str,
    use_cache: bool = True,
) -> torch.Tensor:
    """调用 cloud server 执行 transformer layers。"""
    hidden_bytes = serialize_tensor(hidden_states)
    pos_bytes = serialize_tensor(position_ids)

    # 网络延迟模拟 (发送)
    NETWORK_CONFIG.simulate_transfer(len(hidden_bytes))

    payload = {
        "hidden_states_b64": base64.b64encode(hidden_bytes).decode(),
        "position_ids_b64": base64.b64encode(pos_bytes).decode(),
        "session_id": session_id,
        "use_cache": use_cache,
    }
    resp = await http_client.post(f"{app.state.cloud_url}/forward", json=payload, timeout=120.0)
    resp.raise_for_status()
    data = resp.json()

    output_bytes = base64.b64decode(data["output_hidden_states_b64"])
    # 网络延迟模拟 (接收)
    NETWORK_CONFIG.simulate_transfer(len(output_bytes))

    output_hidden = deserialize_tensor(output_bytes, device=app.state.device)
    return output_hidden


async def clear_cloud_cache(session_id: str):
    """清除 cloud 侧 KV cache。"""
    try:
        await http_client.post(
            f"{app.state.cloud_url}/clear_cache",
            json={"session_id": session_id},
            timeout=30.0,
        )
    except Exception as e:
        print(f"[On-Prem] 清除 cache 失败: {e}")


def sample_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """从 logits 采样下一个 token。logits: [vocab_size]"""
    if temperature <= 0.0:
        return logits.argmax(dim=-1).item()

    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        mask = cumsum - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs /= sorted_probs.sum()
        next_idx = torch.multinomial(sorted_probs, 1)
        return sorted_idx[next_idx].item()

    return torch.multinomial(probs, 1).item()


# ========== 核心生成循环 ==========
async def generate_tokens(
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> dict:
    """
    拆分推理的自回归生成循环。

    流程 (每步):
      1. on-prem: token_ids → embed_tokens → hidden_states
      2. cloud:   hidden_states → 28 layers → output_hidden (KV cache 在 cloud)
      3. on-prem: output_hidden → norm + lm_head → logits → sample → next_token
    """
    session_id = str(uuid.uuid4())
    device = app.state.device

    # 应用 chat template (transformers 5.x 返回 BatchEncoding dict)
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    input_ids = encoded["input_ids"].to(device)

    prompt_len = input_ids.shape[1]
    eos_token_id = tokenizer.eos_token_id
    generated_ids = []

    t_start = time.time()
    ttft = None

    try:
        # ===== Prefill =====
        with torch.no_grad():
            hidden = compute_embeddings(model, input_ids)  # [1, prompt_len, H]
            position_ids = torch.arange(prompt_len, device=device).unsqueeze(0)

        output_hidden = await call_cloud_forward(
            hidden, position_ids, session_id, use_cache=True
        )

        with torch.no_grad():
            # 只需要最后一个位置的 logits
            logits = compute_logits(model, output_hidden[:, -1:, :])  # [1, 1, V]
            next_token = sample_token(logits[0, 0], temperature, top_p)

        ttft = (time.time() - t_start) * 1000
        generated_ids.append(next_token)

        # ===== Decode loop =====
        cur_pos = prompt_len
        for step in range(max_tokens - 1):
            if next_token == eos_token_id:
                break

            with torch.no_grad():
                cur_input = torch.tensor([[next_token]], device=device)
                hidden = compute_embeddings(model, cur_input)  # [1, 1, H]
                position_ids = torch.tensor([[cur_pos]], device=device)

            output_hidden = await call_cloud_forward(
                hidden, position_ids, session_id, use_cache=True
            )

            with torch.no_grad():
                logits = compute_logits(model, output_hidden)  # [1, 1, V]
                next_token = sample_token(logits[0, 0], temperature, top_p)

            generated_ids.append(next_token)
            cur_pos += 1

    finally:
        # 清理 cloud KV cache
        await clear_cloud_cache(session_id)

    total_time = (time.time() - t_start) * 1000
    # 去除末尾 eos
    if generated_ids and generated_ids[-1] == eos_token_id:
        generated_ids = generated_ids[:-1]

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    num_completion = len(generated_ids)
    tpot = (total_time - ttft) / max(1, num_completion - 1) if num_completion > 1 else 0.0

    return {
        "text": text,
        "prompt_tokens": prompt_len,
        "completion_tokens": num_completion,
        "ttft_ms": ttft or 0.0,
        "tpot_ms": tpot,
        "total_time_ms": total_time,
    }


# ========== 应用 ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer, http_client
    print(f"[On-Prem] 加载模型 (embedding + lm_head): {app.state.model_name}")
    print(f"[On-Prem] 设备: {app.state.device}")
    print(f"[On-Prem] Cloud URL: {app.state.cloud_url}")
    t0 = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(app.state.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        app.state.model_name,
        torch_dtype=torch.bfloat16,
        device_map=app.state.device,
        trust_remote_code=True,
    )
    model.eval()
    http_client = httpx.AsyncClient()
    print(f"[On-Prem] 模型加载完成 ({time.time()-t0:.1f}s)")

    # 等待 cloud 就绪
    for attempt in range(30):
        try:
            r = await http_client.get(f"{app.state.cloud_url}/health", timeout=5.0)
            if r.status_code == 200:
                print(f"[On-Prem] Cloud server 已就绪: {r.json()}")
                break
        except Exception:
            pass
        print(f"[On-Prem] 等待 cloud server... ({attempt+1}/30)")
        import asyncio
        await asyncio.sleep(2)

    yield
    await http_client.aclose()


app = FastAPI(title="On-Prem Server - Embedding + LM Head", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "role": "on-prem", "model": app.state.model_name}


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    result = await generate_tokens(req.prompt, req.max_tokens, req.temperature, req.top_p)
    return GenerateResponse(**result)


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    """OpenAI 兼容接口。"""
    result = await generate_tokens(req.prompt, req.max_tokens, req.temperature, req.top_p)
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "model": req.model,
        "choices": [{
            "text": result["text"],
            "index": 0,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
        },
        "timing": {
            "ttft_ms": result["ttft_ms"],
            "tpot_ms": result["tpot_ms"],
            "total_time_ms": result["total_time_ms"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="On-Prem Server: Embedding + LM Head")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cloud-url", default="http://127.0.0.1:8001")
    parser.add_argument("--network-sim", action="store_true")
    args = parser.parse_args()

    app.state.model_name = args.model
    app.state.device = args.device
    app.state.cloud_url = args.cloud_url

    if args.network_sim:
        NETWORK_CONFIG.enabled = True
        print(f"[On-Prem] 网络模拟已启用")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
