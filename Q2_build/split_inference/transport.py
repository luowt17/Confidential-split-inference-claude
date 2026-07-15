"""
Hidden State 传输层：负责在 on-prem 和 cloud 之间序列化/传输张量。

支持：
- bf16/fp16/int8 张量的高效序列化 (msgpack + raw bytes)
- 可选的网络延迟/带宽模拟 (供 Q3 使用)
- 传输量统计
"""

import io
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


@dataclass
class TransferStats:
    """传输统计信息。"""
    total_bytes: int = 0
    total_transfers: int = 0
    total_time: float = 0.0

    def record(self, num_bytes: int, elapsed: float):
        self.total_bytes += num_bytes
        self.total_transfers += 1
        self.total_time += elapsed


@dataclass
class NetworkConfig:
    """
    网络模拟配置 (应用层)。
    默认 disabled；Q3 中启用以模拟 500km/10Gbps 链路。
    """
    enabled: bool = False
    one_way_latency_ms: float = 2.5     # 500km 光纤 ≈ 2.5ms 单向
    bandwidth_gbps: float = 10.0        # 10 Gbps

    def simulate_transfer(self, num_bytes: int):
        """模拟一次单向传输的耗时 (延迟 + 传输时间)。"""
        if not self.enabled:
            return
        latency = self.one_way_latency_ms / 1000.0
        bandwidth_bytes_per_sec = self.bandwidth_gbps * 1e9 / 8.0
        transfer_time = num_bytes / bandwidth_bytes_per_sec
        time.sleep(latency + transfer_time)


# 全局网络配置 (可被 Q3 修改)
NETWORK_CONFIG = NetworkConfig()


def serialize_tensor(tensor: torch.Tensor) -> bytes:
    """
    将张量序列化为 bytes。
    保留 dtype 和 shape 信息，使用 numpy 的高效二进制格式。
    """
    # 转到 CPU，保持原 dtype
    t = tensor.detach().cpu().contiguous()
    buffer = io.BytesIO()
    # 用 torch.save 保留 dtype (支持 bf16)
    torch.save(t, buffer)
    return buffer.getvalue()


def deserialize_tensor(data: bytes, device: str = "cpu") -> torch.Tensor:
    """从 bytes 反序列化张量。"""
    buffer = io.BytesIO(data)
    tensor = torch.load(buffer, map_location=device, weights_only=True)
    return tensor


def quantize_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对称 int8 量化 (供 Q3 压缩优化使用)。
    Returns: (int8_tensor, scale)
    """
    # per-tensor 量化
    amax = tensor.abs().amax()
    scale = amax / 127.0
    quantized = (tensor / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def dequantize_int8(quantized: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """int8 反量化。"""
    return quantized.to(torch.float32) * scale


def tensor_nbytes(tensor: torch.Tensor) -> int:
    """计算张量占用字节数。"""
    return tensor.numel() * tensor.element_size()
