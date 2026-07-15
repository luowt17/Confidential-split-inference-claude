"""
Q3: 应用层网络模拟器。
模拟 500km / 10Gbps 公网链路的延迟和带宽约束。

参数:
- 单向延迟: 2.5ms (光纤传播: 500km / 200km/ms)
- RTT: 5ms
- 带宽: 10 Gbps = 1.25 GB/s
"""

import time
import threading
from dataclasses import dataclass, field


@dataclass
class NetworkSimulator:
    """
    应用层网络模拟器（无需 sudo / tc netem）。
    通过 sleep 模拟延迟，通过令牌桶模拟带宽。
    """
    one_way_latency_ms: float = 2.5   # 500km 光纤
    bandwidth_gbps: float = 10.0      # 10 Gbps
    enabled: bool = True

    # 内部统计
    _total_bytes: int = field(default=0, init=False)
    _total_transfers: int = field(default=0, init=False)
    _total_simulated_time: float = field(default=0, init=False)
    _total_actual_time: float = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def bandwidth_bytes_per_sec(self) -> float:
        return self.bandwidth_gbps * 1e9 / 8.0

    def transfer_time_sec(self, num_bytes: int) -> float:
        """计算理论传输耗时（秒）：延迟 + 数据传输。"""
        latency = self.one_way_latency_ms / 1000.0
        data_time = num_bytes / self.bandwidth_bytes_per_sec
        return latency + data_time

    def simulate_one_way(self, num_bytes: int) -> float:
        """模拟单向传输，返回模拟耗时（秒）。"""
        if not self.enabled:
            return 0.0
        wait = self.transfer_time_sec(num_bytes)
        t0 = time.time()
        time.sleep(wait)
        actual = time.time() - t0

        with self._lock:
            self._total_bytes += num_bytes
            self._total_transfers += 1
            self._total_simulated_time += wait
            self._total_actual_time += actual

        return actual

    def simulate_round_trip(self, send_bytes: int, recv_bytes: int) -> float:
        """模拟一次完整的 request-response 往返。"""
        t1 = self.simulate_one_way(send_bytes)
        t2 = self.simulate_one_way(recv_bytes)
        return t1 + t2

    def stats(self) -> dict:
        """获取统计信息。"""
        with self._lock:
            return {
                "total_bytes": self._total_bytes,
                "total_transfers": self._total_transfers,
                "total_simulated_time_ms": self._total_simulated_time * 1000,
                "total_actual_time_ms": self._total_actual_time * 1000,
                "avg_transfer_ms": (self._total_actual_time / max(1, self._total_transfers)) * 1000,
            }

    def reset_stats(self):
        with self._lock:
            self._total_bytes = 0
            self._total_transfers = 0
            self._total_simulated_time = 0
            self._total_actual_time = 0


# 全局默认实例
DEFAULT_SIMULATOR = NetworkSimulator()


def print_sim_params():
    """打印模拟参数。"""
    sim = DEFAULT_SIMULATOR
    print(f"网络模拟参数:")
    print(f"  单向延迟: {sim.one_way_latency_ms}ms (500km 光纤)")
    print(f"  RTT: {sim.one_way_latency_ms * 2}ms")
    print(f"  带宽: {sim.bandwidth_gbps} Gbps = {sim.bandwidth_bytes_per_sec/1e9:.2f} GB/s")
    print(f"  Prefill 4K hidden (29.4MB): {sim.transfer_time_sec(29.4e6)*1000:.1f}ms/方向")
    print(f"  Decode 1 token hidden (7KB): {sim.transfer_time_sec(7168)*1000:.3f}ms/方向")


if __name__ == "__main__":
    print_sim_params()
    print("\n模拟测试:")
    sim = DEFAULT_SIMULATOR
    # 模拟 prefill round-trip
    t = sim.simulate_round_trip(29.4e6, 29.4e6)
    print(f"  Prefill 4K round-trip: {t*1000:.1f}ms")
    # 模拟 decode round-trip
    t = sim.simulate_round_trip(7168, 7168)
    print(f"  Decode 1-token round-trip: {t*1000:.2f}ms")
    print(f"\n统计: {sim.stats()}")
