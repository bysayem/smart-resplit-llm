from dataclasses import dataclass

@dataclass
class LLMConfig:
    """Llama-3.2-3B architecture parameters (FP16)"""
    model_name: str = "Llama-3.2-3B"
    num_layers: int = 28
    hidden_dim: int = 3072
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2  # FP16

    @property
    def activation_size_mb(self) -> float:
        """Intermediate activation size per token (MB)"""
        return (self.hidden_dim * self.dtype_bytes) / (1024 ** 2)

    @property
    def kv_per_layer_per_token_mb(self) -> float:
        """K+V cache size per layer per token (MB)"""
        bytes_per_token = 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes
        return bytes_per_token / (1024 ** 2)


@dataclass
class SystemConfig:
    """Edge-Cloud system & simulation parameters"""
    candidate_splits: tuple = (0, 4, 8, 12, 16, 20, 24, 28)

    edge_layer_decode_ms: float = 1.8
    cloud_layer_decode_ms: float = 0.25
    prefill_factor: float = 0.35

    base_rtt_ms: float = 15.0
    min_bandwidth_mbps: float = 10.0
    max_bandwidth_mbps: float = 200.0

    min_prompt_len: int = 64
    max_prompt_len: int = 512
    mean_gen_len: int = 180
    max_gen_len: int = 512

    decision_interval_tokens: int = 8

    min_survival_prob: float = 0.60
    wasted_switch_penalty: float = 50.0
