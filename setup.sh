#!/usr/bin/env bash
set -e

echo "=== 1. Creating folder structure ==="
mkdir -p configs src results

echo "=== 2. Creating project files ==="
touch configs/__init__.py \
      src/__init__.py \
      src/cost_model.py \
      src/workloads.py \
      src/env.py \
      src/baselines.py \
      train.py \
      evaluate.py \
      plot_results.py

echo "=== 3. Creating .gitignore ==="
cat << 'GITIGNORE' > .gitignore
venv/
__pycache__/
*.pyc
.DS_Store
results/*.png
results/*.csv
*.zip
GITIGNORE

echo "=== 4. Creating requirements.txt ==="
cat << 'REQ' > requirements.txt
numpy
scipy
pandas
matplotlib
gymnasium
stable-baselines3
sb3-contrib
REQ

echo "=== 5. Writing configs/system_config.py ==="
cat << 'PYEOF' > configs/system_config.py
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
PYEOF

echo "=== 6. Setting up Python virtual environment ==="
python3 -m venv venv
source venv/bin/activate

echo "=== 7. Installing dependencies (CPU PyTorch + RL stack) ==="
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

echo "=== 8. Verifying setup ==="
python -c "import torch, gymnasium, stable_baselines3, sb3_contrib, numpy, scipy, pandas, matplotlib; from configs.system_config import LLMConfig, SystemConfig; m = LLMConfig(); print('ALL OK! | Model:', m.model_name, '| KV/layer/token:', round(m.kv_per_layer_per_token_mb, 5), 'MB')"

echo ""
echo "=== DONE! Run 'source venv/bin/activate' in your terminal before coding ==="
