#!/bin/bash
# 1. 系统依赖（ffmpeg 给 torchcodec 解码视频用，tmux 防断线）
apt-get update && apt-get install -y ffmpeg git tmux ninja-build

# 2. 装 uv（比 pip 快 10 倍，且依赖解析严密）
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

# 3. 建隔离虚拟环境（强制 Python 3.12，放 /opt 或 /workspace 下）
uv venv /opt/swift-env --python 3.12 --seed
source /opt/swift-env/bin/activate


# VLLM

# 让 vllm 拉取它严格匹配的 torch (2.14.0 + cu130)
uv pip install "vllm==0.33.0" --torch-backend=cu130

# 把当前精确的 torch 版本写入约束文件，防止后面任何包偷偷升/降级 torch！
python -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > /tmp/torch-constraint.txt
cat /tmp/torch-constraint.txt


# Step 3：装 ms-swift、精确区间 transformers 与训练生态包

uv pip install -c /tmp/torch-constraint.txt \
  "ms-swift==4.6.2" \
  "transformers>=5.17,<5.21" \
  "qwen-vl-utils>=0.0.14" \
  peft \
  liger-kernel \
  deepspeed \
  einops \
  packaging \
  ninja


# 1. Triton 线性注意力核（Qwen3.5 Gated DeltaNet 必装）
uv pip install -c /tmp/torch-constraint.txt "flash-linear-attention>=0.4.2"

# 2. 从 Astral CUDA 13.0 预编译索引直接装 causal-conv1d 和 flash-attn（秒装！）
uv pip install -c /tmp/torch-constraint.txt \
  --index https://wheels.astral.sh/simple/cu130/ \
  causal-conv1d \
  flash-attn


# Step 5：配置防死锁视频解码器（torchcodec 替代 decord）

# 1. 彻底清除容易死锁的 decord
uv pip uninstall decord || true

# 2. 安装兼容 PyTorch 2.11+ / 2.14 的 torchcodec
uv pip install -c /tmp/torch-constraint.txt "torchcodec>=0.11"

# 3. 写入环境变量（强制 qwen-vl-utils 走 torchcodec）
echo 'source /opt/swift-env/bin/activate' >> ~/.bashrc
echo 'export FORCE_QWENVL_VIDEO_READER=torchcodec' >> ~/.bashrc
echo 'export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' >> ~/.bashrc
source ~/.bashrc


# Step 6：30 秒一键冒烟自检（跑完这一段全绿再开始下载数据/训练！）
python - << 'EOF'
import os, torch, transformers, vllm, swift, peft, deepspeed
import fla, causal_conv1d, flash_attn, torchcodec
from transformers import AutoConfig

print("=== 核心版本 ===")
print("Python / Torch :", torch.__version__, "| CUDA:", torch.version.cuda, "| GPU可用:", torch.cuda.is_available())
print("vLLM           :", vllm.__version__)
print("ms-swift       :", swift.__version__)
print("transformers   :", transformers.__version__)
print("torchcodec     :", torchcodec.__version__)
print("VIDEO_READER   :", os.environ.get("FORCE_QWENVL_VIDEO_READER"))

# 确认 decord 未安装
try:
    import decord
    print("⚠️ 警告: decord 仍在环境中，建议卸载！")
except ImportError:
    print("OK: decord 已移除")

# 检查 Qwen3.5-4B 模型架构能否正常被 transformers 解析
cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B")
print("OK: Qwen3.5-4B Config 加载成功 ->", cfg.model_type)
EOF

