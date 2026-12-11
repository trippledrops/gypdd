#!/usr/bin/bash

mkdir -p /workspace/{hf_cache,models,work}
cat << 'EOF' >> ~/.bashrc
export HF_HOME=/workspace/hf_cache
export HF_DATASETS_CACHE=/workspace/hf_cache/datasets
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=4
EOF
source ~/.bashrc


# 1. 验证 PyTorch 原生支持 sm_120
python3 -c "import torch; print(torch.__version__, torch.cuda.get_arch_list()); print(torch.randn(2, device='cuda'))"


# 2. 拉取最新版 LLaMA-Factory 并安装依赖
cd /workspace/work
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
pip install -U "transformers>=5.2.0" "peft>=0.13" "accelerate>=1.0" "bitsandbytes>=0.45" datasets av decord
pip install "transformers>=4.55.0,<=5.17.0,!=4.57.0,!=5.6.0"

# 3. 加速 Qwen 3.5 的 75% Gated DeltaNet 线性注意力层（必装）
pip install -U flash-linear-attention
git clone https://github.com/Dao-AILab/causal-conv1d.git /tmp/causal-conv1d
pip install /tmp/causal-conv1d --no-build-isolation

# 4. 校验安装
llamafactory-cli version

pip install jieba
pip install nltk
pip install rouge_chinese
pip install -U bitsandbytes

# Qwen 3.5 有 75% 的层是 Gated DeltaNet，没装 flash-linear-attention 和 causal-conv1d 时，每一层都在跑极慢的 PyTorch reference 循环，所以 5090 吞吐被压到了只有 ~1,140 tok/s。 修复（务必用同一个 python3 装进 /usr/local/lib/python3.12）：
bash
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=4


# 1. 装 flash-linear-attention（解决 chunk_gated_delta_rule 警告）
python3 -m pip install -U flash-linear-attention
# 如果 PyPI 版本太旧仍报警告，改从源码装最新版：
# python3 -m pip install -U git+https://github.com/fla-org/flash-linear-attention --no-build-isolation


# 2. 装 causal-conv1d（解决 causal_conv1d_fn 警告）
python3 -m pip install -U git+https://github.com/Dao-AILab/causal-conv1d --no-build-isolation

