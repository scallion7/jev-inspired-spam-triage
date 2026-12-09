# GPU 2 实验环境

在 /home/mxc/projects/jev-inspired-spam-triage 运行。环境使用 Python 3.11、项目的 requirements-llm.txt 以及 .venv-llm。依赖清单 SHA-256 为 741a7ce416f892c01143fe4ce3c3d036060acc54aa1c0d95f5469318ce356833。当前版本使用 PyTorch 2.9.1 与 CUDA 12.8、Transformers 5.4.0、PEFT 0.19.0。实验参数直接读取 llm.json。GPU UUID 对应 nvidia-smi 的物理卡 2。

在项目根目录执行以下只读检查。预期输出包含一张可见的 RTX 3090、形状 (16, 16) 和 True。

```bash
CUDA_VISIBLE_DEVICES=GPU-3e47ca47-4da9-3c19-9459-f699b6f9fa7e CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv-llm/bin/python -c 'import torch, transformers, peft, accelerate; from risk_funnel.llm.model import cuda_device; torch.manual_seed(42); x=torch.randn(16,16,device=cuda_device(),dtype=torch.bfloat16); y=x@x; print("WITNESS",torch.cuda.device_count(),torch.cuda.get_device_name(0),tuple(y.shape),torch.isfinite(y).all().item())'
```

模型使用用户的 Hugging Face 缓存。训练、验证和留出集由本次 data/manifest.json 记录。公开标签基线拟合于短信训练集，复核票独立留作双模型治理输入。

2026-12-08 环境验证通过。独立执行以上命令得到 WITNESS 1 NVIDIA GeForce RTX 3090 (16, 16) True。训练使用 Transformers 自带的 PyTorch 线性注意力实现。实测梯度和训练进度分别见 preflight-9b/preflight.json 与 experiment.log。
