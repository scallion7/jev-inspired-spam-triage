# 基于 Qwen3.5 的异常消息决策流水线

Qwen3.5-9B 在一次前向计算中判断消息是否为垃圾，并从放行、复核和隔离中选择处置动作。模型读取消息正文、发送者关系和五个候选项的判定规范，为两道题分别输出概率。实验使用公开英文短信和 YouTube 留言，发送者关系由程序模拟，处置参考答案由风险标签与固定规则推导。

## 从标签治理到错例回训

```mermaid
flowchart TD
    A["短信与留言清洗、去重、按模板或视频切分"] --> B["训练与反馈短信：27B 教师打分，3B 异构复核"]
    B --> C["用训练区共识标签及支持集留言微调 Qwen3.5-9B"]
    B --> F["独立反馈池：保留共识标签"]
    C --> D["在留出短信与留言上评测首轮模型"]
    C --> E["用首轮模型预测反馈池，筛出错例"]
    F --> E
    E --> G["将合格错例加入训练，从同一 9B 基座回训"]
    G --> H["在相同留出集复测，逐条比较两轮预测"]
    D --> H
    C --> V["按短信验证集与留言校准集的错误率选择模型"]
    G --> V
    V --> I["以 BF16 与 INT4 测量入选模型的七档复判预算"]
```

- **标签治理。** Qwen3.5-27B 教师与 SmolLM3-3B 复核器对 3,587 条训练和反馈短信各交换一次候选顺序。严格规则要求两者的判断一致、换序稳定且达到置信度门槛，最终采纳 1,296 条，其中 36 条与原标签不同。[治理结果](runs/gpu2/labels-strict/manifest.json)
- **训练与评测。** 冻结 9B 语言主干，训练 LoRA 适配器和共享决策头。按验证集选训练轮次，在留出集计算逐题准确率、两题全对率、置信度校准误差和换序翻转率。另有 2B、4B 的公开标签对照，以及 9B 标签治理消融的三种子复验。[训练与评测记录](reports/reviewer-audit/REPORT.md) · [逐条预测](runs/gpu2)

## 9B 的识别效果

![四种 9B 训练方案在留出短信和留言上的两题全对率。加入留言训练后，留言从 69.55% 升至 91.20%。](reports/reviewer-audit/joint-accuracy.svg)

每个点是同一批留出短信（1,032 条）或留言（716 条）上风险与处置均答对的比例。四组均为 9B、BF16、训练种子 42。上两组比较加入 256 条标注留言的效果，下两组比较加入 2 条反馈错例前后的变化。

加入目标域留言后，留出留言的漏报从 215 条降到 61 条，误报保持 1 条。错例回训的收益因来源而异，短信两题全对率提高 3.10 个百分点，留言下降 2.79 个百分点。另一次治理消融实验用验证集选定 2% 的调用预算，同一候选在项目短信上的两题全对率为 96.12%，在独立 ExAIS 接收短信上为 59.06%。[错例与配对评测](reports/reviewer-audit/REPORT.md) · [独立短信预算实验](runs/gpu2/governed-9b-adapted-consensus-hard-budget/budget.json)

## 单卡量化与推理成本

![验证集选中的首轮 9B 在七档调用预算下的两题全对率和处理耗时，分别绘出 BF16 与 INT4 的实测结果。](reports/reviewer-audit/routing-budget.svg)

短信误报率与留言漏报率的等权均值，首轮为 **11.14%**，反馈回训后为 **14.99%**，因此选用首轮 9B。在留出集上，这个模型的短信两题全对率为 **93.80%**，留言为 **94.41%**。[选型记录](runs/gpu2/round-selection/selection.json) · [逐项评测](reports/reviewer-audit/REPORT.md)

横轴列出七档 9B 调用预算，0% 表示全部由词模型处理。两种精度均在同一张 RTX 3090 上处理同一批 1,032 条短信。左图是两题全对率，右图是三次整批耗时的中位数，对数刻度上的误差线覆盖三次实测的最小值与最大值。[绘图脚本](scripts/plot_readme.py)

BF16 在 2% 预算下只把 20 条短信送入 9B，用时 **2.79 秒**，两题全对率为 **96.22%**。全量调用时，BF16 与 INT4 的两题全对率分别为 **93.80%** 和 **95.83%**，耗时分别为 **81.23 秒**和 **185.74 秒**。INT4 将预热后的推理峰值显存从 **15.08 GiB** 降至 **5.64 GiB**。启动时的权重转换另需显存。[七档预算配对结果](runs/gpu2/governed-9b-adapted-int4-delta-funnel/comparison.json) · [量化实现与设备要求](docs/llm-server.md)

## 复现大模型实验

在 Linux 下按服务器指南安装 Python 3.11、CUDA 版 PyTorch 和项目依赖。以下命令从仓库根目录运行，在本机绑定物理 GPU 2，使用主机内存分组加载 27B 教师。脚本完成数据清洗、双模型打分、9B 训练和错例回训，通过验证集选定模型，再做留出评测和成本实验。[环境与分阶段命令](docs/llm-server.md) · [实验配置](llm.json)

```bash
source .venv-llm/bin/activate
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" \
    TEACHER_LAYER_GROUP_ROWS=32 STRICT_CONSENSUS=1 ADAPT_COMMENTS=1 \
    bash scripts/run-llm.sh runs/qwen9b
```

GitHub Releases 提供已训练的适配器、决策头及恢复所需文件，加载时使用清单指定的 Qwen 基座版本。[公开标签模型](https://github.com/scallion7/jev-inspired-spam-triage/releases/tag/qwen-public-label-controls) · [治理消融与三种子复验模型](https://github.com/scallion7/jev-inspired-spam-triage/releases/tag/qwen-governance-ablation)

数据来源包括 Almeida 与 Hidalgo 的 SMS Spam Collection，以及 UCI YouTube Spam Collection。项目对公开语料做了规范化、去重与重新切分。[UCI 短信与许可](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection) · [UCI 留言与许可](https://archive.ics.uci.edu/dataset/380/youtube%2Bspam%2Bcollection)

## CPU 基线

TF-IDF 逻辑回归用于低成本初筛，BERT-Tiny 提供轻量复判对照。独立的 CPU 基线在 10% 预算下将 1,032 条短信中的 103 条送入 BERT，垃圾短信 F1 为 96.60%。[CPU 基线实现](docs/decision-baselines.md) · [CPU 成本与质量报告](reports/reference/REPORT.md) · [BERT 错例与跨域对照](docs/risk-revision.md) · [本地 HTTP 压测](reports/decision/http-benchmark.md)

<details>
<summary>复现 CPU 基线</summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python -m risk_funnel run --out runs/demo
```

</details>
