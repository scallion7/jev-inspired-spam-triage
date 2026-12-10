# JEV 风格的大模型风险决策引擎｜Qwen3.5 教师监督、联合判别与预算推理

把消息内容、发送者关系和五项候选规范交给 Qwen3.5-9B。冻结语言主干，用 LoRA 和共享决策头在一次前向中判断消息是否为垃圾，并从放行、复核和隔离中选择处置动作。离线标签治理使用 Qwen3.5-27B 教师和 SmolLM3-3B 复核器。项目借鉴 QQ 音乐的 JEV 实践，任务、判定规范和训练实现均针对公开短信与留言重新设计。[原文与实现对照](docs/jev-comparison.md)

**在 716 条留出留言上，加入 256 条标注留言训练后，Qwen3.5-9B 的风险与处置两项全对率从 69.55% 升至 91.20%。** 留言漏报从 215 条降至 61 条，误报均为 1 条。在 1,032 条留出短信上，两项全对率从 99.22% 降至 98.74%。上述结果使用公开标签。27B 教师与 3B 复核器已对全部 3,587 条训练和反馈短信完成双顺序投票。严格共识采纳 1,296 条，其中 36 条与原标签不同。治理版 9B 的短信与留言两题全对率分别为 93.80% 和 94.41%，加入独立反馈池的 2 条错例回训后分别为 96.90% 和 91.62%。[实验报告与错例](reports/reviewer-audit/REPORT.md) · [逐条预测与评测数据](runs/gpu2) · [训练权重与恢复说明](https://github.com/scallion7/jev-inspired-spam-triage/releases/tag/qwen-public-label-controls)

| 环节 | 实现与产物 |
|---|---|
| 数据与标签治理 | 模板去重、短信四分区、跨视频留出。两位评审模型各交换候选顺序打分，输出逐条投票、共识标签与可签署的分歧队列。 |
| 决策训练 | 9B 主干覆盖全注意力和线性注意力的 LoRA 投影。读取五个候选位置的隐状态，用共享标量头打分、逐题归一化。风险题支持教师软监督。 |
| 反馈与评测 | 优先回流风险误判，区分仅错处置的记录。从相同基座重训，在同一留出集报告新增正确、新增错误、联合准确率变化及按模板组抽样的区间。 |
| 预算与量化 | 词模型初筛，按窗口上限把不确定消息送入 9B。比较各档实际调用量、识别质量、推理显存和墙钟耗时。回训 9B 的 BF16 与 INT4 已在 GPU 2 完成七档配对。全量复判时 PyTorch 推理峰值显存从 15.08 GiB 降至 5.64 GiB，处理全部 1,032 条短信的耗时从 79.72 秒增至 188.12 秒。[质量与成本对照](reports/reviewer-audit/REPORT.md#回训后-9b-的量化与路由成本) |

在 Linux GPU 服务器装好环境后，从仓库根目录运行以下命令。脚本依次执行真实教师打分、训练、回训、评测和成本实验。分阶段命令、单次反向传播预检和 FP8 配置见服务器指南。[服务器指南](docs/llm-server.md) · [实验配置](llm.json)

```bash
source .venv-llm/bin/activate
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" \
    TEACHER_LAYER_GROUP_ROWS=32 STRICT_CONSENSUS=1 ADAPT_COMMENTS=1 \
    bash scripts/run-llm.sh runs/qwen9b
```

## BERT 基线的跨域错例与修订

原四层 BERT 在 1,679 条留言中有 34 条判对了风险，却选错了处置。保持每条留言的风险分数不变，改由代码执行业务规则，两题全对率便从 54.62% 升至 56.64%。大模型评测也保留了这个对照，可以判断错误来自内容识别还是处置策略。[双题评测与量化实验](reports/decision/REPORT.md) · [本机 HTTP 压测](reports/decision/http-benchmark.md)

跨域复盘发现，原模型漏掉了 693 条垃圾留言，许多是短信训练集中少见的频道自荐，而 57 条回训短信里有 50 条只错处置。新版让四层 LoRA 专门学习文本风险，加入来自两个视频的 256 条标注留言，并用第三个视频的 302 条留言参与置信度校准。训练、校准与测试之间隔离了作者标识和相似模板。在另外两个视频的 **716 条留出留言**上，两题全对率从原四层的 **54.61% 升至 88.55%**，同数据适配的词模型为 86.45%。在短信测试集上，新版为 97.29%，原四层为 97.48%。[高置信错例与复现命令](docs/risk-revision.md) · [配对评测与置信区间](reports/risk-revision/REPORT.md)

## BERT 基线的复判预算与 CPU 推理成本

两级推理实验用 TF-IDF 逻辑回归初筛，在每批短信中优先将最接近判定阈值的样本交给 BERT-Tiny。预设 **10% 复判预算**后，BERT 处理了 **1,032 条测试短信中的 103 条**。最终误报 1 条、漏报 8 条，垃圾短信精确率 99.22%，召回率 94.12%。

| 测试策略 | BERT 处理条数 | 垃圾短信 F1 | CPU 批推理耗时 / 千条 |
|---|---:|---:|---:|
| 全量轻模型 | 0 | 95.52% | 7.68 ms |
| 5% 预算 | 51 | 96.60% | 25.78 ms |
| **10% 预算（主实验）** | **103** | **96.60%** | **39.16 ms** |
| 全量 BERT | 1,032 | 94.51% | 242.39 ms |

5% 和 10% 在这批测试短信上得到相同 F1。将预算加到 20% 后，误报从 1 条升至 8 条。下图覆盖全部六档预算及全量 BERT 对照。计时取本机预热后五轮完整测试集推理的中位数。[完整报告](reports/reference/REPORT.md) · [实验数字与原始计时](reports/reference/metrics.json)

![测试集上各复判预算的垃圾短信 F1 与每千条推理耗时](reports/reference/cost-quality.svg)

## CPU 基线的数据、反馈和评测流程

```mermaid
flowchart LR
    A["UCI 标注短信"] --> B["规范化、去重、相似模板归组"]
    B --> T["训练集"]
    B --> F["反馈池"]
    B --> V["验证集"]
    B --> H["独立测试集"]
    T --> L["TF-IDF 初版"]
    T --> E["微调 BERT-Tiny"]
    L --> Q["选出不确定样本"]
    F --> Q
    Q --> R["复核与回训，等量随机对照"]
    R --> P["验证集选择轻模型及两级阈值"]
    E --> P
    V --> P
    P --> X["冻结策略，执行各档预算"]
    H --> X
    X --> D["误报、漏报、复判条数与 CPU 耗时"]
```

- **清洗与切分。** 5,574 行原始记录中，440 行规范化后重复，另有 2 行只含标点表情，在清洗时剔除。相同词序列及词三元组 Jaccard 相似度达到 0.80 的长模板归入同一连通组。按组分层切为 3,079 条训练、508 条反馈、513 条验证、1,032 条测试。分组约束覆盖规则识别到的模板。
- **训练与反馈。** 使用训练集拟合词级 TF-IDF 和逻辑回归，并对两层 BERT 编码器及分类头做四轮监督微调。初版在反馈池选出最靠近 0.50 的 96 条，从已有标签回放复核。对应 2 个误报、6 个漏报，等量随机抽样找到 1 个漏报。两组分别将复核样本并入训练集，给已发现的错例两倍样本权重。固定 0.50 阈值的独立测试 F1 均为 95.91%。[错例分析与回训结果](docs/badcases.md)
- **策略与评测。** 反馈版在固定阈值的验证 F1 严格超过初版时才启用。随后在验证集上分别选择轻模型与 BERT 的工作阈值，参考实验为 0.725 和 0.500。每 100 条短信按轻模型得分距其阈值的距离排序，交给 BERT 的条数为 `floor(窗口条数 × 预算)`。余下样本沿用轻模型输出。主预算 10% 写在实验配置中。
- **效果与成本。** 用同一测试集对账混淆矩阵、重叠切片、成对模板 bootstrap 区间以及逐级流量。计时包含向量化、分词、路由和模型前向。报告另提供可调整的单机小时单价，折算每万条计算费用。适用范围是历史英文短信的离线 CPU 批处理。

## 在本地复现 CPU 基线

在仓库根目录使用 Python 3.11。首次运行会下载 UCI 数据和固定版本的 BERT 权重，并逐文件校验 SHA-256。缓存齐全后，训练、评测与推理都可离线运行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m risk_funnel fetch
python -m risk_funnel run --out runs/demo
python -m risk_funnel verify --run runs/demo
```

Linux 纯 CPU 环境可先执行 `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0`。省略 `--out` 会自动按时间新建运行目录。`run` 也会补齐缺失的公开输入。

训练结束后打开 `runs/demo/report/REPORT.md`。同一目录下保存了结构化指标与成本曲线。其上一级目录保存逐条切分、复核结果、验证分数、测试预测、测试错例，以及用于推理的两级模型。`verify` 会重新核对切分指纹、复核范围、各策略的混淆矩阵和复判条数。本机两次从预训练权重开始重跑，切分、复核流水、验证分数和逐条测试输出一致。

**用自己的复核结果回训**

```bash
python -m risk_funnel review --out runs/manual-review.csv
# 在 CSV 的 review_label 列填 ham 或 spam，可留空跳过
python -m risk_funnel run --reviews runs/manual-review.csv --out runs/manual
```

默认实验使用 UCI 已有标签回放。导入 CSV 时，仅消费已填写的队列 ID，随机对照也使用相同数量的样本。公开的效果数字来自默认回放。

**使用保存的模型**

```bash
python -m risk_funnel predict --run runs/demo --text 'Are we still meeting at six?'
python -m risk_funnel predict --run runs/demo --input messages.txt
```

批量输入为 UTF-8 文本，每行一条短信。输出 JSON Lines 包含标签、处理阶段、该模型的垃圾短信得分和判定阈值。最后一个窗口按实际大小计算预算，例如单条输入在 10% 硬上限下由轻模型处理。`--policy expert_only` 可单独检验 BERT。

**测试**

```bash
python -m unittest discover -s tests -v
```

测试覆盖模板隔离、盲选复核、反馈标签导入、预算边界和保存模型后的预测一致性。GitHub Actions 配置在推送及 PR 时运行离线测试，手动触发可重跑公开语料实验并导出汇总报告。

## 来源与展示材料

- Almeida 与 Hidalgo 的 SMS Spam Collection 提供英文 `ham/spam` 标注，UCI 标注许可为 CC BY 4.0。本项目进行了文本规范化、去重及重新切分。[UCI 数据集](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection) · [数据 DOI](https://doi.org/10.24432/C5CC84)
- Google BERT-Tiny 使用 2 层、128 维、2 注意力头的英文预训练模型。基础权重许可为 Apache 2.0，下载版本固定至 `30b0a37`。[模型与许可](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f)
- 版本管理包含代码、配置、测试和汇总证据。语料、逐条短信、模型权重、虚拟环境和运行缓存保存在本地忽略目录。[实验配置](experiment.json) · [可直接使用的简历描述](docs/resume.md)

### 治理消融的独立短信复测

已完成种子 42、43、44 的固定分区对照。在 513 条短信验证集选定 2% 的 9B 推理预算后，项目短信与独立 ExAIS 接收短信的两题全对率分别为 96.12% 和 59.06%。[消融与复测结果](reports/reviewer-audit/REPORT.md) · [治理模型权重与恢复包](https://github.com/scallion7/jev-inspired-spam-triage/releases/tag/qwen-governance-ablation)
