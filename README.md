# SMS Risk Funnel · 短信风险识别

哪些短信值得交给第二个模型？这个项目用 TF-IDF + 逻辑回归做初筛，在每批短信内把最接近判定阈值的样本交给本地微调的 BERT-Tiny。可以从公开英文短信开始训练，回放一次错例反馈，比较不同复判预算的效果和 CPU 耗时。

另一组实验参考腾讯云开发者的 QQ 音乐 JEV 实践，在一次前向中同时判断风险与处置，贯通标签治理、LoRA 后训练、跨域评测和 CPU 量化服务。四层模型在短信与独立留言上的两题全对率为 97.48% 和 54.62%。已知处置规则时，直接组合词级分类器和规则在短信上取得 98.93%。[原文与项目逐项对照](docs/jev-comparison.md) · [双题评测](reports/decision/REPORT.md) · [HTTP 压测](reports/decision/http-benchmark.md)

后续复盘发现，原四层漏掉了 693 条垃圾留言，原有 57 条回训短信里有 50 条只错处置。新版用 LoRA 专门学习文本风险，再执行处置规则。从两个来源视频加入 256 条训练留言后，在另外两个视频的 716 条留言上，两题全对率由原四层的 54.61% 升至 88.55%，同数据适配的词模型为 86.45%。新版在短信上的全对率为 97.29%。[高置信错例与复现命令](docs/risk-revision.md) · [同集对照与置信区间](reports/risk-revision/REPORT.md)

在 **1,032 条独立测试短信**上，预设的 **10% 复判预算**让 BERT 处理了 **103 条**。最终误报 1 条、漏报 8 条，垃圾短信精确率 99.22%，召回率 94.12%。

| 测试策略 | BERT 处理条数 | 垃圾短信 F1 | CPU 批推理耗时 / 千条 |
|---|---:|---:|---:|
| 全量轻模型 | 0 | 95.52% | 7.68 ms |
| 5% 预算 | 51 | 96.60% | 25.78 ms |
| **10% 预算（主实验）** | **103** | **96.60%** | **39.16 ms** |
| 全量 BERT | 1,032 | 94.51% | 242.39 ms |

5% 和 10% 在这批测试短信上得到相同 F1。将预算加到 20% 后，误报从 1 条升至 8 条。下图覆盖全部六档预算及全量 BERT 对照。计时取本机预热后五轮完整测试集推理的中位数。[完整报告](reports/reference/REPORT.md) · [实验数字与原始计时](reports/reference/metrics.json)

![测试集上各复判预算的垃圾短信 F1 与每千条推理耗时](reports/reference/cost-quality.svg)

## 从语料到反馈和评测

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

## 在本地复现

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
