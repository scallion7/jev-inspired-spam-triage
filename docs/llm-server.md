# 在 GPU 服务器运行 Qwen 异常消息决策实验

默认教师为 Qwen3.5-27B，复核器为 SmolLM3-3B，决策学生为 Qwen3.5-9B。短信正文使用英文，发送者关系按样本 ID 模拟，处置金标由公开风险标签和版本化规则推导。大模型的指标由服务器运行生成。[配置](../llm.json) · [Qwen 教师](https://huggingface.co/Qwen/Qwen3.5-27B) · [Qwen 学生](https://huggingface.co/Qwen/Qwen3.5-9B) · [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)

## 环境

公开标签对照的分区、投票、预测、训练清单和汇总指标位于 `runs/gpu2/`。要在新检出的仓库中加载已训练的 2B、4B、9B 或留言适配 9B，可在仓库根目录执行以下命令。附件恢复四组 LoRA、决策头、分词器、词模型和训练样本 ID 到各自清单声明的位置。推理时另需各清单固定版本的 Qwen 基座。[实验报告](../reports/reviewer-audit/REPORT.md) · [GitHub Release](https://github.com/scallion7/jev-inspired-spam-triage/releases/tag/qwen-public-label-controls)

```bash
set -o pipefail
gh release download qwen-public-label-controls --pattern qwen-student-checkpoints.tar.gz --output - | tar -xz
```

在仓库根目录使用 Linux、Python 3.11 和支持原生 BF16 的 NVIDIA GPU。下面以 CUDA 12.8 对应的 PyTorch wheel 为例。CUDA 构建应匹配服务器驱动。[PyTorch 安装矩阵](https://pytorch.org/get-started/previous-versions/)

```bash
python3.11 -m venv .venv-llm
source .venv-llm/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-llm.txt
python -m risk_funnel.llm --help
```

每个教师、复核或训练阶段在独立进程内加载权重。按 27B 参数和每参数 2 字节粗算，单教师的 BF16 权重约 54 GB，实际还需要激活、临时张量和运行时空间。教师和复核器可以通过 `--shard` 使用多张可见 GPU。学生训练在单卡上使用梯度检查点和梯度累积。学生加载时先在主机侧打开官方检查点，再只把文本主干转到 GPU，服务器也需要足够的内存和模型缓存空间。

单卡资源较少时，可先用 2B 学生执行 `preflight --student Qwen/Qwen3.5-2B`。要保留完整双评审流程，也可复制 `llm.json`，把教师和学生分别改成 9B 和 4B。修改某个角色时一起更新它的 `model` 和 `revision`，再用 `LLM_CONFIG` 指向新配置，单独保存该组结果。

首次运行会拉取 UCI 压缩包和模型快照。语料缓存放在 `.cache/`，模型沿用 Hugging Face 缓存，可通过 `HF_HOME` 指定目录。三个模型的版本在实验配置中固定。也可使用只读的本地快照绝对路径，推理时需要加载训练所用的同一份基座。

## 一次跑完整个流程

```bash
source .venv-llm/bin/activate
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" \
    TEACHER_LAYER_GROUP_ROWS=32 STRICT_CONSENSUS=1 ADAPT_COMMENTS=1 \
    bash scripts/run-llm.sh runs/qwen9b
```

脚本使用新的输出目录，将实际配置保存为 `config.json`。完成清洗、双模型复核和初训后，从反馈池挖掘错例。有合格错例就回训，然后在开发分区自动选定模型。脚本保存各轮留出评测，并对入选模型测量 BF16 与量化推理成本。反馈池没有合格错例时选用首轮。最后一行给出入选模型目录。训练中断后可用分阶段命令继续，已完成的阶段各自保存在独立目录。

| 可选参数 | 用法 |
|---|---|
| `LLM_CONFIG=path/to/config.json` | 使用自己的模型路径、种子、最大长度、批大小、梯度累积和预算网格。 |
| `SHARD_JUDGES=1` | 对 27B 教师及独立复核器启用 Accelerate 自动放置。 |
| `TEACHER_LAYER_GROUP_ROWS=32` | 单张 24 GiB 卡上分组加载 27B 教师，默认放置预算 21 GiB，可用 `TEACHER_GPU_GIB` 调整。 |
| `STRICT_CONSENSUS=1` | 教师与复核器都须在两种选项顺序下稳定且一致才采纳。 |
| `ADAPT_COMMENTS=1` | 将两个视频的支持集加入训练，使用第三个视频校准评论概率，在另外两个视频上评测。 |
| `QUANT_PRECISION=int4` | 默认。对每个留出集做 BF16 与 INT4 权重量化的逐条配对，再用同一候选测七档预算。RTX 3090 使用项目现有 PyTorch 环境。 |
| `QUANT_PRECISION=fp8` | 选择 FP8，需下文的 TorchAO 和兼容卡。也支持原参数 `WITH_FP8=1`。设为 `QUANT_PRECISION=none` 可仅运行 BF16。 |
| `CNY_PER_HOUR` | 设为实际使用的整机人民币小时租价。省略时只报告时间、显存和调用量。 |

## 分阶段运行

单张 24 GiB 卡可用主机内存卸载 27B 教师权重。将 `CUDA_VISIBLE_DEVICES` 绑定目标卡后，使用以下参数执行投票。前 32 条以原生 BF16 单样本推理生成参考票。之后每次将一层解码器权重传到 GPU，依次计算一组独立单样本，再进入下一层。两种顺序的全部参考概率都逐条相等后继续全量打分。首批票进入同一份正式结果。中断后可用相同命令从已完成的样本继续。[投票实现](../risk_funnel/llm/labels.py) · [按层卸载实现](../risk_funnel/llm/offload.py)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -m risk_funnel.llm vote \
  --data runs/gpu2/data --role teacher --out runs/gpu2/teacher \
  --shard --gpu-memory-gib 21 --resume --layer-group-rows 32
```

本项目在物理 GPU 2 上的治理对照使用 `.venv-llm/bin/python runs/gpu2/run.py teacher-study`。队列按顺序执行双规则治理、严格规则学生训练、两组留出评测、反馈选择及有错例时的回训，最后在短信留出集测量所选学生的七档 BF16 推理预算。为保证首轮和反馈回训使用相同的权重放置，两轮训练均将冻结的 9B 词嵌入和前馈投影存于主机。独立评测和反馈挖掘可在显存充足时将完整学生放回 GPU。词嵌入在 CPU 查表，前馈投影以原始 BF16 权重在 GPU 上运算。首次使用这种放置方式时，会核对两条训练样本的 LoRA 与决策头梯度范数，并逐值核对公开标签基线前 32 条短信的 160 个概率。[队列入口](../runs/gpu2/run.py) · [审计脚本](../scripts/audit_reviewer.py)

在物理 GPU 2 上以 `.venv-llm/bin/python runs/gpu2/run.py ablation-study` 复现实验。对严格采纳的训练行，`train --label-source original|governed` 控制硬目标，`--soft-supervision` / `--no-soft-supervision` 控制教师软监督，`--training-seed` 仅改变拟合随机数。队列使用验证集自动选择模型与预算，最后在既有短信测试集和固定版本的 ExAIS 接收短信上计时。

下列命令使用单独的目录。`preflight` 适合先在服务器确认权重、分词器、CUDA 和反向传播。它从训练集各取一条正常与垃圾短信，对真实主干执行反传，检查决策头和 LoRA 得到有限且非零的梯度。

```bash
jev() { python -m risk_funnel.llm "$@"; }
r=runs/qwen-staged
jev prepare --out "$r/data"
jev preflight --data "$r/data" --out "$r/preflight"

jev vote --data "$r/data" --role teacher --out "$r/teacher"
jev vote --data "$r/data" --role reviewer --out "$r/reviewer"
jev govern --data "$r/data" --teacher "$r/teacher" --reviewer "$r/reviewer" --out "$r/labels"

jev train --data "$r/data" --governance "$r/labels" --out "$r/first"
jev mine --data "$r/data" --governance "$r/labels" --model "$r/first" --out "$r/feedback"
jev validate --data "$r/data" --model "$r/first" --out "$r/first-validation"
round_args=(--first "$r/first")
if python -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$r/feedback/selection.json"; then
    jev train --data "$r/data" --governance "$r/labels" --feedback "$r/feedback" --out "$r/second"
    jev validate --data "$r/data" --model "$r/second" --out "$r/second-validation"
    round_args+=(--retrained "$r/second")
fi
jev select-round --data "$r/data" "${round_args[@]}" --out "$r/round-selection"
candidate=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"])' "$r/round-selection/selection.json")
jev evaluate --data "$r/data" --model "$r/$candidate" --split test --out "$r/$candidate-sms"
```

两名评审各自对 A/B 和 B/A 两种提示运行推理，在每种提示的最后一步只在两个答案 token 间归一化，再将两次分数按语义平均。输入含判定规范与消息正文。训练区和反馈区才进入投票。置信共识可以修订源标签，有分歧或低置信的记录进入 `arbitration.csv`。可填写 `review_label`、`reviewer`、`reason`，用 `govern --adjudications 已填写的.csv` 输出新的标签版本，再用新版本开始一组训练。留出集保留公共数据的标注。受限候选之间的概率用于治理，模型定案的正确率仍需人工抽查。

给 `jev govern` 加上 `--require-order-agreement`，可要求教师和复核器各自在两种选项顺序下都选中同一语义标签。两份均值已达标且彼此同意时，若任一模型发生换序翻转或任一次恰好平票，该条以 `order_unstable` 进入仲裁队列。可用同一批票据比较两种规则的采纳量。[3B 复核票审计](../reports/reviewer-audit/REPORT.md)

冻结 Qwen 文本主干，在全注意力的 Q/V 投影、线性注意力的输入和输出投影上训练 LoRA。五项规范全部放在读出位置之前，让因果模型在打分时看全两题。每项候选都有自己的读出位置，共用一个标量头。训练时随机打乱候选顺序，然后按语义还原为两个和三个 logits 分别计算交叉熵。置信共识样本的风险题另混入教师软分布，人工仲裁样本采用签署标签。默认按短信验证集两题全对率选轮次，并在 LoRA 合并后拟合逐题温度。[模型与读出实现](../risk_funnel/llm/model.py) · [Qwen3.5 的 Transformers 实现](https://github.com/huggingface/transformers/blob/v5.4.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

回流只读独立反馈池，先选风险误判，再考虑仅错处置的记录，同类按相关错题置信度排序，每个模板最多入选一次。训练入口重新从冻结切分取样，用样本 ID、标签治理版本和首轮训练配置核对回流记录。回训从首轮所用的基座提交重新初始化。若 `selection.json` 中的 `selected` 为空，手动流程可直接评测首轮产物。

## 跨域、模型容量与推理精度

```bash
jev evaluate --data "$r/data" --model "$r/first" --split video_holdout --out "$r/first-video"
jev train --data "$r/data" --governance "$r/labels" --adapt-comments --out "$r/adapted"
jev evaluate --data "$r/data" --model "$r/adapted" --split video_holdout --out "$r/adapted-video"
jev compare --data "$r/data" --split video_holdout --left "$r/first-video" \
  --right "$r/adapted-video" --out "$r/domain-delta"

jev train --data "$r/data" --governance "$r/labels" --student Qwen/Qwen3.5-4B --out "$r/4b"
```

`external` 使用全部与短信模板隔离的留言，适用于纯短信训练。`video_holdout` 固定留出第 4、5 个视频，适用于同一批样本上的跨域适配前后对照。作者与相似模板跨分区清除。启用留言适配后，程序会拒绝对含已用支持样本的整个 `external` 集评分。短信仍用短信验证集的温度。每份评测同时报告联合决策、固定同一风险分数后执行显式规则、以及使用相同训练记录拟合的词模型加规则。

需要做容量消融时，将 `--student` 分别设为 `Qwen/Qwen3.5-4B` 和 `Qwen/Qwen3.5-2B`，沿用同一份治理结果、相同配置和留出集。只看学生本身的监督学习对照可用 `train --public-labels`，跳过双模型治理并关闭该批样本的软监督。[4B 检查点](https://huggingface.co/Qwen/Qwen3.5-4B) · [2B 检查点](https://huggingface.co/Qwen/Qwen3.5-2B)

INT4 分支在 LoRA 合并后，按每行连续 128 个权重分组，用四位整数、BF16 缩放和偏移表示各组，使用 PyTorch 的 CUDA 打包权重乘法。激活保持 BF16，决策头保持 FP32。评测记录实际转换的投影数。`compare-funnels` 会核对模型、数据、设备、预算、实际调用数和计时次数，给出每万条耗时差、吞吐比、峰值显存差及两题全对率差。输入实际整机时租后才计算人民币差额。两种精度共用同一检查点、温度、留出集、选项顺序、批大小和预算。计时包括分词与推理，显存为推理阶段 PyTorch 峰值已分配量，均在模型转换和预热完成后采集。驱动保留的缓存与模型载入、转换时的临时开销另计。

GPU 2 队列复用已完成的训练和评测，读取验证结果选定模型，再补齐该模型的 BF16、INT4 七档预算和量化逐条评测。

```bash
.venv-llm/bin/python runs/gpu2/run.py quantization-study
```

FP8 分支先合并同一组 LoRA 权重，然后在当前设备将符合形状约束的注意力和 MLP 线性投影转为 TorchAO 动态 FP8 激活及权重。嵌入、归一化、递归部分和 FP32 小决策头保留原精度。每次启动按配方转换，记录实际转换的投影个数。服务器需要具备相应 FP8 内核和 SM89 或以上 GPU。BF16 为默认路径。[TorchAO 版本与兼容信息](https://github.com/pytorch/ao/releases/tag/v0.15.0)

```bash
python -m pip install torchao==0.15.0
jev evaluate --data "$r/data" --model "$r/$candidate" --precision fp8 --split test --out "$r/fp8-sms"
jev compare --data "$r/data" --split test --left "$r/$candidate-sms" --right "$r/fp8-sms" --out "$r/precision-delta"
jev funnel --data "$r/data" --model "$r/$candidate" --out "$r/funnel-bf16"
jev funnel --data "$r/data" --model "$r/$candidate" --precision fp8 --out "$r/funnel-fp8"
```

## 读报告与调用模型

| 产物 | 能回答的问题 |
|---|---|
| `data/manifest.json`、`labels/ledger.jsonl` | 各分区来自哪版语料，教师和复核器的分数如何，哪些记录暂缓或经人工签署？ |
| `first/model.json`、`first/training-ids.jsonl` | 使用哪个基座提交、LoRA 配置和轮次，短信、留言与反馈分别有多少条入训？ |
| 评测目录的 `report.json`、`predictions.jsonl`、`errors.csv` | 风险 F1、处置宏 F1、联合准确率、校准误差、三种换序翻转率如何，哪些是高置信错例？ |
| 对照目录的 `comparison.json` | 逐条配对后改对及新增错误各有多少，联合准确率差及模板组 bootstrap 区间是多少，两组概率的 KL 与 top-1 一致率如何？ |
| 预算目录的 `funnel.json` | 各预算实际送大模型多少条，各轮耗时、每秒消息数、PyTorch 峰值已分配显存以及单请求 P50/P95 如何？ |
| `round-selection/selection.json` | 哪一轮进入成本实验？留言适配模型按正常短信误报率与垃圾留言漏报率等权择低，平分时按两域平均两题全对率择高，再平分保留首轮。纯短信模型按短信验证集的两题全对率择高，平分保留首轮。 |

预算按每个窗口实际长度取整，默认七档覆盖 0% 到 100%。只有被路由的记录才进入 Qwen 前向。所有档位共用常驻模型，所以 0% 档也记录其显存占用。耗时包含已清洗文本的分词、设备传输、模型运算和概率输出。单请求为预热后、含 GPU 同步的进程内测量。费用按整机小时价和该档实际推理墙钟折算。

```bash
jev predict --model "$r/$candidate" --sender unknown --text 'Subscribe to my channel for free prizes!'
jev serve --model "$r/$candidate" --port 8765
```

HTTP 服务监听回环地址。另一个终端可用以下请求取得五项概率和两题各自的语义标签。适配了留言的模型可传 `"domain":"comments"` 以选用留言温度。

```bash
curl -s http://127.0.0.1:8765/decide -H 'Content-Type: application/json' \
  -d '{"text":"Can we meet after lunch?","sender":"saved","domain":"sms"}'
```

### 恢复治理消融与种子复验权重

在项目根目录执行以下命令。附件按仓库中八份新增模型清单恢复 LoRA、决策头、分词器、词模型及训练 ID，相同内容在压缩包中使用硬链接。种子 42 的公开原标对照使用本页开头的公开基线附件。使用固定版本 9B 基座即可加载各检查点。[治理模型发布页](https://github.com/scallion7/jev-inspired-spam-triage/releases/tag/qwen-governance-ablation)

```bash
set -o pipefail
gh release download qwen-governance-ablation --pattern qwen-governance-checkpoints.tar.gz --output - | tar -xz
```
