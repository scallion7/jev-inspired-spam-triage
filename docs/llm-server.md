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
    TEACHER_LAYER_GROUP_ROWS=32 JEV_OFFLOAD_STUDENT=1 STRICT_CONSENSUS=1 ADAPT_COMMENTS=1 \
    bash scripts/run-llm.sh runs/qwen9b
```

脚本使用新的输出目录，以 `config.json` 相对链接引用配置。运行期间应保持配置不变，模型清单记录训练配方。完成清洗、双模型复核和初训后，从反馈池挖掘错例。有合格错例就回训，然后在开发分区自动选定模型。脚本保存各轮留出评测，并对入选模型测量 BF16 与量化推理成本。反馈池全部被过滤或没有合格错例时，`mine` 输出空的 `selected` 列表，脚本跳过回训，沿用首轮继续复测和成本实验。最后一行给出入选模型目录。训练中断后可用分阶段命令继续，已完成的阶段各自保存在独立目录。

| 可选参数 | 用法 |
|---|---|
| `LLM_CONFIG=path/to/config.json` | 使用自己的模型路径、种子、最大长度、批大小、梯度累积和预算网格。 |
| `SHARD_JUDGES=1` | 对 27B 教师及独立复核器启用 Accelerate 自动放置。 |
| `TEACHER_LAYER_GROUP_ROWS=32` | 单张 24 GiB 卡上分组加载 27B 教师，默认放置预算 21 GiB，可用 `TEACHER_GPU_GIB` 调整。 |
| `JEV_OFFLOAD_STUDENT=1` | 主脚本仅在 9B 初训和反馈回训时将冻结的词嵌入、前馈权重放在主机。量化、扩展实验和 HTTP 测量使用 GPU 常驻权重。 |
| `STRICT_CONSENSUS=1` | 教师与复核器都须在两种选项顺序下稳定且一致才采纳。 |
| `EXTENDED_STUDY=1` | 在主实验后执行[扩展实验](#study)。包括小模型训练、零样本、反馈对照、跨域复测、费用选型与 HTTP 回放。 |
| `ADAPT_COMMENTS=1` | 将两个视频的支持集加入训练，使用第三个视频校准评论概率，在另外两个视频上评测。 |
| `QUANT_PRECISION=int4` | 默认。对每个留出集做 BF16 与 INT4 权重量化的逐条配对，再用同一候选测七档预算。RTX 3090 使用项目现有 PyTorch 环境。 |
| `QUANT_PRECISION=fp8` | 选择 FP8，需下文的 TorchAO 和兼容卡。也支持原参数 `WITH_FP8=1`。设为 `QUANT_PRECISION=none` 可仅运行 BF16。 |
| `CNY_PER_HOUR` | 设为实际使用的整机人民币小时租价。省略时基础漏斗只报告时间、显存和调用量。扩展实验的模拟费用默认采用 4 元/小时、每次误报 0.01 元、每次漏报 0.05 元。 |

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

教师和复核模型各自对 A/B 和 B/A 两种提示运行推理，在每种提示的最后一步只在两个答案 token 间归一化，再将两次分数按语义平均。输入含判定规范与消息正文。训练区和反馈区才进入投票。共识达标时自动采纳。两者分歧或置信度不足时，`ledger.jsonl` 用 `disagree` 或 `low_confidence` 标记原因，`final_label` 留空。为兼容历史记录，`pending` 表示本轮不采纳，训练和反馈挖掘会自动跳过。验证集与留出集沿用公开标签。

给 `jev govern` 加上 `--require-order-agreement`，可要求教师和复核器各自在两种选项顺序下都选中同一语义标签。两份均值已达标且彼此同意时，若任一模型发生换序翻转或任一次恰好平票，该条标记为 `order_unstable` 并自动跳过。可用同一批票据比较两种规则的采纳量。[3B 复核票审计](../reports/reviewer-audit/REPORT.md)

冻结 Qwen 文本主干，在全注意力的 Q/V 投影、线性注意力的输入和输出投影上训练 LoRA。五项规范全部放在读出位置之前，让因果模型在打分时看全两题。每项候选都有自己的读出位置，共用一个标量头。训练时随机打乱候选顺序，然后按语义还原为两个和三个 logits 分别计算交叉熵。置信共识样本的风险题可混入教师软分布。默认按短信验证集两题全对率选轮次，并在 LoRA 合并后拟合逐题温度。[模型与读出实现](../risk_funnel/llm/model.py) · [Qwen3.5 的 Transformers 实现](https://github.com/huggingface/transformers/blob/v5.4.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

主脚本的 LoRA 回训只读独立反馈池，先选风险误判，再考虑仅错处置的记录，同类按相关错题置信度排序，每个模板最多入选一次。训练入口重新从冻结切分取样，用样本 ID、标签治理版本和首轮训练配置核对回流记录。回训从首轮所用的基座提交重新初始化。若 `selection.json` 中的 `selected` 为空，手动流程可直接评测首轮产物。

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
| `data/manifest.json`、`labels/ledger.jsonl` | 各分区来自哪版语料，教师和复核器的分数如何，哪些记录获采纳或因何被过滤？ |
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

### 恢复同批学生和反馈模型

在新检出的仓库中，先按上一节恢复治理模型，再从[扩展实验发布页](https://github.com/scallion7/jev-inspired-spam-triage/releases/tag/qwen-extended-study)恢复 2B、4B 和六组 9B 反馈检查点。六组候选通过相对链接共用首轮 9B 的适配器、分词器与初筛器。请保留目录结构。运行推理还需准备对应版本的 Qwen 基座。

```bash
set -o pipefail
gh release download qwen-extended-study --pattern qwen-extended-checkpoints.tar.gz --output - | tar -xz
python -m scripts.verify_study --check-models
```

<a id="study"></a>

## 扩展实验与自动服务

从数据清洗开始时，按[首页命令](../README.md#复现大模型实验)启用 `EXTENDED_STUDY=1`，主脚本会调用 [run-study.sh](../scripts/run-study.sh)。保留默认的 9B 主模型。新增 2B、4B 和两个未微调 9B 对照需要对应的固定版本基座。所有模型在本地运行，未调用付费 API。已完成主流程时，可给下列命令传入已有运行目录。训练和标签读取已有产物，测时实验会更新同一份结果。

```bash
source .venv-llm/bin/activate
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
bash scripts/run-study.sh runs/qwen9b
```

`runs/gpu2` 使用仓库归档命名。在新检出的仓库中，恢复上方两组附件后即可复用这些模型。要从头训练，请从主流程开始，使用独立运行目录。完整实验按同一份配置匹配数据、模型、策略和预测。

### 分开复现各项实验

以下命令对应本机已有目录。归档原始预测可直接在 CPU 上重算异常指标与 ExAIS 分流，需有本地 ExAIS 缓存或允许程序首次下载公开语料。

```bash
r=runs/gpu2
m=$r/governed-9b-adapted
d=reports/reviewer-audit
python -m risk_funnel.llm.robustness --save
python -m scripts.adapted_cascade --verify
python -m scripts.verify_study
```

下列各项需要模型文件。错例、等量随机、不确定性和高置信错例共享当轮的抽样上限。已完成轮次按实验设置和对应检查点恢复。历史反馈池按模板族随机分批，事件回流按时间分批。默认缓存 Qwen 的五个候选向量，只更新共享决策头和校准温度。每轮比较当前模型与候选，严格改善才更新。所有路径锁定后再打开留出集。对冻结池可以配置 `--update lora` 从相同的基座和累计采纳样本重新训练，使用不同训练配置的独立输出目录。该模式会显著增加计算量。

```bash
python -m risk_funnel.llm.feedback --data "$r/data" --model "$m" --governance "$r/labels-strict" \
    --rounds 3 --batch-size 8 --holdouts --out "$r/feedback-loop"
python -m risk_funnel.llm.fast_update --data "$r/data" --model "$m" --governance "$r/labels-strict" \
    --out "$r/fast-feedback"
python -m scripts.matched_students --size 2b
python -m scripts.matched_students --size 4b
python -m scripts.zero_shot --batch-size 16
python -m scripts.adapted_cascade --save
```

`scripts.zero_shot --external FILE.jsonl` 可在 CPU 离线复评已有第三方预测。每个测试短信和留出留言 ID 恰好一条，字段为 `id`、`risk_label`、`route_label`，取值沿用本项目候选集。不会向第三方发送数据。自由生成组最多解码 4 个 token，需在限额内结束并符合二字母格式，失败样本计为两题错误。

### 选定成本策略并压测

```bash
python -m scripts.development_scores --data "$r/data" --model "$m" --batch 8 --precision bf16 int4
python -m risk_funnel.llm.cost --data "$r/data" --model "$m" --with-recall --out "$d/policy.json" \
    --cny-per-hour 4 --fp-cny 0.01 --fn-cny 0.05 --max-budget 0.20 --max-fpr 0.03 \
    --min-precision 0.80 --min-recall 0.95 --max-gib 24
python -m scripts.benchmark_cascade --data "$r/data" --model "$m" --policy "$d/policy.json" \
    --samples 1032 --clients 1 8 32 --graph-width 192 --compare-eager --compare-solve \
    --out "$d/cascade-http.json"
python -m scripts.benchmark_cascade --data "$r/data" --model "$r/governed-2b-adapted" \
    --budget 1 --wait-ms 0 --batch-size 1 --samples 100 --clients 1 --graph-width 192 \
    --compare-eager --compare-solve --out "$d/graph-2b.json"
for size in 2b 4b 9b; do
    python -m scripts.audit_serving --dual-graph "$r/governed-$size-adapted" --save
done
```

示例的价格和约束可通过 `CNY_PER_HOUR`、`FP_CNY`、`FN_CNY`、`MAX_BUDGET`、`MAX_FPR`、`MIN_PRECISION`、`MIN_RECALL`、`MAX_GIB` 传入扩展脚本。费用估算将预热后的单条 CPU 处理秒数乘以输入量，再加批量专家每条秒数乘以调用量，折算整机租价后加误报和漏报损失。显存限制只约束预热后已分配的显存，INT4 还需要加载和转换 BF16 的启动空间。将 `--out "$d/policy.json"` 换成 `--validation-only` 即可探索单价和约束，不读测试集、不覆盖策略。验证集无可行策略时直接停止。测试集不达标会写入 `acceptance=failed` 和违反的条件，仍允许本地诊断回放。程序不会改动部署。

只有 BF16 常驻权重可用 `--graph-width 192`，对单请求复用 CUDA 图。加 `--graph-solve` 时在图中用单位下三角方程求解短序列的门控增量注意力。超长输入和批量请求沿用常规执行路径。两种加速模式都用预热样本检查首选项是否一致。直接双题服务同样支持 `python -m risk_funnel.llm serve --model "$r/governed-2b-adapted" --graph-width 192 --graph-solve`。长样本不会因为图宽额外截断。量化或纯初筛实验请省略三个图对照参数。

三轮对照的入选检查点与主流程选轮不同时，扩展脚本还会为它独立采集两种精度的开发分数。调用 `risk_funnel.llm.cost --infer-routed` 后，仅对冻结策略选中的留出样本执行 GPU 复判，分数直接保存在 `feedback-loop/policy.json`，避免另存整份留出预测。

### 召回优先的 INT4 服务

`--with-recall` 在同一份策略记录中保留原成本方案和 `recall_priority`。新方案用训练分区的公开短信标签拟合初筛器，围绕 0.5 选择送入 9B 的分数区间。初筛判定阈值独立选择。先按验证集漏报数排序，同分按成本选优。两套方案都在读取测试集前锁定。仅探索验证配置时可用 `--validation-only --with-recall`。

下列命令使用首轮 9B 和冻结的召回优先策略。复现反馈组时，将模型换为 `$r/feedback-loop/` 下由 `study.json` 的 `selected` 指定的目录，策略换为 `$r/feedback-loop/policy.json`。重新计算反馈组成本时同时使用 `--infer-routed` 和 `--with-recall`。

```bash
python -m scripts.benchmark_cascade --data "$r/data" --model "$m" --policy "$d/policy.json" \
    --recall-priority --samples 1032 --clients 1 2 8 --compare-batching 8 150 --out "$d/cascade-http.json"
python -m risk_funnel.llm.serving --data "$r/data" --model "$m" --policy "$d/policy.json" \
    --recall-priority --port 8765
```

显存紧张时，先执行 `unset JEV_OFFLOAD_STUDENT` 和 `export JEV_LAYERWISE_INFERENCE=1`，再运行以上命令。此模式用于 BF16、INT4 推理，逐层将主机权重传至 GPU。权重传输会增大复判时延，不能与 CUDA 图、FP8 或训练卸载同时使用。恢复常驻推理时执行 `unset JEV_LAYERWISE_INFERENCE`。

复现[分层回放](../reports/reviewer-audit/REPORT.md#recall-priority)时，在分层模式下给压测命令加上 `--compare-pinned`，在最高并发下追加锁页内存对照。直接启用锁页传输可设置 `JEV_LAYERWISE_INFERENCE=pinned`，需要为各解码层权重预留可锁定的主机内存。批量对照独立使用 `--batch-size 8 --wait-ms 150`。两种配置均保留 5 秒超时，遇到超时会回退到初筛。

### 服务和时间段反馈

要在本机验证自动回流，可在已绑定单张 GPU 的大模型环境中执行 `RUN_JUDGE_SMOKE=1 python -m unittest discover -s tests -p test_cost_events.py`。测试使用 `runs/gpu2` 的数据和初筛器、固定版本的 27B 与 3B 权重及 ExAIS 缓存。它向临时回环服务提交合成短信和去重对照，测试结束时自动清理临时日志与候选。

显存紧张时可给 `risk_funnel.llm.events` 添加 `--judge-memory-gib 2`，让教师与复核器依次借助主机内存加载。该参数限制自动放置权重时的显存预算，仍需为激活和临时张量预留空间。

```bash
python -m risk_funnel.llm.serving --data "$r/data" --model "$m" --policy "$d/policy.json" --port 8765
```

回环接口接受上文的 `POST /decide`。服务按校准分数与所属分支阈值判定风险，再用发送关系推导动作。读取 `risk_label` 和 `route_label` 作为最终决策。冻结的短信策略仅接收 `sms`，不会把短信阈值直接用于留言。使用 `--budget 0.1` 替代 `--policy` 可显式试验另一组参数，支持已适配的留言域。每个进程独立限制每窗前缀的调用数，重启时计数清零。多副本没有共享全局配额。

`GET /metrics` 提供分支计数、已预留调用数、实际复判数、批量分布、队列深度、失败熔断和最近一窗初筛分数相对开发集的分布距离。默认最多积累 4 条、等待 2 ms、队列容量 32。超时 5 秒或队满时立即沿用初筛判定。连续 3 次超时或推理失败后暂停复判 30 秒，再自动尝试。失败不退还预算。分布漂移是监测信号，不能代替有标签的质量评测。

日志默认关闭。开启时给服务增加 `--events runs/live/events.jsonl`，响应带 `request_id`。日志含规范化后的正文，仍可能含隐私信息，仅应在获准的本地范围启用。以下示范按带时区的已结束区间采集短信，使用同一事件文件，左闭右开。运行时将起止时间换成实际采集区间。脚本会取复判样本及随机抽取的 10% 初筛样本，按请求 ID 固定抽样，排除重复模板、较早记录、项目评测与 ExAIS 模板。保留后续时间段供独立验收。

```bash
python -m risk_funnel.llm.events --events runs/live/events.jsonl --model "$m" --data "$r/data" \
    --start "$START" --stop "$STOP" --fast-fraction 0.1 --out runs/live/cohort
python -m risk_funnel.llm.fast_update --data "$r/data" --model "$m" --fast-cut 0.70 \
    --incoming runs/live/cohort/feedback.json --out runs/live/fast
python -m risk_funnel.llm.feedback --data "$r/data" --model "$m" --governance "$r/labels-strict" \
    --incoming runs/live/cohort/feedback.json --rounds 3 --batch-size 8 --out runs/live/head
```

27B 教师和独立复核器均需通过换序稳定、置信度及共识门槛。服务原判只用于追踪分歧。未采纳项自动略过。初筛增量更新和决策头更新是两项独立对照，各自引用原检查点，不能直接拼接两个结果。初筛器只修正已知词的权重。两域 FP、FN 均不增加且至少一项减少时才采纳。决策头按开发集择优，保留未更新的对照。不同时间区间沿用同一追加日志和互不重叠的采集范围，按实际模型版本核对。新检查点要用自己的开发分数、留出预测与策略，不能沿用旧模型的 `policy.json`。服务不会自动改写运行中的权重。
