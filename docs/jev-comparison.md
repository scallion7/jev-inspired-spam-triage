# QQ 音乐 JEV 流程与本项目对照

对照对象为腾讯云开发者发布、刘叶署名的《JEV决策模型落地QQ音乐实践：把决策延迟打到25ms》（2026-11-26）。微信短链在本次访问中要求环境验证。两份公开全文的标题、署名和章节一致，ReaderMX 与独立来源索引指向同一微信文章 ID。文中上线版本是 9B，25 ms 是另一次 2B 探索的 P50。[微信发布页](https://mp.weixin.qq.com/s/shhMZ8JvuWaky5HSqvoWEg?scene=1) · [ReaderMX 全文](https://reader.mx/p/17956539004001) · [53AI 全文](https://www.53ai.com/news/LargeLanguageModel/2026112624517.html)

## Qwen 大模型实现

服务器主线采用公开的 Qwen3.5-27B 作教师、SmolLM3-3B 作异构复核、Qwen3.5-9B 作决策学生。9B 是本项目选用的具体检查点。原文披露了交付尺寸，线上模型的完整权重、业务数据和人工标签留在腾讯侧。[教师模型](https://huggingface.co/Qwen/Qwen3.5-27B) · [学生模型](https://huggingface.co/Qwen/Qwen3.5-9B)

学生模型在完整规范之后读取五个候选的隐状态，按题计算交叉熵，风险题可混入教师分布。验证集选轮次、校准概率，反馈池单独用于回训。服务器入口支持同一集合上的换序、回训和 BF16 与 INT4 或 FP8 对照，以及按窗口封顶的 GPU 复判。2B、4B 和 9B 已完成公开标签 BF16 对照，9B 的延迟和显存已在 RTX 3090 上实测。[评测产物](../runs/gpu2) · [9B 预算与计时](../runs/gpu2/public-9b-funnel/funnel.json) · [服务器实验指南](llm-server.md)

## 已运行的 CPU 基线

| 原文环节 | 首版 CPU 项目 | 已运行的 BERT 与词模型实验 |
|---|---|---|
| 业务状态、候选项和判定规范 | 一条短信，一个风险标签 | 文本加发送者关系，风险两选一、处置三选一。每个选项的英文规范都进入编码器。在一个前向中读取五个位置，分别归一化。[状态与规范](../risk_funnel/decision/data.py) |
| 教师重标、第二模型复核、分歧仲裁 | 初版挑选不确定样本，读取原标注 | 四折按模板分组的折外教师，全量保存两套概率、原标注、标记原因、处理状态及最终标签。可导入署名仲裁与规则建议。[标签治理](../risk_funnel/decision/governance.py) |
| 错例回流、再次训练 | 轻模型反馈回训与随机对照 | 双题模型先跑独立反馈池，对判错记录按相同治理规则决定是否回训，再从同一基座训练。支持另行导入新案例，对已保留的跨分区模板去重。首版随机对照也新增逐条凭据与成本重算。[实验入口](../risk_funnel/decision/experiment.py) |
| 27B 验证、9B 交付、4B 与 2B 容量实验 | 完整微调一种 BERT | 用预训练 MLM 的 yes/no 得分作同基座参照。冻结编码器，在注意力的 Q、V 上训练 LoRA，同时训练读出层。1 层与 2 层用 128 维 BERT-Tiny，4 层用 256 维 BERT-Mini，共用训练行、种子和轮数。[训练实现](../risk_funnel/decision/model.py) |
| 两份评测集、逐题与联合指标 | 单短信测试集、F1 和切片 | 短信留出集与独立采集的 YouTube 留言分别评测。公布每题准确率、两题全对率、ECE 和换序翻转率。每条样本实际改变输入顺序三次。支持导入其他模型的逐条分布，用同一评分器比较。[评测实现](../risk_funnel/decision/evaluation.py) |
| 量化专项与部署压测 | 限制 BERT 复判量，记录批耗时 | 合并适配器，导出 FP32 和 CPU INT8 模型，重新加载后比较两题准确率、top-1 一致率、KL、文件大小和单条延迟。回环 HTTP 服务支持单实例及多副本压测。[部署实现](../risk_funnel/decision/deployment.py) |

原文还介绍了面向多种题型的通用架构。本地实现覆盖本案例所需的两道选择题。原有按批限制 BERT 调用比例的预算实验仍是单独一项，复判量、模型数值精度和单条请求时延各有独立记录。[首版成本漏斗](../reports/reference/REPORT.md)

## 两道题的参考答案从哪里来

风险题使用公开语料的原始标注。发送者关系是根据文本 ID 生成的模拟业务字段，生成过程不读风险标签。处置题使用版本化策略 `sms-routing-v1`。屏蔽名单一律隔离，已保存联系人发来的垃圾短信进入复核，陌生人的垃圾短信隔离，其他正常短信放行。例如同一条中奖促销在已保存联系人和陌生人场景下有相同风险、不同处置答案。两题的参考标签有关联，联合准确率反映这套处置策略的一致性。

教师为词级 TF-IDF 逻辑回归，复核器为字符 n-gram ComplementNB。两者均只接触训练标签。训练区对每条短信使用折外模型，其他分区使用全部训练行拟合的模型。两模型一致且两者最高分都达到配置下限时采纳共识，对分歧或低置信记录保留人工仲裁入口。未决训练行暂缓入训，验证及测试默认保留公开标签。模型共识改标的正确率仍需独立审核。

在这套已知规则下，词级模型判定风险后直接执行规则，在短信和独立留言上的两题全对率分别是 98.93% 和 55.69%。四层 LoRA 分别为 97.48% 和 54.62%。两层模型加入 57 条回流记录前后，短信两题全对率均为 80.14%。因此可以在简历里报告发现了多少错例、多少进入回训，也应区分回训在两个集合上实际产生的效果。[全部模型和两个测试集的结果](../reports/decision/REPORT.md)

第二测试集取自 UCI 的 YouTube Spam Collection。程序仅提取留言内容和二元标签，再做规范化、去重以及与短信模板的交叉检查。它检验垃圾内容识别的跨域泛化。腾讯的线上会话、用户偏好和真实处置标注都属于另一种数据来源。[UCI 短信](https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection) · [UCI 留言与 CC BY 4.0 许可](https://archive.ics.uci.edu/dataset/380/youtube%2Bspam%2Bcollection)

## 本地运行

在项目根目录激活 README 中的 Python 3.11 环境。首次完整运行会额外缓存 UCI 留言语料和四层模型，下载均校验 SHA-256。默认的交付尺寸在评测前固定为两层。[实验配置](../decision.json) · [BERT-Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) · [BERT-Mini](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4)

```bash
python -m risk_funnel decision run --out runs/decision-demo
python -m risk_funnel decision verify --run runs/decision-demo
python -m risk_funnel decision predict --run runs/decision-demo --precision int8 \
  --sender saved --text 'Are we still meeting at six?'
```

全部尺寸都保存可训练参数的 safetensors 和指纹。可以用保存的四层适配器导出对应模型，供本地接口或压测直接加载。

```bash
python -m risk_funnel decision export --run runs/decision-demo --variant lora_4L --out runs/export-4L
python -m risk_funnel decision predict --run runs/decision-demo --artifact runs/export-4L \
  --sender unknown --text 'Can we meet after lunch?'
```

如有人工复核，先生成队列。`arbitration.csv` 面向训练和反馈，`evaluation-arbitration.csv` 单独列出评测区的疑难记录与共识改标提案。填写 `review_label`、`reviewer`、`reason` 后再导入，留空的评测行沿用公开标签。训练侧的可选 `rule_note` 会进入 `policy-feedback.csv`，供人工修订下一版规范。新到的已标记案例可用 `--incoming field.csv` 传给治理与训练两个命令，列名为 `text,sender,risk,reason`。运行目录保留导入时的发送者状态、标签及给出标签的理由。

```bash
python -m risk_funnel decision govern --out runs/decision-review
python -m risk_funnel decision run --adjudications runs/decision-review/arbitration.csv \
  --evaluation-adjudications runs/decision-review/evaluation-arbitration.csv --out runs/decision-reviewed
```

本地服务仅监听回环地址。压测命令自行启动临时服务并在结束时释放端口。多个副本各自加载模型，客户端轮询同一台机器上的服务实例。返回的墙钟分位数包含 HTTP 连接和排队。

```bash
python -m risk_funnel decision serve --run runs/decision-demo --precision int8 --port 8765
# 单独运行压测时可以直接使用下面的命令
python -m risk_funnel decision loadtest --run runs/decision-demo \
  --precision int8 --clients 4 --replicas 2 --requests 150
python -m risk_funnel decision loadtest --run runs/decision-demo --matrix --requests 150 \
  --out runs/decision-demo/report/http-benchmark.json
```

`POST /decide` 的 JSON 包括 `text` 和 `sender`，后者为 `unknown`、`saved` 或 `blocked`。响应包含五项概率和两道题各自的语义标签。

## 第三方基线与复核材料

每个运行目录下，`test/` 和 `external/` 各有一份不含答案的 `requests.jsonl`。把其他模型的已有预测映射为如下每行一个对象的格式。`id` 要与测试记录一致，`order` 对应请求中的顺序编号，概率按语义名称填入。只提供原序时，评分器把翻转率标记为空。完整的换序对照须覆盖全部记录和四种顺序。

```json
{"id":"对应的样本ID","order":0,"risk":{"ham":0.8,"spam":0.2},"route":{"deliver":0.75,"review":0.15,"quarantine":0.1}}
```

```bash
python -m risk_funnel decision compare --run runs/decision-demo --set test \
  --predictions runs/decision-demo/test/lora_4L.jsonl --errors runs/sms-4L-errors.csv
```

上述命令按置信度从高到低导出答错的题，附上参考答案、模型选择和文本。四层模型在短信上共有 46 道错题，涉及 26 条短信，其中 26 道错题的预测置信度达到 0.90。在跨域留言中，1,420 道错题里有 1,175 道达到这一阈值。逐题清单可用来抽查错标，也能看到模型在新语料上有多确信自己的错误判断。确认错标仍需人工对照规范。

本机交付物验证了 CPU 上的训练、模型导出、实际量化和服务接口。腾讯文中的线上人工仲裁、付费公共 API 对比、GPU FP8 显存和生产流量表现各需相应资源才能实证。本仓库的回流来自离线回放，默认运行中的仲裁数量按实际导入记录统计。[本地双题实验报告](../reports/decision/REPORT.md) · [本机 HTTP 压测](../reports/decision/http-benchmark.md)
