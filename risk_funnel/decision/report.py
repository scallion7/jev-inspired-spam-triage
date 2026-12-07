def http_report(results, path):
    lines = ["# 本地 HTTP 服务压测", "",
             "客户端连接 127.0.0.1，每条短信新建连接。每个副本独立加载一份模型，串行处理请求。"
             "多副本用客户端轮询分配请求。计时包含连接、排队、分词、模型计算及 JSON 往返，排除模型加载和预热。",
             "", "| 精度 | 客户端 | 副本 | 实测条数 | P50 ms | P95 ms | P99 ms | 请求/秒 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in results:
        lines.append(f"| {s['precision']} | {s['clients']} | {s['replicas']} | {s['requests']} | {s['p50_ms']:.3f} | "
                     f"{s['p95_ms']:.3f} | {s['p99_ms']:.3f} | {s['throughput_rps']:.1f} |")
    lines += ["", f"每个测试请求均收到有效的两题响应。[逐请求耗时、测试时长和模型指纹]({path.with_suffix('.json').name})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def render(r, directory):
    f, chosen = r["feedback"], r["delivery"]
    lines = ["# 短信双题决策实验", "",
             "同一条输入包含文本和发送者关系，模型一次前向计算给出风险和处置两道题的选项概率。"
             "风险标签来自公开语料，发送者关系由样本 ID 独立生成，处置参考答案由本项目规范生成。",
             "", "## 标签治理与反馈", "",
             "| 分区 | 双模型确认原标签 | 共识改标提案 | 等待仲裁 | 已导入仲裁 |",
             "|---|---:|---:|---:|---:|"]
    for split, s in r["governance"].items():
        lines.append(f"| {split} | {s.get('confirmed',0)} | {s.get('relabelled',0)} | "
                     f"{s.get('pending',0)} | {s.get('adjudicated',0)} |")
    lines += ["", "训练区使用按模板分组的折外预测，教师与独立复核器分别使用词级逻辑回归和字符级 ComplementNB。"
              "待仲裁训练行暂缓入训。两份评测集默认沿用公开风险标签，可单独导入有来源的评测仲裁。"
              "治理统计里的评测改标提案仅供审核。",
              "", f"首轮在 {f['pool']} 条反馈记录上回放，得到 {f['observed_joint_errors']} 条至少一题判错的记录。"
              f"固定上限内选取 {f['selected']} 条，经过同一治理流程后 {f['admitted']} 条进入下轮训练。",
              "", "## 同题、同数据的模型对照", "",
              "题均准确率对两题等权。联合准确率要求两题同时正确。ECE 按每题最高概率分成十个等宽区间。"
              "对每条文本另做三次实际的选项换序推理，翻转率按题和换序次数取平均。", "",
              "| 测试集 | 模型 | 条数 | 风险准确率 | 处置准确率 | 题均准确率 | 联合准确率 | ECE | 翻转率 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for part, models in r["metrics"].items():
        for name, m in models.items():
            flip = "—" if m["flip"] is None else f"{m['flip']:.2%}"
            lines.append(f"| {'短信' if part == 'test' else '跨域留言'} | {name} | {m['records']} | "
                         f"{m['risk_accuracy']:.2%} | {m['route_accuracy']:.2%} | {m['question_accuracy']:.2%} | "
                         f"{m['joint_accuracy']:.2%} | {m['ece']:.3f} | {flip} |")
    lines += ["", "word_lr_rule 用词级逻辑回归判断风险，再根据已知处置规则分流，按语义键输出，换序栏留空。"
              "base_mlm 使用相同预训练编码器的 yes/no 读出。before_feedback 使用治理训练集。"
              "其余 LoRA 尺寸共享加入反馈后的训练行。每个模型的温度仅由验证集拟合。",
              "", "| 版本 | 入训行 | 可训练参数 | 总参数 | 验证单条 P50 ms | 训练秒数 |", "|---|---:|---:|---:|---:|---:|"]
    for name, item in r["training"].items():
        p50 = f"{item['single_request']['p50_ms']:.3f}" if "single_request" in item else "—"
        lines.append(f"| {name} | {item['rows']} | {item['trainable']:,} | {item['total']:,} | {p50} | {item['train_seconds']:.2f} |")
    lines += ["", "## 导出与量化", "",
              f"预设交付版本为 {chosen}。合并低秩权重后导出 FP32 和 INT8。INT8 在线性层使用动态量化，"
              "词嵌入表使用逐行权重量化。位置和类型嵌入保留浮点。两种模型均从磁盘重新加载后评测。", "",
              "| 集合 | 单题 top-1 一致率 | 整条一致率 | Mean KL (FP32 → INT8) | 联合准确率差 |",
              "|---|---:|---:|---:|---:|"]
    for part, m in r["quantization"].items():
        lines.append(f"| {part} | {m['question_agreement']:.2%} | {m['record_agreement']:.2%} | "
                     f"{m['mean_kl_fp32_to_int8']:.6f} | {m['joint_accuracy_delta']*100:+.2f} 个百分点 |")
    lines += ["", "| 格式 | 导出文件 MiB | 单条请求数 | P50 ms | P95 ms | P99 ms |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, m in r["single_request"].items():
        size = r["export"]["artifacts"][name]["bytes"] / 2**20
        lines.append(f"| {name} | {size:.2f} | {m['requests']} | {m['p50_ms']:.3f} | "
                     f"{m['p95_ms']:.3f} | {m['p99_ms']:.3f} |")
    lines += ["", f"本机 {r['machine']['arch']} CPU，{r['config']['cpu_threads']} 线程。上表采用预热后的"
              "进程内单条请求，含规范化、分词、两题推理与概率解码，排除网络。导出体积按文件字节统计。"
              "本地 HTTP 压测另有独立命令，计入连接、传输、排队和 JSON 编解码。", "",
              "逐条分布、所有试验参数和多集合结果随本地运行生成。[汇总指标](metrics.json)", ""]
    (directory/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")
