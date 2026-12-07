from pathlib import Path

from .routing import budget_name


def plot_frontier(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    cfg, runs = report["config"], report["funnel"]
    budgets = sorted(cfg["budgets"])
    cascade = [runs[budget_name(b)] for b in budgets]
    expert, primary = runs["expert_only"], runs[report["policy"]["primary"]]
    with plt.rc_context({"font.size": 10, "svg.hashsalt": "sms-risk", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        for ax, metric, title in zip(axes, ("f1", "ms_per_1000"), ("Spam F1", "Wall time per 1,000 SMS (ms)")):
            ax.plot([s["expert_rate"] for s in cascade], [s[metric] for s in cascade],
                    color="#226a73", marker="o", ms=4, label="Cascade")
            ax.scatter([primary["expert_rate"]], [primary[metric]], marker="D", s=52,
                       color="#d3812c", label=f"Primary ({cfg['primary_budget']:.0%} cap)", zorder=3)
            ax.scatter([1], [expert[metric]], marker="s", s=38, color="#343f59", label="BERT only")
            ax.set_title(title, loc="left", weight="bold")
            ax.set_xlabel("Share of SMS processed by BERT")
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=.25)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].set_ylim(bottom=0)
        axes[1].legend(frameon=False, fontsize=8)
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


def render(report, directory: Path):
    cfg, data = report["config"], report["cleaning"]
    policy, results = report["policy"], report["funnel"]
    main, expert = results[policy["primary"]], results["expert_only"]
    feedback = report["feedback"]
    split_names = dict(train="训练", feedback="反馈池", validation="验证", test="测试")
    version_names = dict(v0="初版", random="随机复核回训", feedback="不确定样本回训")
    fcut = policy["policies"][policy["primary"]]["fast_cut"]
    ecut = policy["policies"][policy["primary"]]["expert_cut"]
    lines = [
        "# 短信风险识别实验报告", "",
        f"主实验预设 BERT 预算为 **{cfg['primary_budget']:.0%}**。在 {main['n']:,} 条独立测试短信中，"
        f"轻模型直接判定 {main['n']-main['expert_items']} 条，BERT 复判 {main['expert_items']} 条。"
        f"垃圾短信精确率 **{main['precision']:.2%}**，召回率 **{main['recall']:.2%}**，F1 **{main['f1']:.2%}**。",
        "", "## 数据与切分", "",
        f"读取 {data['raw_rows']:,} 行，剔除无效行 {data['invalid_rows']} 条、标签冲突行 {data['conflict_rows']} 条，"
        f"合并规范化重复行 {data['duplicate_rows']} 条。保留 {data['clean_rows']:,} 条，"
        f"分属 {data['families']:,} 个模板组，其中 {data['multi_message_families']} 组包含多条短信。"
        "依据规范化词序列和长文本词三元组相似度归组。每个模板组仅进入一个分区。",
        "", "| 分区 | 短信 | 垃圾短信 | 模板组 |", "|---|---:|---:|---:|"]
    for key in split_names:
        item = report["splits"][key]
        lines.append(f"| {split_names[key]} | {item['n']} | {item['spam']} | {item['families']} |")
    source = "语料已有标签回放" if feedback["source"] == "uci_label_replay" else "导入的复核 CSV"
    lines += ["", "## 反馈回训", "",
              f"反馈标签来源为{source}。初版按距 0.5 的距离对反馈池排序，本轮复核 {feedback['reviewed']} 条。"
              f"其中误报 {feedback['active_outcomes'].get('FP', 0)} 条、漏报 {feedback['active_outcomes'].get('FN', 0)} 条。"
              f"等量随机复核找到误报 {feedback['random_outcomes'].get('FP', 0)} 条、漏报 "
              f"{feedback['random_outcomes'].get('FN', 0)} 条。两种回训共享训练集与错例权重 {cfg['error_weight']:g}。",
              "", "三组轻模型统一使用 0.50 判定阈值。AP 为垃圾短信的平均精确率。",
              "", "| 轻模型 | 验证 F1 | 测试精确率 | 测试召回率 | 测试 F1 | 测试 AP | 误报 / 漏报 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, title in version_names.items():
        s, v = report["ablation_at_050"][key], report["validation_at_050"][key]
        lines.append(f"| {title} | {v['f1']:.2%} | {s['precision']:.2%} | {s['recall']:.2%} | "
                     f"{s['f1']:.2%} | {s['average_precision']:.2%} | {s['fp']} / {s['fn']} |")
    lines += ["", f"按验证集 F1 选用的轻模型为**{version_names[policy['fast_version']]}**。"
              f"两级分类器再分别用验证集选定工作阈值 {fcut:.3f} 和 {ecut:.3f}。阈值和主预算冻结后统一评测。",
              "", "## 推理漏斗与成本", "",
              f"以每 {cfg['window']} 条为一窗，最接近轻模型工作阈值的短信优先复判。"
              "末窗按实际条数向下取整。全量 BERT 对照直接运行专家模型。",
              "", "| BERT 预算 | 复判条数 | 精确率 | 召回率 | F1 | 误报 / 漏报 | 毫秒 / 千条 | 估算元 / 万条 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, title in [(budget_name(b), f"{b:.0%}") for b in cfg["budgets"]] + [("expert_only", "全量 BERT")]:
        s = results[name]
        lines.append(f"| {title} | {s['expert_items']} | {s['precision']:.2%} | {s['recall']:.2%} | "
                     f"{s['f1']:.2%} | {s['fp']} / {s['fn']} | {s['ms_per_1000']:.2f} | "
                     f"{s['estimated_cny_per_10000']:.6f} |")
    env = report["environment"]
    lines += ["", f"主预算下，轻模型直接放行 {main['direct_ham']} 条、判为垃圾 {main['direct_spam']} 条。"
              f"复判后 BERT 放行 {main['expert_ham']} 条、判为垃圾 {main['expert_spam']} 条。"
              f"全量 BERT 和主策略的实测耗时之比为 {expert['ms_per_1000']/main['ms_per_1000']:.2f} 倍。",
              "", f"计时环境为 {env['os']} / {env['machine']}，PyTorch 使用 {cfg['cpu_threads']} 个 CPU 线程。"
              f"所有策略先预热，再以打乱的策略顺序各跑完整测试集 {cfg['benchmark_repeats']} 次，取墙钟中位数。"
              "计时覆盖规范化文本的向量化、分词、路由和前向推理。下载、读盘、训练、模型加载和文本规范化另计。"
              f"金额列按假设的单机 {cfg['worker_cny_per_hour']:g} 元/小时乘运行时长折算，仅供情景估算。",
              "", "![各预算的垃圾短信 F1 和本地每千条耗时](cost-quality.svg)",
              "", "## 成对比较", "",
              "按测试模板组成对重采样已记录的预测，保留当次推理的路由结果。区间描述固定模型在测试样本上的差异，单位为 F1 百分点。",
              "", "| 比较（前者减后者） | 差值 | 95% 区间 |", "|---|---:|---:|"]
    comparisons = dict(feedback_vs_v0="反馈回训 − 初版", feedback_vs_random="反馈回训 − 随机复核",
                       primary_vs_expert="主策略 − 全量 BERT", primary_vs_fast="主策略 − 全量轻模型")
    for key, title in comparisons.items():
        s = report["paired_f1"][key]
        lines.append(f"| {title} | {s['delta']*100:+.2f} | [{s['low']*100:+.2f}, {s['high']*100:+.2f}] |")
    lines += ["", "## 主策略的错例切片", "", "一条短信可同时属于多个切片。分母为零的指标记作「—」。", "",
              "| 切片 | 短信 | 垃圾短信 | 误报 | 漏报 | 精确率 | 召回率 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    slices = dict(short_6_words="最多六个词", contact_or_url="含联系方式或网址", currency="含货币符号", other="其余短信")
    for key, s in report["slices"].items():
        precision = "—" if s["precision"] is None else f"{s['precision']:.2%}"
        recall = "—" if s["recall"] is None else f"{s['recall']:.2%}"
        lines.append(f"| {slices[key]} | {s['n']} | {s['positives']} | {s['fp']} | {s['fn']} | "
                     f"{precision} | {recall} |")
    lines += ["", "## 复核口径", "",
              "本次评测使用历史英文公开语料。复核队列、训练及测试模板分配、各策略逐条预测和误判文本可在本地运行目录中查看。"
              "真实短信流量、人工复核用时及运营商账单需要业务数据另行测量。",
              "", "模型版本、语料指纹、训练损失、切分指纹以及每轮计时保存在同目录。[实验记录](metrics.json)。",
              ""]
    (directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    chart = directory / "cost-quality.svg"
    plot_frontier(report, chart)
    lines = chart.read_text(encoding="utf-8").splitlines()
    chart.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
