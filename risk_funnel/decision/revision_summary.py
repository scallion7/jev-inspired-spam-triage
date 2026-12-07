from .revision import PRIMARY, SOURCE_ONLY


NAMES = {
    "before_feedback":"原两层，回训前", "lora_2L":"原两层，回训后", "lora_4L":"原四层双题",
    "word_lr_rule":"原词模型与规则", "lora_4L_policy":"原四层风险分数与规则",
    SOURCE_ONLY[0]:"四层风险模型，无反馈", SOURCE_ONLY[1]:"四层风险模型，原反馈",
    SOURCE_ONLY[2]:"四层风险模型，随机反馈", SOURCE_ONLY[3]:"四层风险模型，风险不确定性反馈",
    "word_active_feedback":"词模型，相同短信训练行", "word_comment_adapted":"词模型，加入留言",
    PRIMARY:"四层风险模型，加入留言",
}


def render(report, path):
    m, d, pairs = report["metrics"], report["diagnosis"], report["paired"]
    ext, sms = m["external_all"], m["test"]
    old, word = ext["lora_4L"], ext["word_lr_rule"]
    a, b = sms["before_feedback"], sms["lora_2L"]
    scenario = pairs["test"]["before_feedback__lora_2L"]
    chosen = d["admitted"]
    cues = d["promotion_terms"]
    lines = ["# 高置信错例、反馈回训与跨视频复测", "",
             "两题全对要求风险和处置同时正确。风险参考答案来自语料标注。发送者关系由项目模拟，处置按已知策略生成。",
             "", "## 为什么四层模型在留言上低于词模型", "",
             f"原四层在 {old['records']:,} 条留言上两题全对 {old['joint_correct']} 条，词模型加规则答对 "
             f"{word['joint_correct']} 条。只看风险，四层答对 {old['tp']+old['tn']} 条，词模型答对 "
             f"{word['tp']+word['tn']} 条。四层另有 {old['route_only']} 条风险正确、处置错误，直接按策略处置可恢复这些记录。",
             "",
             f"四层漏掉 {old['fn']} 条垃圾留言，其中 {old['high_fn']} 条的正常类概率达到 0.90。"
             f"正常留言中，{old['fp']} 条被误判为垃圾，其中 {old['high_fp']} 条达到同一置信阈值。"
             f"短信训练区的垃圾样本有 {cues['sms_train']['containing']}/{cues['sms_train']['spam']} 条命中订阅、频道、"
             f"求看作品等诊断用词，留言有 {cues['comments']['containing']}/{cues['comments']['spam']} 条命中。"
             "这些词只用于统计样例分布。",
             "",
             f"高置信漏报中，{d['high_confidence_slices'].get('false_negative/promotion',0)} 条包含这组推广用词。"
             f"高置信误报中，{d['high_confidence_slices'].get('false_positive/view_counter',0)} 条包含观看次数和数字标记。"
             "样例文字、预测方向和概率保存在本地运行目录的 prior-high-confidence-risk-errors.csv。",
             "", "## 为什么加回错例后短信全对率持平", "",
             f"原模型的反馈池有 {d['pool']['n']} 条。被采纳的 {chosen['n']} 条中，"
             f"{chosen['errors'].get('route_only',0)} 条只错处置，{chosen['errors'].get('both',0)} 条两题都错，"
             f"{chosen['errors'].get('risk_only',0)} 条只错风险。"
             f"{chosen['blocked_ham']} 条是被屏蔽发送者的正常短信，其处置固定为隔离。原训练把反馈行与同类旧样本同权混合。",
             "",
             f"在相同的 {a['records']:,} 条短信上，第二轮改对 {scenario['gains']} 条，同时改错 {scenario['losses']} 条。"
             f"风险正确但处置错误从 {a['route_only']} 条变为 {b['route_only']} 条，而风险错从 {a['fp']+a['fn']} 条变为 "
             f"{b['fp']+b['fn']} 条。两轮使用相同基座重新训练，加入反馈也会改变批次和梯度。单次对照能定位净变化，"
             "无法将某一条测试误判归因于某一条训练短信。",
             "",
             f"改对的记录中有 {d['changed_sms_slices'].get('corrected/unknown/spam',0)} 条是陌生发送者的垃圾短信。"
             f"改错的记录中有 {d['changed_sms_slices'].get('regressed/saved/spam',0)} 条是已保存联系人发来的垃圾短信，"
             "按业务规范应进入复核。每条变化的两题答案保存在 prior-feedback-changes.csv。",
             "", "## 固定协议后的本地重跑", "",
             "四层 BERT-Mini 的 LoRA 专门学习文本风险，只读取两项风险规范。代码将两项风险概率按发送者策略映射为三项处置概率。"
             "短信训练使用同一基座、种子、学习率和五轮训练。所有反馈组使用相同入训条数。"
             "随机组和不确定性组先排队，对有治理结论的记录才采用训练标签。",
             "", "| 入训反馈策略 | 经过治理的候选 | 实际入训 | 入训中首轮风险判错 |", "|---|---:|---:|---:|"]
    for key,title in (("random","随机"),("uncertain","风险不确定性")):
        f = report["feedback_selection"][key]
        lines.append(f"| {title} | {f['examined']} | {f['admitted']} | {f['reference_risk_errors']} |")
    lines += ["", "### 只用短信标签", "",
              "| 模型 | 短信两题全对 | 全部留言两题全对 | 全部留言垃圾召回 |",
              "|---|---:|---:|---:|"]
    for name in ("word_lr_rule","lora_4L","lora_4L_policy",*SOURCE_ONLY,"word_active_feedback"):
        lines.append(f"| {NAMES[name]} | {sms[name]['joint_accuracy']:.2%} | {ext[name]['joint_accuracy']:.2%} | "
                     f"{ext[name]['spam_recall']:.2%} |")
    v = report["video_counts"]
    lines += ["", "### 允许少量留言标注", "",
              f"从 Psy 与 Katy Perry 两个视频各固定抽取 128 条不同模板，共 {v['support']} 条提供训练标签。"
              f"LMFAO 的 {v['calibration']} 条只用于概率温度校准。Eminem 与 Shakira 的 {v['test']} 条作共同留出集。"
              "按视频分区后，跨区的相同作者和相似模板从较低优先级分区移除。两种模型使用完全相同的训练行，"
              "每轮每条训练留言出现三次。风险最高概率对应的类别直接作为判定。",
              "", "| 模型 | 短信两题全对 | 留出留言两题全对 | 留出留言垃圾召回 | 留出留言风险 ECE | 高置信漏报数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in ("lora_4L","word_lr_rule","lora_4L_policy",SOURCE_ONLY[3],"word_active_feedback","word_comment_adapted",PRIMARY):
        z = m["external"][name]
        lines.append(f"| {NAMES[name]} | {sms[name]['joint_accuracy']:.2%} | {z['joint_accuracy']:.2%} | "
                     f"{z['spam_recall']:.2%} | {z['risk_ece']:.3f} | {z['high_fn']} |")
    cohort = d["held_prior_high_fn"]
    lines += ["", f"追踪原四层在这两个留出视频上的 {cohort['n']} 条高置信漏报。新版正确识别出 "
              f"{cohort['now_caught']} 条垃圾留言，另有 {cohort['still_high_fn']} 条仍被高置信判为正常。"]
    probe = d.get("view_counter_probe")
    if probe:
        lines += ["", f"对原模型另做了一个输入对照。{probe['rows']} 条留言同时含观看次数和电话占位符，将电话标记换成普通数字标记，"
                  f"其中 {probe['ham']} 条正常留言的误报从 {probe['false_positives_before']} 条变为 "
                  f"{probe['false_positives_after']} 条。其余文本、模型权重及处置策略固定。"]
    lines += ["", "### 在相同行上逐条配对", "",
              "| 数据 | 先前 → 对照 | 改对 | 改错 | 全对率差（百分点） | 模板组 bootstrap 95% 区间（百分点） |",
              "|---|---|---:|---:|---:|---:|"]
    for part, src, dest in (("external_all","word_lr_rule","lora_4L"),("test","before_feedback","lora_2L"),
                            ("test",SOURCE_ONLY[0],SOURCE_ONLY[1]),("test",SOURCE_ONLY[2],SOURCE_ONLY[3]),
                            ("test",SOURCE_ONLY[3],PRIMARY),("external",SOURCE_ONLY[3],PRIMARY),
                            ("external","word_comment_adapted",PRIMARY)):
        z = pairs[part][src+"__"+dest]
        lo,hi = z["family_bootstrap_95"]
        title = {"test":"短信","external":"两视频留出","external_all":"全部留言"}[part]
        lines.append(f"| {title} | {NAMES[src]} → {NAMES[dest]} | {z['gains']} | {z['losses']} | "
                     f"{z['delta']*100:+.2f} | [{lo*100:+.2f}, {hi*100:+.2f}] |")
    lines += ["", "本次先检查了旧版在完整留言集上的错例，再固定方案。两视频留出结果是带目标域标注的回顾性评测。"
              "置信区间在当前视频内以模板为单位配对重采样，只描述这些样本上的不确定性。"
              "所有表格中的神经模型使用 FP32。原始逐条预测、训练清单、校准记录和两个精度的导出模型随本地运行生成。"
              "[机器可读结果](metrics.json)", ""]
    path.write_text("\n".join(lines),encoding="utf-8")
