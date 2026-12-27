# 本地模型评测记录

`local-deepseek-r1-8b.json` 是在 Mac mini M2、16 GB 统一内存上，使用 Ollama `deepseek-r1:8b` 跑出的真实本地报告。数据集为 `agent_lab/model_cases.json` 中的 5 组演示样本。

同目录的 `local-deepseek-r1-8b.html` 是该 JSON 的浏览器版；`offline-baseline.html` 对应确定性离线评测。

最终结果：5/5 组精确匹配，问题级 precision/recall 均为 1.0；首轮成功率 4/5，一次“干净批次”用例在生成 2048 token 后未输出 JSON，自动重试成功。耗时中位数 24.7 秒，P95 210.3 秒。`tool_execution_mode=orchestrator` 表示两个确定性工具由程序调用，不能将工具合规率解释为模型自主工具调用准确率。

首轮与第二轮未启用重试时均为 4/5，但失败发生在不同样本上，说明该小模型的输出稳定性是当前主要风险。这个 5 组数据集不能代表生产环境；扩大样本和重复运行后再比较模型或提示词版本。

`local-expanded-13-neutral-fix-20261228.json` 与同名 HTML 是扩充至 13 组后的单次评测记录。模型对标签冲突返回逐条理由，并把客观事实描述视为中性；此次 13/13 组精确匹配，问题级 precision/recall 均为 1.0，无重试。报告保留输入样本、人工预期、规则与模型判断、模型理由及耗时，便于复核。这一次的 100% 不代表后续运行或新数据也能达到相同结果。
