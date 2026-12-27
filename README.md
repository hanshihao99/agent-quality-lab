# Agent Quality Lab

数据交付质检 Agent 项目，包含任务状态管理、数据质量检查和模型效果评测。Python 3.9+。

## 安装与运行

```bash
cd /Users/hanshihao/IdeaPrject/agent-quality-lab
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s agent_lab -p 'test_*.py'
.venv/bin/python -m agent_lab.evaluate
.venv/bin/python -m agent_lab.eval_model --mock
```

`--mock` 只检验工具调用和评测程序，答案直接来自测试夹具，**不是模型效果成绩**。

## DeepSeek API Key 评测

在项目根目录创建 `.env`（已有文件时直接添加对应配置），填入 DeepSeek 平台的 API Key：

```dotenv
DEEPSEEK_API_KEY=你的DeepSeek_API_Key
DEEPSEEK_MODEL=deepseek-flash
```

运行与本地 Ollama 相同的 13 组评测用例：

```bash
.venv/bin/python -m agent_lab.eval_model --deepseek
# 或指定其他已开通的 DeepSeek API 模型
.venv/bin/python -m agent_lab.eval_model --deepseek --model deepseek-v4-pro
```

该模式调用 DeepSeek 的 Responses API，结果写入 `reports/deepseek-<时间>.json`。也可通过环境变量设置 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` 和 `DEEPSEEK_BASE_URL`；环境变量优先于 `.env`。远程 API 评测会产生服务费用。`.env` 和 `reports/` 已被 Git 忽略。接口与模型名参考 [DeepSeek Responses API](https://api-docs.deepseek.com/api/create-response/) 和 [模型列表](https://api-docs.deepseek.com/quick_start/pricing/)。

### 用本地模型模拟带 API Key 的评测

本机 Ollama 提供兼容的 `/v1/responses` 接口。项目附带一个仅监听 `127.0.0.1` 的代理，验证 Bearer Key 后将请求转发给 Ollama。先生成一个仅用于本地的随机 Key，例如 `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`，并在 `.env` 中设置：

```dotenv
DEEPSEEK_API_KEY=刚生成的本地Key
DEEPSEEK_MODEL=deepseek-r1:8b
DEEPSEEK_BASE_URL=http://127.0.0.1:8765/v1
```

在一个终端启动代理，另一个终端运行评测：

```bash
.venv/bin/python -m agent_lab.api_proxy
.venv/bin/python -m agent_lab.eval_model --deepseek
```

以后切换到 DeepSeek 官方 API，停止本地代理，把 `.env` 中这三个值分别换成官方 Key、可用的 API 模型名和 `https://api.deepseek.com`，仍运行同一条 `--deepseek` 评测命令。Key 不能跨服务通用；本地 `deepseek-r1:8b` 与远端模型名也不同。本地兼容接口模拟的是认证与请求流程，评测分数仍反映本地模型的能力。本地模型较难稳定自主调用工具，因此本地 API 路径由程序执行确定性工具，报告标记 `tool_execution_mode=orchestrator`；远端路径仍由模型调用工具。无需模拟认证时，也可继续用 `--local` 直接评测 Ollama。

接入真实 OpenAI API：

```bash
cp .env.example .env
# 在 .env 中填写 OPENAI_API_KEY，或在终端 export OPENAI_API_KEY
.venv/bin/python -m agent_lab.eval_model --live --model gpt-6-luna
```

也可设置 `OPENAI_MODEL` 或用 `--model` 指定其他已开通的模型。真实评测会调用 OpenAI API，产生相应费用；结果默认写入 `reports/live-<时间>.json`。`reports/` 与 `.env` 已加入忽略列表，不要把密钥提交到仓库。没有 Key 时，程序会在发请求前报错。

## 本地 DeepSeek 评测

这台 Mac mini 是 M2、16 GB 统一内存。推荐先用 Ollama 的 `deepseek-r1:8b` 量化版（模型包约 5.2 GB），`1.5b`（约 1.1 GB）适合验证流程，`14b`（约 9 GB）在这台机器上内存余量较小。完整 DeepSeek-V3 模型包约 404 GB，不适合这台机器。模型包大小见 [Ollama 的 DeepSeek-R1 列表](https://ollama.com/library/deepseek-r1/tags)和 [DeepSeek-V3 列表](https://ollama.com/library/deepseek-v3)。

安装 [Ollama](https://ollama.com/download/mac) 后：

```bash
ollama pull deepseek-r1:8b
.venv/bin/python -m agent_lab.eval_model --local --model deepseek-r1:8b
```

如果新项目只需要直接调用本地模型，可向 Ollama 发送 HTTP 请求：

```bash
curl http://127.0.0.1:11434/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-r1:8b",
    "messages": [{"role": "user", "content": "这条评论表达了什么情绪：产品正常送达。"}],
    "stream": false
  }'
```

回答在响应的 `message.content` 中。这里的入参是 Ollama 的对话格式，不是本项目的完整质检批次；程序规则检查、人工预期对比和报告生成由 `eval_model --local` 执行。若使用本项目的带 Key 代理，则向 `http://127.0.0.1:8765/v1/responses` 发送 `Authorization: Bearer <本地Key>`，请求体使用 Responses 格式的 `model` 与 `input` 字段；代理只转发模型请求，不提供批次评测接口。

本地调用使用 Ollama 的 `/api/chat`。在这台机器上，DeepSeek-R1 8B 首次尝试自主工具调用时长时间生成推理内容而没有发出工具调用；因此默认本地模式由程序执行 `get_records` / `check_integrity`，模型专注判断语义错标，并用 JSON Schema 约束输出。报告中的 `tool_execution_mode=orchestrator` 明确标记这一点，工具合规率不代表模型自主工具调用能力。无需 API Key。若模型未安装或服务未启动，命令会在评测前给出错误提示。首次加载模型的延迟会计入该次报告。

为控制无效生成的长尾，首轮最多生成 1536 token；空结果、无效 JSON 或无效样本 ID 才重试一次，重试上限为 2048 token。语义判断与人工答案不同不会触发重试。带本地 Key 的代理模式使用相同的首轮与重试上限。

历史实测（M2、16 GB，`deepseek-r1:8b`，旧版 5 组样本）：最终精确匹配 5/5，首轮成功 4/5，1 次因生成上限耗尽而重试；延迟中位数约 24.7 秒，P95 约 210.3 秒。完整结果见 [本地评测报告](results/local-deepseek-r1-8b.json)。该报告对应旧版数据集，不应直接与扩充后的 13 组成绩比较。样本量仍小，需要重复多轮才能评估稳定性。

最新实测（`deepseek-r1:8b`，13 组样本）：明确要求评论表达与标签相反的情绪，避免将“产品正常送达”等客观事实误判为标签冲突。单次运行 13/13 组精确匹配，问题精确率和召回率均为 100%，无重试。查看 [HTML 报告](results/local-expanded-13-neutral-fix-20261228.html)或 [JSON 数据](results/local-expanded-13-neutral-fix-20261228.json)。这是小样本的单次结果，不代表长期稳定性。

## HTML 报告

已有可直接打开的 [DeepSeek 本地报告](results/local-deepseek-r1-8b.html)和[确定性离线报告](results/offline-baseline.html)。后续任意 JSON 评测报告可这样转换成单文件 HTML：

```bash
.venv/bin/python -m agent_lab.report_html results/local-deepseek-r1-8b.json
.venv/bin/python -m agent_lab.report_html results/local-deepseek-r1-8b.json -o results/custom-report.html
```

页面包含总体指标、逐用例输入记录、人工预期、程序规则检查结果、模型语义判断结果、最终合并问题、状态与耗时、重试错误及工具轨迹。程序规则是代码按固定条件检查缺字段、重复 ID 和来源版本；模型负责评论情绪与标签是否明显冲突。空问题列表表示已检查输入但没有发现问题。新生成的 JSON 报告也分别保存规则和语义结果，HTML 离线打开无需联网；文本已做 HTML 转义。
每条检出问题还显示可核对的输入证据：规则问题展示缺失字段、重复次数或版本比较；语义问题展示评论原文和已有标签。本地模型对每条语义冲突返回样本 ID 和简短判断理由，报告将模型理由与输入证据分开显示。旧报告没有保存模型理由时会注明未记录。
HTML 将 `positive` / `negative` 和已知问题类型显示为中文；JSON 保留原始代码值，供程序对比和自动化处理。

## Agent 做什么

`agent_lab/model_agent.py` 使用官方 Python SDK 的 Responses API。模型面对一个批次 ID，需要先调用 `get_records` 读取记录，再调用 `check_integrity` 获取必填字段、重复 ID 和版本问题，然后输出结构化质检报告。模型负责判断评论语义和标签是否冲突。代码限制工具白名单、参数、重复调用和轮数，并记录调用轨迹、延迟和 token 用量。

`agent_lab/local_agent.py` 实现本地混合质检流程，结果交给相同的 `eval_model.py` 评分。文件中也保留实验性的 `OllamaToolCallingAgent`，用于单独观察小模型自主工具调用表现。接口格式参考 Ollama 的 [工具调用](https://docs.ollama.com/capabilities/tool-calling) 和 [结构化输出](https://docs.ollama.com/capabilities/structured-outputs) 文档。

`agent_lab/quality_agent.py` 是原先的确定性规划器，用来演示任务排队、运行、重试、幂等和故障恢复。`agent_lab/evaluate.py` 对它做 5 组、30 项离线检查，按任务状态、数据质量和结果正确性分别输出通过率。

## 模型效果评测

`agent_lab/model_cases.json` 有 13 组人工指定的期望结果：干净批次、缺字段/重复/版本漂移、正反方向的语义错标、中性描述、否定表达、混合错误，以及评论文本中的指令注入。`eval_model.py` 对每组调用真实模型，并输出：

- 问题集合精确匹配率、问题级 precision/recall、通过/失败判定准确率。
- 工具调用合规率、未关联样本的问题数、任务成功率。
- 延迟中位数/P95、输入/输出 token 总量，以及每组用例的预期与实际结果。
- 数据集和提示词 SHA-256，便于对比模型或提示词版本。

默认发布门槛为成功率 100%、工具合规率 100%、精确匹配率至少 80%；可用 `--min-exact` 调整。样本集较小，只适合学习与初步回归，不代表生产质量。`--mock` 报告和 `--live` 报告必须分开看。

问题精确率（precision）= 正确检出的问题数 / 所有检出的问题数；问题召回率（recall）= 正确检出的问题数 / 人工标注的应检出问题数。一个“问题”由问题类型和样本 ID 共同确定。`verdict_accuracy` 是每组通过/失败判定正确的比例；`exact_match_rate` 更严格，要求整组问题集合与人工预期完全一致且运行成功。若分母为零，当前程序把对应 precision 或 recall 记为 1.0；解读时应同时看用例中的正例数量。

项目使用的接口格式参考 [OpenAI 快速开始](https://developers.openai.com/api/docs/quickstart)、[函数调用](https://developers.openai.com/api/docs/guides/function-calling) 和 [结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs)。

后续练习见 [学习清单](agent_lab/STUDY_PLAN.md)。
