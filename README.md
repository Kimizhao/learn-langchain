# LangChain + OpenAI GPT-4.1 最小示例

## 1. 环境准备

Python 版本: 3.11+

建议使用 [uv](https://github.com/astral-sh/uv) 或 `pip` 安装依赖。

```bash
# 克隆仓库后，在项目根目录执行
pip install -e .
# 或者如果你安装了 uv (更快)
uv pip install -e .
```

## 2. 设置 OpenAI Key

在项目根目录创建 `.env` 文件：

```
OPENAI_API_KEY="sk-你的Key"
```

或在 shell 中临时导出：

```bash
export OPENAI_API_KEY="sk-你的Key"
```

## 3. 运行示例

```bash
python main.py
```

输出示例（示意）：

```
[输入主题] LangChain 的核心思想
[调用模型] ...
=== 模型回答 ===
1. LangChain 通过标准化接口（LLM、Prompt、Chain、Memory 等）让不同模型与组件之间易于组合。\n2. 它提供可组合的链式调用与工具集成，便于快速构建复杂智能体或工作流。\n3. 通过抽象与生态插件，降低实验成本并提升可维护性。
```

## 4. 代码结构说明

`main.py` 包含：

- `build_chain()`：创建一个 (Prompt -> ChatOpenAI -> 解析) 的最小链
- 载入 `.env` 并检查 `OPENAI_API_KEY`
- 示例主题调用

## 5. 自定义

修改主题：

```python
user_topic = "你想了解的主题"
```

使用不同模型（若账号有访问权限，如 gpt-4o）：

```python
chain = build_chain(model="gpt-4o")
```

调整创造力：在 `ChatOpenAI(..., temperature=0.3)` 修改 `temperature`，范围 0~1。

## 6. 常见问题

1. ImportError: 无法解析导入

- 请确认依赖已安装：`pip install -e .` 或 `uv pip install -e .`

2. 401/403 鉴权错误

- 检查 `OPENAI_API_KEY` 是否正确、是否具备对应模型权限。

3. 网络超时

- 可在创建 `ChatOpenAI` 时添加 `timeout=60`。

## 7. 后续扩展建议

- 增加 Memory（会话记忆）
- 增加工具调用（如搜索、计算）
- 构建多步工作流 / Agent
- 引入本地向量数据库进行 RAG（如 Chroma / FAISS）

## 8. DeepSeek 模型示例

本仓库提供 `deepseek_example.py`，演示如何以 OpenAI 兼容方式调用 DeepSeek（假设其接口兼容 Chat Completions）。

环境变量：

```
DEEPSEEK_API_KEY="sk-你的DeepSeekKey"
DEEPSEEK_BASE_URL="https://api.deepseek.com/v1"  # 若官方提供不同地址请修改
DEEPSEEK_MODEL="deepseek-chat"                   # 可按实际可用模型调整
```

运行：

```bash
python deepseek_example.py
```

输出示例（示意）：

```
[输入主题] DeepSeek 与传统 LLM 区别
[调用 DeepSeek 模型] ...
=== DeepSeek 回答 ===
（模型返回的两句总结）
```

如果报 401：

- 检查密钥是否有效
- 是否有权限访问指定模型
- BASE_URL 是否正确

## 9. 使用 langchain-deepseek Provider （官方封装）

如果你希望使用官方/社区提供的 `langchain-deepseek` 封装（相比手动指定 base_url 更语义化），可以使用仓库中的 `deepseek_langchain_provider_example.py`。

环境变量（与前例一致，`DEEPSEEK_BASE_URL` 在该 Provider 方式可能不是必须，取决于库内部默认值）：

```bash
export DEEPSEEK_API_KEY="sk-你的DeepSeekKey"
export DEEPSEEK_MODEL="deepseek-chat"  # 可选
```

运行：

```bash
python deepseek_langchain_provider_example.py
```

核心差异：

- 通过 `from langchain_deepseek import ChatDeepSeek` 获得模型类
- 不再手动传 `base_url`，内部已封装 DeepSeek API 访问逻辑
- 未来若 DeepSeek 增加专属参数（如推理控制、思维链可视化等）可直接在该类构造参数中支持

两个示例如何选择：

| 场景 | 推荐示例 |
|------|----------|
| 想快速兼容任意 OpenAI 风格后端 | `deepseek_example.py` |
| 想利用 DeepSeek 专属高级特性 | `deepseek_langchain_provider_example.py` |

出现导入错误（ImportError: langchain_deepseek）：

```bash
pip install langchain-deepseek
```

---

## 10. 统一入口脚本 `run_provider.py`

方便通过命令行切换不同 Provider：

```bash
python run_provider.py --provider openai --topic "LangChain 核心" --model gpt-4.1 --temperature 0.2
python run_provider.py --provider deepseek --topic "DeepSeek 与传统 LLM 区别" --model deepseek-chat
python run_provider.py --provider deepseek-sdk --topic "DeepSeek 推理特点"
```

参数：

| 参数 | 必填 | 说明 |
|------|------|------|
| --provider | 是 | openai / deepseek / deepseek-sdk |
| --topic | 是 | 主题文本 |
| --model | 否 | 不传则 openai 用 gpt-4.1，DeepSeek 用环境或 deepseek-chat |
| --temperature | 否 | 采样温度，默认 0.3 |

环境变量：

| Provider | 必需 | 说明 |
|----------|------|------|
| openai | OPENAI_API_KEY | OpenAI API Key |
| deepseek | DEEPSEEK_API_KEY (+ 可选 DEEPSEEK_BASE_URL/DEEPSEEK_MODEL) | OpenAI 兼容调用 |
| deepseek-sdk | DEEPSEEK_API_KEY (+ 可选 DEEPSEEK_MODEL) | Provider 封装 |

错误处理：

- 缺 Key -> 明确报错退出
- 未安装 langchain-deepseek 而用 deepseek-sdk -> 提示安装

可扩展方向：

- `--stream` 流式输出
- `--prompt-file` 外部 prompt 模板
- `--json` 结构化输出

---

## 11. 异步统一入口 `run_provider_async.py`

支持与同步版相同的 provider，并额外支持一次性处理多个主题：

```bash
python run_provider_async.py --provider openai --topic "LangChain 架构" --multi-topics "RAG" "Agent" --temperature 0.2
python run_provider_async.py --provider deepseek --topic "DeepSeek 优势" --multi-topics "对比 OpenAI" "适用场景"
```

说明：

| 特性 | 同步版 | 异步版 |
|------|--------|--------|
| 单主题调用 | ✅ | ✅ |
| 多主题批量 | 手动循环 | `--multi-topics` 并发执行 |
| 并发扩展 | 需手写 | 直接 gather |
| 适合场景 | 简单脚本 | 批量处理 / IO 密集 |

参数新增：

| 参数 | 说明 |
|------|------|
| --multi-topics | 可选，后接多个主题（与 --topic 一并执行） |

输出格式：每个主题分别打印结果；如果某个调用异常，会在对应块显示错误信息。

后续可扩展想法：

- 加入并发速率限制（`asyncio.Semaphore`）
- 增加 `--stream` 以边生成边打印
- 增加 `--save-json output.json` 持久化所有主题结果

---

---
欢迎继续提需求：想加哪个功能？对 LangChain 哪一块更感兴趣？
