"""LangChain + DeepSeek Chat 模型最小示例

说明：
1. DeepSeek 官方 API (假设兼容 OpenAI 格式)。这里示例使用一个典型兼容的 OpenAI 风格 endpoint。
2. 需要在环境变量里设置：
   DEEPSEEK_API_KEY=你的Key
3. 若 DeepSeek 提供的基地址不同，请修改 BASE_URL。
4. 模型名称示例："deepseek-chat"（请根据真实可用模型调整）。

运行：
    export DEEPSEEK_API_KEY="sk-..."
    python deepseek_example.py

如果你使用 .env 文件：
    DEEPSEEK_API_KEY="sk-..."

依赖：在本项目 pyproject.toml 中已包含 langchain-openai、openai。

注意：此示例假设 deepseek 的 API 满足 OpenAI Chat Completions 兼容接口结构。
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
MODEL_NAME = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


def build_deepseek_chain(model: str | None = None):
    """构建一个调用 DeepSeek Chat 模型的最小链。

    参数：
        model: 指定模型名称，默认为环境变量 DEEPSEEK_MODEL 或 "deepseek-chat"。
    返回：
        可调用链对象，输入 {"topic": "..."}，输出字符串回答。
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一名擅长用简体中文总结的助手。"),
        ("user", "请用 2 句话总结：{topic}")
    ])

    llm = ChatOpenAI(
        base_url=BASE_URL,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        model=model or MODEL_NAME,
        temperature=0.4,
        # 可根据需要添加 timeout=60
    )
    parser = StrOutputParser()
    return prompt | llm | parser


def ensure_api_key():
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError(
            "未找到 DEEPSEEK_API_KEY。请在环境变量或 .env 中设置。"
        )


def main():
    load_dotenv()
    try:
        ensure_api_key()
    except RuntimeError as e:
        print(f"[配置错误] {e}")
        return

    chain = build_deepseek_chain()
    topic = "DeepSeek 与传统 LLM 区别"
    print(f"[输入主题] {topic}")
    print("[调用 DeepSeek 模型] ...")
    try:
        answer = chain.invoke({"topic": topic})
    except Exception as e:
        print(f"[调用失败] {e}")
        return

    print("\n=== DeepSeek 回答 ===")
    print(answer)


if __name__ == "__main__":  # pragma: no cover
    main()
