"""最简 LangChain + OpenAI GPT-4.1 示例。

运行前请：
1. 在项目根目录创建 .env 文件，写入：
   OPENAI_API_KEY="sk-..."
2. 安装依赖：
   uv pip install -e .  (或  pip install -e .)

示例功能：
 - 使用 langchain-openai 的 ChatOpenAI 调用 gpt-4.1
 - 构建一个简单链：系统提示 + 用户输入
 - 打印模型回复
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def build_chain(model: str | None = None):
    """构建一个最简单的 (Prompt -> LLM -> Parse) 链。

    model: 可覆盖模型名称，默认使用 gpt-4.1
    返回：可调用对象，传入 {"topic": "..."} 获得字符串回答
    """
    model_name = model or "gpt-4.1"

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一名简洁、专业且使用中文回答的助理。"),
            ("user", "请用 3 句话概述：{topic}")
        ]
    )

    llm = ChatOpenAI(model=model_name, temperature=0.3)
    parser = StrOutputParser()
    chain = prompt | llm | parser
    return chain


def ensure_api_key():
    """确保 OPENAI_API_KEY 存在，否则给出清晰提示。"""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "未检测到 OPENAI_API_KEY 环境变量。请在项目根目录创建 .env 文件并写入\n"
            "OPENAI_API_KEY=你的Key，然后重新运行。"
        )


def main():
    load_dotenv()  # 允许 .env 中的变量被读取
    try:
        ensure_api_key()
    except RuntimeError as e:
        print(f"[配置错误] {e}")
        return

    chain = build_chain()

    user_topic = "LangChain 的核心思想"  # 可改成 input("请输入主题: ")
    print(f"[输入主题] {user_topic}")

    print("[调用模型] ...")
    try:
        answer = chain.invoke({"topic": user_topic})
    except Exception as e:  # 捕获网络或鉴权错误
        print(f"[调用失败] {e}")
        return

    print("\n=== 模型回答 ===")
    print(answer)


if __name__ == "__main__":  # pragma: no cover - 直接运行入口
    main()
