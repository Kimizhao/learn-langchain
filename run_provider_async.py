"""异步统一入口脚本：使用 async/await 方式调用不同 Provider

支持 provider：
- openai        -> ChatOpenAI (langchain-openai)
- deepseek      -> ChatOpenAI + base_url (OpenAI 兼容)
- deepseek-sdk  -> ChatDeepSeek (langchain-deepseek)

示例：
    python run_provider_async.py --provider openai --topic "LangChain 核心"
    python run_provider_async.py --provider deepseek --topic "DeepSeek 与传统 LLM 区别"
    python run_provider_async.py --provider deepseek-sdk --topic "DeepSeek 推理特点"

与同步版本差异：
- 使用 chain.ainvoke / await 获取结果
- main 使用 asyncio.run
- 便于未来并发扩展（例如 gather 多主题）
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# ========== 构建各 Provider 的链 ==========

def build_openai_chain(model: str, temperature: float):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一名简洁、专业且使用中文回答的助理。"),
        ("user", "请用 3 句话概述：{topic}")
    ])
    llm = ChatOpenAI(model=model, temperature=temperature)
    return prompt | llm | StrOutputParser()


def build_deepseek_chain(model: str, temperature: float):
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一名擅长用简体中文总结的助手。"),
        ("user", "请用 2 句话总结：{topic}")
    ])
    llm = ChatOpenAI(
        base_url=base_url,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        model=model,
        temperature=temperature,
    )
    return prompt | llm | StrOutputParser()


def build_deepseek_sdk_chain(model: str, temperature: float):
    try:
        from langchain_deepseek import ChatDeepSeek  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "未安装 langchain-deepseek，请先执行: pip install langchain-deepseek"
        ) from e

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一名善于压缩信息的中文助理。"),
        ("user", "请用两句话简述：{topic}")
    ])
    llm = ChatDeepSeek(
        model=model,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=temperature,
    )
    return prompt | llm | StrOutputParser()


PROVIDER_BUILDERS: dict[str, Callable[[str, float], Any]] = {
    "openai": build_openai_chain,
    "deepseek": build_deepseek_chain,
    "deepseek-sdk": build_deepseek_sdk_chain,
}

# ========== 校验密钥 ==========

def ensure_keys(provider: str):
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("缺少 OPENAI_API_KEY。")
    elif provider in {"deepseek", "deepseek-sdk"}:
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise RuntimeError("缺少 DEEPSEEK_API_KEY。")
    else:
        raise RuntimeError(
            f"未知 provider: {provider}. 可选值: {', '.join(PROVIDER_BUILDERS)}"
        )


# ========== 参数解析 ==========

def parse_args(argv: list[str]):
    parser = argparse.ArgumentParser(description="异步 LLM Provider 运行入口")
    parser.add_argument(
        "--provider",
        required=True,
        choices=list(PROVIDER_BUILDERS.keys()),
        help="选择提供方",
    )
    parser.add_argument("--topic", required=True, help="要总结/概述的主题")
    parser.add_argument("--model", help="模型名称（不传则用默认）")
    parser.add_argument("--temperature", type=float, default=0.3, help="采样温度 (0~1)")
    parser.add_argument(
        "--multi-topics",
        nargs="*",
        help="可选：批量主题（与 --topic 共同存在时，会额外处理这些主题）",
    )
    return parser.parse_args(argv)


# ========== 异步执行主逻辑 ==========

async def run_single(chain, topic: str):  # type: ignore[no-untyped-def]
    return await chain.ainvoke({"topic": topic})


async def async_main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv or sys.argv[1:])
    provider = args.provider

    model = (
        args.model
        if args.model
        else ("gpt-4.1" if provider == "openai" else os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    )

    try:
        ensure_keys(provider)
    except RuntimeError as e:
        print(f"[配置错误] {e}")
        return 1

    chain = PROVIDER_BUILDERS[provider](model, args.temperature)

    topics = [args.topic]
    if args.multi_topics:
        topics.extend(args.multi_topics)

    print(f"[Provider] {provider}")
    print(f"[Model] {model}")
    print(f"[Topics] {', '.join(topics)}")

    tasks = [run_single(chain, t) for t in topics]
    print("[异步调用中] ...")
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as e:  # pragma: no cover
        print(f"[调用失败] {e}")
        return 2

    for t, r in zip(topics, results, strict=True):
        print("\n=== 结果 ===")
        print(f"主题: {t}")
        if isinstance(r, Exception):
            print(f"错误: {r}")
        else:
            print(r)

    return 0


def main():  # 同步入口包装
    exit_code = asyncio.run(async_main())
    return exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
