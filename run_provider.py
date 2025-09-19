"""统一入口脚本：通过命令行参数选择不同的 LLM Provider

支持：
- openai        -> 使用 OpenAI 官方（通过 langchain-openai 的 ChatOpenAI）
- deepseek      -> 使用 OpenAI 兼容 API 方式访问 DeepSeek (参见 deepseek_example.py 思路)
- deepseek-sdk  -> 使用 langchain-deepseek Provider (参见 deepseek_langchain_provider_example.py)

示例：
    python run_provider.py --provider openai --topic "LangChain 核心" \
        --model gpt-4.1 --temperature 0.2

    python run_provider.py --provider deepseek --topic "DeepSeek 与传统 LLM 区别" \
        --model deepseek-chat

    python run_provider.py --provider deepseek-sdk --topic "DeepSeek 推理特点"

环境变量：
    OPENAI_API_KEY          （OpenAI 模型）
    DEEPSEEK_API_KEY        （DeepSeek 两种模式都需要）
    DEEPSEEK_BASE_URL       （仅 deepseek 兼容模式可用，默认 https://api.deepseek.com/v1）
    DEEPSEEK_MODEL          （可选，deepseek / deepseek-sdk）

注意：
    未设置必须的 Key 时会给出清晰错误信息。
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# deepseek-sdk (langchain-deepseek) 可能不是必装，延迟导入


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


def parse_args(argv: list[str]):
    parser = argparse.ArgumentParser(description="统一 LLM Provider 运行入口")
    parser.add_argument(
        "--provider",
        required=True,
        choices=list(PROVIDER_BUILDERS.keys()),
        help="选择提供方",
    )
    parser.add_argument("--topic", required=True, help="要总结/概述的主题")
    parser.add_argument("--model", help="模型名称（不传则用默认）")
    parser.add_argument("--temperature", type=float, default=0.3, help="采样温度 (0~1)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    load_dotenv()
    args = parse_args(argv or sys.argv[1:])

    provider = args.provider

    # 默认模型逻辑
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

    builder = PROVIDER_BUILDERS[provider]
    chain = builder(model, args.temperature)

    print(f"[Provider] {provider}")
    print(f"[Model] {model}")
    print(f"[Topic] {args.topic}")
    print("[调用中] ...")

    try:
        result = chain.invoke({"topic": args.topic})
    except Exception as e:  # pragma: no cover
        print(f"[调用失败] {e}")
        return 2

    print("\n=== 输出 ===")
    print(result)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
