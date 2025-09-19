"""使用 langchain-deepseek 官方 Provider 的示例

与 `deepseek_example.py`（通过 OpenAI 兼容 base_url 调用）区别：
- 这里直接使用 langchain-deepseek 提供的 `DeepSeek` / `ChatDeepSeek`（取决于库导出）接口
- 更符合后续如果官方拓展特定参数（如 reasoning tokens / special headers）时的模式

新增功能：
- 支持发送本地文档给 DeepSeek 进行推理分析
- 支持多种文本文件格式（.txt, .md, .py, .js, .ts, .json, .yaml, .yml, .toml, .csv）
- 提供文档内容总结、结构分析等多种分析模式

前置：
    pip install -e .
    export DEEPSEEK_API_KEY="sk-..."
可选：
    export DEEPSEEK_MODEL="deepseek-chat"

运行：
    python deepseek_langchain_provider_example.py

使用文档分析功能：
    from deepseek_langchain_provider_example import analyze_document
    result = analyze_document("path/to/document.txt", "请总结文档内容")
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

try:
    # 假设库导出了 ChatDeepSeek；若版本只导出 DeepSeek 则改名即可
    from langchain_deepseek import ChatDeepSeek  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "未找到 langchain-deepseek，请先安装依赖: pip install langchain-deepseek"
    ) from e

DEFAULT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


def read_document(file_path: str) -> str:
    """读取本地文档文件

    Args:
        file_path: 文件路径

    Returns:
        文件内容字符串

    Raises:
        FileNotFoundError: 文件不存在
        PermissionError: 没有读取权限
        UnicodeDecodeError: 文件编码无法解析
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if not path.is_file():
        raise ValueError(f"路径不是文件: {file_path}")

    # 支持的文本文件扩展名
    supported_extensions = {
        '.txt', '.md', '.py', '.js', '.ts', '.json',
        '.yaml', '.yml', '.toml', '.csv'
    }
    if path.suffix.lower() not in supported_extensions:
        supported_list = ', '.join(supported_extensions)
        raise ValueError(f"不支持的文件类型: {path.suffix}。支持的类型: {supported_list}")

    try:
        # 尝试不同的编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16']
        for encoding in encodings:
            try:
                with open(path, encoding=encoding) as f:
                    content = f.read()
                return content
            except UnicodeDecodeError:
                continue

        # 如果所有编码都失败，抛出异常
        raise UnicodeDecodeError("无法识别文件编码", b"", 0, 1, "尝试了多种编码都失败")

    except PermissionError as e:
        raise PermissionError(f"没有读取文件的权限: {file_path}") from e


def build_chain(model: str | None = None):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一名善于压缩信息的中文助理。"),
        ("user", "请用两句话简述：{topic}")
    ])

    llm = ChatDeepSeek(
        model=model or DEFAULT_MODEL,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0.5,
    )
    return prompt | llm | StrOutputParser()


def build_document_analysis_chain(model: str | None = None):
    """构建用于文档分析的推理链"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一名专业的文档分析助理。请仔细分析用户提供的文档内容，\
并根据用户的要求给出准确、全面的分析结果。

分析时请注意：
1. 理解文档的主要内容和结构
2. 识别关键信息和要点
3. 保持客观和准确
4. 根据用户的具体需求提供针对性的分析"""),
        ("user", """请分析以下文档内容：

文档内容：
{document_content}

分析要求：{analysis_request}""")
    ])

    llm = ChatDeepSeek(
        model=model or DEFAULT_MODEL,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0.3,  # 文档分析使用较低的温度保证准确性
    )
    return prompt | llm | StrOutputParser()


def analyze_document(
    file_path: str,
    analysis_request: str = "请总结文档的主要内容",
    model: str | None = None
) -> str:
    """分析本地文档文件

    Args:
        file_path: 文档文件路径
        analysis_request: 分析要求，默认为总结主要内容
        model: 使用的模型，默认使用环境变量配置

    Returns:
        分析结果字符串

    Raises:
        FileNotFoundError: 文件不存在
        PermissionError: 没有读取权限
        UnicodeDecodeError: 文件编码无法解析
        ValueError: 不支持的文件类型
        RuntimeError: API调用失败
    """
    try:
        # 读取文档内容
        document_content = read_document(file_path)

        # 检查文档内容长度
        if len(document_content.strip()) == 0:
            raise ValueError(f"文档内容为空: {file_path}")

        # 如果文档太长，给出警告但继续处理
        if len(document_content) > 100000:  # 约100KB
            print(f"[警告] 文档较大 ({len(document_content)} 字符)，可能影响处理速度")

        # 构建分析链
        chain = build_document_analysis_chain(model)

        # 执行分析
        result = chain.invoke({
            "document_content": document_content,
            "analysis_request": analysis_request
        })

        return result

    except (FileNotFoundError, PermissionError, UnicodeDecodeError, ValueError) as e:
        # 重新抛出文件相关的异常
        raise e
    except Exception as e:
        # 包装其他异常为RuntimeError
        raise RuntimeError(f"文档分析失败: {str(e)}") from e


def ensure_api_key():
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("缺少 DEEPSEEK_API_KEY 环境变量。")


def main():
    load_dotenv()
    try:
        ensure_api_key()
    except RuntimeError as e:
        print(f"[配置错误] {e}")
        return

    # 原有的主题推理功能
    print("=== 1. 基础主题推理演示 ===")
    chain = build_chain()
    topic = "DeepSeek 推理特点"
    print(f"[输入主题] {topic}")
    print("[调用 langchain-deepseek Provider] ...")
    try:
        resp = chain.invoke({"topic": topic})
        print("\n=== DeepSeek Provider 回答 ===")
        print(resp)
    except Exception as e:  # pragma: no cover
        print(f"[调用失败] {e}")
        return

    # 新增的文档分析功能演示
    print("\n\n=== 2. 文档分析功能演示 ===")
    
    # 示例：分析当前文件本身
    current_file = __file__
    print(f"[分析文件] {current_file}")
    
    analysis_requests = [
        "请总结这个Python文件的主要功能和结构",
        "请分析这个文件中定义了哪些主要函数，并简述它们的作用",
        "请识别这个文件使用的主要Python库和技术栈"
    ]
    
    for i, request in enumerate(analysis_requests, 1):
        print(f"\n--- 分析请求 {i} ---")
        print(f"[分析要求] {request}")
        print("[正在分析] ...")
        
        try:
            result = analyze_document(current_file, request)
            print(f"\n[分析结果]\n{result}")
        except Exception as e:
            print(f"[分析失败] {e}")
            continue
    
    # 提示用户如何使用自己的文档
    print("\n\n=== 使用提示 ===")
    print("您可以通过以下方式分析自己的文档：")
    print("1. 调用 analyze_document(file_path, analysis_request)")
    print("2. 支持的文件类型：.txt, .md, .py, .js, .ts, .json, .yaml, .yml, .toml, .csv")
    print("3. 示例：")
    print('   result = analyze_document("path/to/your/document.txt", "请总结文档内容")')
    print('   result = analyze_document("README.md", "这个项目的主要功能是什么？")')
    print('   result = analyze_document("config.json", "请解释这个配置文件的各个参数")')


if __name__ == "__main__":  # pragma: no cover
    main()
