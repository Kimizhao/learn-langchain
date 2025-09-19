"""DeepSeek文档分析独立示例

这是一个专门用于演示DeepSeek文档分析功能的独立示例。
支持读取本地文档并使用DeepSeek模型进行智能分析。

前置条件：
    pip install -e .
    pip install python-docx  # 用于读取 docx 文件
    pip install python-docx2txt  # 用于读取 doc 文件的备选方案
    export DEEPSEEK_API_KEY="sk-..."

运行：
    python document_analysis_example.py

或者在代码中直接调用：
    from document_analysis_example import analyze_document_with_deepseek
    result = analyze_document_with_deepseek("path/to/document.txt", "分析要求")
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

try:
    from langchain_deepseek import ChatDeepSeek  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "未找到 langchain-deepseek，请先安装依赖: pip install langchain-deepseek"
    ) from e

# Word 文档处理依赖
try:
    from docx import Document as DocxDocument  # type: ignore
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    import docx2txt  # type: ignore
    DOCX2TXT_AVAILABLE = True
except ImportError:
    DOCX2TXT_AVAILABLE = False

DEFAULT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


def read_word_document(file_path: str) -> str:
    """读取 Word 文档内容（.doc 和 .docx）
    
    Args:
        file_path: Word 文档路径
        
    Returns:
        文档文本内容
        
    Raises:
        ImportError: 缺少必要的依赖库
        Exception: 文档读取失败
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    
    if suffix == '.docx':
        # 处理 .docx 文件
        if not DOCX_AVAILABLE:
            raise ImportError(
                "读取 .docx 文件需要安装 python-docx: pip install python-docx"
            )
        
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(file_path)
            
            # 提取所有段落文本
            full_text = []
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    full_text.append(paragraph.text)
            
            # 提取表格文本
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        full_text.append(" | ".join(row_text))
            
            content = "\n".join(full_text)
            
        except Exception as e:
            raise Exception(f"读取 .docx 文件失败: {e}") from e
            
    elif suffix == '.doc':
        # 处理 .doc 文件
        if DOCX2TXT_AVAILABLE:
            try:
                import docx2txt
                content = docx2txt.process(file_path)
            except Exception as e:
                raise Exception(f"读取 .doc 文件失败: {e}") from e
        else:
            # 如果没有 docx2txt，尝试用 python-docx（某些情况下也能处理 .doc）
            if not DOCX_AVAILABLE:
                raise ImportError(
                    "读取 .doc 文件需要安装: pip install python-docx2txt 或 pip install python-docx"
                )
            try:
                from docx import Document as DocxDocument
                doc = DocxDocument(file_path)
                full_text = []
                for paragraph in doc.paragraphs:
                    if paragraph.text.strip():
                        full_text.append(paragraph.text)
                content = "\n".join(full_text)
            except Exception as e:
                raise Exception(f"读取 .doc 文件失败: {e}") from e
    else:
        raise ValueError(f"不支持的 Word 文档格式: {suffix}")
    
    return content


def read_document_content(file_path: str) -> str:
    """读取文档内容

    Args:
        file_path: 文件路径

    Returns:
        文件内容字符串

    Raises:
        FileNotFoundError: 文件不存在
        PermissionError: 没有读取权限
        UnicodeDecodeError: 文件编码无法解析
        ValueError: 不支持的文件类型或文件为空
    """
    path = Path(file_path)

    # 检查文件是否存在
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if not path.is_file():
        raise ValueError(f"路径不是文件: {file_path}")

    # 支持的文本文件扩展名
    supported_extensions = {
        ".txt",
        ".md",
        ".py",
        ".js",
        ".ts",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".csv",
        ".rst",
        ".html",
        ".xml",
        ".sql",
        ".sh",
        ".bat",
        ".doc",    # Word 97-2003 文档
        ".docx",   # Word 2007+ 文档
    }

    if path.suffix.lower() not in supported_extensions:
        supported_list = ", ".join(sorted(supported_extensions))
        raise ValueError(
            f"不支持的文件类型: {path.suffix}。" f"支持的类型: {supported_list}"
        )

    # 检查是否为 Word 文档
    if path.suffix.lower() in {".doc", ".docx"}:
        try:
            content = read_word_document(file_path)
        except Exception as e:
            raise ValueError(f"读取 Word 文档失败: {e}") from e
    else:
        # 处理常规文本文件
        try:
            encodings = ["utf-8", "gbk", "gb2312", "utf-16", "iso-8859-1"]
            for encoding in encodings:
                try:
                    with open(path, encoding=encoding) as f:
                        content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise UnicodeDecodeError(
                    "无法识别文件编码", b"", 0, 1, "尝试了多种编码都失败"
                )

        except PermissionError as e:
            raise PermissionError(f"没有读取文件的权限: {file_path}") from e

    # 检查内容是否为空
    if not content.strip():
        raise ValueError(f"文档内容为空: {file_path}")

    return content


def create_document_analysis_chain(model: str | None = None):
    """创建文档分析推理链"""

    system_prompt = """你是一名专业的文档分析专家。请根据用户的要求仔细分析提供的文档内容。

分析原则：
1. 仔细阅读和理解文档的完整内容
2. 根据用户的具体要求进行针对性分析
3. 保持分析的客观性和准确性
4. 如果文档内容不足以回答用户问题，请明确说明
5. 提供结构化和易于理解的分析结果

请始终用中文回复。"""

    user_prompt = """请分析以下文档：

=== 文档内容开始 ===
{document_content}
=== 文档内容结束 ===

分析要求：{analysis_request}

请根据上述要求对文档进行分析。"""

    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("user", user_prompt)]
    )

    llm = ChatDeepSeek(
        model=model or DEFAULT_MODEL,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0.2,  # 使用较低温度保证分析的准确性
    )

    return prompt | llm | StrOutputParser()


def analyze_document_with_deepseek(
    file_path: str,
    analysis_request: str = "请总结这个文档的主要内容和关键信息",
    model: str | None = None,
    max_retries: int = 3,
) -> str:
    """使用DeepSeek分析文档

    Args:
        file_path: 文档文件路径
        analysis_request: 分析要求
        model: 使用的模型名称
        max_retries: 最大重试次数

    Returns:
        分析结果字符串

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件类型不支持或内容为空
        RuntimeError: API调用失败
    """
    # 检查API密钥
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError(
            "缺少 DEEPSEEK_API_KEY 环境变量。请设置您的DeepSeek API密钥。"
        )

    # 读取文档内容
    try:
        document_content = read_document_content(file_path)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, ValueError) as e:
        raise e

    # 检查文档长度
    content_length = len(document_content)
    if content_length > 200000:  # 约200KB
        print(f"[警告] 文档较大 ({content_length:,} 字符)，处理可能需要较长时间")

    # 创建分析链
    chain = create_document_analysis_chain(model)

    # 执行分析（带重试机制）
    last_error = None
    for attempt in range(max_retries):
        try:
            result = chain.invoke(
                {
                    "document_content": document_content,
                    "analysis_request": analysis_request,
                }
            )
            return result

        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                print(f"[重试] 第 {attempt + 1} 次调用失败，正在重试...")
                continue

    # 所有重试都失败了
    raise RuntimeError(
        f"文档分析失败（重试 {max_retries} 次后仍失败）: {last_error}"
    ) from last_error


def main():
    """主函数 - 演示文档分析功能"""
    load_dotenv()

    print("=== DeepSeek 文档分析示例 ===\n")

    # 检查API密钥
    try:
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise RuntimeError("缺少 DEEPSEEK_API_KEY 环境变量")
    except RuntimeError as e:
        print(f"[配置错误] {e}")
        print("请设置环境变量: export DEEPSEEK_API_KEY='your-api-key'")
        return

    # 获取当前脚本的路径，用作示例文档
    current_file = __file__
    example_doc = Path(__file__).parent / "example_document.md"

    # 选择要分析的文档
    if example_doc.exists():
        target_file = str(example_doc)
        print(f"[使用示例文档] {example_doc.name}")
    else:
        target_file = current_file
        print(f"[使用当前脚本] {Path(current_file).name}")

    # 定义不同的分析任务
    analysis_tasks = [
        {
            "name": "内容总结",
            "request": "请总结这个文档的主要内容，包括核心功能和使用方法",
        },
        {"name": "技术分析", "request": "请分析这个文档中涉及的技术栈和依赖关系"},
        {"name": "结构分析", "request": "请分析这个文档的结构和组织方式，列出主要章节"},
    ]

    # 执行分析任务
    for i, task in enumerate(analysis_tasks, 1):
        print(f"\n--- 任务 {i}: {task['name']} ---")
        print(f"[分析要求] {task['request']}")
        print("[正在分析...]\n")

        try:
            result = analyze_document_with_deepseek(target_file, task["request"])
            print(f"[分析结果]\n{result}")

        except Exception as e:
            print(f"[分析失败] {e}")
            continue

        if i < len(analysis_tasks):
            print("\n" + "=" * 60)

    # 使用说明
    print("\n\n=== 使用说明 ===")
    print("1. 直接调用函数:")
    print("   from document_analysis_example import analyze_document_with_deepseek")
    print('   result = analyze_document_with_deepseek("document.txt", "请分析...")')
    print()
    print("2. 支持的文件类型:")
    print("   .txt, .md, .py, .js, .ts, .json, .yaml, .yml, .toml, .csv")
    print("   .rst, .html, .xml, .sql, .sh, .bat")
    print()
    print("3. 分析示例:")
    print('   - "请总结文档的主要内容"')
    print('   - "这个配置文件的各项参数分别有什么作用？"')
    print('   - "请提取文档中的关键技术信息"')
    print('   - "这段代码的主要功能是什么？"')


if __name__ == "__main__":
    main()
