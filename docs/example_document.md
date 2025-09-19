# 示例文档 - LangChain与DeepSeek集成

## 项目概述

本项目演示如何使用LangChain框架与DeepSeek AI模型进行集成，实现文档分析和智能推理功能。

## 主要特性

1. **基础对话功能**：支持与DeepSeek模型进行简单的问答交互
2. **文档分析功能**：能够读取本地文档并进行智能分析
3. **多格式支持**：支持txt、md、py、js、json等多种文本文件格式
4. **错误处理**：完善的异常处理机制，提供友好的错误提示

## 技术栈

- **LangChain**：提供强大的语言模型集成框架
- **DeepSeek API**：先进的AI推理模型
- **Python**：主要开发语言
- **dotenv**：环境变量管理

## 使用方法

### 环境配置

```bash
export DEEPSEEK_API_KEY="your-api-key-here"
export DEEPSEEK_MODEL="deepseek-chat"  # 可选
```

### 基本使用

```python
from deepseek_langchain_provider_example import analyze_document

# 分析文档
result = analyze_document("document.txt", "请总结文档的主要内容")
print(result)
```

## 注意事项

- 确保API密钥配置正确
- 支持的文件大小建议在100KB以内
- 确保文件编码为UTF-8或其他常见编码格式

## 版本信息

- 当前版本：v0.1.0
- 更新日期：2025年9月15日
- 作者：AI助理
