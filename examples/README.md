# Ollama + LangChain 对话示例

这个项目演示了如何使用 LangChain 框架与本地 Ollama 服务进行交互，实现文本对话和文件分析功能。

## 🚀 快速开始

### 前提条件

1. **安装 Ollama**

   ```bash
   # macOS
   brew install ollama
   
   # 或从官网下载: https://ollama.ai
   ```

2. **启动 Ollama 服务**

   ```bash
   ollama serve
   ```

3. **下载模型**

   ```bash
   # 推荐使用 llama3.1 模型
   ollama pull llama3.1
   
   # 或者其他模型
   ollama pull llama3
   ollama pull mistral
   ```

4. **安装项目依赖**

   ```bash
   pip install -e .
   ```

### 📁 项目结构

```
examples/
├── ollama_basic_config.py      # 基础配置和连接测试
├── ollama_text_chat.py         # 文本对话功能
├── ollama_file_chat.py         # 文件分析功能
└── ollama_unified_chat.py      # 完整的统一应用
```

## 🛠️ 使用示例

### 1. 基础配置测试

测试 Ollama 连接是否正常：

```bash
cd examples
python ollama_basic_config.py
```

这将测试与 Ollama 服务的连接，确保一切配置正确。

### 2. 文本对话

运行纯文本对话示例：

```bash
python ollama_text_chat.py
```

功能包括：

- 单轮对话演示
- 多轮对话演示
- 交互式聊天界面

### 3. 文件分析

运行文件分析示例：

```bash
python ollama_file_chat.py
```

支持的文件格式：

- `.txt` - 文本文件
- `.md` - Markdown 文件
- `.pdf` - PDF 文档
- `.docx/.doc` - Word 文档

功能包括：

- 文件内容总结
- 结构分析
- 关键点提取
- 自定义问答

### 4. 完整应用

运行统一的对话应用：

```bash
python ollama_unified_chat.py
```

这是一个完整的交互式应用，整合了所有功能。

## 📋 应用功能

### 🗨️ 文本对话命令

- 直接输入问题进行对话
- `/clear` - 清空对话历史
- `/summary` - 查看对话摘要

### 📁 文件操作命令

- `/load <文件路径>` - 加载文件
- `/file <问题>` - 询问关于文件的问题
- `/analyze` - 分析当前文件
- `/summarize` - 总结当前文件
- `/keypoints` - 提取文件关键点
- `/structure` - 分析文件结构

### 🔧 系统命令

- `/mode` - 切换对话模式 (text/file)
- `/status` - 查看当前状态
- `/help` - 显示帮助信息
- `/exit` 或 `/quit` - 退出应用

## ⚙️ 配置选项

可以在代码中修改以下配置：

```python
# 模型配置
model_name = "llama3.1"  # 更改为你安装的模型
base_url = "http://localhost:11434"  # Ollama 服务地址
temperature = 0.7  # 生成文本的随机性 (0-1)
```

## 🔍 使用场景

### 文档分析

- 📚 学术论文总结
- 📄 合同条款分析
- 📝 会议记录整理
- 📖 技术文档解读

### 智能问答

- 💡 技术问题咨询
- 🎯 学习辅导
- 🔍 信息查找
- 💬 日常对话

### 内容创作

- ✍️ 文章创作辅助
- 📋 报告生成
- 🎨 创意构思
- 📊 数据分析

## 🐛 常见问题

### Q: 连接失败怎么办？

A: 确保 Ollama 服务正在运行：

```bash
ollama serve
```

### Q: 模型下载缓慢？

A: 可以使用国内镜像或更换网络环境。

### Q: 文件加载失败？

A: 检查文件路径是否正确，文件格式是否支持。

### Q: 内存不足？

A: 尝试使用更小的模型，如 `ollama pull llama3:8b`。

## 🔧 开发说明

### 添加新的文件格式支持

在 `FileProcessor` 类中添加新的加载器：

```python
def _load_your_format(self, file_path: str) -> str:
    # 实现你的文件加载逻辑
    pass

# 在 __init__ 中注册
self.supported_extensions['.your_ext'] = self._load_your_format
```

### 自定义系统提示词

修改 `system_prompt` 参数来定制 AI 的行为：

```python
system_prompt = "你是一个专业的技术文档分析师..."
```

## 📝 注意事项

1. **性能考虑**: 大文件可能需要较长处理时间
2. **内存使用**: 确保有足够的系统内存运行模型
3. **文件编码**: 支持 UTF-8 和 GBK 编码的文本文件
4. **网络连接**: 首次使用需要下载模型

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

1. Fork 项目
2. 创建功能分支
3. 提交更改
4. 发起 Pull Request

## 📄 许可证

本项目采用 MIT 许可证。详见 LICENSE 文件。

---

🎉 享受与 AI 的对话体验！如有问题，请随时提出 Issue。
