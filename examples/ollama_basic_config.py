"""
Ollama 基础配置和连接示例

这个模块演示如何使用 LangChain 连接到本地 Ollama 服务。
"""

import os

from langchain.schema import HumanMessage
from langchain_ollama import ChatOllama


def get_env(key: str, default: str = "") -> str:
    """从环境变量或 .env 文件获取配置"""
    value = os.getenv(key)
    if value:
        return value
    # 兼容 dotenv 文件
    try:
        from dotenv import load_dotenv

        load_dotenv()
        return os.getenv(key, default)
    except ImportError:
        return default


class OllamaConfig:
    """Ollama 配置管理类"""

    def __init__(
        self,
        model_name: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
    ):
        """
        初始化 Ollama 配置

        Args:
            model_name: 模型名称，默认为 llama3.1
            base_url: Ollama 服务地址，默认为 localhost:11434
            temperature: 温度参数，控制生成文本的随机性
        """
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature

    def create_llm(self) -> ChatOllama:
        """
        创建 Ollama LLM 实例

        Returns:
            ChatOllama: 配置好的 Ollama 聊天模型实例
        """
        return ChatOllama(
            model=self.model_name, base_url=self.base_url, temperature=self.temperature
        )


def test_ollama_connection(config: OllamaConfig) -> bool:
    """
    测试 Ollama 连接

    Args:
        config: Ollama 配置对象

    Returns:
        bool: 连接成功返回 True，否则返回 False
    """
    try:
        llm = config.create_llm()
        # 发送一个简单的测试消息
        response = llm.invoke([HumanMessage(content="Hello, can you hear me?")])
        print(f"✅ Ollama 连接成功！模型响应: {response.content[:50]}...")
        return True
    except Exception as e:
        print(f"❌ Ollama 连接失败: {str(e)}")
        return False


def main():
    """演示基础连接功能"""
    print("🤖 Ollama LangChain 基础配置示例")
    print("=" * 50)

    model_name = get_env("OLLAMA_MODEL", "llama3.1")
    base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434")
    temperature = float(get_env("OLLAMA_TEMPERATURE", "0.7"))

    # 创建配置
    config = OllamaConfig(model_name=model_name, base_url=base_url, temperature=temperature)

    print("📋 配置信息:")
    print(f"   模型: {config.model_name}")
    print(f"   地址: {config.base_url}")
    print(f"   温度: {config.temperature}")
    print()

    # 测试连接
    print("🔗 测试连接...")
    if test_ollama_connection(config):
        print("✅ 可以开始使用 Ollama 进行对话了！")
    else:
        print("❌ 请检查 Ollama 服务是否正常运行")
        print("提示: 使用 'ollama serve' 启动服务")


if __name__ == "__main__":
    main()
