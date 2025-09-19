"""
Ollama 文本对话示例

本示例演示如何通过 LangChain + Ollama 实现多轮文本对话。
"""
import os
from langchain_ollama import ChatOllama
from langchain.schema import HumanMessage, SystemMessage, AIMessage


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


def main():
    model_name = get_env("OLLAMA_MODEL", "llama3.1")
    base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434")
    temperature = float(get_env("OLLAMA_TEMPERATURE", "0.7"))

    print(f"🤖 使用模型: {model_name}")
    print(f"🔗 服务地址: {base_url}")
    print("输入 exit 退出，输入 clear 清空历史。\n")

    llm = ChatOllama(model=model_name, base_url=base_url, temperature=temperature)
    system_prompt = "你是一个友好且乐于助人的AI助手。"
    history = [SystemMessage(content=system_prompt)]

    while True:
        user_input = input("您: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break
        if user_input.lower() == "clear":
            history = [SystemMessage(content=system_prompt)]
            print("历史已清空。\n")
            continue
        history.append(HumanMessage(content=user_input))
        try:
            response = llm.invoke(history)
            print(f"AI: {response.content}\n")
            history.append(AIMessage(content=response.content))
        except Exception as e:
            print(f"[错误] {e}\n")


if __name__ == "__main__":
    main()
