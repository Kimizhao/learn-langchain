#!/usr/bin/env python3
"""
Ollama 对话应用启动脚本

这个脚本提供了一个简单的方式来启动不同的 Ollama 示例应用。
"""

import os
import subprocess
import sys
from pathlib import Path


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


def check_ollama_service():
    """检查 Ollama 服务是否运行"""
    try:
        base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434")
        result = subprocess.run(
            ["curl", "-s", f"{base_url}/api/tags"],
            capture_output=True,
            timeout=5
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def main():
    """主函数"""
    print("🚀 Ollama + LangChain 对话应用")
    print("=" * 40)

    # 检查 Ollama 服务
    print("🔗 检查 Ollama 服务状态...")
    if not check_ollama_service():
        print("❌ Ollama 服务未运行")
        print("请先启动 Ollama 服务:")
        print("   ollama serve")
        print("\n然后下载模型 (如果尚未下载):")
        print("   ollama pull llama3.1")
        return

    print("✅ Ollama 服务正在运行")

    # 选择应用
    print("\n📋 请选择要运行的应用:")
    print("1. 🔧 基础配置测试")
    print("2. 💬 文本对话")
    print("3. 📁 文件分析")
    print("4. 🤖 完整对话应用 (推荐)")
    print("5. ❌ 退出")

    try:
        choice = input("\n请输入选择 (1-5): ").strip()

        scripts = {
            "1": "ollama_basic_config.py",
            "2": "ollama_text_chat.py",
            "3": "ollama_file_chat.py",
            "4": "ollama_unified_chat.py"
        }

        if choice == "5":
            print("👋 再见！")
            return

        if choice in scripts:
            script_path = Path(__file__).parent / "examples" / scripts[choice]
            if script_path.exists():
                print(f"\n🚀 启动 {scripts[choice]}...")
                subprocess.run([sys.executable, str(script_path)])
            else:
                print(f"❌ 文件不存在: {script_path}")
        else:
            print("❌ 无效选择")

    except KeyboardInterrupt:
        print("\n👋 再见！")
    except Exception as e:
        print(f"❌ 发生错误: {str(e)}")


if __name__ == "__main__":
    main()