"""
Ollama 完整对话应用

这个模块整合了文本和文件对话功能，提供一个完整的交互式聊天应用。
"""

import os
import sys
from pathlib import Path
from typing import Optional

# 添加项目根目录到路径，以便导入其他模块
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

try:
    from ollama_basic_config import OllamaConfig, test_ollama_connection
    from ollama_text_chat import OllamaChatBot
    from ollama_file_chat import OllamaFileChat, FileProcessor
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保所有必要的文件都在 examples 目录中")
    sys.exit(1)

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


class OllamaUnifiedChat:
    """
    统一的 Ollama 聊天应用
    整合文本聊天和文件分析功能
    """

    def __init__(
        self,
        model_name: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7
    ):
        """
        初始化统一聊天应用

        Args:
            model_name: 模型名称
            base_url: Ollama 服务地址
            temperature: 温度参数
        """
        self.config = OllamaConfig(model_name, base_url, temperature)
        self.text_chat = OllamaChatBot(model_name, base_url, temperature)
        self.file_chat = OllamaFileChat(model_name, base_url, temperature)
        self.file_processor = FileProcessor()

        self.current_mode = "text"  # "text" 或 "file"
        self.current_file = None

    def start(self):
        """启动应用"""
        print("🚀 Ollama 统一对话应用")
        print("=" * 50)

        # 测试连接
        print("🔗 测试 Ollama 连接...")
        if not test_ollama_connection(self.config):
            print("❌ 无法连接到 Ollama 服务，请检查服务是否运行")
            return

        print("✅ 连接成功！")
        self.show_welcome()
        self.main_loop()

    def show_welcome(self):
        """显示欢迎信息"""
        print("\n🤖 欢迎使用 Ollama 对话应用！")
        print("\n📋 可用功能:")
        print("   • 文本对话 - 直接与 AI 聊天")
        print("   • 文件分析 - 上传文件进行分析和问答")
        print("   • 混合模式 - 在对话中切换文本和文件模式")
        print(f"\n📁 支持的文件格式: {', '.join(self.file_processor.supported_extensions.keys())}")

    def show_help(self):
        """显示帮助信息"""
        print("\n📖 命令帮助:")
        print("   🗨️  文本对话命令:")
        print("      • 直接输入问题进行对话")
        print("      • /clear - 清空对话历史")
        print("      • /summary - 查看对话摘要")
        print("")
        print("   📁 文件操作命令:")
        print("      • /load <文件路径> - 加载文件")
        print("      • /file <问题> - 询问关于文件的问题")
        print("      • /analyze - 分析当前文件")
        print("      • /summarize - 总结当前文件")
        print("      • /keypoints - 提取文件关键点")
        print("      • /structure - 分析文件结构")
        print("")
        print("   🔧 系统命令:")
        print("      • /mode - 切换对话模式 (text/file)")
        print("      • /status - 查看当前状态")
        print("      • /help - 显示此帮助")
        print("      • /exit 或 /quit - 退出应用")

    def show_status(self):
        """显示当前状态"""
        print(f"\n📊 当前状态:")
        print(f"   • 模式: {self.current_mode}")
        print(f"   • 模型: {self.config.model_name}")
        print(f"   • 服务地址: {self.config.base_url}")
        print(f"   • 温度: {self.config.temperature}")

        if self.current_file:
            file_info = self.file_processor.get_file_info(self.current_file)
            print(f"   • 当前文件: {file_info['文件名']} ({file_info['文件大小']})")
        else:
            print("   • 当前文件: 无")

        # 对话历史统计
        if hasattr(self.text_chat, 'conversation_history'):
            msg_count = len([msg for msg in self.text_chat.conversation_history
                           if not msg.__class__.__name__ == 'SystemMessage'])
            print(f"   • 对话轮数: {msg_count // 2}")

    def process_command(self, user_input: str) -> bool:
        """
        处理用户命令

        Args:
            user_input: 用户输入

        Returns:
            bool: 如果是退出命令返回 False，否则返回 True
        """
        command = user_input.lower().strip()

        # 退出命令
        if command in ['/exit', '/quit']:
            print("\n👋 再见！感谢使用 Ollama 对话应用！")
            return False

        # 帮助命令
        elif command == '/help':
            self.show_help()

        # 状态命令
        elif command == '/status':
            self.show_status()

        # 模式切换
        elif command == '/mode':
            new_mode = "file" if self.current_mode == "text" else "text"
            self.current_mode = new_mode
            print(f"🔄 已切换到 {new_mode} 模式")

        # 清空对话历史
        elif command == '/clear':
            self.text_chat.clear_history()
            print("✅ 对话历史已清空")

        # 对话摘要
        elif command == '/summary':
            summary = self.text_chat.get_conversation_summary()
            print(f"\n📋 对话摘要:\n{summary}")

        # 文件加载
        elif command.startswith('/load '):
            file_path = command[6:].strip()
            if self.load_file(file_path):
                self.current_mode = "file"
                print("🔄 已自动切换到文件模式")

        # 文件问答
        elif command.startswith('/file '):
            question = command[6:].strip()
            if self.current_file:
                self.ask_about_file(question)
            else:
                print("❌ 请先加载一个文件 (使用 /load <文件路径>)")

        # 文件分析命令
        elif command == '/analyze':
            self.analyze_current_file()

        elif command == '/summarize':
            self.summarize_current_file()

        elif command == '/keypoints':
            self.extract_keypoints()

        elif command == '/structure':
            self.analyze_structure()

        else:
            print("❓ 未知命令，输入 /help 查看可用命令")

        return True

    def load_file(self, file_path: str) -> bool:
        """加载文件"""
        if self.file_chat.load_file(file_path):
            self.current_file = file_path
            return True
        return False

    def ask_about_file(self, question: str):
        """询问关于文件的问题"""
        print("🤔 AI 正在分析文件...")
        answer = self.file_chat.ask_about_file(question)
        print(f"\n💡 AI: {answer}")

    def analyze_current_file(self):
        """分析当前文件"""
        if not self.current_file:
            print("❌ 没有加载的文件")
            return

        print("🔍 正在分析文件...")
        analysis = self.file_chat.analyze_file_structure()
        print(f"\n📊 文件分析:\n{analysis}")

    def summarize_current_file(self):
        """总结当前文件"""
        if not self.current_file:
            print("❌ 没有加载的文件")
            return

        print("📝 正在生成摘要...")
        summary = self.file_chat.summarize_file()
        print(f"\n📋 文件摘要:\n{summary}")

    def extract_keypoints(self):
        """提取关键点"""
        if not self.current_file:
            print("❌ 没有加载的文件")
            return

        print("🎯 正在提取关键点...")
        keypoints = self.file_chat.extract_key_points()
        print(f"\n✨ 关键点:\n{keypoints}")

    def analyze_structure(self):
        """分析结构"""
        if not self.current_file:
            print("❌ 没有加载的文件")
            return

        print("🏗️ 正在分析结构...")
        structure = self.file_chat.analyze_file_structure()
        print(f"\n🔧 文件结构:\n{structure}")

    def handle_text_chat(self, user_input: str):
        """处理文本聊天"""
        print("🤔 AI 正在思考...")
        response = self.text_chat.multi_turn_chat(user_input)
        print(f"\n🤖 AI: {response}")

    def main_loop(self):
        """主循环"""
        print("\n💬 开始对话! (输入 /help 查看帮助)")

        while True:
            try:
                # 显示提示符
                mode_indicator = "📁" if self.current_mode == "file" else "💬"
                user_input = input(f"\n{mode_indicator} 您: ").strip()

                if not user_input:
                    continue

                # 处理命令
                if user_input.startswith('/'):
                    if not self.process_command(user_input):
                        break
                    continue

                # 根据模式处理输入
                if self.current_mode == "text":
                    self.handle_text_chat(user_input)
                elif self.current_mode == "file":
                    if self.current_file:
                        self.ask_about_file(user_input)
                    else:
                        print("❌ 文件模式需要先加载文件，请使用 /load <文件路径>")
                        print("💡 或者切换到文本模式: /mode")

            except KeyboardInterrupt:
                print("\n\n👋 再见！感谢使用 Ollama 对话应用！")
                break
            except Exception as e:
                print(f"\n❌ 发生错误: {str(e)}")


def main():
    """主函数"""
    try:
        # 创建并启动应用
        model_name = get_env("OLLAMA_MODEL", "llama3.1")
        base_url = get_env("OLLAMA_BASE_URL", "http://localhost:11434")
        temperature = float(get_env("OLLAMA_TEMPERATURE", "0.7"))
        app = OllamaUnifiedChat(model_name=model_name, base_url=base_url, temperature=temperature)
        app.start()
    except Exception as e:
        print(f"启动应用时发生错误: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
