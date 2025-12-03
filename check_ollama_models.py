#!/usr/bin/env python3
"""
检查Ollama模型可用性脚本
验证所需的模型是否已安装并可用
"""

import litellm
import sys

# 需要评估的模型列表
REQUIRED_MODELS = [
    "llama3.2:3b",
    "mistral:7b",
    "qwen2.5:14b",
    "gemma2:9b",
    "deepseek-r1:14b",
    "phi4:14b",
    "qwen2.5-coder:7b"
]

def check_ollama_installed():
    """检查ollama是否安装"""
    try:
        import ollama
        return True, ollama
    except ImportError:
        return False, None

def test_model_call(model):
    """测试模型是否可以正常调用"""
    try:
        response = litellm.completion(
            model=f"ollama/{model}",
            messages=[{"role": "user", "content": "Hello"}],
            timeout=30
        )
        return True, "✅ 可用"
    except Exception as e:
        return False, f"❌ 错误: {str(e)[:50]}"

def main():
    print("=" * 80)
    print("🔍 Ollama 模型可用性检查")
    print("=" * 80)
    print()

    # 1. 检查ollama包
    print("1️⃣  检查ollama包...")
    has_ollama, ollama = check_ollama_installed()

    if not has_ollama:
        print("❌ ollama包未安装")
        print("\n请运行: pip install ollama")
        sys.exit(1)
    else:
        print("✅ ollama包已安装")
    print()

    # 2. 检查已安装的模型
    print("2️⃣  检查已安装的ollama模型...")
    try:
        installed_models = ollama.list()["models"]
        installed_names = [model.model for model in installed_models]

        print(f"✅ 找到 {len(installed_models)} 个已安装的模型:")
        for model in installed_models:
            print(f"   - {model.model}")
    except Exception as e:
        print(f"❌ 无法获取模型列表: {e}")
        print("\n请确保ollama服务正在运行: ollama serve")
        sys.exit(1)
    print()

    # 3. 检查所需模型
    print("3️⃣  检查所需模型...")
    print()

    missing_models = []
    available_models = []

    for model in REQUIRED_MODELS:
        print(f"检查模型: {model:25s} ", end="")

        # 检查是否安装
        if model in installed_names:
            print("✅ 已安装 ", end="")
            available_models.append(model)

            # 测试是否可调用
            print("- 测试调用...", end=" ")
            success, message = test_model_call(model)
            print(message)
        else:
            print("❌ 未安装")
            missing_models.append(model)

    print()

    # 4. 汇总结果
    print("=" * 80)
    print("📊 检查结果汇总")
    print("=" * 80)
    print()

    print(f"✅ 可用模型: {len(available_models)}/{len(REQUIRED_MODELS)}")
    for model in available_models:
        print(f"   - {model}")
    print()

    if missing_models:
        print(f"❌ 缺失模型: {len(missing_models)}/{len(REQUIRED_MODELS)}")
        for model in missing_models:
            print(f"   - {model}")
        print()
        print("安装缺失模型的命令:")
        for model in missing_models:
            print(f"   ollama pull {model}")
        print()

    # 5. 建议
    print("=" * 80)
    print("💡 建议")
    print("=" * 80)
    print()

    if len(available_models) == len(REQUIRED_MODELS):
        print("✅ 所有模型都可用，可以开始评估!")
        print()
        print("运行快速测试:")
        print("   python test_ollama_quick.py")
        print()
        print("运行完整评估:")
        print("   python eval_ollama_full.py")
    elif len(available_models) > 0:
        print(f"⚠️  有 {len(available_models)} 个模型可用，可以评估这些模型")
        print()
        print("如果想要评估所有模型，请先安装缺失的模型")
    else:
        print("❌ 没有可用的模型，请先安装模型")
        print()
        print("安装所有所需模型:")
        for model in REQUIRED_MODELS:
            print(f"   ollama pull {model}")

    print()

if __name__ == "__main__":
    main()
