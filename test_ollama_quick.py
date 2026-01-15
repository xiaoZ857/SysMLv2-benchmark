#!/usr/bin/env python3
"""
快速测试脚本 - 测试ollama模型调用能力和评估流程
只测试少量文件以快速验证配置是否正确
"""

import litellm
from utilities import read_files
import os
import time
import pickle
import pandas as pd
import numpy as np
from metrics.rouge import precision_ngrams, recall_ngrams, f1_ngrams
from metrics.blue import blue_score, mean_blue
from math import exp

# 配置
CONTEXT_MAX = 9000
TEST_FILE_COUNT = 5  # 只测试5个文件

# 测试模型列表（先测试较小的模型）
TEST_MODELS = [
    "llama3.2:3b",
    "mistral:7b"
]

def get_examples_folder(file):
    """获取同文件夹的示例"""
    dir = "/".join(file.split("/")[:-1])
    examples = [f"{dir}/{f}" for f in os.listdir(dir)
                if f.endswith('.sysml') and f != file.split("/")[-1]]
    if len(examples) > 3:
        return np.random.choice(examples, 3, replace=False).tolist()
    else:
        return examples

def get_examples_clusters(file):
    """获取同聚类的示例"""
    try:
        df = pd.read_pickle("embeddings/df_text_embedding_large.pkl")
        cluster = df[df["file"] == file]["kmeans_labels"].values[0]
        df = df.drop(df[df["file"] == file].index)
        examples = df[df["kmeans_labels"] == cluster]["file"].values

        if len(examples) > 3:
            return np.random.choice(examples, 3, replace=False).tolist()
        else:
            return examples.tolist()
    except Exception as e:
        print(f"  ⚠️  聚类示例获取失败，使用文件夹示例: {e}")
        return get_examples_folder(file)

def generate_code(file, mode, model, model_name, examples_dict):
    """生成SysML v2代码"""
    file_name = file.split("/")[-1].replace(".sysml", "")

    # 获取示例
    if mode == "cluster":
        examples = examples_dict[file]["cluster"]
    else:
        examples = examples_dict[file]["folder"]

    # 构建提示词
    template_prompt = [
        {
            "role": "system",
            "content": "You are a SysMLV2 Engineer. You are given a description of a model and you have to generate the code in SysMLV2. You should output the code only and nothing else. Here are some examples : \n"
        },
        {
            "role": "user",
            "content": ""
        }
    ]

    prompt = template_prompt.copy()

    # 读取提示词描述
    prompt_file = f"prompts/{file.split('/')[-1].replace('.sysml', '.txt')}"
    if not os.path.exists(prompt_file):
        print(f"  ⚠️  提示词文件不存在: {prompt_file}")
        return None

    text_content = open(prompt_file).read()

    # 添加示例
    prompt[0]['content'] += "\n".join([f"Example {i+1} : \n{open(f).read()}\n"
                                       for i, f in enumerate(examples)])
    prompt[1]["content"] = f"Generate the code in SysMLV2 for the following description : \n{text_content}\n Output the code only and nothing else."

    # 限制上下文长度
    if len(prompt[1]["content"]) > CONTEXT_MAX:
        prompt[1]["content"] = prompt[1]["content"][:CONTEXT_MAX]

    # 调用模型
    try:
        response = litellm.completion(
            model=f"ollama/{model}",
            messages=prompt,
            timeout=120  # 2分钟超时
        )
        generated_code = response["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"  ❌ 模型调用失败: {e}")
        return None

    # 保存结果
    output_dir = f"results/{model_name}"
    os.makedirs(output_dir, exist_ok=True)

    output_file = f"{output_dir}/{file_name}_{mode}.txt"
    with open(output_file, "w") as f:
        f.write(generated_code)

    return output_file

def evaluate_file(generated_file, ground_truth_files):
    """评估单个生成文件"""
    # 找到对应的真值文件
    name = generated_file.split("/")[-1].split("_")[0]
    ground_truth = [f for f in ground_truth_files if name in f]

    if not ground_truth:
        return None

    ground_truth = ground_truth[0]

    # 读取内容
    try:
        generated_text = open(generated_file).read()
        gt_text = open(ground_truth).read()
    except:
        return None

    if not generated_text.strip():
        return {
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rouge3": 0.0,
            "bleu": 0.0
        }

    # 计算评分
    rouge1 = f1_ngrams(generated_text, gt_text, 1)
    rouge2 = f1_ngrams(generated_text, gt_text, 2)
    rouge3 = f1_ngrams(generated_text, gt_text, 3)

    # 计算BLEU
    if len(generated_text) > len(gt_text):
        bp = 1.0
    else:
        try:
            bp = exp(1 - len(gt_text) / len(generated_text))
        except:
            bp = 0.0

    bleu = blue_score(generated_text, gt_text, bp, 4)

    return {
        "rouge1": rouge1,
        "rouge2": rouge2,
        "rouge3": rouge3,
        "bleu": bleu
    }

def main():
    print("=" * 80)
    print("🚀 Ollama 模型快速测试脚本")
    print("=" * 80)
    print()

    # 1. 读取文件
    print("📁 读取SysML文件...")
    all_files = read_files("./data/examples")

    # 只选择前N个文件进行测试
    test_files = all_files[:TEST_FILE_COUNT]
    print(f"✅ 将测试 {len(test_files)} 个文件")
    for f in test_files:
        print(f"   - {f.split('/')[-1]}")
    print()

    # 2. 准备示例字典
    print("📚 准备示例数据...")
    examples_dict = {}
    for file in test_files:
        examples_dict[file] = {
            "folder": get_examples_folder(file),
            "cluster": get_examples_clusters(file)
        }
    print("✅ 示例数据准备完成")
    print()

    # 3. 测试每个模型
    ground_truth_files = read_files("./data/examples")

    for model in TEST_MODELS:
        model_name = model.replace(":", "_")
        print("=" * 80)
        print(f"🤖 测试模型: {model}")
        print("=" * 80)

        results = {
            "cluster": [],
            "folder": []
        }

        # 测试每个文件
        for idx, file in enumerate(test_files, 1):
            file_name = file.split("/")[-1]
            print(f"\n[{idx}/{len(test_files)}] 处理文件: {file_name}")

            # 生成两种模式
            for mode in ["cluster", "folder"]:
                print(f"  📝 生成代码 ({mode} 模式)...", end=" ")
                start = time.time()

                output_file = generate_code(file, mode, model, model_name, examples_dict)

                elapsed = time.time() - start

                if output_file:
                    print(f"✅ 完成 ({elapsed:.2f}s)")

                    # 评估
                    print(f"  📊 评估质量...", end=" ")
                    scores = evaluate_file(output_file, ground_truth_files)

                    if scores:
                        results[mode].append({
                            "file": file_name,
                            "scores": scores,
                            "time": elapsed
                        })
                        print(f"✅ ROUGE-1: {scores['rouge1']:.3f}, BLEU: {scores['bleu']:.3f}")
                    else:
                        print("⚠️  评估失败")
                else:
                    print(f"❌ 失败 ({elapsed:.2f}s)")

        # 打印汇总结果
        print("\n" + "=" * 80)
        print(f"📊 {model} 测试结果汇总")
        print("=" * 80)

        for mode in ["cluster", "folder"]:
            if results[mode]:
                avg_rouge1 = np.mean([r["scores"]["rouge1"] for r in results[mode]])
                avg_rouge2 = np.mean([r["scores"]["rouge2"] for r in results[mode]])
                avg_rouge3 = np.mean([r["scores"]["rouge3"] for r in results[mode]])
                avg_bleu = np.mean([r["scores"]["bleu"] for r in results[mode]])
                avg_time = np.mean([r["time"] for r in results[mode]])

                print(f"\n{mode.upper()} 模式:")
                print(f"  ROUGE-1: {avg_rouge1:.4f}")
                print(f"  ROUGE-2: {avg_rouge2:.4f}")
                print(f"  ROUGE-3: {avg_rouge3:.4f}")
                print(f"  BLEU:    {avg_bleu:.4f}")
                print(f"  平均耗时: {avg_time:.2f}s")

        print()

    print("=" * 80)
    print("✅ 快速测试完成!")
    print("=" * 80)
    print("\n如果测试通过，可以运行完整评估脚本: python eval_ollama_full.py")
    print()

if __name__ == "__main__":
    main()
