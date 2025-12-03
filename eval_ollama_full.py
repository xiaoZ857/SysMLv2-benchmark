#!/usr/bin/env python3
"""
完整评估脚本 - 评估所有ollama模型的SysML v2代码生成能力
逐个运行所有模型，完整评估并生成结果汇总
"""

import litellm
from utilities import read_files
import os
import time
import pickle
import pandas as pd
import numpy as np
from metrics.rouge import f1_ngrams
from metrics.blue import blue_score
from math import exp
import sys
from datetime import datetime
import json

# 配置
CONTEXT_MAX = 9000

# 所有要评估的ollama模型
OLLAMA_MODELS = [
    "llama3.2:3b",
    "mistral:7b",
    "qwen2.5:14b",
    "gemma2:9b",
    "deepseek-r1:14b",
    "phi4:14b",
    "qwen2.5-coder:7b"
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
        # 如果聚类数据不可用，回退到文件夹示例
        return get_examples_folder(file)

def generate_code(file, mode, model, model_name, examples_dict):
    """生成SysML v2代码"""
    file_name = file.split("/")[-1].replace(".sysml", "")

    # 检查是否已经生成
    output_dir = f"results/{model_name}"
    output_file = f"{output_dir}/{file_name}_{mode}.txt"
    if os.path.exists(output_file):
        return output_file, 0, True  # 返回文件路径、时间、是否跳过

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
        return None, 0, False

    text_content = open(prompt_file).read()

    # 添加示例
    prompt[0]['content'] += "\n".join([f"Example {i+1} : \n{open(f).read()}\n"
                                       for i, f in enumerate(examples)])
    prompt[1]["content"] = f"Generate the code in SysMLV2 for the following description : \n{text_content}\n Output the code only and nothing else."

    # 限制上下文长度
    if len(prompt[1]["content"]) > CONTEXT_MAX:
        prompt[1]["content"] = prompt[1]["content"][:CONTEXT_MAX]

    # 调用模型
    start = time.time()
    try:
        response = litellm.completion(
            model=f"ollama/{model}",
            messages=prompt,
            timeout=300  # 5分钟超时
        )
        generated_code = response["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"      ❌ 模型调用失败: {e}")
        # 保存空文件以标记失败
        os.makedirs(output_dir, exist_ok=True)
        with open(output_file, "w") as f:
            f.write("")
        return output_file, 0, False

    elapsed = time.time() - start

    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    with open(output_file, "w") as f:
        f.write(generated_code)

    return output_file, elapsed, False

def compute_metrics_for_model(model_name, ground_truth_files):
    """为单个模型计算所有评估指标"""
    print(f"\n  📊 计算评估指标...")

    results_dir = f"./results/{model_name}"
    if not os.path.exists(results_dir):
        print(f"    ⚠️  结果目录不存在: {results_dir}")
        return

    generated_files = read_files(results_dir, sysml=False)

    # 初始化结果字典
    rouge_scores = {1: {"cluster": [], "folder": []},
                   2: {"cluster": [], "folder": []},
                   3: {"cluster": [], "folder": []}}
    bleu_scores = {"cluster": [], "folder": []}

    # 计算每个文件的评分
    for gen_file in generated_files:
        # 找到对应的真值文件
        name = gen_file.split("/")[-1].split("_")[0]
        gt_candidates = [f for f in ground_truth_files if name in f]

        if not gt_candidates:
            continue

        gt_file = gt_candidates[0]

        # 读取内容
        try:
            gen_text = open(gen_file).read()
            gt_text = open(gt_file).read()
        except:
            continue

        # 确定模式
        mode = "cluster" if "cluster" in gen_file else "folder"

        # 计算ROUGE分数
        for n in [1, 2, 3]:
            rouge_n = f1_ngrams(gen_text, gt_text, n)
            rouge_scores[n][mode].append((gen_file, rouge_n))

        # 计算BLEU分数
        if len(gen_text) > len(gt_text):
            bp = 1.0
        else:
            try:
                bp = exp(1 - len(gt_text) / len(gen_text))
            except:
                bp = 0.0

        bleu = blue_score(gen_text, gt_text, bp, 4)
        bleu_scores[mode].append((gen_file, bleu))

    # 保存为pickle文件
    metrics_dir = "./metrics/scores"
    os.makedirs(metrics_dir, exist_ok=True)

    for n in [1, 2, 3]:
        with open(f"{metrics_dir}/{model_name}_rouge_{n}.pkl", "wb") as f:
            pickle.dump(rouge_scores[n], f)

    with open(f"{metrics_dir}/{model_name}_bleu.pkl", "wb") as f:
        pickle.dump(bleu_scores, f)

    # 计算平均分
    avg_scores = {}
    for mode in ["cluster", "folder"]:
        if rouge_scores[1][mode]:
            avg_scores[f"{mode}_rouge1"] = np.mean([s[1] for s in rouge_scores[1][mode]])
            avg_scores[f"{mode}_rouge2"] = np.mean([s[1] for s in rouge_scores[2][mode]])
            avg_scores[f"{mode}_rouge3"] = np.mean([s[1] for s in rouge_scores[3][mode]])
            avg_scores[f"{mode}_bleu"] = np.mean([s[1] for s in bleu_scores[mode]])

    print(f"  ✅ 评估指标计算完成")
    for mode in ["cluster", "folder"]:
        if f"{mode}_rouge1" in avg_scores:
            print(f"     {mode.upper()} - ROUGE-1: {avg_scores[f'{mode}_rouge1']:.4f}, "
                  f"ROUGE-2: {avg_scores[f'{mode}_rouge2']:.4f}, "
                  f"ROUGE-3: {avg_scores[f'{mode}_rouge3']:.4f}, "
                  f"BLEU: {avg_scores[f'{mode}_bleu']:.4f}")

    return avg_scores

def save_progress(progress_data):
    """保存进度信息"""
    with open("eval_progress.json", "w") as f:
        json.dump(progress_data, f, indent=2)

def load_progress():
    """加载进度信息"""
    if os.path.exists("eval_progress.json"):
        with open("eval_progress.json", "r") as f:
            return json.load(f)
    return {"completed_models": [], "start_time": None}

def main():
    print("=" * 80)
    print("🚀 Ollama 模型完整评估脚本")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 加载进度
    progress = load_progress()
    if progress["start_time"] is None:
        progress["start_time"] = datetime.now().isoformat()

    # 1. 读取所有文件
    print("📁 读取SysML文件...")
    all_files = read_files("./data/examples")
    print(f"✅ 找到 {len(all_files)} 个SysML文件")
    print()

    # 2. 准备示例字典
    print("📚 准备示例数据...")
    examples_dict = {}
    for idx, file in enumerate(all_files, 1):
        if idx % 20 == 0:
            print(f"  处理中... {idx}/{len(all_files)}")
        examples_dict[file] = {
            "folder": get_examples_folder(file),
            "cluster": get_examples_clusters(file)
        }
    print("✅ 示例数据准备完成")
    print()

    # 读取真值文件
    ground_truth_files = read_files("./data/examples")

    # 用于汇总所有模型的结果
    all_model_results = []

    # 3. 逐个评估每个模型
    for model_idx, model in enumerate(OLLAMA_MODELS, 1):
        model_name = model.replace(":", "_")

        # 检查是否已完成
        if model_name in progress["completed_models"]:
            print(f"⏭️  跳过已完成的模型: {model} ({model_idx}/{len(OLLAMA_MODELS)})")
            print()
            continue

        print("=" * 80)
        print(f"🤖 [{model_idx}/{len(OLLAMA_MODELS)}] 评估模型: {model}")
        print("=" * 80)

        model_start_time = time.time()
        total_time = 0
        success_count = 0
        skip_count = 0
        fail_count = 0

        # 生成代码
        print(f"\n📝 生成代码...")
        for file_idx, file in enumerate(all_files, 1):
            file_name = file.split("/")[-1]

            # 每10个文件显示一次进度
            if file_idx % 10 == 0 or file_idx == len(all_files):
                print(f"  进度: {file_idx}/{len(all_files)} 文件 "
                      f"(成功: {success_count}, 跳过: {skip_count}, 失败: {fail_count})")

            # 生成两种模式
            for mode in ["cluster", "folder"]:
                output_file, elapsed, skipped = generate_code(
                    file, mode, model, model_name, examples_dict
                )

                if output_file:
                    total_time += elapsed
                    if skipped:
                        skip_count += 1
                    else:
                        success_count += 1
                else:
                    fail_count += 1

        # 计算评估指标
        avg_scores = compute_metrics_for_model(model_name, ground_truth_files)

        model_elapsed = time.time() - model_start_time

        # 保存结果
        model_result = {
            "model": model,
            "model_name": model_name,
            "total_files": len(all_files),
            "success_count": success_count,
            "skip_count": skip_count,
            "fail_count": fail_count,
            "total_generation_time": total_time,
            "total_elapsed_time": model_elapsed,
            "avg_time_per_file": total_time / (success_count if success_count > 0 else 1),
            "scores": avg_scores if avg_scores else {}
        }
        all_model_results.append(model_result)

        # 更新进度
        progress["completed_models"].append(model_name)
        save_progress(progress)

        # 打印模型汇总
        print(f"\n{'=' * 80}")
        print(f"✅ {model} 评估完成")
        print(f"{'=' * 80}")
        print(f"  总文件数: {len(all_files)} × 2模式 = {len(all_files) * 2}")
        print(f"  成功: {success_count}, 跳过: {skip_count}, 失败: {fail_count}")
        print(f"  代码生成总耗时: {total_time:.2f}s ({total_time/60:.2f}分钟)")
        print(f"  整体耗时: {model_elapsed:.2f}s ({model_elapsed/60:.2f}分钟)")
        if success_count > 0:
            print(f"  平均每文件: {total_time/success_count:.2f}s")
        print()

    # 4. 生成最终汇总报告
    print("=" * 80)
    print("📊 生成最终评估报告")
    print("=" * 80)

    # 保存详细结果为JSON
    with open("ollama_eval_results.json", "w") as f:
        json.dump({
            "evaluation_date": datetime.now().isoformat(),
            "models": all_model_results
        }, f, indent=2)

    # 生成CSV汇总
    csv_data = []
    for result in all_model_results:
        row = {
            "model": result["model"],
            "total_files": result["total_files"],
            "success_count": result["success_count"],
            "fail_count": result["fail_count"],
            "avg_time_per_file": result["avg_time_per_file"],
        }
        # 添加评分
        if result["scores"]:
            for key, value in result["scores"].items():
                row[key] = value
        csv_data.append(row)

    df = pd.DataFrame(csv_data)
    df.to_csv("ollama_eval_summary.csv", index=False)

    print("\n✅ 评估报告已生成:")
    print("  📄 ollama_eval_results.json - 详细结果")
    print("  📄 ollama_eval_summary.csv - 汇总表格")
    print()

    # 打印最终汇总表格
    print("=" * 80)
    print("📈 所有模型评估结果汇总")
    print("=" * 80)
    print()

    print(df.to_string(index=False))
    print()

    print("=" * 80)
    print("✅ 所有模型评估完成!")
    print("=" * 80)
    total_elapsed = (datetime.now() - datetime.fromisoformat(progress["start_time"])).total_seconds()
    print(f"总耗时: {total_elapsed:.2f}s ({total_elapsed/60:.2f}分钟 / {total_elapsed/3600:.2f}小时)")
    print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  评估被中断")
        print("进度已保存，可以重新运行脚本继续评估")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ 评估过程出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
