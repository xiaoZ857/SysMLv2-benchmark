#!/usr/bin/env python3
"""
评估结果汇总脚本 - 读取评估结果并生成详细汇总报告
可以独立运行，用于查看和分析已完成的评估结果
"""

import os
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import json

def load_model_scores(model_name, metrics_dir="./metrics/scores"):
    """加载模型的所有评分"""
    scores = {
        "rouge1": None,
        "rouge2": None,
        "rouge3": None,
        "bleu": None
    }

    # 加载ROUGE分数
    for n in [1, 2, 3]:
        pkl_file = f"{metrics_dir}/{model_name}_rouge_{n}.pkl"
        if os.path.exists(pkl_file):
            with open(pkl_file, "rb") as f:
                scores[f"rouge{n}"] = pickle.load(f)

    # 加载BLEU分数
    bleu_file = f"{metrics_dir}/{model_name}_bleu.pkl"
    if os.path.exists(bleu_file):
        with open(bleu_file, "rb") as f:
            scores["bleu"] = pickle.load(f)

    return scores

def calculate_statistics(scores_list):
    """计算统计数据"""
    if not scores_list:
        return None

    values = [s[1] for s in scores_list]  # 提取分数值
    return {
        "mean": np.mean(values),
        "std": np.std(values),
        "min": np.min(values),
        "max": np.max(values),
        "median": np.median(values),
        "count": len(values)
    }

def analyze_model(model_name):
    """分析单个模型的性能"""
    scores = load_model_scores(model_name)

    if not any(scores.values()):
        return None

    result = {"model": model_name}

    # 分析每种模式
    for mode in ["cluster", "folder"]:
        mode_stats = {}

        # ROUGE分数
        for metric in ["rouge1", "rouge2", "rouge3"]:
            if scores[metric] and mode in scores[metric]:
                stats = calculate_statistics(scores[metric][mode])
                if stats:
                    mode_stats[metric] = stats["mean"]
                    mode_stats[f"{metric}_std"] = stats["std"]

        # BLEU分数
        if scores["bleu"] and mode in scores["bleu"]:
            stats = calculate_statistics(scores["bleu"][mode])
            if stats:
                mode_stats["bleu"] = stats["mean"]
                mode_stats["bleu_std"] = stats["std"]

        # 添加到结果
        for key, value in mode_stats.items():
            result[f"{mode}_{key}"] = value

    return result

def count_generated_files(model_name):
    """统计生成的文件数量"""
    results_dir = f"./results/{model_name}"
    if not os.path.exists(results_dir):
        return 0, 0, 0

    files = [f for f in os.listdir(results_dir) if f.endswith('.txt')]

    total = len(files)
    non_empty = 0
    empty = 0

    for f in files:
        file_path = os.path.join(results_dir, f)
        content = open(file_path).read().strip()
        if content:
            non_empty += 1
        else:
            empty += 1

    return total, non_empty, empty

def main():
    print("=" * 80)
    print("📊 Ollama模型评估结果汇总")
    print("=" * 80)
    print(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 1. 查找所有已评估的模型
    metrics_dir = "./metrics/scores"
    if not os.path.exists(metrics_dir):
        print(f"❌ 评估结果目录不存在: {metrics_dir}")
        print("请先运行评估脚本生成结果")
        return

    # 从pickle文件中提取模型名称
    pkl_files = [f for f in os.listdir(metrics_dir) if f.endswith("_bleu.pkl")]
    model_names = [f.replace("_bleu.pkl", "") for f in pkl_files]

    # 过滤ollama模型（根据命名规则）
    ollama_models = [m for m in model_names if "_" in m or any(k in m.lower()
                     for k in ["llama", "mistral", "qwen", "gemma", "deepseek", "phi", "gpt"])]

    print(f"📁 找到 {len(ollama_models)} 个已评估的模型")
    for m in ollama_models:
        print(f"   - {m}")
    print()

    # 2. 分析每个模型
    print("🔍 分析模型性能...")
    all_results = []

    for model_name in ollama_models:
        print(f"  处理: {model_name}...", end=" ")

        # 分析性能
        result = analyze_model(model_name)

        if result:
            # 添加文件统计
            total, non_empty, empty = count_generated_files(model_name)
            result["total_files"] = total
            result["non_empty_files"] = non_empty
            result["empty_files"] = empty

            all_results.append(result)
            print("✅")
        else:
            print("⚠️  无数据")

    print()

    if not all_results:
        print("❌ 没有找到可分析的结果")
        return

    # 3. 创建汇总DataFrame
    df = pd.DataFrame(all_results)

    # 重新排列列顺序
    base_cols = ["model", "total_files", "non_empty_files", "empty_files"]
    metric_cols = []

    for mode in ["cluster", "folder"]:
        for metric in ["rouge1", "rouge2", "rouge3", "bleu"]:
            if f"{mode}_{metric}" in df.columns:
                metric_cols.append(f"{mode}_{metric}")

    df = df[base_cols + metric_cols]

    # 4. 保存结果
    print("💾 保存结果...")

    # CSV格式
    csv_file = "ollama_evaluation_summary.csv"
    df.to_csv(csv_file, index=False, float_format="%.4f")
    print(f"  ✅ {csv_file}")

    # JSON格式（包含更多详细信息）
    json_file = "ollama_evaluation_summary.json"
    with open(json_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "total_models": len(all_results),
            "results": all_results
        }, f, indent=2)
    print(f"  ✅ {json_file}")

    # Excel格式（如果pandas支持）
    try:
        excel_file = "ollama_evaluation_summary.xlsx"
        df.to_excel(excel_file, index=False, float_format="%.4f")
        print(f"  ✅ {excel_file}")
    except:
        pass

    print()

    # 5. 打印汇总表格
    print("=" * 80)
    print("📈 评估结果汇总表")
    print("=" * 80)
    print()

    # 基本信息表
    print("模型基本信息:")
    print("-" * 80)
    print(df[base_cols].to_string(index=False))
    print()

    # Cluster模式性能
    cluster_cols = ["model"] + [c for c in metric_cols if c.startswith("cluster_")]
    if len(cluster_cols) > 1:
        print("Cluster模式性能:")
        print("-" * 80)
        # 简化列名显示
        display_df = df[cluster_cols].copy()
        display_df.columns = [c.replace("cluster_", "") for c in display_df.columns]
        print(display_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print()

    # Folder模式性能
    folder_cols = ["model"] + [c for c in metric_cols if c.startswith("folder_")]
    if len(folder_cols) > 1:
        print("Folder模式性能:")
        print("-" * 80)
        # 简化列名显示
        display_df = df[folder_cols].copy()
        display_df.columns = [c.replace("folder_", "") for c in display_df.columns]
        print(display_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print()

    # 6. 性能排名
    print("=" * 80)
    print("🏆 性能排名")
    print("=" * 80)
    print()

    for mode in ["cluster", "folder"]:
        for metric in ["rouge1", "rouge2", "rouge3", "bleu"]:
            col_name = f"{mode}_{metric}"
            if col_name in df.columns:
                ranked = df[["model", col_name]].sort_values(by=col_name, ascending=False)
                print(f"{mode.upper()} - {metric.upper()}:")
                for idx, row in ranked.head(5).iterrows():
                    print(f"  {row['model']:30s} {row[col_name]:.4f}")
                print()

    # 7. 统计摘要
    print("=" * 80)
    print("📊 统计摘要")
    print("=" * 80)
    print()

    for mode in ["cluster", "folder"]:
        print(f"{mode.upper()} 模式:")
        for metric in ["rouge1", "rouge2", "rouge3", "bleu"]:
            col_name = f"{mode}_{metric}"
            if col_name in df.columns:
                values = df[col_name].dropna()
                if len(values) > 0:
                    print(f"  {metric.upper():8s}: "
                          f"均值={values.mean():.4f}, "
                          f"标准差={values.std():.4f}, "
                          f"最小值={values.min():.4f}, "
                          f"最大值={values.max():.4f}")
        print()

    print("=" * 80)
    print("✅ 汇总完成!")
    print("=" * 80)
    print()

if __name__ == "__main__":
    main()
