#!/usr/bin/env python3
"""
提取SysML v2基准测试数据集中的"自然语言需求-SysML v2代码"数据对
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Optional

def get_basename_without_ext(filepath: str) -> str:
    """获取文件的基本名称（不含扩展名）"""
    return Path(filepath).stem

def find_sysml_file(base_name: str, sysml_files: List[str]) -> Optional[str]:
    """根据基本名称在sysml文件列表中查找匹配的文件"""
    for sysml_file in sysml_files:
        if get_basename_without_ext(sysml_file) == base_name:
            return sysml_file
    return None

def read_file_content(filepath: str) -> str:
    """读取文件内容"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"警告: 读取文件 {filepath} 时出错: {e}")
        return ""

def extract_data_pairs() -> List[Dict]:
    """提取所有数据对"""
    # 获取项目根目录
    root_dir = Path(__file__).parent
    prompts_dir = root_dir / "prompts"
    examples_dir = root_dir / "data" / "examples"

    # 获取所有prompt文件
    prompt_files = sorted(prompts_dir.glob("*.txt"))

    # 获取所有sysml文件
    sysml_files = sorted(examples_dir.glob("**/*.sysml"))
    sysml_files_str = [str(f) for f in sysml_files]

    data_pairs = []
    matched_count = 0
    unmatched_prompts = []

    print(f"找到 {len(prompt_files)} 个prompt文件")
    print(f"找到 {len(sysml_files)} 个SysML文件")
    print("\n开始提取数据对...\n")

    for prompt_file in prompt_files:
        base_name = get_basename_without_ext(str(prompt_file))

        # 查找对应的sysml文件
        sysml_file = find_sysml_file(base_name, sysml_files_str)

        if sysml_file:
            # 读取文件内容
            requirement = read_file_content(str(prompt_file))
            code = read_file_content(sysml_file)

            # 检查内容是否为空
            if not requirement.strip():
                print(f"⚠️  跳过: {base_name} (prompt文件为空)")
                continue

            if not code.strip():
                print(f"⚠️  警告: {base_name} (SysML代码文件为空)")

            # 创建数据对
            data_pair = {
                "id": base_name,
                "requirement": requirement.strip(),
                "code": code.strip(),
                "prompt_file": str(prompt_file.relative_to(root_dir)),
                "sysml_file": str(Path(sysml_file).relative_to(root_dir)),
                "category": get_category_from_path(sysml_file)
            }

            data_pairs.append(data_pair)
            matched_count += 1
            print(f"✓ 匹配成功: {base_name}")
        else:
            unmatched_prompts.append(base_name)
            print(f"✗ 未找到匹配: {base_name}")

    # 打印统计信息
    print(f"\n{'='*60}")
    print(f"提取完成!")
    print(f"{'='*60}")
    print(f"成功匹配: {matched_count} 对")
    print(f"未能匹配: {len(unmatched_prompts)} 个prompt文件")

    if unmatched_prompts:
        print(f"\n未匹配的prompt文件:")
        for name in unmatched_prompts:
            print(f"  - {name}")

    return data_pairs

def get_category_from_path(sysml_path: str) -> str:
    """从文件路径中提取分类"""
    path_parts = Path(sysml_path).parts
    # 查找data/examples/之后的目录名
    try:
        examples_idx = path_parts.index("examples")
        if examples_idx + 1 < len(path_parts):
            return path_parts[examples_idx + 1]
    except (ValueError, IndexError):
        pass
    return "Unknown"

def save_to_json(data_pairs: List[Dict], output_file: str):
    """保存数据对到JSON文件"""
    # 创建输出数据结构
    output_data = {
        "metadata": {
            "dataset_name": "SysMLv2 Benchmark Dataset",
            "description": "自然语言需求描述与对应的SysML v2代码数据对",
            "total_pairs": len(data_pairs),
            "version": "1.0",
            "categories": list(set(pair["category"] for pair in data_pairs))
        },
        "data_pairs": data_pairs
    }

    # 保存为JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n数据已保存到: {output_file}")
    print(f"数据对总数: {len(data_pairs)}")
    print(f"分类总数: {len(output_data['metadata']['categories'])}")

def print_statistics(data_pairs: List[Dict]):
    """打印统计信息"""
    print(f"\n{'='*60}")
    print("数据集统计信息")
    print(f"{'='*60}")

    # 按分类统计
    categories = {}
    for pair in data_pairs:
        cat = pair["category"]
        categories[cat] = categories.get(cat, 0) + 1

    print("\n按分类统计:")
    for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cat:40s}: {count:3d} 个")

    # 统计代码和需求的长度
    req_lengths = [len(pair["requirement"]) for pair in data_pairs]
    code_lengths = [len(pair["code"]) for pair in data_pairs]

    print(f"\n需求描述长度统计:")
    print(f"  平均长度: {sum(req_lengths) / len(req_lengths):.0f} 字符")
    print(f"  最短: {min(req_lengths)} 字符")
    print(f"  最长: {max(req_lengths)} 字符")

    print(f"\nSysML代码长度统计:")
    print(f"  平均长度: {sum(code_lengths) / len(code_lengths):.0f} 字符")
    print(f"  最短: {min(code_lengths)} 字符")
    print(f"  最长: {max(code_lengths)} 字符")

if __name__ == "__main__":
    # 提取数据对
    data_pairs = extract_data_pairs()

    # 如果有数据，保存并打印统计信息
    if data_pairs:
        output_file = "sysmlv2_data_pairs.json"
        save_to_json(data_pairs, output_file)
        print_statistics(data_pairs)

        # 打印一个示例
        print(f"\n{'='*60}")
        print("示例数据对 (第1个):")
        print(f"{'='*60}")
        example = data_pairs[0]
        print(f"ID: {example['id']}")
        print(f"分类: {example['category']}")
        print(f"\n需求描述 (前200字符):")
        print(example['requirement'][:200] + "...")
        print(f"\nSysML代码 (前200字符):")
        print(example['code'][:200] + "...")
    else:
        print("\n错误: 未能提取任何数据对!")
