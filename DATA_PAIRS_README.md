# SysML v2 数据对 (Data Pairs) 使用说明

## 📋 概述

`sysmlv2_data_pairs.json` 是一个包含 **88对** "自然语言需求描述 → SysML v2代码" 的高质量数据集，专门用于训练和评估从自然语言生成SysML v2代码的AI模型。

## 📊 数据集统计

- **数据对总数**: 88对
- **分类数量**: 20个主题分类
- **文件大小**: 222KB
- **JSON行数**: 735行

### 需求描述统计
- **平均长度**: 553字符
- **长度范围**: 198 - 936字符
- **主要分布**: 大部分在300-700字符之间

### SysML代码统计
- **平均长度**: 1,598字符
- **长度范围**: 137 - 11,156字符
- **涵盖概念**: part def (164次), requirement (77次), constraint (55次), attribute def (50次), state (42次)等

## 🏗️ JSON数据结构

### 整体结构
```json
{
  "metadata": {
    "dataset_name": "SysMLv2 Benchmark Dataset",
    "description": "自然语言需求描述与对应的SysML v2代码数据对",
    "total_pairs": 88,
    "version": "1.0",
    "categories": ["分类1", "分类2", ...]
  },
  "data_pairs": [
    {数据对1},
    {数据对2},
    ...
  ]
}
```

### 每个数据对的结构
```json
{
  "id": "文件标识符 (例如: HSUVRequirements)",
  "requirement": "自然语言需求描述 (完整的英文段落)",
  "code": "对应的SysML v2代码 (完整可执行代码)",
  "prompt_file": "原始prompt文件路径 (例如: prompts/HSUVRequirements.txt)",
  "sysml_file": "原始SysML文件路径 (例如: data/examples/Requirements Examples/HSUVRequirements.sysml)",
  "category": "分类名称 (例如: Requirements Examples)"
}
```

## 📚 数据对示例

### 示例1: 简单的枚举定义

**需求描述** (424字符):
```
Create a SysMLv2 model in a package named `EnumerationTest` which demonstrates
various uses of enumerations and attributes. This model should include an
enumeration extending a base attribute to define colors with specific values...
```

**SysML v2代码** (1,030字符):
```sysml
package EnumerationTest {
    attribute def Color {
        attribute val : ScalarValues::Natural;
    }

    enum def ColorKind :> Color {
        enum red { :>> val = 0; }
        enum blue { :>> val = 1; }
        enum green { :>> val = 2; }
    }
    ...
}
```

### 示例2: 车辆需求建模

**需求描述** (359字符):
```
Create a SysMLv2 model for a Hybrid Sport Utility Vehicle (HSUV) outlining
specific requirement categories such as load capacity, eco-friendliness,
performance, and ergonomics...
```

**SysML v2代码** (1,106字符):
```sysml
package HSUVRequirements {
    private import Requirements::*;

    requirement <'UR1.1'> Load: FunctionalRequirementCheck {
        requirement Passengers;
        requirement FuelCapacity;
        requirement Cargo;
    }

    requirement <'UR1.2'> EcoFriendliness: PerformanceRequirementCheck {
        requirement <'URI1.2.1'> Emissions: PerformanceRequirementCheck {
            /* The car shall meet 2010 Kyoto Accord emissions standards. */
        }
    }
    ...
}
```

## 📁 按分类统计

| 分类 | 数据对数量 | 说明 |
|------|-----------|------|
| Simple Tests | 33 | 各种SysML v2基础语法测试 |
| Interaction Sequencing Examples | 6 | 交互序列和消息传递 |
| Geometry Examples | 5 | 几何形状和空间建模 |
| v1 Spec Examples | 5 | SysML v1规范示例 |
| Metadata Examples | 5 | 元数据和注解使用 |
| Arrowhead Framework Example | 4 | 分布式系统架构框架 |
| Import Tests | 4 | 导入和命名空间测试 |
| Analysis Examples | 3 | 分析和计算示例 |
| **Requirements Examples** | **3** | **需求建模（重点）** |
| Mass Roll-up Example | 3 | 质量汇总和约束 |
| 其他10个分类 | 21 | 包括车辆、相机、手电筒等实际应用 |

## 💡 使用场景

### 1. 训练AI模型
```python
import json

# 加载数据集
with open('sysmlv2_data_pairs.json', 'r', encoding='utf-8') as f:
    dataset = json.load(f)

# 准备训练数据
train_data = []
for pair in dataset['data_pairs']:
    train_data.append({
        'input': pair['requirement'],
        'output': pair['code']
    })
```

### 2. 评估模型性能
```python
# 选择测试数据
test_pairs = [p for p in dataset['data_pairs'] if p['category'] == 'Requirements Examples']

# 评估模型
for pair in test_pairs:
    prompt = f"Generate SysML v2 code for: {pair['requirement']}"
    generated_code = model.generate(prompt)

    # 对比生成的代码和真实代码
    evaluate(generated_code, pair['code'])
```

### 3. 按分类筛选
```python
# 获取所有需求相关的数据对
requirements_pairs = [
    pair for pair in dataset['data_pairs']
    if 'requirement' in pair['category'].lower()
]

# 获取简单测试用例
simple_tests = [
    pair for pair in dataset['data_pairs']
    if pair['category'] == 'Simple Tests'
]
```

### 4. 分析代码特征
```python
# 统计不同概念的使用频率
concept_stats = {}
for pair in dataset['data_pairs']:
    code = pair['code']
    if 'requirement' in code:
        concept_stats['requirement'] = concept_stats.get('requirement', 0) + 1
    if 'part def' in code:
        concept_stats['part_def'] = concept_stats.get('part_def', 0) + 1
```

## 🎯 数据对特点

### ✅ 优势
1. **高质量配对**: 每个需求描述都有对应的可执行SysML v2代码
2. **覆盖广泛**: 涵盖20个主题，从基础语法到复杂应用
3. **真实来源**: 所有数据来自官方SysML v2示例和测试用例
4. **结构清晰**: JSON格式，易于解析和处理
5. **可追溯性**: 保留原始文件路径，便于查找和验证

### 📌 注意事项
1. **需求描述语言**: 全部为英文
2. **代码风格**: 遵循SysML v2官方规范
3. **复杂度分布**: 包含简单到复杂的各种示例
4. **版本**: 基于SysML v2规范（非v1）

## 🔍 关键SysML v2概念覆盖

数据集涵盖以下主要概念（按出现频率排序）：

1. **part def** (164次) - 部件定义
2. **requirement** (77次) - 需求定义
3. **constraint** (55次) - 约束
4. **attribute def** (50次) - 属性定义
5. **state** (42次) - 状态机
6. **analysis** (31次) - 分析用例
7. **port def** (30次) - 端口定义
8. **action def** (18次) - 动作定义

还包括：
- 连接 (connections)
- 接口 (interfaces)
- 分配 (allocations)
- 验证 (verification)
- 元数据 (metadata)
- 变异性 (variability)
- 个体 (individuals)

## 📖 相关文件

- `extract_data_pairs.py` - 数据提取脚本
- `prompts/` - 原始需求描述文件
- `data/examples/` - 原始SysML v2代码文件
- `stats/data.csv` - 代码统计信息

## 🔄 重新生成数据集

如果需要重新生成或更新数据集：

```bash
python3 extract_data_pairs.py
```

脚本会自动：
1. 扫描 `prompts/` 目录中的所有.txt文件
2. 在 `data/examples/` 中查找匹配的.sysml文件
3. 提取内容并生成新的 `sysmlv2_data_pairs.json`
4. 输出统计报告

## 📊 数据质量

- **完整性**: 88/90 的prompt文件成功匹配（97.8%）
- **有效性**: 所有代码均为可执行的SysML v2代码
- **一致性**: 需求描述由GPT-4从代码自动生成，保证语义一致
- **可用性**: JSON格式，易于加载和处理

## 🚀 快速开始

```python
import json

# 1. 加载数据集
with open('sysmlv2_data_pairs.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"数据集包含 {data['metadata']['total_pairs']} 对数据")

# 2. 遍历数据对
for pair in data['data_pairs']:
    print(f"\nID: {pair['id']}")
    print(f"分类: {pair['category']}")
    print(f"需求: {pair['requirement'][:100]}...")
    print(f"代码行数: {pair['code'].count(chr(10))}")

# 3. 按ID查找特定数据对
def find_pair(data, pair_id):
    for pair in data['data_pairs']:
        if pair['id'] == pair_id:
            return pair
    return None

example = find_pair(data, 'HSUVRequirements')
print(f"\n需求描述:\n{example['requirement']}")
print(f"\nSysML代码:\n{example['code']}")
```

## 📧 联系与反馈

如有问题或建议，请提交Issue到GitHub仓库。

---

**版本**: 1.0
**更新日期**: 2026-01-15
**数据来源**: SysMLv2 Official Examples and Test Cases
