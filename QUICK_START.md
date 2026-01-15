# 快速开始指南 - Ollama模型SysMLv2评估

## 🎯 目标

本指南帮助你快速开始评估本地Ollama模型在SysMLv2代码生成任务上的性能。

## 📦 安装依赖

### 1. 安装Python依赖包

```bash
pip install litellm ollama pandas numpy scikit-learn
```

### 2. 确保Ollama服务运行

```bash
# 启动ollama服务
ollama serve
```

在另一个终端继续以下步骤。

### 3. 安装评估所需的模型

```bash
# 安装所有模型（推荐）
ollama pull llama3.2:3b
ollama pull mistral:7b
ollama pull qwen2.5:14b
ollama pull gemma2:9b
ollama pull deepseek-r1:14b
ollama pull phi4:14b
ollama pull qwen2.5-coder:7b
```

或者只安装部分模型进行测试：

```bash
# 只安装较小的模型用于快速测试
ollama pull llama3.2:3b
ollama pull mistral:7b
```

## 🚀 运行评估

### 步骤1: 检查模型可用性

```bash
python check_ollama_models.py
```

**期望输出**:
- ✅ 列出所有已安装的模型
- ✅ 测试每个模型是否可调用
- ⚠️ 显示缺失的模型

---

### 步骤2: 快速测试（推荐第一次运行）

```bash
python test_ollama_quick.py
```

**功能**:
- 只测试5个文件
- 只测试2个小模型（llama3.2:3b, mistral:7b）
- 快速验证配置是否正确
- 耗时约5-10分钟

**期望输出**:
```
🚀 Ollama 模型快速测试脚本
================================================================================

📁 读取SysML文件...
✅ 将测试 5 个文件
   - ActionTest.sysml
   - ...

📚 准备示例数据...
✅ 示例数据准备完成

================================================================================
🤖 测试模型: llama3.2:3b
================================================================================

[1/5] 处理文件: ActionTest.sysml
  📝 生成代码 (cluster 模式)... ✅ 完成 (3.45s)
  📊 评估质量... ✅ ROUGE-1: 0.234, BLEU: 0.156
  ...

================================================================================
📊 llama3.2:3b 测试结果汇总
================================================================================

CLUSTER 模式:
  ROUGE-1: 0.2451
  ROUGE-2: 0.1234
  ROUGE-3: 0.0876
  BLEU:    0.1567
  平均耗时: 3.21s
```

**如果测试通过**: 继续下一步
**如果测试失败**: 检查错误信息，确认ollama服务正在运行

---

### 步骤3: 完整评估（可选）

⚠️ **注意**: 完整评估可能需要数小时，建议在资源充足时运行

```bash
python eval_ollama_full.py
```

**功能**:
- 评估所有文件（160+个）
- 评估所有模型（7个）
- 保存所有输出
- 生成完整报告

**可以随时中断**（Ctrl+C）并重新运行，会自动跳过已完成的模型。

**输出文件**:
- `results/{model_name}/*.txt` - 所有生成的代码
- `metrics/scores/{model_name}_*.pkl` - 评分结果
- `ollama_eval_results.json` - 详细结果
- `ollama_eval_summary.csv` - 汇总表格

---

### 步骤4: 查看结果汇总

```bash
python summarize_results.py
```

**功能**:
- 读取所有评分结果
- 生成性能排名
- 比较不同模型
- 输出多种格式的报告

**输出文件**:
- `ollama_evaluation_summary.csv`
- `ollama_evaluation_summary.json`
- `ollama_evaluation_summary.xlsx`（如果支持）

**期望输出**:
```
📊 Ollama模型评估结果汇总
================================================================================

📁 找到 7 个已评估的模型
   - llama3.2_3b
   - mistral_7b
   - ...

📈 评估结果汇总表
================================================================================

模型基本信息:
--------------------------------------------------------------------------------
           model  total_files  non_empty_files  empty_files
    llama3.2_3b          320              315            5
      mistral_7b          320              318            2
           ...

Cluster模式性能:
--------------------------------------------------------------------------------
           model   rouge1   rouge2   rouge3     bleu
    llama3.2_3b   0.2451   0.1234   0.0876   0.1567
      mistral_7b   0.2678   0.1456   0.1023   0.1789
           ...

🏆 性能排名
================================================================================

CLUSTER - ROUGE1:
  qwen2.5_14b                    0.3245
  gemma2_9b                      0.2987
  ...
```

## 📊 结果文件说明

### 生成的代码

```
results/
├── llama3.2_3b/
│   ├── ActionTest_cluster.txt    # cluster模式生成
│   ├── ActionTest_folder.txt     # folder模式生成
│   └── ...
├── mistral_7b/
└── ...
```

### 评分文件

```
metrics/scores/
├── llama3.2_3b_rouge_1.pkl    # ROUGE-1分数
├── llama3.2_3b_rouge_2.pkl    # ROUGE-2分数
├── llama3.2_3b_rouge_3.pkl    # ROUGE-3分数
├── llama3.2_3b_bleu.pkl       # BLEU分数
└── ...
```

### 汇总报告

- `ollama_eval_summary.csv` - 简洁的表格
- `ollama_eval_results.json` - 详细的JSON
- `ollama_evaluation_summary.csv` - 完整统计

## 🔧 自定义配置

### 只评估特定模型

编辑 `eval_ollama_full.py`:

```python
OLLAMA_MODELS = [
    "llama3.2:3b",    # 只保留你想评估的模型
    "mistral:7b",
]
```

### 修改快速测试的文件数量

编辑 `test_ollama_quick.py`:

```python
TEST_FILE_COUNT = 10  # 改为你想要的数量
```

## 🐛 常见问题

### Q1: 提示 "ollama包未安装"

**解决**:
```bash
pip install ollama
```

### Q2: 提示 "无法获取模型列表"

**解决**: 确保ollama服务正在运行
```bash
ollama serve
```

### Q3: 模型调用超时

**解决**:
- 检查硬件资源（CPU/内存）
- 使用较小的模型
- 增加脚本中的timeout值

### Q4: 聚类数据不可用

**解决**: 脚本会自动回退到folder模式，不影响评估

### Q5: 评估中断后如何继续

**解决**: 直接重新运行，脚本会自动跳过已完成的模型
```bash
python eval_ollama_full.py  # 会从中断处继续
```

## 📈 评估指标说明

### ROUGE分数（0.0 - 1.0）
- **ROUGE-1**: 单词重叠度
- **ROUGE-2**: 二元组重叠度
- **ROUGE-3**: 三元组重叠度

分数越高越好：
- < 0.3: 较差
- 0.3 - 0.5: 中等
- \> 0.5: 良好

### BLEU分数（0.0 - 1.0）
- 综合1-4元组的精确度
- 包含长度惩罚

分数越高越好：
- < 0.2: 较差
- 0.2 - 0.4: 中等
- \> 0.4: 良好

### 评估模式

- **Cluster模式**: 使用相似代码作为示例（通常性能更好）
- **Folder模式**: 使用同目录代码作为示例（更真实）

## 💡 建议的工作流程

1. **首次使用**:
   ```bash
   python check_ollama_models.py    # 检查环境
   python test_ollama_quick.py      # 快速测试
   ```

2. **完整评估**（在有足够时间时）:
   ```bash
   python eval_ollama_full.py       # 开始完整评估
   ```

3. **查看结果**:
   ```bash
   python summarize_results.py      # 生成汇总报告
   cat ollama_eval_summary.csv      # 查看表格
   ```

4. **分析代码**:
   ```bash
   # 查看具体生成的代码
   cat results/llama3.2_3b/ActionTest_cluster.txt
   ```

## 📚 更多信息

详细文档请参考: `OLLAMA_EVALUATION_README.md`

原始项目: SysMLv2-benchmark

## ✅ 检查清单

运行评估前确认：
- [ ] Python >= 3.8
- [ ] 已安装 litellm, ollama, pandas, numpy, scikit-learn
- [ ] ollama服务正在运行（`ollama serve`）
- [ ] 至少安装了一个模型（`ollama pull llama3.2:3b`）
- [ ] 运行了 `check_ollama_models.py` 确认模型可用
- [ ] （推荐）先运行 `test_ollama_quick.py` 验证配置

开始评估！ 🚀
