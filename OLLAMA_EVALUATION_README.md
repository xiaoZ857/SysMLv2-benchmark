# Ollama模型SysMLv2评估指南

本指南说明如何使用本地Ollama模型评估SysMLv2代码生成能力。

## 📋 评估的模型

本评估将测试以下7个Ollama模型：

1. `llama3.2:3b` - Meta Llama 3.2 3B
2. `mistral:7b` - Mistral 7B
3. `qwen2.5:14b` - Qwen 2.5 14B
4. `gemma2:9b` - Google Gemma 2 9B
5. `deepseek-r1:14b` - DeepSeek-R1 14B
6. `phi4:14b` - Microsoft Phi-4 14B
7. `qwen2.5-coder:7b` - Qwen 2.5 Coder 7B

## 🚀 快速开始

### 1. 环境准备

确保已安装所需的Python包：

```bash
pip install litellm ollama pandas numpy scikit-learn
```

确保Ollama服务正在运行：

```bash
ollama serve
```

### 2. 安装模型

安装所有需要评估的模型：

```bash
ollama pull llama3.2:3b
ollama pull mistral:7b
ollama pull qwen2.5:14b
ollama pull gemma2:9b
ollama pull deepseek-r1:14b
ollama pull phi4:14b
ollama pull qwen2.5-coder:7b
```

### 3. 检查模型可用性

运行检查脚本确认所有模型都可用：

```bash
python check_ollama_models.py
```

该脚本会：
- ✅ 检查ollama包是否安装
- ✅ 列出已安装的模型
- ✅ 测试每个模型是否可以正常调用
- ✅ 显示缺失的模型并提供安装命令

## 📝 评估脚本说明

### 脚本1: `check_ollama_models.py`

**用途**: 检查Ollama模型可用性

**运行**:
```bash
python check_ollama_models.py
```

**功能**:
- 检查ollama服务状态
- 列出所有已安装的模型
- 测试每个模型的调用能力
- 提供缺失模型的安装命令

---

### 脚本2: `test_ollama_quick.py`

**用途**: 快速测试模型调用能力和评估流程

**运行**:
```bash
python test_ollama_quick.py
```

**功能**:
- 只测试5个SysML文件（快速验证）
- 测试2个较小的模型（llama3.2:3b, mistral:7b）
- 生成cluster和folder两种模式的代码
- 立即计算和显示评估指标
- 耗时约5-10分钟

**适用场景**:
- ✅ 第一次运行，验证配置是否正确
- ✅ 测试模型是否能正常调用
- ✅ 快速查看评估流程
- ✅ 调试和开发

**输出**:
- 生成的代码保存在 `results/{model_name}/`
- 实时显示每个文件的评分
- 打印汇总统计信息

---

### 脚本3: `eval_ollama_full.py`

**用途**: 完整评估所有模型

**运行**:
```bash
python eval_ollama_full.py
```

**功能**:
- 评估所有SysML文件（160+个）
- 逐个评估所有7个模型
- 生成cluster和folder两种模式的代码
- 计算ROUGE-1/2/3和BLEU评分
- 保存所有模型输出
- 生成完整的评估报告
- 支持断点续传（可中断后继续）
- 耗时约数小时（取决于硬件）

**特性**:
- ✅ 自动跳过已评估的模型
- ✅ 自动保存进度
- ✅ 可以中断后继续运行
- ✅ 详细的进度显示
- ✅ 错误处理和重试机制

**输出文件**:
1. `results/{model_name}/*.txt` - 所有生成的代码
2. `metrics/scores/{model_name}_rouge_{1,2,3}.pkl` - ROUGE评分
3. `metrics/scores/{model_name}_bleu.pkl` - BLEU评分
4. `ollama_eval_results.json` - 详细评估结果
5. `ollama_eval_summary.csv` - 汇总表格
6. `eval_progress.json` - 进度信息

---

### 脚本4: `summarize_results.py`

**用途**: 汇总和分析评估结果

**运行**:
```bash
python summarize_results.py
```

**功能**:
- 读取所有已保存的评分文件
- 计算统计数据（均值、标准差、最小值、最大值）
- 生成性能排名
- 比较不同模型的性能
- 生成多种格式的报告

**输出文件**:
1. `ollama_evaluation_summary.csv` - CSV格式汇总
2. `ollama_evaluation_summary.json` - JSON格式详细结果
3. `ollama_evaluation_summary.xlsx` - Excel格式（如果支持）

**显示内容**:
- 📊 模型基本信息（文件数、成功率）
- 📈 Cluster和Folder模式的性能指标
- 🏆 各指标的性能排名（Top 5）
- 📊 统计摘要（均值、标准差、范围）

## 📊 评估指标说明

### ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

- **ROUGE-1**: 单词级别的重叠度
- **ROUGE-2**: 二元组（连续两个词）的重叠度
- **ROUGE-3**: 三元组（连续三个词）的重叠度

**计算方式**: F1分数（精确度和召回率的调和平均）

### BLEU (Bilingual Evaluation Understudy)

- 基于1-4元组的精确度
- 包含简洁惩罚（Brevity Penalty）
- 评估生成代码与真值的相似度

### 评估模式

1. **Cluster模式**: 使用聚类算法找到相似的示例代码作为上下文
2. **Folder模式**: 使用同文件夹内的示例代码作为上下文

## 📁 目录结构

```
SysMLv2-benchmark/
├── data/
│   └── examples/          # 原始SysML v2示例文件
├── prompts/               # 生成的提示词文本
├── results/               # 模型生成的代码
│   ├── llama3.2_3b/
│   ├── mistral_7b/
│   ├── qwen2.5_14b/
│   └── ...
├── metrics/
│   └── scores/            # 评分结果（pickle文件）
├── embeddings/            # 预计算的嵌入向量
├── check_ollama_models.py # 检查模型可用性
├── test_ollama_quick.py   # 快速测试
├── eval_ollama_full.py    # 完整评估
└── summarize_results.py   # 结果汇总
```

## 🔄 完整评估流程

### 步骤1: 检查环境

```bash
# 检查模型可用性
python check_ollama_models.py
```

### 步骤2: 快速测试

```bash
# 运行快速测试（推荐第一次运行）
python test_ollama_quick.py
```

预期输出：
- 每个文件的生成时间
- 实时评分（ROUGE-1, BLEU）
- 模式汇总（cluster vs folder）

### 步骤3: 完整评估

```bash
# 运行完整评估
python eval_ollama_full.py
```

特点：
- 逐个模型评估（不会同时运行多个模型）
- 每个模型完成后保存进度
- 可以随时中断（Ctrl+C）
- 重新运行会跳过已完成的模型

### 步骤4: 查看结果

```bash
# 生成结果汇总
python summarize_results.py
```

或查看生成的文件：
```bash
# 查看CSV汇总
cat ollama_eval_summary.csv

# 查看JSON详细结果
cat ollama_eval_results.json
```

## ⚙️ 自定义配置

### 修改测试的模型

编辑脚本中的模型列表：

```python
# eval_ollama_full.py
OLLAMA_MODELS = [
    "llama3.2:3b",
    "your-custom-model:tag"
]
```

### 修改上下文长度限制

```python
# eval_ollama_full.py
CONTEXT_MAX = 9000  # 修改为所需值
```

### 修改快速测试的文件数量

```python
# test_ollama_quick.py
TEST_FILE_COUNT = 5  # 修改为所需值
```

## 🐛 故障排除

### 问题1: 模型调用超时

**症状**: `timeout` 错误

**解决方案**:
- 增加timeout值（默认300秒）
- 检查硬件资源（CPU/GPU/内存）
- 使用较小的模型进行测试

### 问题2: 聚类数据不可用

**症状**: `embeddings/df_text_embedding_large.pkl` 文件不存在

**解决方案**:
- 脚本会自动回退到folder模式
- 或者运行 `clustering/clustering.ipynb` 生成嵌入

### 问题3: 评估中断

**症状**: 评估运行到一半停止

**解决方案**:
- 重新运行 `eval_ollama_full.py`
- 脚本会自动跳过已完成的模型
- 查看 `eval_progress.json` 了解进度

### 问题4: 内存不足

**症状**: OOM (Out of Memory) 错误

**解决方案**:
- 一次只评估一个模型
- 使用较小的模型
- 增加系统交换空间

## 📈 结果解读

### 分数范围

- **ROUGE分数**: 0.0 - 1.0（越高越好）
  - < 0.3: 较差
  - 0.3 - 0.5: 中等
  - \> 0.5: 良好

- **BLEU分数**: 0.0 - 1.0（越高越好）
  - < 0.2: 较差
  - 0.2 - 0.4: 中等
  - \> 0.4: 良好

### 模式比较

- **Cluster模式**: 通常性能更好，因为示例更相关
- **Folder模式**: 性能可能较低，但更真实（示例不一定相关）

### 模型比较

- 较大的模型通常性能更好，但速度更慢
- Coder系列模型在代码生成任务上可能表现更好
- 不同模型可能在不同类型的SysML结构上表现不同

## 💡 最佳实践

1. **首次运行**: 先运行 `check_ollama_models.py` 和 `test_ollama_quick.py`
2. **完整评估**: 在资源充足的机器上运行 `eval_ollama_full.py`
3. **分批评估**: 如果资源有限，可以注释掉部分模型分批评估
4. **结果分析**: 使用 `summarize_results.py` 生成报告和排名
5. **保留输出**: 所有生成的代码都保留在 `results/` 目录中，便于后续分析

## 📞 支持

如有问题或建议，请查看：
- 原始benchmark项目文档
- Ollama官方文档: https://ollama.ai/
- LiteLLM文档: https://docs.litellm.ai/

## 📄 许可证

本评估脚本遵循原SysMLv2-benchmark项目的许可证。
