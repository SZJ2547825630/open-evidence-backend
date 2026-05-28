# PICO提取处理脚本使用说明

## 功能描述
`pico_process.py` 脚本用于读取 `output` 文件夹中的MD文件，构建PICO prompt并调用多个LLM模型进行PICO元素提取。

## 主要特性
- 自动扫描 `output` 目录下所有子文件夹中的MD文件
- 支持多个LLM模型并行处理
- 使用PICO提取prompt构建器生成标准化的prompt
- 结果按文档和模型分类保存
- 详细的处理进度显示和日志记录
- 错误处理和失败任务统计

## 文件结构

### 输入结构
```
output/
├── {文档名1}/
│   └── markdown/
│       └── {文档名1}.md
├── {文档名2}/
│   └── markdown/
│       └── {文档名2}.md
└── ...
```

### 输出结构
```
output/
├── {文档名1}/
│   ├── markdown/
│   ├── pdf/
│   ├── images/
│   └── PICO/                    # 新增的PICO结果目录
│       ├── {文档名1}_openai_gpt-4-turbo_20241201_143022.json
│       ├── {文档名1}_anthropic_claude-sonnet-4.5_20241201_143025.json
│       └── ...
├── {文档名2}/
│   └── PICO/
│       └── ...
└── ...
```

## 配置文件

### model_config.json
```json
{
  "models": {
    "openai/gpt-4-turbo": {
      "api_key": "your-api-key",
      "base_url": "https://openrouter.ai/api/v1",
      "model": "openai/gpt-4-turbo"
    },
    "anthropic/claude-sonnet-4.5": {
      "api_key": "your-api-key",
      "base_url": "https://openrouter.ai/api/v1",
      "model": "anthropic/claude-sonnet-4.5"
    }
  }
}
```

## 使用方法

### 1. 直接运行脚本
```bash
cd /Users/pppsy/code/python/NewOpenEvidence/data_process/file_process
python pico_process.py
```

### 2. 后台运行
```bash
nohup python pico_process.py > PICO_process.log 2>&1 &
```

### 3. 指定特定模型
修改脚本中的 `process_all_documents` 调用：
```python
# 只使用特定模型
processor.process_all_documents(models=["openai/gpt-4-turbo", "anthropic/claude-sonnet-4.5"])
```

## 输出文件格式

每个结果文件包含以下信息：
```json
{
  "doc_name": "文档名称",
  "model_name": "模型名称",
  "timestamp": "2024-12-01T14:30:22",
  "success": true,
  "result": "LLM返回的PICO提取结果",
  "prompt_info": {
    "num_examples": 3,
    "random_seed": 42,
    "language": "en"
  }
}
```

## 支持的模型
- openai/gpt-4-turbo
- openai/chatgpt-4o-latest
- anthropic/claude-sonnet-4.5
- deepseek/deepseek-chat
- meta-llama/llama-3.1-70b-instruct

## 处理流程
1. 扫描 `output` 目录获取所有MD文件
2. 为每个MD文件读取内容
3. 使用PICO prompt构建器生成标准prompt
4. 使用每个配置的模型处理文本
5. 保存结果到对应的PICO子文件夹
6. 记录处理统计信息

## 注意事项
- 确保 `model_config.json` 配置文件存在且格式正确
- 确保 `prompts/gold_standard.json` 金标准数据文件存在
- 确保API密钥有效且有足够的配额
- 处理大量文档时可能需要较长时间
- 脚本会在每个API调用之间添加1秒延迟以避免限制
- 可以通过 Ctrl+C 中断处理过程

## 日志文件
- `pico_process.log`: 详细的处理日志
- 控制台实时显示处理进度
