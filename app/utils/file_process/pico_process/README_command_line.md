# PICO提取处理脚本 - 命令行参数使用说明

## 功能更新
脚本现在支持命令行参数，可以灵活指定输出目录、跳过特定文件夹、选择模型等。

## 命令行参数

### 基本用法
```bash
python pico_process.py
```

### 完整参数列表
```bash
python pico_process.py [选项]
```

### 参数说明

#### `--output-dir`
- **功能**: 指定输出目录路径
- **默认值**: `/Users/pppsy/code/python/NewOpenEvidence/data_process/file_process/pdf_process/output`
- **示例**: 
  ```bash
  python pico_process.py --output-dir /path/to/your/output
  ```

#### `--skip-folders`
- **功能**: 指定要跳过的文件夹名称列表
- **默认值**: 空列表（不跳过任何文件夹）
- **示例**: 
  ```bash
  # 跳过名为 "test" 和 "sample" 的文件夹
  python pico_process.py --skip-folders test sample
  
  # 跳过单个文件夹
  python pico_process.py --skip-folders test
  ```

#### `--models`
- **功能**: 指定要使用的模型列表
- **默认值**: None（使用所有配置的模型）
- **示例**: 
  ```bash
  # 只使用指定的模型
  python pico_process.py --models qwen3-max qwen-plus
  
  # 使用单个模型
  python pico_process.py --models openai/gpt-4-turbo
  ```

#### `--gold-standard`
- **功能**: 指定金标准数据文件路径
- **默认值**: `/Users/pppsy/code/python/NewOpenEvidence/data_process/prompts/gold_standard.json`
- **示例**: 
  ```bash
  python pico_process.py --gold-standard /path/to/gold_standard.json
  ```

#### `--model-config`
- **功能**: 指定模型配置文件路径
- **默认值**: `model_config.json`
- **示例**: 
  ```bash
  python pico_process.py --model-config /path/to/model_config.json
  ```

## 使用示例

### 1. 跳过特定文件夹
```bash
# 跳过名为 "test" 和 "sample" 的文件夹
python pico_process.py --skip-folders test sample
```

### 2. 只使用特定模型
```bash
# 只使用阿里百炼的模型
python pico_process.py --models qwen3-max qwen-plus
```

### 3. 组合使用多个参数
```bash
# 跳过特定文件夹，只使用特定模型
python pico_process.py --skip-folders test sample --models qwen3-max openai/gpt-4-turbo
```

### 4. 指定不同的输出目录
```bash
# 处理不同目录的文件
python pico_process.py --output-dir /path/to/other/output --skip-folders processed
```

### 5. 后台运行
```bash
# 后台运行并跳过特定文件夹
nohup python pico_process.py --skip-folders test sample > PICO_process.log 2>&1 &
```

## 日志输出
脚本会显示详细的参数信息：
```
================================================================================
PICO提取处理脚本启动
================================================================================
输出目录: /Users/pppsy/code/python/NewOpenEvidence/data_process/file_process/pdf_process/output
跳过文件夹: ['test', 'sample']
指定模型: ['qwen3-max', 'qwen-plus']
金标准文件: /Users/pppsy/code/python/NewOpenEvidence/data_process/prompts/gold_standard.json
模型配置文件: model_config.json
```

## 跳过文件夹功能
当指定 `--skip-folders` 参数时，脚本会：
1. 检查每个子文件夹的名称
2. 如果文件夹名称在跳过列表中，则跳过该文件夹
3. 在日志中显示跳过的文件夹信息
4. 只处理不在跳过列表中的文件夹

## 注意事项
- 文件夹名称匹配是精确匹配（区分大小写）
- 跳过列表为空时，处理所有文件夹
- 可以使用 `--help` 查看完整的参数说明
