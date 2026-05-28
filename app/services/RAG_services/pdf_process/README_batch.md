# 批量PDF处理脚本使用说明

## 功能描述
`batch_process.py` 脚本用于批量处理 `data/11` 目录下的所有PDF文件，调用 `handle_pdf_with_folder_structure` 函数进行文档分析和转换，并为每个文档创建规范的文件夹结构。

## 主要特性
- 自动扫描 `data/11` 目录下的所有PDF文件
- 依次调用 `handle_pdf_with_folder_structure` 函数处理每个PDF文件
- 为每个PDF文档创建专门的文件夹结构
- 详细的处理进度显示和日志记录
- 错误处理和失败文件统计
- 处理时间统计

# 前置依赖
运行downlad_models.py下载模型，并且修改配置文件magic-pdf.json
运行环境具体见：https://github.com/opendatalab/MinerU/blob/master/README_zh-CN.md
```bash
pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple
pip install uv -i https://mirrors.aliyun.com/pypi/simple
uv pip install -U "mineru[core]" -i https://mirrors.aliyun.com/pypi/simple 
```


## 使用方法

### 1. 直接运行脚本
```bash
cd /Users/pppsy/code/python/NewOpenEvidence/data_process/file_process
nohup python batch_process.py > PDF_process.log 2>&1 &
```

### 2. 作为模块导入使用
```python
from batch_process import batch_process_pdfs

# 处理指定目录的PDF文件
batch_process_pdfs("data/11", "output")
```

## 输出文件夹结构
每个PDF文件会创建一个专门的文件夹，结构如下：
```
output/
├── {文档名1}/
│   ├── markdown/
│   │   └── {文档名1}.md          # 解析后的Markdown文件
│   ├── pdf/
│   │   └── {文档名1}_model.pdf   # 模型分析结果PDF
│   └── images/
│       └── (提取的图片文件)        # 从PDF中提取的图片
├── {文档名2}/
│   ├── markdown/
│   ├── pdf/
│   └── images/
└── ...
```

## 输出说明
- 处理结果会保存在 `output` 目录下
- 每个PDF文档都有独立的文件夹
- 文件按类型分类存储（markdown、pdf、images）
- 处理过程中的日志会保存到 `batch_process.log` 文件中
- 控制台会实时显示处理进度

## 处理流程
1. 扫描 `data/11` 目录获取所有PDF文件
2. 为每个PDF文件创建专门的文件夹结构
3. 对每个PDF文件调用 `handle_pdf_with_folder_structure` 函数
4. 根据PDF类型自动选择OCR或直接文本提取
5. 生成分类存储的Markdown文件、模型结果PDF和图片
6. 记录处理结果和统计信息

## 注意事项
- 确保 `magic-pdf.json` 配置文件在当前目录
- 确保有足够的磁盘空间存储处理结果
- 处理大量文件时可能需要较长时间
- 可以通过 Ctrl+C 中断处理过程
