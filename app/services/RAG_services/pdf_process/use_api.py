import logging
import os
os.environ["MINERU_TOOLS_CONFIG_JSON"] = "/Users/pppsy/code/python/NewOpenEvidence/data_process/file_process/magic-pdf.json"#当前目录的配置文件
from magic_pdf.data.data_reader_writer import FileBasedDataWriter, FileBasedDataReader
from magic_pdf.data.dataset import PymuDocDataset
from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze
from magic_pdf.config.enums import SupportedPdfParseMethod
import re

# 配置日志
logger = logging.getLogger(__name__)
# 如果没有配置日志处理器，添加一个
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# args
# pdf_file_name = "abc.pdf"  # replace with the real pdf path
# prepare env
# local_image_dir, local_md_dir = "output/images", "output"
def remove_file_extension(file_path_str):
    # 使用正则表达式移除最后一个 '.' 及其后所有的字符（即文件扩展名）
    return re.sub(r'\.[^./]*$', '', file_path_str)
def remove_last_segment(path):
    # 使用正则表达式匹配最后一个斜杠及其后面的内容
    modified_path = re.sub(r'(/[^/]+)$', '', path)
    return modified_path
def  handle_pdf(pdf_file_name):

    #存储的文件夹
    # local_md_dir=remove_file_extension(pdf_file_name)
    # 使用 os.path.splitext 只移除最后一个扩展名，保留文件名中的其他点号
    pdf_basename = os.path.basename(pdf_file_name)
    name_without_suff = os.path.splitext(pdf_basename)[0]

    local_md_dir =remove_last_segment(name_without_suff)
    local_image_dir = local_md_dir + "/images"
    image_dir = str(os.path.basename(local_image_dir))

    os.makedirs(local_image_dir, exist_ok=True)

    image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(
        local_md_dir
    )

    # read bytes，读取文档内容
    reader1 = FileBasedDataReader("")
    pdf_bytes = reader1.read(pdf_file_name)  # read the pdf content

    # proc，常见数据集实例，自动分类？哪一步启动的模型？
    ## Create Dataset Instance
    ds = PymuDocDataset(pdf_bytes)
    #
    # infer_result = ds.apply(doc_analyze, formula_enable=False, table_enable=False, layout_model="layoutlmv3",
    #                         ocr=True)  # 文档分析工具
    # print(pdf_file_name + ":文档OCR处理")
    # ## pipeline
    # pipe_result = infer_result.pipe_ocr_mode(image_writer)
    ## inference
    if ds.classify() == SupportedPdfParseMethod.OCR:
        infer_result = ds.apply(doc_analyze, formula_enable=False, table_enable=False, layout_model="layoutlmv3",ocr=True)#文档分析工具
        print(pdf_file_name + ":文档OCR处理")
        ## pipeline
        pipe_result = infer_result.pipe_ocr_mode(image_writer)

    else:
        infer_result = ds.apply(doc_analyze, formula_enable=False, table_enable=False, layout_model="layoutlmv3",
                                ocr=False)  # 文档分析工具

        print(pdf_file_name+":文档直接提取文本处理")
        ## pipeline
        pipe_result = infer_result.pipe_txt_mode(image_writer)

    #生成输出文件

    ### draw model result on each page
    infer_result.draw_model(f"{name_without_suff}_model.pdf")

    ### draw layout result on each page
    # pipe_result.draw_layout(f"{name_without_suff}_layout.pdf")

    ### draw spans result on each page
    # pipe_result.draw_span(f"{name_without_suff}_spans.pdf")

    ### dump markdown
    pipe_result.dump_md(md_writer, f"{name_without_suff}.md", image_dir)

    ### dump content list
    # pipe_result.dump_content_list(md_writer, f"{name_without_suff}_content_list.json", image_dir)

    return f"{name_without_suff}.md"


def handle_pdf_with_folder_structure(pdf_file_name, base_output_dir="output"):
    """
    处理PDF文件并创建规范的文件夹结构
    文件夹结构：
    base_output_dir/
    └── {文档名}/
        ├── markdown/
        │   └── {文档名}.md
        ├── pdf/
        │   └── {文档名}_model.pdf
        └── images/
            └── (提取的图片文件)
    
    Args:
        pdf_file_name: PDF文件路径
        base_output_dir: 基础输出目录
        
    Returns:
        生成的markdown文件路径
    """
    import os
    import re
    
    # 获取PDF文件名（不含扩展名）
    pdf_basename = os.path.basename(pdf_file_name)
    # 使用 os.path.splitext 只移除最后一个扩展名，保留文件名中的其他点号
    name_without_suff = os.path.splitext(pdf_basename)[0]
    
    # 确保base_output_dir是绝对路径或相对于当前工作目录的路径
    # 如果base_output_dir不是绝对路径，则转换为绝对路径
    if not os.path.isabs(base_output_dir):
        # 如果base_output_dir是相对路径，使用当前工作目录作为基础
        base_output_dir = os.path.abspath(base_output_dir)
    
    # 创建文档专用文件夹结构
    doc_folder = os.path.join(base_output_dir, name_without_suff)
    markdown_dir = os.path.join(doc_folder, "markdown")
    pdf_dir = os.path.join(doc_folder, "pdf")
    images_dir = os.path.join(doc_folder, "images")
    
    # 记录将要创建的路径
    logger.info(f"[{pdf_basename}] 输出目录结构:")
    logger.info(f"  - 基础输出目录: {base_output_dir}")
    logger.info(f"  - 文档文件夹: {doc_folder}")
    logger.info(f"  - Markdown目录: {markdown_dir}")
    logger.info(f"  - PDF目录: {pdf_dir}")
    logger.info(f"  - 图片目录: {images_dir}")
    
    # 创建所有必要的目录
    os.makedirs(markdown_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    logger.info(f"[{pdf_basename}] 目录创建完成")
    
    # 创建数据写入器
    image_writer = FileBasedDataWriter(images_dir)
    md_writer = FileBasedDataWriter(markdown_dir)
    
    # 读取PDF文件
    logger.info(f"[{pdf_basename}] 开始读取PDF文件...")
    reader1 = FileBasedDataReader("")
    pdf_bytes = reader1.read(pdf_file_name)
    logger.info(f"[{pdf_basename}] PDF文件读取完成，大小: {len(pdf_bytes)} bytes")
    
    # 创建数据集实例
    logger.info(f"[{pdf_basename}] 创建数据集实例...")
    ds = PymuDocDataset(pdf_bytes)
    logger.info(f"[{pdf_basename}] 数据集实例创建完成")
    
    # 根据PDF类型选择处理方式
    logger.info(f"[{pdf_basename}] 检测PDF类型...")
    pdf_type = ds.classify()
    logger.info(f"[{pdf_basename}] PDF类型检测完成: {pdf_type}")
    
    if pdf_type == SupportedPdfParseMethod.OCR:
        print(f"{pdf_basename}: 文档OCR处理")
        logger.info(f"[{pdf_basename}] 开始OCR处理（ds.apply调用中）...")
        infer_result = ds.apply(doc_analyze, formula_enable=False, table_enable=False, 
                               layout_model="layoutlmv3", ocr=True)
        logger.info(f"[{pdf_basename}] OCR处理完成（ds.apply返回），开始生成管道结果（pipe_ocr_mode调用中）...")
        pipe_result = infer_result.pipe_ocr_mode(image_writer)
        logger.info(f"[{pdf_basename}] 管道结果生成完成（pipe_ocr_mode返回）")
    else:
        print(f"{pdf_basename}: 文档直接提取文本处理")
        logger.info(f"[{pdf_basename}] 开始直接提取文本处理（ds.apply调用中）...")
        infer_result = ds.apply(doc_analyze, formula_enable=False, table_enable=False, 
                               layout_model="layoutlmv3", ocr=False)
        logger.info(f"[{pdf_basename}] 文本提取完成（ds.apply返回），开始生成管道结果（pipe_txt_mode调用中）...")
        pipe_result = infer_result.pipe_txt_mode(image_writer)
        logger.info(f"[{pdf_basename}] 管道结果生成完成（pipe_txt_mode返回）")
    
    # 生成输出文件
    logger.info(f"[{pdf_basename}] 开始生成输出文件...")
    # 保存模型结果PDF到pdf子文件夹
    model_pdf_path = os.path.join(pdf_dir, f"{name_without_suff}_model.pdf")
    logger.info(f"[{pdf_basename}] 正在保存模型PDF到: {model_pdf_path}")
    infer_result.draw_model(model_pdf_path)
    # 验证文件是否保存成功
    if os.path.exists(model_pdf_path):
        file_size = os.path.getsize(model_pdf_path)
        logger.info(f"[{pdf_basename}] ✓ 模型PDF已保存: {model_pdf_path} (大小: {file_size} bytes)")
    else:
        logger.error(f"[{pdf_basename}] ✗ 模型PDF保存失败: {model_pdf_path}")
    
    # 保存markdown文件到markdown子文件夹
    md_filename = f"{name_without_suff}.md"
    logger.info(f"[{pdf_basename}] 正在保存Markdown文件...")
    pipe_result.dump_md(md_writer, md_filename, "images")
    
    # 返回markdown文件的完整路径
    md_file_path = os.path.join(markdown_dir, md_filename)
    # 验证Markdown文件是否保存成功
    if os.path.exists(md_file_path):
        file_size = os.path.getsize(md_file_path)
        logger.info(f"[{pdf_basename}] ✓ Markdown文件已保存: {md_file_path} (大小: {file_size} bytes)")
    else:
        logger.warning(f"[{pdf_basename}] ⚠ Markdown文件路径不存在，可能由FileBasedDataWriter保存到其他位置")
        # FileBasedDataWriter可能使用不同的保存逻辑，记录md_writer使用的目录
        logger.info(f"[{pdf_basename}] Markdown写入器目录: {markdown_dir}, 文件名: {md_filename}")
    
    logger.info(f"[{pdf_basename}] 处理完成，返回文件路径: {md_file_path}")
    return md_file_path


