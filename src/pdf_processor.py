"""
PDF文档处理模块 - 支持OCR文字识别
"""
import os
import sys
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

# 设置离线模式，禁用PaddleOCR的网络检查
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["HF_HUB_OFFLINE"] = "1"

# LangChain 兼容性：langchain-classic 包提供旧版模块支持
# 如果没有安装 langchain-classic，则手动创建兼容层
def _fix_langchain_compat():
    """确保 langchain.docstore 模块可用"""
    try:
        # 尝试直接导入（langchain-classic 提供）
        from langchain.docstore.document import Document
        return
    except ImportError:
        pass
    
    # 手动创建兼容层
    import types
    try:
        import langchain
        from langchain_core.documents import Document
        
        if 'langchain.docstore' not in sys.modules:
            docstore_module = types.ModuleType('langchain.docstore')
            docstore_document_module = types.ModuleType('langchain.docstore.document')
            docstore_document_module.Document = Document
            docstore_module.document = docstore_document_module
            
            sys.modules['langchain.docstore'] = docstore_module
            sys.modules['langchain.docstore.document'] = docstore_document_module
            langchain.docstore = docstore_module
    except Exception:
        pass

_fix_langchain_compat()

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """文档块"""
    chunk_id: str
    filename: str
    page_number: int
    content: str
    doc_title: str
    char_count: int


class PDFProcessor:
    """PDF文档处理器，支持OCR"""
    
    def __init__(
        self,
        use_ocr: bool = False,  # 默认禁用OCR，PaddleOCR 3.x 有兼容性问题
        ocr_batch_size: int = 8,
        chunk_size: int = 512,
        chunk_overlap: int = 128
    ):
        self.use_ocr = use_ocr
        self.ocr_batch_size = ocr_batch_size
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.ocr_engine = None
        
        if use_ocr:
            self._init_ocr()
    
    def _init_ocr(self):
        """初始化OCR引擎（使用本地模型，PaddleOCR 2.x API）"""
        # 本地OCR模型路径
        OCR_MODEL_DIR = "/share/home/202520143336/.cache/paddleocr/models"
        DET_MODEL = "ch_PP-OCRv4_det_infer"
        REC_MODEL = "ch_PP-OCRv4_rec_infer"
        CLS_MODEL = "ch_ppocr_mobile_v2.0_cls_infer"
        
        det_path = os.path.join(OCR_MODEL_DIR, DET_MODEL)
        rec_path = os.path.join(OCR_MODEL_DIR, REC_MODEL)
        cls_path = os.path.join(OCR_MODEL_DIR, CLS_MODEL)
        
        try:
            # 检查本地模型是否存在
            if not all(os.path.exists(p) for p in [det_path, rec_path, cls_path]):
                logger.warning(f"OCR模型不存在于 {OCR_MODEL_DIR}，将仅使用文本提取")
                self.use_ocr = False
                return
            
            # 设置离线模式
            os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
            
            from paddleocr import PaddleOCR
            
            # PaddleOCR 2.x API
            self.ocr_engine = PaddleOCR(
                use_angle_cls=True,
                lang='ch',
                use_gpu=True,
                show_log=False,
                det_model_dir=det_path,
                rec_model_dir=rec_path,
                cls_model_dir=cls_path,
            )
            logger.info("PaddleOCR初始化成功（使用本地模型）")
            
        except ImportError as e:
            logger.warning(f"PaddleOCR未安装: {e}，将仅使用文本提取")
            self.use_ocr = False
        except Exception as e:
            logger.warning(f"PaddleOCR初始化失败: {e}，将仅使用文本提取")
            self.use_ocr = False
    
    def process_pdf(self, pdf_path: str) -> List[DocumentChunk]:
        """处理单个PDF文件"""
        filename = os.path.basename(pdf_path)
        logger.info(f"处理PDF: {filename}")
        
        chunks = []
        try:
            doc = fitz.open(pdf_path)
            doc_title = doc.metadata.get('title', '') or filename
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # 尝试直接提取文本
                text = page.get_text().strip()
                
                # 如果文本为空且启用OCR，则进行OCR识别
                if not text and self.use_ocr and self.ocr_engine:
                    text = self._ocr_page(page)
                
                if text:
                    # 分块处理
                    page_chunks = self._split_text(
                        text=text,
                        filename=filename,
                        page_number=page_num + 1,
                        doc_title=doc_title
                    )
                    chunks.extend(page_chunks)
            
            doc.close()
            logger.info(f"  -> 生成 {len(chunks)} 个文本块")
            
        except Exception as e:
            logger.error(f"处理PDF失败 {filename}: {e}")
        
        return chunks
    
    def _ocr_page(self, page) -> str:
        """对页面进行OCR识别"""
        try:
            # 渲染页面为图像
            mat = fitz.Matrix(2.0, 2.0)  # 2x缩放提高OCR精度
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            
            # OCR识别
            import numpy as np
            from PIL import Image
            import io
            
            img = Image.open(io.BytesIO(img_data))
            img_array = np.array(img)
            
            result = self.ocr_engine.ocr(img_array, cls=True)
            
            # 提取文本
            texts = []
            if result and result[0]:
                for line in result[0]:
                    if line[1][1] > 0.5:  # 置信度阈值
                        texts.append(line[1][0])
            
            return '\n'.join(texts)
            
        except Exception as e:
            logger.warning(f"OCR识别失败: {e}")
            return ""
    
    def _split_text(
        self,
        text: str,
        filename: str,
        page_number: int,
        doc_title: str
    ) -> List[DocumentChunk]:
        """将文本分割成块"""
        chunks = []
        
        # 清理文本
        text = text.strip()
        if not text:
            return chunks
        
        # 按段落分割
        paragraphs = text.split('\n\n')
        current_chunk = ""
        chunk_idx = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            if len(current_chunk) + len(para) <= self.chunk_size:
                current_chunk += para + "\n"
            else:
                if current_chunk:
                    chunk_id = f"{filename}_p{page_number}_c{chunk_idx}"
                    chunks.append(DocumentChunk(
                        chunk_id=chunk_id,
                        filename=filename,
                        page_number=page_number,
                        content=current_chunk.strip(),
                        doc_title=doc_title,
                        char_count=len(current_chunk)
                    ))
                    chunk_idx += 1
                
                # 保留重叠部分
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + para + "\n"
                else:
                    current_chunk = para + "\n"
        
        # 处理最后一个块
        if current_chunk.strip():
            chunk_id = f"{filename}_p{page_number}_c{chunk_idx}"
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                filename=filename,
                page_number=page_number,
                content=current_chunk.strip(),
                doc_title=doc_title,
                char_count=len(current_chunk)
            ))
        
        return chunks
    
    def process_directory(self, pdf_dir: str) -> List[DocumentChunk]:
        """处理目录下所有PDF文件"""
        from tqdm import tqdm
        import time
        
        all_chunks = []
        
        pdf_files = sorted([f for f in os.listdir(pdf_dir) if f.endswith('.pdf')])
        total_files = len(pdf_files)
        logger.info(f"发现 {total_files} 个PDF文件")
        print(f"\n📁 发现 {total_files} 个PDF文件，开始处理...\n", flush=True)
        
        start_time = time.time()
        processed_count = 0
        ocr_count = 0
        error_count = 0
        
        # 使用 tqdm 显示进度
        for pdf_file in tqdm(pdf_files, desc="处理PDF", unit="文件", ncols=100):
            pdf_path = os.path.join(pdf_dir, pdf_file)
            try:
                chunks = self.process_pdf(pdf_path)
                all_chunks.extend(chunks)
                processed_count += 1
                
                # 每处理10个文件输出一次统计
                if processed_count % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = processed_count / elapsed if elapsed > 0 else 0
                    print(f"  📊 进度: {processed_count}/{total_files} ({processed_count/total_files*100:.1f}%) | "
                          f"文本块: {len(all_chunks)} | 速度: {rate:.2f} 文件/秒", flush=True)
                    
            except Exception as e:
                error_count += 1
                logger.error(f"处理失败 {pdf_file}: {e}")
        
        elapsed = time.time() - start_time
        
        print(f"\n{'='*60}", flush=True)
        print(f"✅ PDF处理完成!", flush=True)
        print(f"  - 总文件数: {total_files}", flush=True)
        print(f"  - 成功处理: {processed_count}", flush=True)
        print(f"  - 处理失败: {error_count}", flush=True)
        print(f"  - 总文本块: {len(all_chunks)}", flush=True)
        print(f"  - 总耗时: {elapsed:.1f}秒 ({elapsed/60:.1f}分钟)", flush=True)
        print(f"  - 平均速度: {processed_count/elapsed:.2f} 文件/秒", flush=True)
        print(f"{'='*60}\n", flush=True)
        
        logger.info(f"总共生成 {len(all_chunks)} 个文本块，耗时 {elapsed:.1f}秒")
        return all_chunks
