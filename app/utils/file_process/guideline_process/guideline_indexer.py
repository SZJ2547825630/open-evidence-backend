"""
指南索引构建器

将抽取的Recommendation和指南元数据写入数据库和向量库。

优化特性：
- 增强向量化文本：包含更完整的上下文信息
- 结构化元数据：支持更精准的过滤检索
"""
import json
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.models.clinical_data import GuidelineMetadata, Recommendation
from .recommendation_extractor import ExtractedRecommendation

logger = logging.getLogger(__name__)


@dataclass
class IndexResult:
    """索引结果"""
    guideline_id: int
    rec_count: int
    vector_count: int = 0


class GuidelineIndexer:
    """指南索引构建器（优化版）"""
    
    COLLECTION_NAME = "recommendation_Guideline"
    
    # 向量文本最小长度阈值（太短的文本检索效果差）
    MIN_VECTOR_TEXT_LENGTH = 50
    
    def __init__(self, db_session: Session, vector_store=None):
        """
        初始化索引构建器
        
        Args:
            db_session: 数据库会话
            vector_store: 向量库实例（可选，如果不提供则不进行向量化）
        """
        self.db = db_session
        self.vector_store = vector_store
    
    def index_guideline(self, 
                        doc_info: Dict,
                        recommendations: List[ExtractedRecommendation],
                        skip_existing: bool = True) -> IndexResult:
        """
        完整索引流程：
        1. 检查是否已存在，根据 skip_existing 决定跳过或删除重建
        2. 写入指南元数据表
        3. 写入Recommendation表
        4. 向量化并写入Chroma（如果提供了vector_store）
        """
        doc_name = doc_info.get('doc_name', '')
        
        # 检查是否已存在
        existing = self.db.query(GuidelineMetadata).filter(
            GuidelineMetadata.doc_name == doc_name
        ).first()
        
        if existing:
            if skip_existing:
                # 跳过已存在的指南
                logger.info(f"指南已存在，跳过: {doc_name}")
                return IndexResult(
                    guideline_id=existing.id,
                    rec_count=existing.rec_count
                )
            else:
                # --force 模式：删除旧数据后重新处理
                logger.info(f"指南已存在，强制重新处理: {doc_name} (id={existing.id})")
                self._delete_guideline_data(existing.id)
        
        # 1. 写入指南表
        guideline = self._save_guideline_metadata(doc_info)
        logger.info(f"保存指南元数据: id={guideline.id}")
        
        # 2. 写入Recommendation表
        saved_recs = self._save_recommendations(recommendations, guideline.id)
        logger.info(f"保存Recommendation: {len(saved_recs)} 条")
        
        # 更新指南的rec_count
        guideline.rec_count = len(saved_recs)
        guideline.process_status = "completed"
        self.db.commit()
        
        # 3. 向量化入库（如果提供了vector_store）
        vector_count = 0
        if self.vector_store and saved_recs:
            vector_count = self._index_to_vector_store(saved_recs, guideline)
            logger.info(f"向量化完成: {vector_count} 条")
        
        return IndexResult(
            guideline_id=guideline.id,
            rec_count=len(saved_recs),
            vector_count=vector_count
        )
    
    def _save_guideline_metadata(self, doc_info: Dict) -> GuidelineMetadata:
        """保存指南元数据"""
        metadata = doc_info.get('metadata', {})
        
        guideline = GuidelineMetadata(
            doc_name=doc_info.get('doc_name', ''),
            title=doc_info.get('title', ''),
            doc_type=doc_info.get('doc_type', 'Guideline'),
            publish_year=metadata.get('publish_year'),
            publish_org=metadata.get('publish_org'),
            process_status="processing"
        )
        
        self.db.add(guideline)
        self.db.commit()
        self.db.refresh(guideline)
        
        return guideline
    
    def _save_recommendations(self, 
                              recommendations: List[ExtractedRecommendation],
                              guideline_id: int) -> List[Recommendation]:
        """保存Recommendation列表（包含 scenario 字段）"""
        saved = []
        
        for rec in recommendations:
            db_rec = Recommendation(
                guideline_id=guideline_id,
                scenario=rec.scenario,  # 新增：推荐场景
                rec_text=rec.rec_text,
                topic=rec.topic,
                applicability=rec.applicability.to_dict() if rec.applicability else None,
                strength=rec.strength,
                evidence_level=rec.evidence_level,
                supporting_context=rec.supporting_context,
                heading_path=rec.heading_path,
                source_block_id=rec.source_block_id,
                vector_indexed=0
            )
            self.db.add(db_rec)
            saved.append(db_rec)
        
        self.db.commit()
        
        # 刷新以获取ID
        for rec in saved:
            self.db.refresh(rec)
        
        return saved
    
    def _build_vector_text(self, rec: Recommendation, guideline: GuidelineMetadata) -> str:
        """
        构建向量化文本（场景化版本）
        
        设计理念（基于RAG专家建议）：
        - scenario 是用于向量检索匹配用户问题的核心内容
        - rec_text 和 supporting_context 作为补充语义
        
        向量文本结构：
        【推荐场景】scenario（核心，用于匹配用户问题）
        【具体建议】rec_text
        【话题】topic
        【来源】guideline.title
        """
        parts = []
        
        # 1. 推荐场景（核心，用于向量检索匹配）
        parts.append(f"【推荐场景】{rec.scenario}")
        
        # 2. 具体推荐建议
        parts.append(f"【具体建议】{rec.rec_text}")
        
        # 3. 话题分类
        parts.append(f"【话题】{rec.topic}")
        
        # 4. 来源指南
        parts.append(f"【来源】{guideline.title}")
        
        # 5. 适用范围（结构化信息，帮助检索）
        if rec.applicability:
            app = rec.applicability
            applicability_parts = []
            
            if app.get('population'):
                applicability_parts.append(f"适用人群：{app['population']}")
            
            if app.get('conditions'):
                conditions_str = "、".join(app['conditions'][:3])
                applicability_parts.append(f"适用条件：{conditions_str}")
            
            if app.get('thresholds'):
                thresholds_str = "、".join(app['thresholds'][:3])
                applicability_parts.append(f"数值阈值：{thresholds_str}")
            
            if applicability_parts:
                parts.append(f"【适用范围】" + "；".join(applicability_parts))
        
        # 组合所有部分
        vector_text = "\n".join(parts)
        
        # 确保向量文本不会太短
        if len(vector_text) < self.MIN_VECTOR_TEXT_LENGTH:
            logger.warning(f"向量文本过短({len(vector_text)}字符): {rec.scenario[:50]}...")
        
        return vector_text
    
    def _build_vector_text_compact(self, rec: Recommendation, guideline: GuidelineMetadata) -> str:
        """
        构建紧凑版向量化文本（用于向量相似度计算更高效）
        
        仅包含核心语义信息，去除格式化标签
        """
        parts = []
        
        # 来源
        parts.append(guideline.title)
        
        # 话题
        parts.append(rec.topic)
        
        # 推荐原文
        parts.append(rec.rec_text)
        
        # 上下文
        if rec.supporting_context:
            parts.append(rec.supporting_context)
        
        # 适用人群
        if rec.applicability and rec.applicability.get('population'):
            parts.append(rec.applicability['population'])
        
        return " ".join(parts)
    
    def _index_to_vector_store(self, 
                                recommendations: List[Recommendation],
                                guideline: GuidelineMetadata) -> int:
        """
        写入向量库（修复版）
        
        修复内容：
        1. rec_id 和 doc_id 直接存储字符串格式的整数，确保检索时能正确关联
        2. 增加 supporting_context 和 applicability 的完整信息到元数据
        3. 优化 paragraph_text 字段（用于检索结果展示）
        """
        if not self.vector_store:
            return 0
        
        texts = []
        metadatas = []
        ids = []
        
        for rec in recommendations:
            # 使用增强版向量文本
            vector_text = self._build_vector_text(rec, guideline)
            texts.append(vector_text)
            
            # 构建丰富的元数据（支持过滤检索）
            # 注意：rec_id 和 doc_id 存储为字符串格式的整数，便于检索时转换
            metadata = {
                # 基础ID
                "rec_id": str(rec.id),
                "doc_id": str(guideline.id),
                
                # 文档信息
                "doc_name": guideline.doc_name,
                "doc_title": guideline.title,
                "doc_type": guideline.doc_type or "Guideline",
                
                # 核心内容（场景 + 推荐）
                "scenario": rec.scenario or "",  # 推荐场景（用于检索匹配）
                "rec_text": rec.rec_text or "",  # 具体推荐（返回给用户）
                
                # 分类信息
                "topic": rec.topic or "其他",
                
                # 证据等级
                "strength": rec.strength or "",
                "evidence_level": rec.evidence_level or "",
                
                # 类型标记
                "evidence_type": "recommendation",
                "analysis_type": "Guideline",
                
                # 适用人群（便于过滤）
                "population": "",
                
                # 章节路径
                "heading_path": " > ".join(rec.heading_path) if rec.heading_path else "",
                
                # 依据说明
                "supporting_context": rec.supporting_context or "",
                
                # 适用条件 JSON
                "applicability": "",
            }
            
            # 添加适用人群信息
            if rec.applicability:
                if rec.applicability.get('population'):
                    metadata["population"] = rec.applicability['population']
                # 将完整applicability转为JSON字符串存储
                import json
                metadata["applicability"] = json.dumps(rec.applicability, ensure_ascii=False)
            
            metadatas.append(metadata)
            
            # 生成唯一ID
            chunk_id = f"rec_{guideline.id}_{rec.id}"
            ids.append(chunk_id)
            
            # 更新数据库中的向量化状态
            rec.vector_indexed = 1
            rec.vector_chunk_id = chunk_id
        
        try:
            # 调用向量库的添加方法
            # VectorStore.add_texts 的第一个参数是 doc_type（集合名称）
            self.vector_store.add_texts(
                doc_type=self.COLLECTION_NAME,
                texts=texts,
                metadatas=metadatas,
                ids=ids
            )
            self.db.commit()
            
            logger.info(f"向量化入库成功: {len(texts)} 条，集合: {self.COLLECTION_NAME}")
            return len(texts)
            
        except Exception as e:
            logger.error(f"向量化失败: {e}")
            import traceback
            traceback.print_exc()
            self.db.rollback()
            return 0
    
    def _delete_guideline_data(self, guideline_id: int) -> bool:
        """
        删除指南的关联数据（用于 --force 重新处理）
        
        删除内容：
        1. 向量库中的记录
        2. 数据库中的 Recommendation 记录
        3. 数据库中的 GuidelineMetadata 记录
        """
        try:
            # 1. 删除向量库中的记录
            if self.vector_store:
                recs = self.db.query(Recommendation).filter(
                    Recommendation.guideline_id == guideline_id
                ).all()
                chunk_ids = [rec.vector_chunk_id for rec in recs if rec.vector_chunk_id]
                
                if chunk_ids:
                    try:
                        self.vector_store.delete_by_ids(
                            doc_type=self.COLLECTION_NAME,
                            ids=chunk_ids
                        )
                        logger.info(f"从向量库删除 {len(chunk_ids)} 条记录")
                    except Exception as e:
                        logger.warning(f"从向量库删除失败: {e}")
            
            # 2. 删除数据库中的 Recommendation 记录
            deleted_count = self.db.query(Recommendation).filter(
                Recommendation.guideline_id == guideline_id
            ).delete()
            logger.info(f"从数据库删除 {deleted_count} 条 Recommendation 记录")
            
            # 3. 删除数据库中的 GuidelineMetadata 记录
            self.db.query(GuidelineMetadata).filter(
                GuidelineMetadata.id == guideline_id
            ).delete()
            
            self.db.commit()
            logger.info(f"旧数据删除完成: guideline_id={guideline_id}")
            return True
            
        except Exception as e:
            logger.error(f"删除旧数据失败: {e}")
            self.db.rollback()
            return False
    
    def delete_guideline(self, guideline_id: int) -> bool:
        """删除指南及其关联数据（公开接口）"""
        try:
            guideline = self.db.query(GuidelineMetadata).filter(
                GuidelineMetadata.id == guideline_id
            ).first()
            
            if not guideline:
                logger.warning(f"指南不存在: {guideline_id}")
                return False
            
            return self._delete_guideline_data(guideline_id)
            
        except Exception as e:
            logger.error(f"删除指南失败: {e}")
            return False
            
        except Exception as e:
            logger.error(f"删除指南失败: {e}")
            self.db.rollback()
            return False
    
    def rebuild_vector_index(self, guideline_id: int) -> int:
        """
        重建指定指南的向量索引
        
        用于：
        - 向量文本格式更新后重新索引
        - 修复向量化失败的记录
        """
        if not self.vector_store:
            logger.warning("未配置向量库，无法重建索引")
            return 0
        
        # 获取指南
        guideline = self.db.query(GuidelineMetadata).filter(
            GuidelineMetadata.id == guideline_id
        ).first()
        
        if not guideline:
            logger.warning(f"指南不存在: {guideline_id}")
            return 0
        
        # 获取所有推荐
        recs = self.db.query(Recommendation).filter(
            Recommendation.guideline_id == guideline_id
        ).all()
        
        if not recs:
            logger.warning(f"指南 {guideline_id} 没有推荐记录")
            return 0
        
        # 先删除旧的向量
        old_chunk_ids = [rec.vector_chunk_id for rec in recs if rec.vector_chunk_id]
        if old_chunk_ids:
            try:
                self.vector_store.delete_by_ids(
                    doc_type=self.COLLECTION_NAME,
                    ids=old_chunk_ids
                )
            except Exception as e:
                logger.warning(f"删除旧向量失败: {e}")
        
        # 重新向量化
        vector_count = self._index_to_vector_store(recs, guideline)
        
        logger.info(f"重建向量索引完成: 指南{guideline_id}, {vector_count}条")
        return vector_count
    
    def rebuild_all_vector_indexes(self) -> Dict[int, int]:
        """
        重建所有指南的向量索引
        
        Returns:
            Dict[guideline_id, vector_count]
        """
        results = {}
        
        guidelines = self.db.query(GuidelineMetadata).all()
        
        for guideline in guidelines:
            count = self.rebuild_vector_index(guideline.id)
            results[guideline.id] = count
        
        return results
