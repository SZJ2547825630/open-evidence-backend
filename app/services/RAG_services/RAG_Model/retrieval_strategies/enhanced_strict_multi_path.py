"""
增强的严格拆解多路召回检索策略

基于候选区块的本地抽取结果进行匹配，P和I合并匹配，带奖励/惩罚机制
"""
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
import logging
from tqdm import tqdm

from .base_strategy import RetrievalStrategy
from ..utils.medical_condition_extractor import MedicalConditionExtractor
from ..utils.similarity_calculator import SimilarityCalculator

logger = logging.getLogger(__name__)


class EnhancedStrictMultiPathRetrievalStrategy(RetrievalStrategy):
    """
    增强的严格拆解多路召回检索策略
    
    改动：
    1. P和I合并匹配（因为P和I加在一起才是完整的病症信息）
    2. P+I使用更严格的阈值0.8，其他字段（C、O等）使用0.6
    3. 对于P+I匹配，实现奖励/惩罚机制：
       - 问题中涵盖的病症，候选区块没有涵盖 → 惩罚
       - 候选区块多涵盖了病症 → 奖励（减轻多涵盖带来的相关性降低）
    """
    
    def retrieve(
        self,
        query: str,
        expanded_query: str,
        analysis_type: str,
        collection_name: str,
        where: Optional[Dict[str, Any]] = None,
        db: Optional[Session] = None,
        pi_similarity_threshold: float = 0.5,
        other_similarity_threshold: float = 0.6,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        执行增强的严格拆解多路召回检索
        
        Args:
            query: 原始问题（用于获取问题抽取结果，不用于向量检索）
            expanded_query: 扩展后的问题（用于向量检索）
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            collection_name: 向量库名称
            where: 元数据过滤条件
            db: 数据库会话
            pi_similarity_threshold: P+I合并匹配的相似度阈值（默认0.5，实际使用0.8）
            other_similarity_threshold: 其他字段的相似度阈值（默认0.6）
            **kwargs: 其他参数
            
        Returns:
            排序后的检索结果列表
        """
        logger.info(f"开始增强的严格拆解多路召回（{analysis_type}）...")
        logger.info(f"P+I阈值: {pi_similarity_threshold}, 其他字段阈值: {other_similarity_threshold}")
        
        # 1. 使用直接检索策略进行主召回，得到候选区块（同时获取文档抽取结果）
        from .direct_retrieval import DirectRetrievalStrategy
        direct_strategy = DirectRetrievalStrategy(
            retriever=self.retriever,
            query_expander=self.query_expander,
            document_extractor=self.document_extractor,
            reranker=getattr(self, "reranker", None),
        )
        
        candidate_results = direct_strategy.retrieve(
            query=query,
            expanded_query=expanded_query,
            analysis_type=analysis_type,
            collection_name=collection_name,
            where=where,
            db=db,
            **kwargs
        )
        
        logger.info(f"主召回（扩展后问题）得到 {len(candidate_results)} 个候选区块")
        
        # 2. 获取问题的抽取结果（P、I、C等）
        query_extraction_list = self.get_extraction_for_analysis_type(query, analysis_type, db=db)
        if not query_extraction_list or len(query_extraction_list) == 0:
            logger.warning(f"无法获取 {analysis_type} 的问题抽取结果，回退到直接召回")
            return candidate_results
        
        # 使用第一个抽取结果（保持向后兼容）
        query_extraction = query_extraction_list[0]
        logger.info(f"获取到问题抽取结果: {query_extraction}")
        
        # 3. 根据analysis_type确定要使用的抽取字段
        if analysis_type == "PICO":
            # P和I合并，C和O单独处理
            pi_combined = True
            other_fields = ["C"]  # C字段
            outcome_field = "O"  # O字段单独处理
        elif analysis_type == "PI-Co":
            pi_combined = True
            other_fields = ["Co"]
            outcome_field = None
        elif analysis_type == "PCC":
            pi_combined = False
            other_fields = ["Concept", "Context"]
            outcome_field = None
        else:
            logger.warning(f"未知的analysis_type: {analysis_type}，回退到直接召回")
            return candidate_results
        
        # 4. 对于每个候选区块，获取其抽取结果并计算匹配相关性
        if not self.document_extractor:
            logger.warning("文档抽取功能未启用，无法进行增强的严格拆解多路召回，回退到直接召回")
            return candidate_results
        
        # 存储每个分路的匹配结果：{field: {doi: similarity_score}}
        path_matches = {}
        if pi_combined:
            path_matches["PI"] = {}  # P+I合并匹配
        for field in other_fields:
            path_matches[field] = {}
        if outcome_field:
            path_matches[outcome_field] = {}
        
        # 存储候选区块的信息
        candidate_info = []
        total_candidates = len(candidate_results)
        candidates_with_extraction = 0
        
        # 收集所有候选区块的信息
        for candidate in candidate_results:
            doi = candidate.get('doi', '')
            doc_abstract = candidate.get('paragraph_text', '')
            doc_title = candidate.get('doc_title', '')
            
            if not doi or not doc_abstract:
                logger.debug(f"候选区块缺少DOI或摘要，跳过: {doi}")
                continue
            
            candidate_info.append({
                'doi': doi,
                'abstract': doc_abstract,
                'title': doc_title,
                'candidate': candidate
            })
        
        if not candidate_info:
            logger.warning("没有有效的候选区块")
            return []
        
        # 从候选结果中提取已获取的抽取结果（DirectRetrievalStrategy 已经批量获取过）
        abstract_to_extractions = {}
        
        # 第一步：收集已经有的抽取结果
        missing_extraction_info = []  # 需要批量查询的候选区块信息
        
        for info in candidate_info:
            candidate = info['candidate']
            abstract = info['abstract']
            doi = info['doi']
            
            # 优先使用 DirectRetrievalStrategy 已经获取的抽取结果
            if '_doc_extraction' in candidate:
                doc_extraction = candidate.get('_doc_extraction')
                if doc_extraction:
                    # 确保是列表格式（兼容后续处理）
                    if isinstance(doc_extraction, list):
                        abstract_to_extractions[abstract] = doc_extraction
                    else:
                        # 如果不是列表，转换为列表
                        abstract_to_extractions[abstract] = [doc_extraction]
                    candidates_with_extraction += 1
                    continue
            
            # 收集需要批量查询的候选区块
            missing_extraction_info.append(info)
        
        # 第二步：批量查询缺失的抽取结果（优化：一次性查询所有缺失的）
        if missing_extraction_info and self.document_extractor:
            abstracts_to_query = [info['abstract'] for info in missing_extraction_info]
            dois_to_query = [info['doi'] for info in missing_extraction_info]
            
            logger.info(f"批量查询 {len(abstracts_to_query)} 个缺失的文档抽取结果...")
            batch_extractions = self.document_extractor.batch_get_extractions_by_abstracts(
                abstracts=abstracts_to_query,
                analysis_type=analysis_type,
                dois=dois_to_query,
                db=db
            )
            
            # 将批量查询结果映射回 abstract_to_extractions
            for info in missing_extraction_info:
                abstract = info['abstract']
                doi = info['doi']
                
                doc_extractions = batch_extractions.get(abstract)
                if doc_extractions:
                    abstract_to_extractions[abstract] = doc_extractions if isinstance(doc_extractions, list) else [doc_extractions]
                    candidates_with_extraction += 1
                else:
                    logger.debug(f"无法获取候选区块的抽取结果（DOI: {doi}, {analysis_type}），跳过")
        
        # 提取问题的P+I合并文本和病症信息（用于奖励/惩罚）
        query_pi_text = ""
        query_pi_conditions = set()
        if pi_combined:
            query_p = query_extraction.get("P", "")
            query_i = query_extraction.get("I", "")
            query_pi_text = f"{query_p} {query_i}".strip()
            if query_pi_text:
                query_pi_conditions = MedicalConditionExtractor.extract(query_pi_text)
                logger.debug(f"问题P+I病症: {query_pi_conditions}")
        
        # ========== 优化：批量计算相似度 ==========
        # 第一步：收集所有需要计算的文本对
        logger.info("开始收集需要计算的文本对...")
        text_pairs_to_calculate = []
        
        # 为每个候选区块准备数据结构
        candidate_extraction_data = {}  # {doi: List[Dict]} 每个Dict包含extraction_item和对应的item_index
        
        for info in candidate_info:
            doi = info['doi']
            abstract = info['abstract']
            
            doc_extractions = abstract_to_extractions.get(abstract)
            if not doc_extractions or not isinstance(doc_extractions, list):
                continue
            
            candidate_extraction_data[doi] = []
            
            for item_idx, extraction_item in enumerate(doc_extractions):
                if not isinstance(extraction_item, dict):
                    continue
                
                candidate_extraction_data[doi].append({
                    'extraction_item': extraction_item,
                    'item_index': item_idx
                })
                
                # 1. 收集P+I合并匹配的文本对（如果适用）
                if pi_combined:
                    query_p = query_extraction.get("P", "")
                    query_i = query_extraction.get("I", "")
                    doc_p = extraction_item.get("P", "")
                    doc_i = extraction_item.get("I", "")
                    
                    query_pi = f"{query_p} {query_i}".strip()
                    doc_pi = f"{doc_p} {doc_i}".strip()
                    
                    if query_pi and doc_pi:
                        text_pairs_to_calculate.append({
                            'doi': doi,
                            'abstract': abstract,
                            'extraction_item': extraction_item,
                            'item_index': item_idx,
                            'field_type': 'PI',
                            'query_text': query_pi,
                            'doc_text': doc_pi
                        })
                
                # 2. 收集其他字段的文本对
                for field in other_fields:
                    query_field_value = query_extraction.get(field, '')
                    doc_field_value = extraction_item.get(field, '')
                    
                    if query_field_value and doc_field_value:
                        text_pairs_to_calculate.append({
                            'doi': doi,
                            'abstract': abstract,
                            'extraction_item': extraction_item,
                            'item_index': item_idx,
                            'field_type': field,
                            'query_text': query_field_value,
                            'doc_text': doc_field_value
                        })
                
                # 3. 收集O字段的文本对（如果适用）
                if outcome_field and outcome_field in query_extraction:
                    query_o = query_extraction.get(outcome_field, '')
                    doc_o = extraction_item.get(outcome_field, '')
                    
                    if query_o and doc_o:
                        text_pairs_to_calculate.append({
                            'doi': doi,
                            'abstract': abstract,
                            'extraction_item': extraction_item,
                            'item_index': item_idx,
                            'field_type': outcome_field,
                            'query_text': query_o,
                            'doc_text': doc_o
                        })
        
        logger.info(f"收集到 {len(text_pairs_to_calculate)} 个文本对需要计算相似度")
        
        # 第二步：批量计算相似度（优化：按查询文本分组，减少重复嵌入计算）
        logger.info("开始批量计算相似度...")
        similarity_results = {}  # {(doi, item_index, field_type): similarity_score}
        
        # 按查询文本分组，相同查询文本的文档可以批量处理
        query_to_pairs = {}  # {query_text: List[pair]}
        for pair in text_pairs_to_calculate:
            query_text = pair['query_text']
            if query_text not in query_to_pairs:
                query_to_pairs[query_text] = []
            query_to_pairs[query_text].append(pair)
        
        logger.info(f"按查询文本分组后，共有 {len(query_to_pairs)} 个不同的查询文本")
        
        # 对每个查询文本，批量计算与所有文档的相似度
        for query_text, pairs in tqdm(query_to_pairs.items(), desc="批量计算相似度（按查询文本分组）"):
            # 提取所有文档文本
            doc_texts = [pair['doc_text'] for pair in pairs]
            
            # 批量计算相似度（优化：对于相同的查询文本，只嵌入一次）
            similarities = SimilarityCalculator.batch_calculate(
                retriever=self.retriever,
                query_text=query_text,
                doc_texts=doc_texts
            )
            
            # 将结果映射回对应的键
            for i, pair in enumerate(pairs):
                if i < len(similarities):
                    key = (pair['doi'], pair['item_index'], pair['field_type'])
                    similarity_results[key] = similarities[i]
        
        logger.info(f"批量相似度计算完成，共计算 {len(similarity_results)} 个相似度分数")
        
        # 第三步：构建extraction_similarities并应用层级选择
        for info in candidate_info:
            doi = info['doi']
            abstract = info['abstract']
            
            if doi not in candidate_extraction_data:
                continue
            
            # 层级选择最优抽取结果
            extraction_similarities = []
            
            for data in candidate_extraction_data[doi]:
                extraction_item = data['extraction_item']
                item_idx = data['item_index']
                
                item_similarities = {
                    'extraction': extraction_item,
                    'similarities': {}
                }
                
                # 1. 获取P+I合并匹配的相似度（如果适用）
                if pi_combined:
                    query_p = query_extraction.get("P", "")
                    query_i = query_extraction.get("I", "")
                    doc_p = extraction_item.get("P", "")
                    doc_i = extraction_item.get("I", "")
                    
                    query_pi = f"{query_p} {query_i}".strip()
                    doc_pi = f"{doc_p} {doc_i}".strip()
                    
                    if query_pi and doc_pi:
                        # 从批量计算结果中获取相似度
                        pi_similarity = similarity_results.get((doi, item_idx, 'PI'), 0.0)
                        
                        # 提取文档的P+I病症信息
                        doc_pi_conditions = MedicalConditionExtractor.extract(doc_pi)
                        
                        # 计算奖励/惩罚调整系数
                        coverage_adjustment = MedicalConditionExtractor.calculate_coverage_score(
                            query_pi_conditions,
                            doc_pi_conditions
                        )
                        
                        # 应用调整系数
                        adjusted_pi_similarity = MedicalConditionExtractor.combine_similarity_with_conditions(
                            pi_similarity=pi_similarity,
                            coverage_adjustment=coverage_adjustment,
                            alpha=0.35,  # 可以根据实验调，比如 0.2~0.4
                        )

                        item_similarities['similarities']['PI'] = adjusted_pi_similarity
                        item_similarities['pi_base_similarity'] = pi_similarity
                        item_similarities['coverage_adjustment'] = coverage_adjustment
                        item_similarities['pi_conditions'] = {
                            'query': query_pi_conditions,
                            'doc': doc_pi_conditions
                        }
                    else:
                        item_similarities['similarities']['PI'] = 0.0
                
                # 2. 获取其他字段的相似度
                for field in other_fields:
                    query_field_value = query_extraction.get(field, '')
                    doc_field_value = extraction_item.get(field, '')
                    
                    if query_field_value and doc_field_value:
                        similarity = similarity_results.get((doi, item_idx, field), 0.0)
                        item_similarities['similarities'][field] = similarity
                    else:
                        item_similarities['similarities'][field] = 0.0
                
                # 3. 获取O字段的相似度（如果适用）
                if outcome_field and outcome_field in query_extraction:
                    query_o = query_extraction.get(outcome_field, '')
                    doc_o = extraction_item.get(outcome_field, '')
                    
                    if query_o and doc_o:
                        similarity = similarity_results.get((doi, item_idx, outcome_field), 0.0)
                        item_similarities['similarities'][outcome_field] = similarity
                    else:
                        item_similarities['similarities'][outcome_field] = 0.0
                
                extraction_similarities.append(item_similarities)
            
            if not extraction_similarities:
                continue
            
            # 层级选择：先按P+I筛选，再按其他字段筛选
            candidates = extraction_similarities
            
            # 第一层：P+I合并匹配（使用传入的阈值参数）
            # 注意：阈值现在由接口参数控制，不再硬编码
            actual_pi_threshold = pi_similarity_threshold
            if pi_combined:
                max_pi_similarity = max(
                    (item['similarities'].get('PI', 0.0) for item in candidates),
                    default=0.0
                )
                
                if max_pi_similarity < actual_pi_threshold:
                    logger.debug(f"DOI {doi} 的P+I最高相似度 {max_pi_similarity:.4f} 低于阈值 {actual_pi_threshold}，跳过")
                    continue
                
                candidates = [
                    item for item in candidates
                    if abs(item['similarities'].get('PI', 0.0) - max_pi_similarity) < 1e-6
                ]
                
                logger.debug(
                    f"DOI {doi} P+I筛选: 最高相似度 {max_pi_similarity:.4f}, "
                    f"剩余候选数 {len(candidates)}"
                )
            
            # 第二层：其他字段筛选（使用阈值0.6）
            for field in other_fields:
                if len(candidates) == 1:
                    break
                
                max_similarity = max(
                    (item['similarities'].get(field, 0.0) for item in candidates),
                    default=0.0
                )
                
                candidates = [
                    item for item in candidates
                    if abs(item['similarities'].get(field, 0.0) - max_similarity) < 1e-6
                ]
                
                logger.debug(
                    f"DOI {doi} 字段 {field} 筛选: 最高相似度 {max_similarity:.4f}, "
                    f"剩余候选数 {len(candidates)}"
                )
            
            # 第三层：O字段筛选（如果适用，使用阈值0.6）
            if outcome_field and len(candidates) > 1:
                max_o_similarity = max(
                    (item['similarities'].get(outcome_field, 0.0) for item in candidates),
                    default=0.0
                )
                
                candidates = [
                    item for item in candidates
                    if abs(item['similarities'].get(outcome_field, 0.0) - max_o_similarity) < 1e-6
                ]
            
            if not candidates:
                continue
            
            # 选择第一个候选
            selected_item = candidates[0]
            selected_extraction = selected_item['extraction']
            selected_similarities = selected_item['similarities']
            
            # 记录匹配结果到 path_matches
            if pi_combined and 'PI' in selected_similarities:
                pi_sim = selected_similarities['PI']
                if pi_sim >= actual_pi_threshold:
                    if doi not in path_matches['PI'] or pi_sim > path_matches['PI'].get(doi, 0.0):
                        path_matches['PI'][doi] = pi_sim
            
            for field in other_fields:
                if field in selected_similarities:
                    sim = selected_similarities[field]
                    if sim >= other_similarity_threshold:
                        if doi not in path_matches[field] or sim > path_matches[field].get(doi, 0.0):
                            path_matches[field][doi] = sim
            
            if outcome_field and outcome_field in selected_similarities:
                o_sim = selected_similarities[outcome_field]
                if o_sim >= other_similarity_threshold:
                    if doi not in path_matches[outcome_field] or o_sim > path_matches[outcome_field].get(doi, 0.0):
                        path_matches[outcome_field][doi] = o_sim
        
        logger.info(f"各分路匹配统计:")
        logger.info(f"  总候选区块数: {total_candidates}")
        logger.info(f"  成功获取抽取结果的候选区块数: {candidates_with_extraction}")
        if pi_combined:
            actual_pi_threshold = pi_similarity_threshold
            logger.info(f"  P+I路: {len(path_matches.get('PI', {}))} 个匹配（相似度 >= {actual_pi_threshold}）")
        for field in other_fields:
            logger.info(f"  {field}路: {len(path_matches.get(field, {}))} 个匹配（相似度 >= {other_similarity_threshold}）")
        if outcome_field:
            logger.info(f"  {outcome_field}路: {len(path_matches.get(outcome_field, {}))} 个匹配（相似度 >= {other_similarity_threshold}）")
        
        # 对候选区块进行过滤和排序
        filtered_and_ranked_results = []
        
        # P+I路匹配的DOI集合（用于过滤）
        pi_path_dois = set(path_matches.get("PI", {}).keys()) if pi_combined else set()
        
        # 其他路匹配的DOI集合（用于排序）
        other_path_matches_by_doi = {}
        for field in other_fields:
            for doi, similarity in path_matches.get(field, {}).items():
                if doi not in other_path_matches_by_doi:
                    other_path_matches_by_doi[doi] = {}
                other_path_matches_by_doi[doi][field] = similarity
        
        if outcome_field:
            for doi, similarity in path_matches.get(outcome_field, {}).items():
                if doi not in other_path_matches_by_doi:
                    other_path_matches_by_doi[doi] = {}
                other_path_matches_by_doi[doi][outcome_field] = similarity
        
        for candidate in candidate_results:
            candidate_doi = candidate.get('doi', '')
            
            # 规则1: 如果使用P+I合并，候选区块的DOI必须在P+I路匹配中
            if pi_combined:
                if not candidate_doi or candidate_doi not in pi_path_dois:
                    logger.debug(f"候选区块不在P+I路匹配中（DOI: {candidate_doi}），删除")
                    continue
            
            # 规则2: 计算候选区块在其他路匹配中的情况
            matched_paths = other_path_matches_by_doi.get(candidate_doi, {})
            matched_count = len(matched_paths)
            
            # 根据匹配数量设置优先级
            if matched_count >= 2:
                priority = 2
            elif matched_count == 1:
                priority = 1
            else:
                priority = 0
            
            # 计算综合相似度分数
            original_score = candidate.get('score', 0.0)
            
            # 结合P+I相似度和其他字段相似度
            all_similarities = []
            if pi_combined and candidate_doi in path_matches.get("PI", {}):
                all_similarities.append(path_matches["PI"][candidate_doi])
            for field, similarity in matched_paths.items():
                all_similarities.append(similarity)
            
            avg_similarity = sum(all_similarities) / len(all_similarities) if all_similarities else 0.0
            
            # 添加优先级和相似度信息
            candidate['multi_path_priority'] = priority
            candidate['matched_paths'] = list(matched_paths.keys())
            candidate['extraction_similarity'] = avg_similarity
            candidate['matched_count'] = matched_count  # 设置matched_count，用于后续排序和RCT调整
            #TODO 确定PICO影响的分数混合权重
            candidate['score'] = (original_score * 0.7 + avg_similarity * 0.3)
            
            filtered_and_ranked_results.append(candidate)
        
        logger.info(
            f"增强严格拆解多路召回过滤后: {len(filtered_and_ranked_results)} 个结果 "
            f"(两路相同: {sum(1 for r in filtered_and_ranked_results if r.get('multi_path_priority') == 2)}, "
            f"一路相同: {sum(1 for r in filtered_and_ranked_results if r.get('multi_path_priority') == 1)}, "
            f"零路相同: {sum(1 for r in filtered_and_ranked_results if r.get('multi_path_priority') == 0)})"
        )
        
        # 排序：先按优先级，再按分数
        filtered_and_ranked_results.sort(
            key=lambda x: (-x.get('multi_path_priority', 0), -x.get('score', 0.0))
        )
        
        return filtered_and_ranked_results

