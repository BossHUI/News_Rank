# -*- coding: utf-8 -*-
import numpy as np
import time
from datetime import datetime
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi
import jieba
import copy
from collections import defaultdict
import logging
import json
import os
from typing import Dict, List, Optional, Tuple, Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

try:
    import yaml
except Exception:
    yaml = None


class ConfigManager:
    """配置管理器，负责加载和管理系统配置"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径，默认为当前目录下的 config.yaml
        """
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
        
        self.config_path = config_path
        self.config = self._load_config()
        self._setup_logging()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件，支持 YAML 和 .env"""
        default_config = {
            'model': {'dense_model_name': 'BAAI/bge-base-zh-v1.5'},
            'media_weights': {},
            'risk_keywords': {},
            'ranking': {
                'weights': {'relevance': 0.6, 'timeliness': 0.4, 'authority': 0.0, 'preference': 0.0},
                'dynamic_weights': {'relevance': 0.3, 'timeliness': 0.5, 'authority': 0.1, 'preference': 0.1},
                'timeliness': {'lambda_decay': 0.05, 'unit': 'days'},  # 天级衰减，适合长时间跨度（30天内有效）
                'semantic': {'dense_weight': 0.7, 'bm25_weight': 0.3},
                'quality_threshold': 0.3,
                'textrank': {'damping': 0.85, 'max_iter': 100, 'boost_factor': 0.2, 'core_event_threshold': 0.7},
                'graph': {'similarity_threshold': 0.3, 'top_graph_n': 50, 'ann_k': 10},
                'mmr': {'lambda_param': 0.8, 'top_n_pool': 20, 'use_keyword_similarity': True}
            },
            'timeline': {'high_score_threshold': 0.7, 'persistent_event_min_count': 3},
            'logging': {'level': 'INFO'}
        }
        
        if yaml is not None and os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    file_config = yaml.safe_load(f) or {}
                    # 深度合并配置
                    default_config = self._deep_merge(default_config, file_config)
            except Exception as e:
                logging.warning(f"加载配置文件失败: {e}，使用默认配置")
        
        return default_config
    
    def _deep_merge(self, base: Dict, update: Dict) -> Dict:
        """深度合并字典"""
        result = base.copy()
        for key, value in update.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    def _setup_logging(self):
        """设置日志配置"""
        log_level = os.getenv('LOG_LEVEL', self.config.get('logging', {}).get('level', 'INFO')).upper()
        logging.basicConfig(
            level=getattr(logging, log_level, logging.INFO),
            format='%(asctime)s %(levelname)s %(name)s %(message)s'
        )
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        获取配置值，支持点号分隔的路径
        
        Args:
            key_path: 配置路径，如 'ranking.weights.relevance'
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key_path.split('.')
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default
        return value if value is not None else default
    
    @property
    def media_weights(self) -> Dict[str, float]:
        """获取媒体权重映射"""
        return self.config.get('media_weights', {})
    
    @property
    def risk_keywords(self) -> Dict[str, float]:
        """获取风险关键词映射"""
        return self.config.get('risk_keywords', {})
    
    @property
    def model_name(self) -> str:
        """获取模型名称"""
        return os.getenv('DENSE_MODEL_NAME', self.get('model.dense_model_name', 'BAAI/bge-base-zh-v1.5'))


class ScoreCalculator:
    """得分计算器，负责计算各种维度的得分"""
    
    def __init__(self, config: ConfigManager, dense_model: SentenceTransformer):
        """
        初始化得分计算器
        
        Args:
            config: 配置管理器
            dense_model: 句子嵌入模型
        """
        self.config = config
        self.dense_model = dense_model
        self.logger = logging.getLogger('news_rank.ScoreCalculator')
    
    def normalize_scores(self, scores: List[float], method: str = 'minmax') -> List[float]:
        """
        归一化分数，支持 Min-Max 和 Z-score 两种方法
        
        Args:
            scores: 待归一化的分数列表或 numpy 数组
            method: 归一化方法 ('minmax' 或 'zscore')
            
        Returns:
            范围为 [0, 1] 的归一化分数列表
        """
        # 处理 numpy 数组的情况
        if scores is None:
            return []
        if isinstance(scores, np.ndarray):
            if scores.size == 0:
                return []
            scores = scores.tolist()
        elif len(scores) == 0:
            return []
        
        min_s = min(scores)
        max_s = max(scores)
        
        # 处理所有值相同的情况
        if max_s == min_s:
            return [1.0] * len(scores) if max_s > 0 else [0.0] * len(scores)
        
        # 处理单个文档的情况（完全匹配应该得分）
        if len(scores) == 1:
            return [1.0] if scores[0] > 0 else [0.0]
        
        if method == 'zscore':
            # Z-score 风格的归一化：使用平滑的 min-max，避免极端值影响
            # 通过缩小分母来增强区分度
            range_s = max_s - min_s
            if range_s > 0:
                # 使用平滑因子，避免除以零
                smooth_factor = range_s * 0.1
                normalized = [(s - min_s + smooth_factor) / (range_s + smooth_factor * 2) for s in scores]
                # 确保结果在 [0, 1] 范围内
                normalized = [max(0.0, min(1.0, s)) for s in normalized]
                return normalized
            else:
                return [1.0] * len(scores) if max_s > 0 else [0.0] * len(scores)
        else:
            # Min-Max 归一化（默认）
            return [(s - min_s) / (max_s - min_s) for s in scores]
    
    def calculate_bm25_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        批量计算 BM25 分数并归一化
        
        Args:
            query: 用户查询字符串
            documents: 新闻正文列表
            
        Returns:
            归一化后的 BM25 分数列表
        """
        # 处理空文档列表的情况
        if not documents:
            return []
        
        # 检查完全匹配的情况（查询和文档完全相同）
        # 对于单个文档的完全匹配，直接返回 [1.0]
        if len(documents) == 1:
            query_normalized = query.lower().strip()
            doc_normalized = documents[0].lower().strip()
            if query_normalized == doc_normalized:
                return [1.0]
        
        tokenized_query = list(jieba.cut(query.lower()))
        tokenized_docs = [list(jieba.cut(doc.lower())) for doc in documents]
        
        # 对于单个文档，检查分词后是否完全匹配
        if len(documents) == 1:
            if tokenized_query == tokenized_docs[0]:
                return [1.0]
        
        bm25 = BM25Okapi(tokenized_docs)
        raw_scores = bm25.get_scores(tokenized_query)
        
        # 对于单个文档的情况，如果原始分数为 0，检查是否是高度相似或完全匹配
        if len(documents) == 1:
            if raw_scores[0] == 0:
                # 检查查询词是否都在文档中（分词后的完全匹配）
                query_tokens = set(tokenized_query)
                doc_tokens = set(tokenized_docs[0])
                # 如果查询的所有词都在文档中，或者文档的所有词都在查询中，给予最小正数
                if query_tokens and (query_tokens.issubset(doc_tokens) or doc_tokens.issubset(query_tokens)):
                    raw_scores = [0.1]
        
        # 使用 zscore 归一化处理 BM25 的长尾分布
        normalized = self.normalize_scores(raw_scores, method='zscore')
        
        # 对于单个文档的完全匹配，确保返回正数（最后的保险）
        if len(documents) == 1 and normalized[0] == 0:
            # 如果归一化后仍然是 0，检查是否是完全匹配（字符串或分词后）
            query_normalized = query.lower().strip()
            doc_normalized = documents[0].lower().strip()
            if query_normalized == doc_normalized or tokenized_query == tokenized_docs[0]:
                return [1.0]
        
        return normalized
    
    def calculate_timeliness_score(self, publish_time_str: str) -> float:
        """
        计算单个新闻的时效性得分（原始指数衰减值，未归一化）
        
        Args:
            publish_time_str: 发布时间字符串 (YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS)
            
        Returns:
            范围为 [0, 1] 的时效性得分（指数衰减）
        """
        try:
            # 兼容两种时间格式
            if len(publish_time_str) == 10:
                publish_time_str += " 00:00:00"
            
            pub_ts = time.mktime(datetime.strptime(publish_time_str, "%Y-%m-%d %H:%M:%S").timetuple())
            curr_ts = time.time()
            
            # 获取衰减单位配置（默认为天级）
            decay_unit = self.config.get('ranking.timeliness.unit', 'days')
            lambda_decay = self.config.get('ranking.timeliness.lambda_decay')
            
            # 根据配置的单位计算时间差
            if decay_unit == 'hours':
                delta_time = max(0, (curr_ts - pub_ts) / 3600)  # 小时级
            elif decay_unit == 'days':  # days（默认）
                delta_time = max(0, (curr_ts - pub_ts) / 86400)  # 天级（86400秒=1天）
            
            return np.exp(-lambda_decay * delta_time)
        except Exception as e:
            self.logger.warning(json.dumps({
                "event": "timeliness_parse_error",
                "publish_time": publish_time_str,
                "error": str(e)
            }, ensure_ascii=False))
            return 0.5
    
    def calculate_timeliness_scores_batch(self, publish_times: List[str], normalize: bool = True) -> List[float]:
        """
        批量计算时效性得分并使用 z-score 归一化
        
        通过归一化将时效性得分拉伸到与其他维度（如语义相关性）相同的数值范围，
        确保时效性权重能够真正体现在最终得分中。
        
        Args:
            publish_times: 发布时间字符串列表
            normalize: 是否使用 z-score 归一化（默认 True）
            
        Returns:
            归一化后的时效性得分列表，范围为 [0, 1]
            
        示例：
            未归一化：[0.905, 0.819, 0.091, 0.0001]  # 衰减太快，范围差异大
            归一化后：[1.0, 0.8, 0.2, 0.0]           # 保持相对关系，区分度更好
        """
        if not publish_times:
            return []
        
        # 批量计算原始指数衰减得分
        raw_scores = [self.calculate_timeliness_score(pt) for pt in publish_times]
        
        # 如果不需要归一化，直接返回原始得分
        if not normalize:
            return raw_scores
        
        # 使用 z-score 归一化增强区分度，将时效性得分拉伸到 [0, 1] 范围
        return self.normalize_scores(raw_scores, method='zscore')
    
    def get_source_weight(self, source_name: str) -> float:
        """
        查询新闻来源的权威性权重
        
        Args:
            source_name: 新闻来源名称
            
        Returns:
            范围为 [0, 1] 的权威性权重
        """
        mapping = self.config.media_weights
        source_lower = source_name.lower()
        for key, val in mapping.items():
            if key.lower() in source_lower:
                return val
        return 0.5  # 默认权重
    
    def calculate_preference_score(
        self,
        news_tags: List[str],
        user_pref_dict: Dict[str, float],
        news_embedding: Optional[np.ndarray] = None
    ) -> float:
        """
        根据新闻标签和用户偏好计算偏好得分
        
        Args:
            news_tags: 文章标签列表
            user_pref_dict: 用户偏好字典
            news_embedding: 可选，新闻内容或标签的Embedding向量
            
        Returns:
            范围为 [0, 1] 的偏好得分
        """
        if not user_pref_dict:
            return 0.5
        
        # 优先使用 Embedding 语义相似度
        if news_embedding is not None:
            try:
                tagged_prefs = [(tag, w) for tag, w in user_pref_dict.items() if w > 0]
                if tagged_prefs:
                    texts = [t for t, _ in tagged_prefs]
                    weights = np.array([w for _, w in tagged_prefs], dtype=float)
                    if weights.sum() > 0:
                        user_embs = self.dense_model.encode(texts, normalize_embeddings=True)
                        weights_norm = weights / weights.sum()
                        user_vec = np.average(user_embs, axis=0, weights=weights_norm)
                        user_vec = user_vec / (np.linalg.norm(user_vec) + 1e-12)
                        news_vec = np.array(news_embedding, dtype=float)
                        news_vec = news_vec / (np.linalg.norm(news_vec) + 1e-12)
                        return float(np.clip(np.dot(user_vec, news_vec), 0.0, 1.0))
            except Exception:
                pass
        
        # 回退：标签匹配
        if not news_tags:
            return 0.5
        
        score = sum(user_pref_dict.get(tag, 0) for tag in news_tags)
        hit_count = sum(1 for tag in news_tags if tag in user_pref_dict)
        
        if hit_count > 0:
            return min(score / hit_count, 1.0)
        return 0.2


class KnowledgeGraphEnhancer:
    """知识图谱增强器，模拟知识图谱推理"""
    
    def __init__(self, config: ConfigManager):
        """
        初始化知识图谱增强器
        
        Args:
            config: 配置管理器
        """
        self.config = config
        self.risk_keywords = config.risk_keywords
    
    def apply_boost(self, news_item: Dict[str, Any], target_entity: str) -> Tuple[float, str]:
        """
        应用知识图谱增强与理由生成
        
        Args:
            news_item: 包含 'content' 和 'title' 字段的新闻项
            target_entity: 目标企业名称
            
        Returns:
            (boost_score, reasoning) 元组
        """
        content = news_item.get('content', '') + ' ' + news_item.get('title', '')
        boost_score = 1.0
        reasoning = "常规相关性匹配。"
        
        matched_risks = [(w, score) for w, score in self.risk_keywords.items() if w in content]
        has_risk = len(matched_risks) > 0
        
        if has_risk and target_entity not in content:
            # 隐性风险：新闻有风险词，但没提目标企业
            boost_score = max([score for _, score in matched_risks])
            risk_words = ','.join([w for w, _ in matched_risks])
            reasoning = f"检测到上游风险事件({risk_words})。虽未直接提及{target_entity}，但基于知识图谱推断存在供应链传导风险。"
        elif has_risk and target_entity in content:
            # 目标实体直接关联风险
            boost_score = 1.0 + 0.1 * len(matched_risks)
            risk_words = ','.join([w for w, _ in matched_risks])
            reasoning = f"目标主体{target_entity}直接关联高风险关键词({risk_words})。"
        elif target_entity in content:
            boost_score = 1.05
            reasoning = f"新闻直接提及目标主体{target_entity}。"
        
        return boost_score, reasoning


class GraphBuilder:
    """新闻图构建器，负责构建新闻相似度图"""
    
    def __init__(self, config: ConfigManager, dense_model: SentenceTransformer):
        """
        初始化图构建器
        
        Args:
            config: 配置管理器
            dense_model: 句子嵌入模型
        """
        self.config = config
        self.dense_model = dense_model
    
    def calculate_similarity(self, news1: Dict[str, Any], news2: Dict[str, Any]) -> float:
        """
        计算两篇新闻之间的相似度
        
        Args:
            news1: 第一篇新闻
            news2: 第二篇新闻
            
        Returns:
            相似度分数（0-1 之间）
        """
        # 优先使用预计算的向量相似度
        emb1 = news1.get('embedding', None)
        emb2 = news2.get('embedding', None)
        if emb1 is not None and emb2 is not None:
            try:
                v1 = np.array(emb1).reshape(1, -1)
                v2 = np.array(emb2).reshape(1, -1)
                sim = util.cos_sim(v1, v2).item()
                return float(np.clip(sim, 0.0, 1.0))
            except Exception:
                pass
        
        # 回退：Jaccard 相似度
        text1 = news1.get('title', '') + ' ' + news1.get('news_body', news1.get('content', ''))
        text2 = news2.get('title', '') + ' ' + news2.get('news_body', news2.get('content', ''))
        words1 = set(jieba.cut(text1))
        words2 = set(jieba.cut(text2))
        if not words1 or not words2:
            return 0.0
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        return len(intersection) / len(union) if union else 0.0
    
    def build_graph(self, news_list: List[Dict[str, Any]], similarity_threshold: Optional[float] = None) -> Dict[int, List[Tuple[int, float]]]:
        """
        构建新闻相似度图（暴力方法）
        
        Args:
            news_list: 新闻列表
            similarity_threshold: 相似度阈值
            
        Returns:
            新闻图结构（字典）
        """
        if similarity_threshold is None:
            similarity_threshold = self.config.get('ranking.graph.similarity_threshold', 0.3)
        
        graph = defaultdict(list)
        for i, news1 in enumerate(news_list):
            for j, news2 in enumerate(news_list[i+1:], i+1):
                sim = self.calculate_similarity(news1, news2)
                if sim > similarity_threshold:
                    graph[i].append((j, sim))
                    graph[j].append((i, sim))
        return graph
    
    def build_graph_ann(
        self,
        news_list: List[Dict[str, Any]],
        doc_embs: List[np.ndarray],
        similarity_threshold: Optional[float] = None,
        ann_k: Optional[int] = None
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        使用 FAISS 近似最近邻构建新闻相似度图
        
        Args:
            news_list: 新闻列表
            doc_embs: 新闻嵌入向量列表
            similarity_threshold: 相似度阈值
            ann_k: FAISS 最近邻搜索数量
            
        Returns:
            新闻图结构（字典）
        """
        if similarity_threshold is None:
            similarity_threshold = self.config.get('ranking.graph.similarity_threshold', 0.3)
        if ann_k is None:
            ann_k = self.config.get('ranking.graph.ann_k', 10)
        
        try:
            import faiss
            emb = np.array(doc_embs, dtype='float32')
            d = emb.shape[1]
            index = faiss.IndexFlatIP(d)
            index.add(emb)
            sims, idxs = index.search(emb, ann_k + 1)  # 包含自身
            
            graph = defaultdict(list)
            n = len(news_list)
            for i in range(n):
                for j_pos, j in enumerate(idxs[i]):
                    if j == i:
                        continue
                    sim = float(sims[i][j_pos])
                    if sim >= similarity_threshold:
                        graph[i].append((j, sim))
                        graph[j].append((i, sim))
            return graph
        except Exception:
            # 回退到暴力方法
            return self.build_graph(news_list, similarity_threshold)


class TextRankProcessor:
    """TextRank 处理器，计算新闻的全局重要性"""
    
    def __init__(self, config: ConfigManager):
        """
        初始化 TextRank 处理器
        
        Args:
            config: 配置管理器
        """
        self.config = config
    
    def apply_boost(
        self,
        news_list: List[Dict[str, Any]],
        news_graph: Dict[int, List[Tuple[int, float]]]
    ) -> Dict[int, float]:
        """
        使用 TextRank 算法计算新闻的全局重要性
        
        Args:
            news_list: 新闻列表
            news_graph: 新闻相似度图
            
        Returns:
            每篇新闻的 TextRank 权重字典（索引 -> 权重）
        """
        if not news_graph:
            return {i: 1.0 for i in range(len(news_list))}
        
        damping = self.config.get('ranking.textrank.damping', 0.85)
        max_iter = self.config.get('ranking.textrank.max_iter', 100)
        
        n = len(news_list)
        weights = {i: 1.0 / n for i in range(n)}
        
        # 计算出度权重
        outsum = {node: sum(edge[1] for edge in edges) for node, edges in news_graph.items()}
        
        # 迭代计算 PageRank
        for iteration in range(max_iter):
            new_weights = {}
            for node in range(n):
                if node not in news_graph:
                    new_weights[node] = (1 - damping)
                else:
                    s = sum(
                        edge_weight / outsum[neighbor] * weights[neighbor]
                        for neighbor, edge_weight in news_graph[node]
                        if neighbor in outsum and outsum[neighbor] > 0
                    )
                    new_weights[node] = (1 - damping) + damping * s
            
            # 检查收敛
            if iteration > 0:
                diff = sum(abs(new_weights[i] - weights[i]) for i in range(n))
                if diff < 1e-5:
                    break
            
            weights = new_weights
        
        # 归一化到 [0, 1]
        if weights:
            min_w = min(weights.values())
            max_w = max(weights.values())
            if max_w > min_w:
                weights = {k: (v - min_w) / (max_w - min_w) for k, v in weights.items()}
        
        return weights


class DiversityController:
    """多样性控制器，实现 MMR 算法"""
    
    def __init__(self, config: ConfigManager, graph_builder: GraphBuilder):
        """
        初始化多样性控制器
        
        Args:
            config: 配置管理器
            graph_builder: 图构建器（用于计算相似度）
        """
        self.config = config
        self.graph_builder = graph_builder
    
    def maximal_marginal_relevance(
        self,
        candidate_list: List[Dict[str, Any]],
        query_emb: np.ndarray,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        实现 MMR（最大边际相关性）算法进行多样性重排
        
        Args:
            candidate_list: 已打分且包含 'embedding' 字段的新闻列表
            query_emb: 查询嵌入向量
            top_k: 返回的结果数量
            
        Returns:
            重排后的新闻列表
        """
        if not candidate_list:
            return []
        
        lambda_param = self.config.get('ranking.mmr.lambda_param', 0.8)
        use_keyword_similarity = self.config.get('ranking.mmr.use_keyword_similarity', True)
        
        selected_indices = []
        candidate_indices = list(range(len(candidate_list)))
        doc_embs = np.array([item['embedding'] for item in candidate_list])
        
        while len(selected_indices) < top_k and candidate_indices:
            best_score = -np.inf
            best_idx = -1
            
            for idx in candidate_indices:
                relevance = candidate_list[idx]['total_score']
                
                # 多样性惩罚
                if not selected_indices:
                    diversity_penalty = 0
                else:
                    selected_embs = doc_embs[selected_indices]
                    current_emb = doc_embs[idx].reshape(1, -1)
                    sim_to_selected = util.cos_sim(current_emb, selected_embs).numpy()
                    semantic_sim = np.max(sim_to_selected)
                    
                    if use_keyword_similarity:
                        keyword_sims = [
                            self.graph_builder.calculate_similarity(
                                candidate_list[idx],
                                candidate_list[selected_idx]
                            )
                            for selected_idx in selected_indices
                        ]
                        keyword_sim = max(keyword_sims) if keyword_sims else 0
                        diversity_penalty = 0.7 * semantic_sim + 0.3 * keyword_sim
                    else:
                        diversity_penalty = semantic_sim
                
                # MMR 公式
                mmr_score = lambda_param * relevance - (1 - lambda_param) * diversity_penalty
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            
            if best_idx != -1:
                selected_indices.append(best_idx)
                candidate_indices.remove(best_idx)
        
        return [candidate_list[i] for i in selected_indices]


class NewsRanker:
    """新闻排序器，主排序服务类"""
    
    def __init__(self, config: Optional[ConfigManager] = None):
        """
        初始化新闻排序器
        
        Args:
            config: 配置管理器，如果为 None 则创建新的实例
        """
        self.config = config or ConfigManager()
        self.logger = logging.getLogger('news_rank.NewsRanker')
        
        # 初始化模型
        model_name = self.config.model_name
        self.dense_model = SentenceTransformer(model_name)
        
        # 初始化各个组件
        self.score_calculator = ScoreCalculator(self.config, self.dense_model)
        self.knowledge_enhancer = KnowledgeGraphEnhancer(self.config)
        self.graph_builder = GraphBuilder(self.config, self.dense_model)
        self.textrank_processor = TextRankProcessor(self.config)
        self.diversity_controller = DiversityController(self.config, self.graph_builder)
    
    def rank(
        self,
        user_query: str,
        target_entity: str,
        news_candidates: List[Dict[str, Any]],
        user_pref: Optional[Dict[str, float]] = None,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        新闻排序服务的主入口点
        
        Args:
            user_query: 用户查询字符串
            target_entity: 目标实体名称（如企业名称）
            news_candidates: 候选新闻项列表
            user_pref: 可选的用户偏好字典
            top_k: 返回的结果数量
            
        Returns:
            包含排序结果的字典
        """
        if not news_candidates:
            return {
                "status": "success",
                "total_processed": 0,
                "top_ranked_news": [],
                "discarded_count": 0
            }
        
        start_ts = time.time()
        self.logger.info(json.dumps({
            "event": "news_rank_start",
            "total_candidates": len(news_candidates),
            "target_entity": target_entity,
            "top_k": top_k
        }, ensure_ascii=False))
        
        # 1. 批处理准备
        query_emb = self.dense_model.encode(user_query, normalize_embeddings=True)
        doc_contents = [
            n['title'] + " " + n.get('news_body', n.get('content', ''))
            for n in news_candidates
        ]
        doc_embs = self.dense_model.encode(doc_contents, normalize_embeddings=True)
        
        # 计算基础得分
        dense_scores = util.cos_sim(query_emb, doc_embs)[0].numpy()
        bm25_scores = self.score_calculator.calculate_bm25_scores(user_query, doc_contents)
        # 确保 bm25_scores 是 numpy 数组，以便与 dense_scores 进行运算
        bm25_scores = np.array(bm25_scores)
        
        dense_weight = self.config.get('ranking.semantic.dense_weight', 0.7)
        bm25_weight = self.config.get('ranking.semantic.bm25_weight', 0.3)
        
        # 2. 构建新闻图并计算 TextRank
        top_graph_n = min(
            self.config.get('ranking.graph.top_graph_n', 50),
            len(news_candidates)
        )
        prelim_scores = dense_weight * dense_scores + bm25_weight * bm25_scores
        top_graph_indices = list(np.argsort(prelim_scores)[::-1][:top_graph_n])
        news_for_graph = [news_candidates[i] for i in top_graph_indices]
        doc_embs_for_graph = [doc_embs[i] for i in top_graph_indices]
        
        # 为图构建准备嵌入
        for i, news in enumerate(news_for_graph):
            news['embedding'] = doc_embs_for_graph[i]
        
        news_graph = self.graph_builder.build_graph_ann(
            news_for_graph,
            doc_embs_for_graph,
            similarity_threshold=self.config.get('ranking.graph.similarity_threshold', 0.3),
            ann_k=self.config.get('ranking.graph.ann_k', 10)
        )
        textrank_weights_sub = self.textrank_processor.apply_boost(news_for_graph, news_graph)
        textrank_weights = {
            orig_idx: textrank_weights_sub.get(sub_idx, 0.0)
            for sub_idx, orig_idx in enumerate(top_graph_indices)
        }
        
        # 3. 批量计算时效性得分（使用 z-score 归一化）
        publish_times = [
            news.get('publish_time', news.get('crawl_time', ''))
            for news in news_candidates
        ]
        timeliness_scores = self.score_calculator.calculate_timeliness_scores_batch(
            publish_times, normalize=True
        )
        
        # 4. 为每条新闻打分
        ranked_results = []
        for i, news in enumerate(news_candidates):
            # 基础维度得分
            s_sem = dense_weight * dense_scores[i] + bm25_weight * bm25_scores[i]
            s_time = timeliness_scores[i]  # 使用批量归一化后的时效性得分
            source = news.get('source_platform', news.get('source', '默认'))
            s_auth = self.score_calculator.get_source_weight(source)
            s_pref = self.score_calculator.calculate_preference_score(
                news.get('tags', []),
                user_pref or {},
                news_embedding=doc_embs[i]
            )
            
            # 动态权重调整
            weights = self._get_weights(user_query)
            base_score = (
                s_sem * weights['relevance'] +
                s_time * weights['timeliness'] +
                s_auth * weights['authority'] +
                s_pref * weights['preference']
            )
            
            # 知识图谱增强
            content_text = news.get('news_body', news.get('content', ''))
            k_boost, reason_text = self.knowledge_enhancer.apply_boost(
                {'content': content_text, 'title': news.get('title', '')},
                target_entity
            )
            
            # TextRank 增强
            textrank_boost_factor = self.config.get('ranking.textrank.boost_factor', 0.2)
            textrank_boost = 1.0 + textrank_boost_factor * textrank_weights.get(i, 0.0)
            core_event_threshold = self.config.get('ranking.textrank.core_event_threshold', 0.7)
            
            final_score = base_score * k_boost * textrank_boost
            
            ranked_results.append({
                **news,
                "embedding": doc_embs[i],
                "total_score": final_score,
                "base_score": base_score,
                "reasoning": reason_text,
                "breakdown": {
                    "relevance_score": float(s_sem),
                    "timeliness_score": float(s_time),
                    "authority_score": float(s_auth),
                    "preference_score": float(s_pref)
                },
                "K_boost": k_boost,
                "textrank_boost": textrank_boost,
                "is_core_event": textrank_weights.get(i, 0.0) > core_event_threshold
            })
        
        # 5. 排序和过滤
        ranked_results.sort(key=lambda x: x['total_score'], reverse=True)
        quality_threshold = self.config.get('ranking.quality_threshold', 0.3)
        high_quality_results = [r for r in ranked_results if r['total_score'] >= quality_threshold]
        
        if not high_quality_results:
            return self._format_empty_result(len(news_candidates), quality_threshold, start_ts)
        
        # 6. MMR 多样性重排
        top_n_pool = min(
            self.config.get('ranking.mmr.top_n_pool', 20),
            len(high_quality_results)
        )
        final_list = self.diversity_controller.maximal_marginal_relevance(
            high_quality_results[:top_n_pool],
            query_emb,
            top_k=min(top_k, len(high_quality_results))
        )
        
        # 7. 格式化输出
        formatted_output = self._format_output(final_list)
        
        # 8. 返回结果
        return self._format_result(
            formatted_output,
            len(news_candidates),
            quality_threshold,
            start_ts
        )
    
    def _get_weights(self, user_query: str) -> Dict[str, float]:
        """获取得分权重"""
        if "最新" in user_query or "今日" in user_query:
            return self.config.get('ranking.dynamic_weights', {
                'relevance': 0.3, 'timeliness': 0.5, 'authority': 0.1, 'preference': 0.1
            })
        return self.config.get('ranking.weights', {
            'relevance': 0.6, 'timeliness': 0.4, 'authority': 0.0, 'preference': 0.0
        })
    
    def _format_output(self, final_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """格式化输出"""
        formatted_output = []
        for rank, item in enumerate(final_list, 1):
            item_copy = copy.deepcopy(item)
            if 'embedding' in item_copy:
                del item_copy['embedding']
            item_copy['rank'] = rank
            item_copy['final_score'] = item_copy['total_score']
            formatted_output.append(item_copy)
        return formatted_output
    
    def _format_empty_result(
        self,
        total_processed: int,
        quality_threshold: float,
        start_ts: float
    ) -> Dict[str, Any]:
        """格式化空结果"""
        elapsed_ms = int((time.time() - start_ts) * 1000)
        self.logger.info(json.dumps({
            "event": "news_rank_finish",
            "status": "no_high_quality_results",
            "elapsed_ms": elapsed_ms,
            "total_processed": total_processed,
            "returned": 0,
            "discarded_count": total_processed,
            "discard_rate": 1.0,
            "quality_threshold": quality_threshold,
            "core_events_count": 0
        }, ensure_ascii=False))
        return {
            "status": "no_high_quality_results",
            "message": "未发现高价值新闻，建议扩大查询范围或调整搜索条件",
            "total_processed": total_processed,
            "top_ranked_news": [],
            "discarded_count": total_processed
        }
    
    def _format_result(
        self,
        formatted_output: List[Dict[str, Any]],
        total_processed: int,
        quality_threshold: float,
        start_ts: float
    ) -> Dict[str, Any]:
        """格式化最终结果"""
        core_events_count = sum(1 for item in formatted_output if item.get('is_core_event', False))
        discarded_count = total_processed - len(formatted_output)
        discard_rate = round(discarded_count / max(1, total_processed), 4)
        elapsed_ms = int((time.time() - start_ts) * 1000)
        
        self.logger.info(json.dumps({
            "event": "news_rank_finish",
            "status": "success",
            "elapsed_ms": elapsed_ms,
            "total_processed": total_processed,
            "returned": len(formatted_output),
            "discarded_count": discarded_count,
            "discard_rate": discard_rate,
            "quality_threshold": quality_threshold,
            "core_events_count": core_events_count
        }, ensure_ascii=False))
        
        return {
            "status": "success",
            "total_processed": total_processed,
            "top_ranked_news": formatted_output,
            "discarded_count": discarded_count,
            "quality_threshold": quality_threshold,
            "core_events_count": core_events_count
        }


class TimelineAnalyzer:
    """时间线分析器，按日期分组新闻并识别持续事件"""
    
    def __init__(self, config: ConfigManager):
        """
        初始化时间线分析器
        
        Args:
            config: 配置管理器
        """
        self.config = config
    
    def group_by_timeline(self, ranked_news: List[Dict[str, Any]]) -> Tuple[Dict[str, List[Dict]], List[Dict]]:
        """
        按日期分组新闻，识别持续发酵事件
        
        Args:
            ranked_news: 排序后的新闻列表
            
        Returns:
            (时间线字典, 持续事件列表) 元组
        """
        timeline = defaultdict(list)
        
        for news in ranked_news:
            publish_time = news.get('publish_time', news.get('crawl_time', ''))
            if publish_time:
                date = publish_time[:10]  # 提取日期部分 YYYY-MM-DD
                timeline[date].append(news)
        
        # 识别持续发酵事件
        high_score_threshold = self.config.get('timeline.high_score_threshold', 0.7)
        min_count = self.config.get('timeline.persistent_event_min_count', 3)
        
        persistent_events = []
        for date, news_list in timeline.items():
            high_score_count = sum(
                1 for n in news_list
                if n.get('total_score', 0) > high_score_threshold
            )
            if high_score_count >= min_count:
                persistent_events.append({
                    'date': date,
                    'news_count': len(news_list),
                    'high_score_count': high_score_count,
                    'top_news': sorted(news_list, key=lambda x: x.get('total_score', 0), reverse=True)[0]
                })
        
        return dict(timeline), persistent_events


# 向后兼容的函数接口
# 创建全局实例以保持向后兼容性
_global_config = ConfigManager()
_global_dense_model = SentenceTransformer(_global_config.model_name)
_global_score_calculator = ScoreCalculator(_global_config, _global_dense_model)
_global_knowledge_enhancer = KnowledgeGraphEnhancer(_global_config)
_global_graph_builder = GraphBuilder(_global_config, _global_dense_model)
_global_textrank_processor = TextRankProcessor(_global_config)
_global_diversity_controller = DiversityController(_global_config, _global_graph_builder)


def normalize_scores(scores: List[float], method: str = 'minmax') -> List[float]:
    """归一化分数（向后兼容接口）"""
    return _global_score_calculator.normalize_scores(scores, method)


def calculate_bm25_scores(query: str, documents: List[str]) -> List[float]:
    """批量计算 BM25 分数（向后兼容接口）"""
    return _global_score_calculator.calculate_bm25_scores(query, documents)


def calculate_timeliness_score(publish_time_str: str, lambda_decay: Optional[float] = None) -> float:
    """计算时效性得分（向后兼容接口）"""
    return _global_score_calculator.calculate_timeliness_score(publish_time_str)


def get_source_weight(source_name: str) -> float:
    """查询新闻来源的权威性权重（向后兼容接口）"""
    return _global_score_calculator.get_source_weight(source_name)


def calculate_preference_score(
    news_tags: List[str],
    user_pref_dict: Dict[str, float],
    news_embedding: Optional[np.ndarray] = None
) -> float:
    """根据新闻标签和用户偏好计算偏好得分（向后兼容接口）"""
    return _global_score_calculator.calculate_preference_score(news_tags, user_pref_dict, news_embedding)


def apply_knowledge_boost(news_item: Dict[str, Any], target_entity: str) -> Tuple[float, str]:
    """应用知识图谱增强（向后兼容接口）"""
    return _global_knowledge_enhancer.apply_boost(news_item, target_entity)


def calculate_inter_news_similarity(news1: Dict[str, Any], news2: Dict[str, Any]) -> float:
    """计算两篇新闻之间的相似度（向后兼容接口）"""
    return _global_graph_builder.calculate_similarity(news1, news2)


def build_news_graph(news_list: List[Dict[str, Any]], similarity_threshold: float = 0.3) -> Dict[int, List[Tuple[int, float]]]:
    """构建新闻相似度图（向后兼容接口）"""
    return _global_graph_builder.build_graph(news_list, similarity_threshold)


def apply_textrank_boost(
    news_list: List[Dict[str, Any]],
    news_graph: Dict[int, List[Tuple[int, float]]],
    damping: Optional[float] = None,
    max_iter: Optional[int] = None
) -> Dict[int, float]:
    """使用 TextRank 算法计算新闻的全局重要性（向后兼容接口）"""
    return _global_textrank_processor.apply_boost(news_list, news_graph)


def maximal_marginal_relevance(
    candidate_list: List[Dict[str, Any]],
    query_emb: np.ndarray,
    top_k: int = 10,
    lambda_param: Optional[float] = None,
    use_keyword_similarity: Optional[bool] = None
) -> List[Dict[str, Any]]:
    """实现 MMR 算法进行多样性重排（向后兼容接口）"""
    return _global_diversity_controller.maximal_marginal_relevance(candidate_list, query_emb, top_k)


def news_ranking_service(
    user_query: str,
    target_entity: str,
    news_candidates: List[Dict[str, Any]],
    user_pref: Optional[Dict[str, float]] = None,
    top_k: int = 10
) -> Dict[str, Any]:
    """
    新闻排序服务的主入口点（向后兼容接口）
    
    Args:
        user_query: 用户查询字符串
        target_entity: 目标实体名称（如企业名称）
        news_candidates: 候选新闻项列表
        user_pref: 可选的用户偏好字典
        top_k: 返回的结果数量（默认值：10）
        
    Returns:
        包含排序结果的字典
    """
    ranker = NewsRanker()
    return ranker.rank(user_query, target_entity, news_candidates, user_pref, top_k)


def group_news_by_timeline(ranked_news: List[Dict[str, Any]]) -> Tuple[Dict[str, List[Dict]], List[Dict]]:
    """
    按日期分组新闻，识别持续发酵事件（向后兼容接口）
    
    Args:
        ranked_news: 排序后的新闻列表
        
    Returns:
        (时间线字典, 持续事件列表) 元组
    """
    config = ConfigManager()
    analyzer = TimelineAnalyzer(config)
    return analyzer.group_by_timeline(ranked_news)
