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

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

try:
    import yaml
except Exception:
    yaml = None

# 配置加载（支持 .env + config.yaml，带默认回退）

DEFAULT_MODEL_NAME = 'BAAI/bge-base-zh-v1.5'
DEFAULT_MEDIA_MAPPING = {
    # 国家级官媒（权重 1.0）
    "人民日报": 1.0, "新华社": 1.0, "路透社": 1.0,
    # 行业权威媒体（权重 0.9）
    "财新": 0.9, "36氪": 0.9, "36kr": 0.9,
    # 知名媒体（权重 0.85）
    "澎湃新闻": 0.85,
    # 地方/行业媒体（权重 0.7-0.8）
    "每日经济新闻": 0.8, "北京日报": 0.7,
    # 平台来源（权重 0.4-0.7）
    "微博": 0.4, "weibo": 0.4,
    "头条号": 0.4, "toutiao": 0.4,
    "知乎": 0.6, "zhihu": 0.6,
    "bilibili": 0.5,
    "douyin": 0.4
}

DEFAULT_RISK_KEYWORDS = {
    "断供": 1.5, "罢工": 1.4, "停产": 1.4,
    "违规": 1.3, "制裁": 1.5, "破产": 1.5,
    "环保违规": 1.3, "地缘政治": 1.2,
    "火灾": 1.3, "违约": 1.3, "贪腐": 1.3
}

CONFIG = {}
CONFIG_MEDIA_MAPPING = DEFAULT_MEDIA_MAPPING
CONFIG_RISK_KEYWORDS = DEFAULT_RISK_KEYWORDS

config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
if yaml is not None and os.path.exists(config_path):
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            CONFIG = yaml.safe_load(f) or {}
        if isinstance(CONFIG.get('media_weights'), dict):
            CONFIG_MEDIA_MAPPING = {**DEFAULT_MEDIA_MAPPING, **CONFIG['media_weights']}
        if isinstance(CONFIG.get('risk_keywords'), dict):
            CONFIG_RISK_KEYWORDS = {**DEFAULT_RISK_KEYWORDS, **CONFIG['risk_keywords']}
    except Exception:
        CONFIG = {}
        CONFIG_MEDIA_MAPPING = DEFAULT_MEDIA_MAPPING
        CONFIG_RISK_KEYWORDS = DEFAULT_RISK_KEYWORDS

# 日志配置（结构化JSON日志）
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO), format='%(asctime)s %(levelname)s %(name)s %(message)s')
logger = logging.getLogger('news_rank')

# 单例模型初始化（模型名称支持 .env 覆盖）
model_name = os.getenv('DENSE_MODEL_NAME', DEFAULT_MODEL_NAME)
dense_model = SentenceTransformer(model_name)


# 核心打分组件。

def normalize_scores(scores, method='minmax'):
    """归一化分数，支持 Min-Max 和 Z-score 两种方法
    
    Args:
        scores: 待归一化的分数列表
        method: 归一化方法 ('minmax' 或 'zscore')
        
    Returns:
        范围为 [0, 1] 的归一化分数列表
    """
    if len(scores) == 0:
        return []
    
    if method == 'zscore':
        # Z-score 归一化
        min_s = min(scores)
        max_s = max(scores)
        if max_s == min_s:
            return [1.0] * len(scores) if max_s > 0 else [0.0] * len(scores)
        # 归一化策略，避免极端值影响
        return [(s - min_s/10.0) / (max_s - min_s/10.0) for s in scores]
    else:
        # Min-Max 归一化（默认）
        min_s = min(scores)
        max_s = max(scores)
        if max_s == min_s:
            return [1.0] * len(scores) if max_s > 0 else [0.0] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]

def calculate_bm25_scores(query, documents):
    """批量计算 BM25 分数并归一化
    
    Args:
        query: 用户查询字符串
        documents: 新闻正文列表
        
    Returns:
        归一化后的 BM25 分数列表
    """
    # 使用 jieba 进行中文分词
    tokenized_query = list(jieba.cut(query.lower()))
    tokenized_docs = [list(jieba.cut(doc.lower())) for doc in documents]
    
    bm25 = BM25Okapi(tokenized_docs)
    raw_scores = bm25.get_scores(tokenized_query)
    
    # 使用 zscore 归一化处理 BM25 的长尾分布，提升鲁棒性
    return normalize_scores(raw_scores, method='zscore')

def calculate_timeliness_score(publish_time_str, lambda_decay=0.1):
    """计算时效性得分，使用指数衰减。
    
    Args:
        publish_time_str: 发布时间字符串 (YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS)
        lambda_decay: 衰减系数（默认值：0.1）
        
    Returns:
        范围为 [0, 1] 的时效性得分
    """
    try:
        # 兼容两种时间格式：YYYY-MM-DD 和 YYYY-MM-DD HH:MM:SS
        if len(publish_time_str) == 10:
            publish_time_str += " 00:00:00"
        
        pub_ts = time.mktime(datetime.strptime(publish_time_str, "%Y-%m-%d %H:%M:%S").timetuple())
        curr_ts = time.time()
        delta_hours = (curr_ts - pub_ts) / 3600
        
        # 避免负数时间差（未来日期）
        if delta_hours < 0:
            delta_hours = 0 
        
        return np.exp(-lambda_decay * delta_hours)
    except Exception as e:
        logger.warning(json.dumps({"event": "timeliness_parse_error", "publish_time": publish_time_str, "error": str(e)}, ensure_ascii=False))
        return 0.5  # 默认中等权重。

def get_source_weight(source_name):
    """查询新闻来源的权威性权重
    
    根据预定义的映射表将新闻来源映射到可信度权重
    支持 source_platform 字段 (weibo|zhihu|bilibili|toutiao|douyin 等)
    
    Args:
        source_name: 新闻来源名称。
        
    Returns:
        范围为 [0, 1] 的权威性权重。
    """
    mapping = CONFIG_MEDIA_MAPPING
    source_lower = source_name.lower()
    for key, val in mapping.items():
        if key.lower() in source_lower:
            return val
    return 0.5  # 默认权重

def calculate_preference_score(news_tags, user_pref_dict, news_embedding=None):
    """根据新闻标签和用户偏好计算偏好得分
    
    优先使用Embedding语义相似度；在无向量或用户嵌入时回退到标签匹配。
    
    Args:
        news_tags: 文章标签列表 (如 ['科技', '半导体'])。
        user_pref_dict: 用户偏好字典 (如 {'科技': 0.8, '娱乐': 0.1})
        news_embedding: 可选，新闻内容或标签的Embedding向量
        
    Returns:
        范围为 [0, 1] 的偏好得分
    """
    if not user_pref_dict:
        return 0.5

    # 1) 若提供了新闻向量，尝试构造用户兴趣向量并做余弦相似
    if news_embedding is not None:
        try:
            # 基于用户偏好标签加权生成用户兴趣向量
            tagged_prefs = [(tag, w) for tag, w in user_pref_dict.items() if w > 0]
            if tagged_prefs:
                texts = [t for t, _ in tagged_prefs]
                weights = np.array([w for _, w in tagged_prefs], dtype=float)
                if weights.sum() > 0:
                    user_embs = dense_model.encode(texts, normalize_embeddings=True)
                    # 加权平均得到用户兴趣向量
                    weights_norm = weights / weights.sum()
                    user_vec = np.average(user_embs, axis=0, weights=weights_norm)
                    user_vec = user_vec / (np.linalg.norm(user_vec) + 1e-12)
                    news_vec = np.array(news_embedding, dtype=float)
                    news_vec = news_vec / (np.linalg.norm(news_vec) + 1e-12)
                    sim = float(np.clip(np.dot(user_vec, news_vec), 0.0, 1.0))
                    return sim
        except Exception:
            # 任意异常则回退到标签规则
            pass

    # 2) 回退：标签匹配（原有逻辑）
    if not news_tags:
        return 0.5
    score = 0.0
    hit_count = 0
    for tag in news_tags:
        if tag in user_pref_dict:
            score += user_pref_dict[tag]
            hit_count += 1
    if hit_count > 0:
        return min(score / hit_count, 1.0)
    return 0.2  # 无标签匹配时的基础分

# 知识图谱与推理模拟

def apply_knowledge_boost(news_item, target_entity):
    """模拟知识图谱增强与理由生成。
    
    生产环境应查询 Neo4j 获取实际的供应链关系。
    
    Args:
        news_item: 包含 'content' 和 'title' 字段的新闻项。
        target_entity: 目标企业名称。
        
    Returns:
        (boost_score, reasoning) 元组，其中 boost_score > 1.0 时会放大得分。
    """
    content = news_item.get('content', '') + ' ' + news_item.get('title', '')
    boost_score = 1.0
    reasoning = "常规相关性匹配。"
    
    # 模拟规则：供应链风险传导（基于方案中的 focus_areas）。
    risk_keywords = CONFIG_RISK_KEYWORDS
    
    matched_risks = [(w, score) for w, score in risk_keywords.items() if w in content]
    has_risk = len(matched_risks) > 0
    
    if has_risk and target_entity not in content:
        # 典型的"隐性风险"：新闻有风险词，但没提目标企业。
        # 可能是供应商出事 - 模拟图谱命中。
        boost_score = max([score for _, score in matched_risks])
        risk_words = ','.join([w for w, _ in matched_risks])
        reasoning = f"检测到上游风险事件({risk_words})。虽未直接提及{target_entity}，但基于知识图谱推断存在供应链传导风险。"
    elif has_risk and target_entity in content:
        # 目标实体直接关联风险。
        boost_score = 1.0 + 0.1 * len(matched_risks)  # 多个风险词叠加。
        risk_words = ','.join([w for w, _ in matched_risks])
        reasoning = f"目标主体{target_entity}直接关联高风险关键词({risk_words})。"
    elif target_entity in content:
        boost_score = 1.05
        reasoning = f"新闻直接提及目标主体{target_entity}。"
        
    return boost_score, reasoning

# 新闻文档间相似度计算（借鉴 https://github.com/liuhuanyong/ImportantEventExtractor）

def calculate_inter_news_similarity(news1, news2):
    """计算两篇新闻之间的相似度。
    
    优先使用Embedding余弦相似度；缺少Embedding时回退到Jaccard。用于识别重复新闻和核心事件。
    
    Args:
        news1: 第一篇新闻（包含 'title' 和 'content' 字段）
        news2: 第二篇新闻（包含 'title' 和 'content' 字段）
        
    Returns:
        相似度分数（0-1 之间）
    """
    # 优先使用预计算的向量相似度（更准确且无需分词）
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
    
    # 回退：Jaccard（jieba分词）保持兼容
    text1 = news1.get('title', '') + ' ' + news1.get('news_body', news1.get('content', ''))
    text2 = news2.get('title', '') + ' ' + news2.get('news_body', news2.get('content', ''))
    words1 = set(jieba.cut(text1))
    words2 = set(jieba.cut(text2))
    if not words1 or not words2:
        return 0.0
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    return len(intersection) / len(union) if union else 0.0

def build_news_graph(news_list, similarity_threshold=0.3):
    """构建新闻相似度图，识别核心事件
    
    通过文档间关系识别被多篇引用的核心新闻
    
    Args:
        news_list: 新闻列表
        similarity_threshold: 相似度阈值
        
    Returns:
        新闻图结构（字典）
    """
    graph = defaultdict(list)
    
    for i, news1 in enumerate(news_list):
        for j, news2 in enumerate(news_list[i+1:], i+1):
            sim = calculate_inter_news_similarity(news1, news2)
            if sim > similarity_threshold:
                graph[i].append((j, sim))
                graph[j].append((i, sim))
    
    return graph

# 新增：基于FAISS的近似最近邻构图，避免O(N^2)暴力比较

def build_news_graph_ann(news_list, doc_embs, similarity_threshold=0.3, ann_k=10):
    """使用FAISS近似最近邻构建新闻相似度图
    当FAISS不可用时回退到原双重循环（建议先截断候选集）
    
    Args:
        news_list: 新闻列表
        doc_embs: 新闻嵌入向量列表
        similarity_threshold: 相似度阈值
        ann_k: FAISS最近邻搜索数量

    Returns:
        新闻图结构（字典）
    """
    graph = defaultdict(list)
    try:
        import faiss
        emb = np.array(doc_embs, dtype='float32')
        d = emb.shape[1]
        index = faiss.IndexFlatIP(d)  # 归一化后使用内积等同余弦
        index.add(emb)
        sims, idxs = index.search(emb, ann_k + 1)  # 包含自身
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
        # 回退到原双重循环（此时新闻数量建议先截断）
        return build_news_graph(news_list, similarity_threshold)

def apply_textrank_boost(news_list, news_graph, damping=0.85, max_iter=100):
    """使用 TextRank 算法计算新闻的全局重要性
    

    识别被多篇新闻引用的核心事件，提升其权重
    
    Args:
        news_list: 新闻列表
        news_graph: 新闻相似度图
        damping: 阻尼系数（默认 0.85）
        max_iter: 最大迭代次数
        
    Returns:
        每篇新闻的 TextRank 权重字典（索引 -> 权重）
    """
    if not news_graph:
        return {i: 1.0 for i in range(len(news_list))}
    
    # 初始化权重
    n = len(news_list)
    weights = {i: 1.0 / n for i in range(n)}
    
    # 计算出度权重
    outsum = {}
    for node, edges in news_graph.items():
        outsum[node] = sum(edge[1] for edge in edges)
    
    # 迭代计算 PageRank
    for iteration in range(max_iter):
        new_weights = {}
        for node in range(n):
            if node not in news_graph:
                new_weights[node] = (1 - damping)
            else:
                s = 0
                for neighbor, edge_weight in news_graph[node]:
                    if neighbor in outsum and outsum[neighbor] > 0:
                        s += edge_weight / outsum[neighbor] * weights[neighbor]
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

# 多样性控制 (MMR) - 最大边际相关性

def maximal_marginal_relevance(candidate_list, query_emb, top_k=10, lambda_param=0.7, use_keyword_similarity=True):
    """实现 MMR（最大边际相关性）算法进行多样性重排。
    
    
    Args:
        candidate_list: 已打分且包含 'embedding' 字段的新闻列表
        query_emb: 查询嵌入向量
        top_k: 返回的结果数量（默认值：5）
        lambda_param: 相关性与多样性的权衡参数
            0.7 强调相关性，0.3 强调多样性
        use_keyword_similarity: 是否结合关键词相似度（借鉴 doc_rank.py）
            
    Returns:
        重排后的新闻列表（兼具多样性和相关性）
    """
    if not candidate_list:
        return []

    selected_indices = []
    candidate_indices = list(range(len(candidate_list)))
    
    # 提取所有候选新闻项的嵌入
    # 注意：确保 candidate_list 包含预计算的嵌入
    doc_embs = np.array([item['embedding'] for item in candidate_list])
    
    # 计算所有文档与查询的相似度 (Sim_1)
    # 复用预计算的 total_score 作为相关性依据（包含时效性、权威性等）
    sim_to_query = util.cos_sim(query_emb, doc_embs)[0].numpy()
    
    while len(selected_indices) < top_k and candidate_indices:
        best_score = -np.inf
        best_idx = -1
        
        for idx in candidate_indices:
            # 第一部分：相关性。
            # 复用预计算的 total_score 作为相关性依据（包含时效性、权威性等）
            relevance = candidate_list[idx]['total_score'] 
            
            # 第二部分：多样性（与已选文档的最大相似度）
            if not selected_indices:
                diversity_penalty = 0
            else:
                selected_embs = doc_embs[selected_indices]
                current_emb = doc_embs[idx].reshape(1, -1)
                # 计算当前文档与已选文档的相似度。
                sim_to_selected = util.cos_sim(current_emb, selected_embs).numpy()
                semantic_sim = np.max(sim_to_selected)
                
                # 结合关键词相似度
                if use_keyword_similarity:
                    keyword_sims = []
                    for selected_idx in selected_indices:
                        kw_sim = calculate_inter_news_similarity(
                            candidate_list[idx], 
                            candidate_list[selected_idx]
                        )
                        keyword_sims.append(kw_sim)
                    keyword_sim = max(keyword_sims) if keyword_sims else 0
                    # 融合语义相似度和关键词相似度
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


def news_ranking_service(user_query, target_entity, news_candidates, user_pref=None, top_k=10):
    """新闻排序服务的主入口点
    
    实现完整的排序管道：打分、过滤、多样性重排和输出格式化
    
    Args:
        user_query: 用户查询字符串
        target_entity: 目标实体名称（如企业名称）
        news_candidates: 候选新闻项列表
        user_pref: 可选的用户偏好字典
        top_k: 返回的结果数量（默认值：10）
        
    Returns:
        包含以下键的字典：
            - status: 成功状态
            - total_processed: 处理的新闻总数
            - top_ranked_news: 排序后的新闻列表（含得分和理由）
            - discarded_count: 被过滤的项目数
    """
    if not news_candidates:
        return {
            "status": "success",
            "total_processed": 0,
            "top_ranked_news": [],
            "discarded_count": 0
        }

    # 1. 批处理准备
    start_ts = time.time()
    logger.info(json.dumps({"event": "news_rank_start", "total_candidates": len(news_candidates), "target_entity": target_entity, "top_k": top_k}, ensure_ascii=False))
    # 将查询编码为嵌入向量
    query_emb = dense_model.encode(user_query, normalize_embeddings=True)
    
    # 提取文本用于 BM25（标题 + 正文提升匹配精度）
    doc_contents = [n['title'] + " " + n.get('news_body', n.get('content', '')) for n in news_candidates]
    
    # 批量计算稠密相似度得分
    doc_embs = dense_model.encode(doc_contents, normalize_embeddings=True)
    dense_scores = util.cos_sim(query_emb, doc_embs)[0].numpy()
    
    # 批量计算归一化的 BM25 得分
    bm25_scores = calculate_bm25_scores(user_query, doc_contents)
    
    ranked_results = []
    
    # 1.5 构建新闻图并计算 TextRank 全局重要性
    top_graph_N = min(50, len(news_candidates))
    prelim_scores = 0.7 * dense_scores + 0.3 * bm25_scores
    top_graph_indices = list(np.argsort(prelim_scores)[::-1][:top_graph_N])
    news_for_graph = [news_candidates[i] for i in top_graph_indices]
    doc_embs_for_graph = [doc_embs[i] for i in top_graph_indices]

    # 优先使用ANN构图，失败则回退到有限对比
    news_graph = build_news_graph_ann(news_for_graph, doc_embs_for_graph, similarity_threshold=0.3, ann_k=10)
    textrank_weights_sub = apply_textrank_boost(news_for_graph, news_graph)
    # 将子图权重映射回原索引（未在子图中的默认不加权）
    textrank_weights = {orig_idx: textrank_weights_sub.get(sub_idx, 0.0) for sub_idx, orig_idx in enumerate(top_graph_indices)}
    
    # 2. 精排：为每条新闻项打分
    for i, news in enumerate(news_candidates):
        # --- 基础维度 ---
        # 语义得分 (Dense + BM25)
        s_sem = 0.7 * dense_scores[i] + 0.3 * bm25_scores[i]
        
        # 时效性得分（使用 publish_time 字段）
        publish_time = news.get('publish_time', news.get('crawl_time', ''))
        s_time = calculate_timeliness_score(publish_time)
        
        # 权威性得分（使用 source_platform 字段）
        source = news.get('source_platform', news.get('source', '默认'))
        s_auth = get_source_weight(source)
        
        # 偏好得分
        s_pref = calculate_preference_score(news.get('tags', []), user_pref or {}, news_embedding=doc_embs[i])
        
        # --- 加权求和（权重和 = 1.0）---
        # 动态调整权重：若查询提及"最新"或"今日"，则提升时效性
        w_rel, w_time, w_auth, w_pref = 0.5, 0.3, 0.1, 0.1
        if "最新" in user_query or "今日" in user_query:
            w_rel, w_time, w_auth, w_pref = 0.3, 0.5, 0.1, 0.1
            
        base_score = (s_sem * w_rel) + (s_time * w_time) + (s_auth * w_auth) + (s_pref * w_pref)
        
        # --- 知识图谱增强（提升）---
        content_text = news.get('news_body', news.get('content', ''))
        k_boost, reason_text = apply_knowledge_boost(
            {'content': content_text, 'title': news.get('title', '')}, 
            target_entity
        )
        
        # 应用 TextRank 全局重要性加权（识别核心事件）
        textrank_boost = 1.0 + 0.2 * textrank_weights.get(i, 0.0)  # 最多提升 20%
        
        final_score = base_score * k_boost * textrank_boost
        
        ranked_results.append({
            **news,  # 保留原始数据
            "embedding": doc_embs[i],  # 用于 MMR
            "total_score": final_score,
            "base_score": base_score,
            "reasoning": reason_text,  # 填充缺少的 API 字段
            "breakdown": {
                "relevance_score": float(s_sem),
                "timeliness_score": float(s_time), 
                "authority_score": float(s_auth),
                "preference_score": float(s_pref)
            },
            "K_boost": k_boost,
            "textrank_boost": textrank_boost,  # 新增：TextRank 全局重要性
            "is_core_event": textrank_weights.get(i, 0.0) > 0.7  # 标记核心事件
        })
        
    # 3. 按总得分排序（粗排）
    ranked_results.sort(key=lambda x: x['total_score'], reverse=True)
    
    # 3.5 质量阈值过滤
    # 过滤掉得分过低的新闻，避免返回低质量结果
    quality_threshold = 0.3
    high_quality_results = [r for r in ranked_results if r['total_score'] >= quality_threshold]
    
    if not high_quality_results:
        elapsed_ms = int((time.time() - start_ts) * 1000)
        logger.info(json.dumps({
            "event": "news_rank_finish",
            "status": "no_high_quality_results",
            "elapsed_ms": elapsed_ms,
            "total_processed": len(news_candidates),
            "returned": 0,
            "discarded_count": len(news_candidates),
            "discard_rate": 1.0,
            "quality_threshold": quality_threshold,
            "core_events_count": 0
        }, ensure_ascii=False))
        return {
            "status": "no_high_quality_results",
            "message": "未发现高价值新闻，建议扩大查询范围或调整搜索条件",
            "total_processed": len(news_candidates),
            "top_ranked_news": [],
            "discarded_count": len(news_candidates)
        }
    
    # 4. MMR 多样性重排（应用于 Top 20，启用关键词相似度增强）
    top_n_pool = high_quality_results[:min(20, len(high_quality_results))]
    final_list = maximal_marginal_relevance(
        top_n_pool, query_emb, top_k=min(top_k, len(top_n_pool)), 
        lambda_param=0.8, use_keyword_similarity=True
    )
    
    # 5. 格式化输出（符合设计文档规范）
    formatted_output = []
    for rank, item in enumerate(final_list, 1):
        # 清理中间数据。
        item_copy = copy.deepcopy(item)
        if 'embedding' in item_copy:
            del item_copy['embedding']
        
        # 添加排名字段。
        item_copy['rank'] = rank
        item_copy['final_score'] = item_copy['total_score']
        
        formatted_output.append(item_copy)
    
    # 返回符合设计文档的 JSON 结构
    core_events_count = sum(1 for item in formatted_output if item.get('is_core_event', False))
    discarded_count = len(news_candidates) - len(formatted_output)
    discard_rate = round(discarded_count / max(1, len(news_candidates)), 4)
    elapsed_ms = int((time.time() - start_ts) * 1000)
    logger.info(json.dumps({
        "event": "news_rank_finish",
        "status": "success",
        "elapsed_ms": elapsed_ms,
        "total_processed": len(news_candidates),
        "returned": len(formatted_output),
        "discarded_count": discarded_count,
        "discard_rate": discard_rate,
        "quality_threshold": quality_threshold,
        "core_events_count": core_events_count
    }, ensure_ascii=False))
    return {
        "status": "success",
        "total_processed": len(news_candidates),
        "top_ranked_news": formatted_output,
        "discarded_count": discarded_count,
        "quality_threshold": quality_threshold,
        "core_events_count": core_events_count
    }

# 时间线事件追踪

def group_news_by_timeline(ranked_news):
    """按日期分组新闻，识别持续发酵事件。
    
    借鉴 doc_rank.py 的 timeline 方法（第 116-147 行），
    追踪供应链风险从传闻到确认到影响扩散的演变轨迹。
    
    Args:
        ranked_news: 排序后的新闻列表。
        
    Returns:
        时间线字典和持续事件列表。
    """
    timeline = defaultdict(list)
    
    for news in ranked_news:
        publish_time = news.get('publish_time', news.get('crawl_time', ''))
        if publish_time:
            date = publish_time[:10]  # 提取日期部分 YYYY-MM-DD
            timeline[date].append(news)
    
    # 识别持续发酵事件（多日高分）
    persistent_events = []
    for date, news_list in timeline.items():
        # 如果某日有3篇以上高分新闻，视为持续事件
        high_score_count = sum(1 for n in news_list if n.get('total_score', 0) > 0.7)
        if high_score_count >= 3:
            persistent_events.append({
                'date': date,
                'news_count': len(news_list),
                'high_score_count': high_score_count,
                'top_news': sorted(news_list, key=lambda x: x.get('total_score', 0), reverse=True)[0]
            })
    
    return dict(timeline), persistent_events