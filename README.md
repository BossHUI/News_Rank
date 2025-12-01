# 新闻排序系统方案

## 一、核心设计原则

本系统旨在解决海量新闻数据中的价值筛选问题，核心设计遵循以下原则：

1. **用户中心与场景适配**：排序核心是“用户问题/指令与新闻的匹配度”，而非新闻本身的通用热度
2. **多维度融合**：打破单一的语义相关性判断，融合**相关性**、**时效性**、**权威性**、**用户偏好**（或风险偏好）
3. **可解释性与可调优性**：排序分数需具备可拆解性，便于Manager层或后续人工调优。最终输出需附带**推理理由**（Reasoning）和细粒度得分
4. **工程可行性**：采用漏斗模型（Funnel）架构，算法复杂度适配百万/亿级数据量，支持低延迟检索

## 二、系统架构：漏斗模型 (The Funnel)

系统采用从“粗”到“精”的三阶段筛选漏斗架构，完成从非结构化数据垃圾场到高价值情报库的转换。

### 阶段一：清洗与去重 (ETL & Deduplication)

**目标**：物理层面的清洗，剔除无效数据

- **HTML 解析**：剔除网页导航、广告代码、版权信息，提取正文
- **指纹去重 (SimHash)**：计算文本指纹，识别互联网上不同来源的同一篇文章（副本），只保留最早或最权威来源
- **物理时效过滤**：剔除超过特定时间窗口（如1年前）的旧闻，除非用户指定查询历史回溯

### 阶段二：粗排/召回 (Recall)

目标：从清洗后的海量文章（如5000+）中，快速筛选出候选集（$K_1$ =100）

1. **关键词匹配 (BM25)**：
   - **通用**：匹配用户查询的核心词
   - **风险特化**：检查“高危关键词”（如：停产、罢工、制裁、违约、火灾）
   - **负例过滤**：过滤与查询完全无关键词重叠的噪声数据
2. **向量检索 (Vector Search)**：
   - 使用轻量级 Embedding 模型将文章摘要转化为向量
   - 计算余弦相似度，召回语义相关但未出现精准关键词的文章（如“某公司供应链风险”召回“原料出口受阻”）

### 阶段三：精排/重排序 (Re-ranking)⭐

目标：从候选集（$K_1$）中精准计算得分，输出最终列表（$K_2$=10）

核心逻辑：采用加权求和公式计算综合得分，并结合知识图谱进行逻辑增强

技术层面：**多维细粒度打分**，利用 Cross-Encoder 模型 或 LL对每篇候选新闻进行多维度量化评估

逻辑层面：将各维度得分按预设权重加权求和，并引入知识图谱提供的上下文信息（如产业链关系、实体类型等）动态调整最终得分。
$$
\mathrm{Score}_{\mathrm{total}}=\left(\sum_{i=1}^nS_{\mathrm{dim}_i}\times W_{\mathrm{dim}_i}\right)\times K_{\mathrm{boost}}
$$

- $S_{dim}$：第 *i* 个维度（相关性、时效性、权威性、偏好/风险）的原始得分（0~1）
  
- $W_{dim}$：各维度权重
  
- $K_{boost}$：特定场景（如产业链传导）的放大系数（由知识图谱触发，≥1）

## 三、核心排序维度与计算方法（re-ranking）

### 1. 语义相关性 (Semantic Relevance) - 权重最高

**目标**：精准捕捉用户问题与新闻的语义关联，决定“贴不贴合”。（如用户问 “新能源汽车政策”，优先匹配 “2024 新能源汽车补贴政策”，而非泛泛的 “汽车行业新闻”）。

- **技术选型**：
  - 短文本（<512token）：Dense Embedding (`BGE-base`/`E5-base`) 做全局匹配
  - 长文本（>512token）：Multi-Vector (`ColBERT`) 做细粒度匹配，避免信息丢失
  - 关键词强相关场景：叠加 Sparse Embedding（如bm25） 做关键词匹配（如用户问题含 “政策”“补贴” 等核心词，优先匹配含这些词的新闻）。【可选】
- 计算方法：
  - 稠密匹配得分：余弦相似度（归一化后 0~1）；
  - 关键词匹配得分：BM25 分数（归一化后 0~1）；
  - **混合检索**：`0.7 × 稠密得分 + 0.3 × BM25得分`

### 2. 时效性 (Timeliness) - 动态权重

**目标**：根据新闻发布时间与当前时间的差距进行衰减，决定“新不新”。（如用户问 “今日股市行情”，1 小时前的新闻比 3 天前的重要 10 倍）。

- 计算公式（指数衰减）：
  $$
  S_{time} = e^{-\lambda \times \frac{(T_{now} - T_{pub})}{Unit}}
  $$

  - $\lambda$：衰减系数（需调优，如 λ=0.1 表示 “10 个时间单位后得分衰减到 0.37”）；

  - $T_{now}$、$T_{pub}$：当前时间、新闻发布时间

  - $Unit$：时间单位，根据新闻类型调整（如突发新闻用 “小时”，行业新闻用 “天”）；

- 示例：当前时间 2024-10-01 12:00，新闻 A 发布于 2024-10-01 11:00（1 小时前），新闻 B 发布于 2024-09-28 12:00（3 天前），λ=0.1（小时级）：

  - 新闻 A 得分 = exp (-0.1×1) ≈ 0.905；
  - 新闻 B 得分 = exp (-0.1×72) ≈ 0.0007（几乎无权重）

- **策略调整**：

  - **突发事件**（地震、罢工）：$\lambda$ 较大（如0.3），24小时后权重极低
  - **深度/合规**（政策、碳足迹）：$\lambda$ 较小（如0.05），半年前的报道仍具高权重

### 3. 权威性 (Authority) - 信任背书

**目标**：基于来源的可信度打分，决定“信不信”。

- **计算方法**：基于预定义权重表映射。
  
  | 新闻来源类型          | 权重 | 示例                           |
  | --------------------- | ---- | ------------------------------ |
  | 国家级官媒            | 1.0  | 人民日报、新华社、路透社       |
  | 行业权威媒体          | 0.9  | 36 氪（科技）、财新（财经）    |
  | 地方媒体 / 知名自媒体 | 0.7  | 北京日报、丁香医生             |
  | 普通自媒体            | 0.4  | 个人公众号、小网站、普通自媒体 |

- **动态更新**：可结合历史准确性反馈机制动态调整媒体权重。

### 4. 垂直场景特化维度（风险/供应链）【待】

**目标**：让排序适配特定业务场景（如风险评估、供应链监控）

- **负面偏好 (Negative Bias)**：
  - 在风险场景下，“坏消息”价值 > “好消息”。
  - 若情感极性检测为“负面”，得分上浮；若是“新品发布”等公关稿，权重降低
- **产业链传导 (Supply Chain Propagation)**：
  - **逻辑**：若用户查“A公司”，新闻讲“B公司罢工”
  - **计算**：查询知识图谱，若存在 `B --供应--> A` 关系，则该新闻的相关性得分被放大，防止被误删

### 5.  多样性控制（Maximal Marginal Relevance, MMR）【待确定位置】

- **目标**：避免 top-K 结果同质化（如全部聚焦同一罢工事件）

- **实现方式**：

  - 在排序后阶段应用 MMR 算法：

  $$
  \mathrm{MMR}(D_i)=\lambda\cdot\mathrm{Score}_{\mathrm{total}}(D_i)-(1-\lambda)\cdot\max_{D_j\in S}\mathrm{Sim}(D_i,D_j)
  $$

  其中`S` 是已选文档集合，Sim 可用 Sentence-BERT 计算语义相似度。

  - *λ*∈[0,1] 控制相关性与多样性的平衡（通常取 0.7~0.8）

> 注：MMR 通常不在单篇打分阶段计算，而是在 Top-N 排序后用于重排（re-ranking），但其效果可视为对“信息覆盖广度”的间接打分。

### 6. 加权求和设计【待调整】

典型维度及权重示例（可根据客户风险偏好调整）：

| 维度   | 符号       | 默认权重 *W* | 说明                   |
| ------ | ---------- | ------------ | ---------------------- |
| 关联度 | $S_{rel}$  | 0.4          | 最基础，决定新闻与查询的贴合度。**混合检索**：$0.7 \times \text{Dense} + 0.3 \times \text{BM25}$。BM25 分数需在候选集内进行**Min-Max归一化**。 |
| 时效性 | $S_{time}$ | 0.3          | 动态衰减，决定新闻的新鲜度。衰减函数：$S_{time} = e^{-\lambda \times \frac{(T_{now} - T_{pub})}{Unit}}$ |
| 权威性 | $S_{auth}$ | 0.2          |基于来源的可信度打分。查表映射，支持结合历史准确性反馈机制动态调整。|
| 偏好   | $S_{pre}$  | 0.1          | 适配用户或场景的特定倾向（如风险偏好、行业偏好）。基于新闻标签和用户预设偏好平均匹配度计算。 |

### 7. 知识图谱增强（$K_{boost}$）与推理(reasoning)

- **作用**：在特定业务场景下动态放大得分，同时生成可解释的**推理理由**。

- **逻辑**：若新闻实体与目标企业存在“高风险路径”（如 2 跳内供应链关系），则触发 boost。

- **典型场景**：

  - **产业链传导**：若新闻涉及某供应商暴雷，而目标企业是其核心客户，则 $K_{boost}$=1.5。
  - **高管关联**：新闻主角是目标企业前高管，且涉贪腐 → *K*=1.3。
  - **地域/行业热点**：当前行业处于监管风暴期（如教培、地产），同类风险事件 *K*=1.2。

- **实现方式**：

  - 构建企业知识图谱（节点：公司、人、产品；边：控股、任职、供应链）。

  - 当新闻中实体与目标企业存在“高风险路径”（如 2 跳内供应链关系），触发 boost。

  - $K_{boost}$可设计为：
    $$
    K_{boost} = 1 + α · PathRiskScore
    $$
    

    其中`α`为敏感度参数（如 0.2~0.5）。

### 8. 代码实现片段 

```python
import numpy as np
import time
from datetime import datetime
from sentence_transformers import SentenceTransformer, util
from rank_bm25 import BM25Okapi
import nltk

# 1. 初始化模型
dense_model = SentenceTransformer('BAAI/bge-base-zh-v1.5')# 中文新闻用中文模型
tokenizer = nltk.tokenize.word_tokenize # 中文环境建议替换为 jieba

# 2. 维度计算函数
def calculate_relevance_score(user_query, news_content):
    """语义相关性：稠密向量 + BM25"""
    # 稠密匹配（语义）
    query_emb = dense_model.encode(user_query, normalize_embeddings=True)
    news_emb = dense_model.encode(news_content, normalize_embeddings=True)
    dense_score = util.cos_sim(query_emb, news_emb).item()
    
    # BM25匹配 (简化版，实际应预计算)
    tokenized_query = tokenizer(user_query.lower())
    tokenized_news = tokenizer(news_content.lower())
    bm25 = BM25Okapi([tokenized_news])
    bm25_score_norm = min(bm25.get_scores(tokenized_query)[0] / 10, 1.0)
    
    return 0.7 * dense_score + 0.3 * bm25_score_norm

def calculate_timeliness_score_simple(news_publish_time, lambda_decay=0.1):
    """时效性：指数衰减（简易版）"""
    publish_ts = time.mktime(datetime.strptime(news_publish_time, "%Y-%m-%d %H:%M:%S").timetuple())
    delta_hours = (time.time() - publish_ts) / 3600
    return max(np.exp(-lambda_decay * delta_hours), 0.0)

def calculate_timeliness_score(news_publish_time, time_unit="hour", lambda_decay=0.1):
    """
    计算时效性得分（指数衰减）
    :param news_publish_time: 新闻发布时间（字符串，如"2024-10-01 11:00:00"）
    :param time_unit: 时间单位（"hour"或"day"）
    :param lambda_decay: 衰减系数
    :return: 时效性得分（0~1）
    """
    # 转换为时间戳
    publish_ts = time.mktime(datetime.strptime(news_publish_time, "%Y-%m-%d %H:%M:%S").timetuple())
    current_ts = time.time()
    delta = current_ts - publish_ts  # 秒数差

    # 转换为目标时间单位
    if time_unit == "hour":
        delta_unit = delta / 3600 # 小时级
    elif time_unit == "day":
        delta_unit = delta / 86400 # 天级
    else:
        delta_unit = delta / 3600  # 默认小时级

    # 指数衰减，确保得分≥0
    timeliness_score = max(np.exp(-lambda_decay * delta_unit), 0.0)
    return timeliness_score

def get_source_weight(source):
    """权威性：查表"""
    mapping = {"新华社": 1.0, "财新": 0.9, "国际矿业网": 0.9, "默认": 0.4}
    return mapping.get(source, 0.4)

def calculate_risk_bias(news_content, risk_keywords):
    """风险偏好（简单规则版）"""
    for word in risk_keywords:
        if word in news_content:
            return 1.2 # 命中风险词，得分放大20%
    return 1.0

# 3. 综合排序流程 (Fine Ranking)
def rank_news(user_query, candidate_news_list):
    ranked_news = []
    risk_words = ["罢工", "断供", "违规", "制裁"]
    
    for news in candidate_news_list:
        # 基础得分
        relevance = calculate_relevance_score(user_query, news['content'])
        timeliness = calculate_timeliness_score(news['publish_time'])
        authority = get_source_weight(news['source'])
        
        # 风险/供应链场景加权
        risk_multiplier = calculate_risk_bias(news['content'], risk_words)
        
        # 综合打分 (权重可配置)
        total_score = (0.4 * relevance + 0.3 * timeliness + 0.2 * authority + 0.1* preference) * risk_multiplier
        
        ranked_news.append({
            "id": news['id'],
            "title": news['title'],
            "total_score": total_score,
            "breakdown": {"rel": relevance, "time": timeliness, "auth": authority}
        })
    
    # 降序排列
    return sorted(ranked_news, key=lambda x: x['total_score'], reverse=True)
```

## 四、排序系统流程

### 1. 离线预处理（新闻库准备）

- 新闻结构化

  {

  ​	“id”:”自增ID”，# 非空，自增

  ​	“news_id”:”新闻唯一标识”，# 非空，

  ​	“source_platform”:”新闻源平台(weibo|zhihu|bilibili|toutiao|douyin等)”, #非空

  ​	“title”:”新闻标题”,# 非空

  ​	“url”:”新闻链接”,

  ​	“description”:”新闻描述或摘要”,

  ​	“news_body”:”新闻正文”,

  ​	“crawl_data”:”爬取日期”,

  ​	“rank_position”:”热榜排名”,

  ​	“add_ts”:”记录添加时间戳”,

  ​	“last_modify_ts”:”记录最后修改时间戳”,

  }

- 预计算特征：

  - 对新闻正文生成 Dense Embedding（批量编码，存储到向量数据库如 FAISS/Chroma）；
  - 预计算新闻的 “权威性得分”（根据来源直接映射）；
  - 对长新闻分块（如每 512token 一块），生成 Multi-Vector（可选，提升长文本匹配精度）；

- 向量数据库索引：将新闻 Embedding + 元数据（发布时间、来源、标签）存入向量数据库，支持快速检索。

### 2. 在线排序流程（用户查询时）

1. **输入**：目标企业“ABC科技”，时间窗口 7 天，候选新闻 1000 篇
2. **预处理**：过滤无关媒体、提取实体、链接知识图谱
3. 打分阶段
   - 每篇新闻经 Cross-Encoder 输出$S_{rel}$
   - 查表得 $S_{auth}$，时间衰减得$S_{time}$
4. **加权融合**：计算基础得分 $S_{base}$=∑*S*×*W*
5. **知识增强**：若新闻涉及“ABC的芯片供应商XYZ破产”，查图谱确认 XYZ 是一级供应商 → *K*=1.4
6. **最终得分**：$S_{totle}$=*S*base×1.4
7. **多样性重排**：Top 20 中应用 MMR，选出 5 篇覆盖“供应链中断”“股价波动”“监管问询”等不同视角。



参考代码：

```python
import numpy as np

def news_ranking_algorithm(user_query, user_preference, news_database, top_k=10):
    """
    完整新闻排序算法
    :param user_query: 用户问题
    :param user_preference: 用户偏好字典
    :param news_database: 新闻数据库（含向量+元数据，可从FAISS/Chroma查询）
    :param top_k: 返回TopK条新闻
    :return: 排序后的新闻列表（含得分）
    """
    # 步骤1：从向量数据库检索候选新闻（粗排，快速筛选Top100）
    query_emb = dense_model.encode(user_query, normalize_embeddings=True)
    candidate_news = news_database.search(query_emb, top_n=100)  # 向量数据库检索
    
    # 步骤2：对候选新闻计算综合得分
    ranked_news = []
    for news in candidate_news:
        # 提取新闻元数据
        news_content = news["title"] + " " + news["content"]  # 标题+正文提升匹配精度
        news_publish_time = news["publish_time"]
        news_source = news["source"]
        news_tags = news["tags"]

        # 计算各维度得分
        relevance_score = calculate_relevance_score(user_query, news_content)
        timeliness_score = calculate_timeliness_score(news_publish_time)
        authority_score = get_source_weight(news_source)  # 映射来源权重
        preference_score = calculate_preference_score(news_tags, user_preference)

        # 综合得分（权重可通过数据标注调优）
        total_score = (
            0.4 * relevance_score
            + 0.3 * timeliness_score
            + 0.2 * authority_score
            + 0.1 * preference_score
        )

        ranked_news.append({
            "news_id": news["news_id"],
            "title": news["title"],
            "content": news["content"],
            "total_score": total_score,
            "breakdown": {
                "relevance": relevance_score,
                "timeliness": timeliness_score,
                "authority": authority_score,
                "preference": preference_score
            }
        })

    # 步骤3：按综合得分降序排序，返回TopK
    ranked_news.sort(key=lambda x: x["total_score"], reverse=True)
    return ranked_news[:top_k]
	
    # 辅助函数：来源权重映射
    def get_source_weight(source):
        source_weight_map = {
            "人民日报": 1.0, "新华社": 1.0,
            "36氪": 0.9, "财新": 0.9,
            "北京日报": 0.7, "丁香医生": 0.7,
            "默认": 0.4
        }
        return source_weight_map.get(source, 0.4)
```



## 五、系统接口定义 (JSON)

为了方便与其他Agent（如风险评估Agent）交互，定义严格的数据接口。

### 1. 系统输入 (Input)

系统接收两路输入：**用户的查询意图** 和 **原始新闻数据流**。

```json
{
  "query_context": {
    "query": "宁德时代最新的供应链风险",
    "target_entity": "宁德时代",
    "keywords": ["锂电池", "正极材料", "储能"],
    "focus_areas": ["断供", "地缘政治", "环保违规"]
  },
  "raw_data_batch": [
    {
        "id": 1001,
        "news_id": "toutiao_123456",
        "source_platform": "toutiao", // 关键字段：用于判断来源权威度
        "title": "突发！某地锂矿因环保问题停产",
        "url": "https://...",
        "description": "...",
        "news_body": "...", // 用于提取摘要和长文本匹配
        "publish_time":"2023-10-10 10:00:00",// 关键字段：用于计算时效性
        "crawl_time": "2023-10-27 10:00:00", 
        "rank_position": 5, // 关键字段：热榜排名
        "add_ts": 1698372000,
        "last_modify_ts": 1698372000
    },
  ]
}
```

### 2. 系统输出 (Output)

输出的是一个**有序的、结构化的、带注解的**列表，直接投喂给的“风险评估 Agent”。

```json
{
  "status": "success",
  "total_processed": 150,
  "top_ranked_news": [
    {
      "rank": 1,
      "id": "news_001",
      "title": "某锂矿产地发生罢工，原料出口受阻",
      "risk_label": "High",// 风险标签
      "risk_category": "Supply_Chain_Disruption", // 风险类别：供应链中断
      "reasoning": "虽然未直接提及目标企业，但该矿区是其核心原材料主要来源，属重大上游风险。", // 排序算法生成的简短理由
      "summary": "...", // 提取的摘要
      "relevance_score": 0.95,// 相关性得分
      "timeliness_score": 0.90,
      "authority_score":0.7,
      "preference——score":0.4,
      "total_score": 0.83,
      "K_boost":1.2,
      "final_score":0.996,
    },

  ],
  "discarded_count": 140 // 被过滤掉的营销号、低价值新闻
}
```

## 六、后续优化

### 1. 关键优化技巧

#### 1. 精度优化

- 长新闻处理：用 ColBERT 多向量匹配（替代单向量），捕捉段落级关键信息
- 关键词增强：用户问题含 “最新”“今日”“政策” 等词时，动态提升时效性 / 权威性权重（如 “最新”→时效性权重从 0.2→0.3）
- 负例过滤：用 BM25 过滤与用户问题无关键词重叠的新闻（避免语义嵌入误匹配）

#### 2. 效率优化（支持大规模新闻）

- 粗排 + 精排架构：
  - 粗排：用 BM25 + 轻量 Embedding（如 all-MiniLM-L6-v2）快速筛选 Top1000，耗时 < 10ms
  - 精排：用 BGE-base/ColBERT 计算综合得分，耗时 < 50ms
- 向量数据库优化：FAISS GPU 索引（检索速度提升 10 倍）、Milvus 分布式部署（支持亿级新闻）
- 缓存策略：缓存高频用户问题的排序结果（如 “今日股市行情”），缓存有效期 10 分钟（兼顾实时性和效率）
- 批量编码：离线批量生成新闻 Embedding，避免在线实时编码（节省算力）
- 多样性控制 (MMR)：在最终输出前，使用 Maximal Marginal Relevance 算法去重，避免Top 5全是关于同一个事件的重复报道。

#### 3. 权重调优（让排序更贴合用户感知）

- 人工标注：标注 1000 + 用户问题与新闻的 “重要性标签”（1~5 分），用线性回归 / 梯度提升树（XGBoost）学习各维度权重（替代人工设定）；
- A/B 测试：上线不同权重组合，根据用户点击转化率（CTR）、停留时长调整（如提升相关性权重后 CTR 上升，则保留）；
- 动态权重：根据新闻类型调整（如突发新闻→时效性权重 0.3，行业报告→权威性权重 0.25）。

## 2. 代码改进历史

#### 2024-11-29: 基于 doc_rank.py 的改进

**改进目标**：结合 TextRank 图算法思想，增强新闻排序系统的全局视角和鲁棒性。

**核心改进点**：

1. **Z-score 归一化增强**（借鉴 doc_rank.py 第 56-66 行）
   - 在 `normalize_scores()` 中新增 `zscore` 方法选项
   - 用于处理 BM25 分数的长尾分布，避免极端值影响
   - 使用与 doc_rank.py 相同的归一化策略：`(s - min_s/10.0) / (max_s - min_s/10.0)`

2. **TextRank 全局重要性计算**（借鉴 doc_rank.py 第 27-68 行）
   - 新增 `build_news_graph()`: 构建新闻相似度图
   - 新增 `apply_textrank_boost()`: 使用 PageRank 算法计算全局重要性
   - 识别被多篇新闻引用的"核心事件"（如重大供应链风险事件）
   - 在最终得分中应用 TextRank 加权（最多提升 20%）

3. **新闻间相似度计算**（借鉴 doc_rank.py 第 108-113 行）
   - 新增 `calculate_inter_news_similarity()`: 基于词汇交集的 Jaccard 相似度
   - 用于改进 MMR 多样性控制，不仅考虑语义相似度，还考虑关键词重叠度
   - 在 `maximal_marginal_relevance()` 中融合语义相似度（70%）和关键词相似度（30%）

4. **质量阈值过滤**（借鉴 doc_rank.py 第 134 行）
   - 在精排后增加质量阈值过滤（threshold=0.3）
   - 当无高质量新闻时，返回明确的提示信息而非强行凑数
   - 避免返回低价值或不相关的新闻结果

5. **时间线事件追踪**（借鉴 doc_rank.py 第 116-147 行）
   - 新增 `group_news_by_timeline()`: 按日期分组新闻
   - 识别"持续发酵事件"（多日高分新闻）vs "一日热点"
   - 支持追踪供应链风险从"传闻"→"官方确认"→"影响扩散"的演变轨迹

**新增输出字段**：
- `textrank_boost`: TextRank 全局重要性加权系数
- `is_core_event`: 是否为核心事件标记（TextRank 权重 > 0.7）
- `quality_threshold`: 应用的质量阈值
- `core_events_count`: 核心事件数量统计

**技术优势**：
- **全局视角**：从单纯的"查询-文档"匹配扩展到"文档间关系"建模
- **事件识别**：自动识别被多篇报道引用的重大事件
- **鲁棒性提升**：Z-score 归一化更好处理 BM25 的长尾分布
- **多样性增强**：MMR 同时考虑语义和关键词维度的相似性
- **质量保障**：阈值过滤确保返回结果的价值

**应用场景**：
- 供应链风险预警中的核心事件识别
- 多日持续发酵风险的演化追踪
- 相关新闻的去重与聚类
- 枢纽新闻的优先推送

### 2025-12-01: 构图效率优化（Top50 + FAISS ANN）

改进目标：避免 O(N^2) 两两相似度比较在大候选集下的计算爆炸。

核心改进点：
- 限定 TextRank 构图候选为 Top50（按 0.7×Dense + 0.3×BM25 的初步分数选取）
- 新增 `build_news_graph_ann`：使用 FAISS IndexFlatIP 在归一化向量上做近似最近邻，按相似度阈值连边；失败自动回退 `build_news_graph`
- 在 `news_ranking_service` 构图阶段映射子图权重到原索引，未参与子图的默认权重改为 0.0（避免误加权）
- 调整 `textrank_boost` 与 `is_core_event` 的默认取值来源为 0.0

影响：
- 将复杂度从 O(N^2) 降至 O(M·k)，其中 M≤50，k 为近邻数
- 显著降低在 N=1000 等场景下的构图时间与内存占用

配置与依赖：
- 建议安装 `faiss-cpu`；未安装时自动回退到有限对比的构图（Top50）

涉及文件与函数：
- `news_rank.py`：`build_news_graph_ann`、`news_ranking_service` 图构建段、`textrank_boost`/`is_core_event` 默认值


#### 2025-12-01: 新闻间相似度从 Jaccard 切换为 Embedding 余弦

- 将 `calculate_inter_news_similarity` 改为优先使用 `SentenceTransformer` 嵌入余弦相似度，直接利用候选新闻的 `embedding` 字段，无需分词。
- 当缺少 `embedding` 时，回退到原 `jieba` + Jaccard，保持兼容性。
- 影响：更高的语义准确性与稳定性，同时减少分词开销；在 `maximal_marginal_relevance` 的关键词相似度分量中也同步受益。

#### 2025-12-01: 用户偏好从标签精确匹配升级为Embedding语义偏好

- 将 `calculate_preference_score` 改为优先使用 `SentenceTransformer` 生成的用户兴趣向量与新闻向量做余弦相似度。
- 用户兴趣向量通过对 `user_pref_dict` 中的偏好标签做加权编码并加权平均获得，自动支持“芯片”≈“半导体”这类语义相近匹配。
- 当缺少新闻向量或编码异常时，回退到原有的标签精确匹配逻辑，保持兼容性。
- 影响：偏好维度从“严格标签匹配”升级为连续的语义偏好得分，更贴近真实用户兴趣。

### 3. 下一步计划
