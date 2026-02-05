# 基于多维度融合与知识增强的个性化新闻重排序

## 一、核心设计原则

本系统旨在解决海量新闻数据中的价值筛选问题，核心设计遵循以下原则：

1. **用户中心与场景适配**：排序核心是“用户问题/指令与新闻的匹配度”，而非新闻本身的通用热度
2. **多维度融合**：打破单一的语义相关性判断，融合**相关性**、**时效性**、**权威性**、**用户偏好**（或风险偏好）
3. **可解释性与可调优性**：排序分数需具备可拆解性，便于Manager层或后续人工调优。最终输出需附带**推理理由**（Reasoning）和细粒度得分
4. **工程可行性**：采用漏斗模型（Funnel）架构，算法复杂度适配百万/亿级数据量，支持低延迟检索

## 二、系统架构：漏斗模型 (The Funnel)

系统采用从"粗"到"精"的三阶段筛选漏斗架构，完成从非结构化数据垃圾场到高价值情报库的转换。

> **当前实现状态说明**：
> - ✅ **阶段三（精排）**：已完全实现
> - ⚠️ **阶段二（粗排）**：部分实现（BM25和向量检索已实现，但作为精排的一部分，未独立为粗排筛选步骤）
> - ❌ **阶段一（清洗与去重）**：未实现（需在数据预处理阶段完成）

### 阶段一：清洗与去重 (ETL & Deduplication)【待实现】

**目标**：物理层面的清洗，剔除无效数据

- **HTML 解析**：剔除网页导航、广告代码、版权信息，提取正文
- **指纹去重 (SimHash)**：计算文本指纹，识别互联网上不同来源的同一篇文章（副本），只保留最早或最权威来源
- **物理时效过滤**：剔除超过特定时间窗口（如1年前）的旧闻，除非用户指定查询历史回溯

> **说明**：当前系统假设输入的 `news_candidates` 已经过清洗和去重处理。此阶段应在数据预处理或上游系统中完成。

### 阶段二：粗排/召回 (Recall)【部分实现】

**目标**：从清洗后的海量文章（如5000+）中，快速筛选出候选集（$K_1$ =100）

**当前实现状态**：
- ✅ **关键词匹配 (BM25)**：已实现 `calculate_bm25_scores()`，用于计算关键词匹配得分
- ✅ **向量检索 (Vector Search)**：已实现，使用 `BAAI/bge-base-zh-v1.5` 进行向量编码和相似度计算
- ⚠️ **粗排筛选步骤**：当前系统中，BM25 和向量检索作为精排的一部分，直接对所有候选新闻进行计算，未实现独立的粗排筛选步骤

**设计目标**（未来优化方向）：

1. **关键词匹配 (BM25)**：
   - **通用**：匹配用户查询的核心词
   - **风险特化**：检查"高危关键词"（如：停产、罢工、制裁、违约、火灾）
   - **负例过滤**：过滤与查询完全无关键词重叠的噪声数据
2. **向量检索 (Vector Search)**：
   - 使用轻量级 Embedding 模型将文章摘要转化为向量
   - 计算余弦相似度，召回语义相关但未出现精准关键词的文章（如"某公司供应链风险"召回"原料出口受阻"）
   - 从海量候选集中快速筛选 Top $K_1$（如100）进入精排阶段

> **说明**：当前系统直接对输入的 `news_candidates` 进行精排，适合候选集较小（<1000）的场景。对于大规模场景，建议在上游系统实现粗排筛选，或未来在系统中添加粗排步骤

### 阶段三：精排/重排序 (Re-ranking)⭐【已实现】

**目标**：从候选集（$K_1$）中精准计算得分，输出最终列表（$K_2$=10）

**核心逻辑**：采用加权求和公式计算综合得分，并结合知识图谱进行逻辑增强

**技术层面**：**多维细粒度打分**，对每篇候选新闻进行多维度量化评估

**逻辑层面**：将各维度得分按预设权重加权求和，并引入知识图谱提供的上下文信息（如产业链关系、实体类型等）动态调整最终得分。
$$
\mathrm{Score}_{\mathrm{total}} = S_{base} \times K_{boost} \times \text{textrank\_boost}
$$

其中：
- $S_{\mathrm{base}} = \sum_{i=1}^n S_{\mathrm{dim}_i} \times W_{\mathrm{dim}_i}$：基础得分（加权求和）
  - $S_{dim}$：第 *i* 个维度（相关性、时效性、权威性、偏好/风险）的原始得分（0~1）
  - $W_{dim}$：各维度权重
- $K_{boost}$：知识图谱增强系数（≥1.0，由风险关键词匹配触发）
- $\text{textrank\_boost}$：TextRank 全局重要性加权（1.0~1.2）

## 三、核心排序维度与计算方法（re-ranking）

### 0. 最终得分计算公式

$$
\mathrm{Score}_{\mathrm{total}} = S_{base} \times K_{boost} \times \text{textrank\_boost}
$$

其中：
- $S_{base}$：基础得分（加权求和）
- $K_{boost}$：知识图谱增强系数（≥1.0）
- $textrank_{\text{boost}}$：TextRank 全局重要性加权（1.0~1.2）

### 1. 语义相关性 (Semantic Relevance) - 权重最高

**目标**：精准捕捉用户问题与新闻的语义关联，决定"贴不贴合"。（如用户问 "新能源汽车政策"，优先匹配 "2024 新能源汽车补贴政策"，而非泛泛的 "汽车行业新闻"）。

- **技术选型**：
  - 使用 `BAAI/bge-base-zh-v1.5` 作为 Dense Embedding 模型，对查询和新闻正文（标题+正文）进行批量编码
  - 使用 `rank_bm25` + `jieba` 进行中文分词和关键词匹配
  - **混合检索**：`0.7 × 稠密得分 + 0.3 × BM25得分`
- **计算方法**：
  - 稠密匹配得分：使用 `SentenceTransformer` 对查询和文档进行编码，计算余弦相似度（归一化后 0~1）
  - 关键词匹配得分：使用 BM25 算法计算分数，采用 **Z-score 归一化**处理长尾分布，提升鲁棒性
  - 文本处理：使用 `标题 + 正文` 的组合文本进行匹配，提升匹配精度

### 2. 时效性 (Timeliness) - 动态权重

**目标**：根据新闻发布时间与当前时间的差距进行衰减，决定"新不新"。（如用户问 "今日股市行情"，1 小时前的新闻比 3 天前的重要 10 倍）。

- **计算公式（指数衰减）**：
  $$
  S_{time} = e^{-\lambda \times \Delta_{time}}
  $$
  
  其中：
  - $\lambda$：衰减系数（默认值：0.05）
  - $\Delta_{time}$：当前时间与新闻发布时间的差值
  - **衰减单位**：支持天级（`days`，默认）或小时级（`hours`）
  - 时间格式支持：`YYYY-MM-DD` 或 `YYYY-MM-DD HH:MM:SS`，自动兼容处理

- **衰减单位说明**：
  - **天级衰减**（推荐，默认配置）：`unit='days', λ=0.05`
    - 适用场景：新闻时效跨度较长（如供应链风险预警、行业趋势分析），30天内的新闻仍有价值
    - 示例效果：
      - 当天：得分 1.0
      - 1天前：得分 0.951
      - 10天前：得分 0.606
      - 30天前：得分 0.223
      - 60天前：得分 0.050
  
  - **小时级衰减**：`unit='hours', λ=0.1`
    - 适用场景：实时性要求极高的场景（如突发事件、股市快讯），24小时内的新闻最重要
    - 示例效果：
      - 1小时前：得分 0.905
      - 6小时前：得分 0.549
      - 24小时前：得分 0.091
      - 3天后：得分 ≈ 0

- **配置方式**：
  ```yaml
  # config.yaml
  ranking:
    timeliness:
      lambda_decay: 0.05  # 衰减系数
      unit: days          # 衰减单位（days 或 hours）
  ```
  
- **实现细节**：
  - 使用 `publish_time` 字段（若缺失则回退到 `crawl_time`）
  - 处理未来日期异常（返回 0.5 默认值）
  - 时间解析失败时返回 0.5 作为默认中等权重
  - **使用 z-score 批量归一化**：对新闻列表进行归一化，将时效性得分拉伸到与其他维度（如语义相关性）相同的数值范围，确保时效性权重能够真正体现在最终得分中

- **参数调优建议**：
  - **λ 值越小**：衰减越慢，长期新闻保留更多权重（如 λ=0.03，60天前仍有0.16得分）
  - **λ 值越大**：衰减越快，强调最新新闻（如 λ=0.1，10天前仅有0.05得分）
  - **推荐配置**：
    - 供应链风险预警：`λ=0.05, unit=days`（30天有效期）
    - 实时新闻推荐：`λ=0.1, unit=hours`（24小时有效期）
    - 历史事件分析：`λ=0.02, unit=days`（90天有效期）

### 3. 权威性 (Authority) - 信任背书

**目标**：基于来源的可信度打分，决定"信不信"

- **计算方法**：基于预定义权重表映射，支持通过 `config.yaml` 文件动态配置
  
  | 新闻来源类型          | 权重 | 示例                           |
  | --------------------- | ---- | ------------------------------ |
  | 国家级官媒            | 1.0  | 人民日报、新华社、路透社       |
  | 行业权威媒体          | 0.9  | 36 氪、36kr、财新              |
  | 知名媒体              | 0.85 | 澎湃新闻                        |
  | 地方/行业媒体         | 0.7-0.8 | 每日经济新闻(0.8)、北京日报(0.7) |
  | 平台来源              | 0.4-0.6 | 知乎(0.6)、bilibili(0.5)、微博/头条号/抖音(0.4) |
  | 未匹配来源            | 0.5  | 默认权重                        |

- **实现细节**：
  - 使用 `source_platform` 字段进行匹配（若缺失则回退到 `source` 字段）
  - 支持大小写不敏感匹配
  - 配置优先级：`config.yaml` > 默认配置（`DEFAULT_MEDIA_MAPPING`）

### 4. 用户偏好 (User Preference) - 语义增强

**目标**：根据用户偏好标签或兴趣领域进行个性化排序

- **计算方法**：
  - **优先策略**：使用 Embedding 语义相似度
    - 基于用户偏好标签（如 `{'科技': 0.8, '娱乐': 0.1}`）加权生成用户兴趣向量
    - 对用户偏好标签进行加权编码并加权平均，得到用户兴趣向量
    - 计算用户兴趣向量与新闻向量的余弦相似度（0~1）
  - **回退策略**：标签精确匹配
    - 若新闻标签与用户偏好标签有交集，计算平均匹配度
    - 无匹配时返回 0.2 作为基础分
    - 无用户偏好时返回 0.5 作为默认值

- **优势**：支持语义相近匹配（如"芯片"≈"半导体"），比严格标签匹配更灵活

### 5. 加权求和设计

**基础得分计算公式**：
$$
S_{base} = S_{rel} \times W_{rel} + S_{time} \times W_{time} + S_{auth} \times W_{auth} + S_{pref} \times W_{pref}
$$

**默认权重配置**（可根据查询意图动态调整）：

| 维度   | 符号       | 默认权重 *W* | 说明                   |
| ------ | ---------- | ------------ | ---------------------- |
| 关联度 | $S_{rel}$  | 0.7          | 最基础，决定新闻与查询的贴合度。**混合检索**：$0.7 \times \text{Dense} + 0.3 \times \text{BM25}$。BM25 分数使用**Z-score归一化**处理长尾分布 |
| 时效性 | $S_{time}$ | 0.3          | 动态衰减，决定新闻的新鲜度。衰减函数：$S_{time} = e^{-\lambda \times \Delta_{hours}}$，默认 $\lambda=0.1$（小时级） |
| 权威性 | $S_{auth}$ | 0.0          | 基于来源的可信度打分。查表映射，支持通过 `config.yaml` 配置 |
| 偏好   | $S_{pref}$ | 0.0          | 适配用户或场景的特定倾向。优先使用 Embedding 语义相似度，回退到标签匹配 |

**动态权重调整**：
- 当查询包含"最新"或"今日"关键词时，权重自动调整为：
  - $W_{rel}=0.3, W_{time}=0.5, W_{auth}=0.1, W_{pref}=0.1$
  - 提升时效性权重，适配实时性查询需求

### 6. 知识图谱增强（$K_{boost}$）与推理(reasoning)

- **作用**：在特定业务场景下动态放大得分，同时生成可解释的推理理由

- **实现逻辑**（当前为模拟实现，生产环境应查询 Neo4j 等知识图谱）：
  - 基于风险关键词匹配（支持通过 `config.yaml` 配置）
  - 默认风险关键词及权重：断供(1.5)、罢工(1.4)、停产(1.4)、制裁(1.5)、破产(1.5)、违规(1.3)、环保违规(1.3)、地缘政治(1.2)、火灾(1.3)、违约(1.3)、贪腐(1.3)

- **典型场景与计算规则**：

  - **隐性风险传导**：新闻包含风险关键词但未直接提及目标实体
    - $K_{boost}$ = 匹配到的风险关键词的最大权重值（如 1.5）
    - 推理理由：`"检测到上游风险事件(关键词)。虽未直接提及{target_entity}，但基于知识图谱推断存在供应链传导风险。"`
  
  - **直接风险关联**：新闻包含风险关键词且直接提及目标实体
    - $K_{boost}$ = 1.0 + 0.1 × 匹配到的风险关键词数量
    - 推理理由：`"目标主体{target_entity}直接关联高风险关键词(关键词列表)。"`
  
  - **直接提及**：新闻直接提及目标实体但无风险关键词
    - $K_{boost}$ = 1.05
    - 推理理由：`"新闻直接提及目标主体{target_entity}。"`
  
  - **常规匹配**：无风险关键词且未提及目标实体
    - $K_{boost}$ = 1.0
    - 推理理由：`"常规相关性匹配。"`

- **未来扩展**：
  - 生产环境应查询 Neo4j 等知识图谱获取实际的供应链关系
  - 支持多跳路径查询（如 2 跳内供应链关系）
  - 支持高管关联、地域/行业热点等复杂场景

### 7. TextRank 全局重要性增强

- **目标**：识别被多篇新闻引用的核心事件，提升其权重

- **实现方式**：
  - 构建新闻相似度图：从 Top50 候选新闻中构建相似度图（基于初步得分：0.7×Dense + 0.3×BM25）
  - 使用 FAISS ANN（近似最近邻）优化构图效率，避免 O(N²) 暴力比较
    - 相似度阈值：0.3
    - 近邻搜索数量：10
    - 若 FAISS 不可用，自动回退到有限对比的构图方式
  - 应用 PageRank 算法计算全局重要性：
    - 阻尼系数：0.85
    - 最大迭代次数：100
    - 收敛条件：权重变化 < 1e-5
  - TextRank 加权：$textrank\_boost = 1.0 + 0.2 \times textrank\_weight$（最多提升 20%）
  - 核心事件标记：TextRank 权重 > 0.7 的新闻标记为 `is_core_event=True`

- **优势**：
  - 从全局视角识别枢纽新闻（被多篇报道引用的重大事件）
  - 构图复杂度从 O(N²) 降至 O(M·k)，其中 M≤50，k 为近邻数

### 8. 多样性控制（Maximal Marginal Relevance, MMR）

- **目标**：避免 top-K 结果同质化（如全部聚焦同一罢工事件）

- **实现方式**：
  - 在质量阈值过滤后，应用于 Top 20 候选集进行重排
  - MMR 公式：
    $$
    \mathrm{MMR}(D_i)=\lambda\cdot\mathrm{Score}_{\mathrm{total}}(D_i)-(1-\lambda)\cdot\max_{D_j\in S}\mathrm{Sim}(D_i,D_j)
    $$
    其中：
    - `S` 是已选文档集合
    - $\lambda=0.8$（强调相关性）
    - 多样性惩罚项结合语义相似度和关键词相似度：
      - 语义相似度（70%）：使用预计算的 Embedding 向量计算余弦相似度
      - 关键词相似度（30%）：使用 `calculate_inter_news_similarity` 计算（优先使用 Embedding 余弦相似度，回退到 Jaccard）

- **应用阶段**：在最终输出前，从 Top 20 中选出 Top K（默认 10）篇兼具相关性和多样性的新闻

### 9. 质量阈值过滤

- **目标**：过滤低价值新闻，确保返回结果的质量

- **实现方式**：
  - 质量阈值：0.3（`total_score < 0.3` 的新闻被丢弃）
  - 若过滤后无高价值新闻，返回明确提示信息：`"未发现高价值新闻，建议扩大查询范围或调整搜索条件"`
  - 统计丢弃率和核心事件数量，便于监控和调优

## 四、排序系统流程

### 1. 离线预处理（新闻库准备）【待确定】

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

> **说明**：当前实现对应**阶段三（精排）**。系统假设输入的 `news_candidates` 已经过阶段一（清洗与去重）和阶段二（粗排筛选）处理。对于大规模场景，建议在上游系统完成粗排筛选后再调用本系统。

**主入口函数**：`news_ranking_service(user_query, target_entity, news_candidates, user_pref=None, top_k=10)`

**详细流程**：

1. **输入验证**：检查候选新闻列表是否为空，若为空则直接返回空结果

2. **批处理准备**（混合检索：BM25 + 向量检索）：
   - 使用 `BAAI/bge-base-zh-v1.5` 对用户查询进行编码，得到查询向量 `query_emb`
   - 提取新闻文本：`标题 + 正文`（优先使用 `news_body`，回退到 `content`）
   - 批量编码所有新闻文档，得到文档向量列表 `doc_embs`
   - 批量计算稠密相似度得分：`dense_scores = cos_sim(query_emb, doc_embs)`
   - 批量计算 BM25 得分（使用 Z-score 归一化）：`bm25_scores = calculate_bm25_scores(query, doc_contents)`

3. **TextRank 全局重要性计算**（优化构图效率）：
   - 从候选集中选取 Top50（基于初步得分：0.7×Dense + 0.3×BM25）
   - 使用 FAISS ANN 构建新闻相似度图（相似度阈值 0.3，近邻数 10）
   - 应用 PageRank 算法计算 TextRank 权重
   - 将子图权重映射回原索引（未参与子图的新闻权重为 0.0）

4. **精排打分阶段**（遍历每条新闻）：
   - **语义相关性**：$S_{rel} = 0.7 \times \text{dense\_scores}[i] + 0.3 \times \text{bm25\_scores}[i]$
   - **时效性**：$S_{time} = \exp(-\lambda \times \Delta_{time})$（批量归一化，默认使用天级衰减 $\lambda=0.05$）
   - **权威性**：$S_{auth} = \text{get\_source\_weight}(\text{source\_platform})$（查表映射）
   - **偏好得分**：$S_{pref} = \text{calculate\_preference\_score}(\text{tags}, \text{user\_pref}, \text{news\_embedding})$（优先使用 Embedding 语义相似度）
   - **动态权重调整**：
     - 默认：$W_{rel}=0.7, W_{time}=0.3, W_{auth}=0.0, W_{pref}=0.0$
     - 若查询含"最新"或"今日"：$W_{rel}=0.3, W_{time}=0.5, W_{auth}=0.1, W_{pref}=0.1$
   - **基础得分**：$S_{base} = S_{rel} \times W_{rel} + S_{time} \times W_{time} + S_{auth} \times W_{auth} + S_{pref} \times W_{pref}$
   - **知识图谱增强**：$K_{boost}, \text{reasoning} = \text{apply\_knowledge\_boost}(\text{news\_item}, \text{target\_entity})$（基于风险关键词匹配）
   - **TextRank 加权**：$\text{textrank\_boost} = 1.0 + 0.2 \times \text{textrank\_weights}[i]$（最多提升 20%）
   - **最终得分**：$\text{total\_score} = S_{base} \times K_{boost} \times \text{textrank\_boost}$

5. **质量阈值过滤**：
   - 按 `total_score` 降序排序
   - 过滤阈值：0.3（得分 < 0.3 的新闻被丢弃）
   - 若过滤后无高价值新闻，返回明确提示信息

6. **MMR 多样性重排**：
   - 从高质量结果中选取 Top 20 作为候选池
   - 应用 MMR 算法（$\lambda=0.8$，启用关键词相似度增强）
   - 选出 Top K（默认 10）篇兼具相关性和多样性的新闻

7. **格式化输出**：
   - 清理中间数据（删除 `embedding` 字段）
   - 添加 `rank` 和 `final_score` 字段
   - 统计核心事件数量（`is_core_event=True` 的新闻数）
   - 返回符合设计文档规范的 JSON 结构

**性能优化**：
- 批量编码避免逐条处理
- FAISS ANN 优化构图复杂度（O(N²) → O(M·k)）
- 质量阈值过滤减少无效计算
- 结构化 JSON 日志记录处理时间和统计信息



## 五、系统接口定义 (JSON)

为了方便与其他Agent（如风险评估Agent）交互，定义严格的数据接口。

### 1. 系统输入 (Input)【待确定】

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

输出的是一个**有序的、结构化的、带注解的**列表，直接投喂给"风险评估 Agent"

```json
{
  "status": "success",  // 或 "no_high_quality_results"
  "total_processed": 150,
  "top_ranked_news": [
    {
      "rank": 1,
      "id": "news_001",
      "news_id": "toutiao_123456",
      "title": "某锂矿产地发生罢工，原料出口受阻",
      "source_platform": "toutiao",
      "publish_time": "2023-10-10 10:00:00",
      "reasoning": "检测到上游风险事件(罢工)。虽未直接提及目标企业，但基于知识图谱推断存在供应链传导风险。",  // 排序算法生成的推理理由
      "breakdown": {
        "relevance_score": 0.95,  // 相关性得分（0.7×Dense + 0.3×BM25）
        "timeliness_score": 0.90,  // 时效性得分
        "authority_score": 0.4,    // 权威性得分
        "preference_score": 0.5     // 偏好得分
      },
      "base_score": 0.83,          // 基础得分（加权求和）
      "K_boost": 1.4,              // 知识图谱增强系数
      "textrank_boost": 1.15,       // TextRank 全局重要性加权
      "is_core_event": true,        // 是否为核心事件标记
      "total_score": 0.996,         // 最终得分（base_score × K_boost × textrank_boost）
      "final_score": 0.996          // 最终得分（与 total_score 相同）
    }
  ],
  "discarded_count": 140,          // 被过滤掉的低价值新闻数量
  "quality_threshold": 0.3,        // 应用的质量阈值
  "core_events_count": 5            // 核心事件数量统计
}
```

**输出字段说明**：
- `status`: 处理状态（`"success"` 或 `"no_high_quality_results"`）
- `total_processed`: 处理的新闻总数
- `top_ranked_news`: 排序后的新闻列表（含得分和理由）
- `discarded_count`: 被过滤的项目数
- `quality_threshold`: 应用的质量阈值（默认 0.3）
- `core_events_count`: 核心事件数量（`is_core_event=True` 的新闻数）

## 六、系统使用说明（.old）

### 1. 环境配置

#### 1.1 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖包括：
- `sentence-transformers`: 用于文本向量编码
- `rank-bm25`: 用于BM25关键词匹配
- `jieba`: 用于中文分词
- `faiss-cpu`: 用于向量检索优化（可选，未安装时自动回退）
- `networkx`: 用于图算法（TextRank）
- `numpy`, `pandas`: 数据处理

#### 1.2 配置文件

系统支持通过 `config.yaml` 进行配置：

```yaml
model:
  name: "BAAI/bge-base-zh-v1.5"

media_weights:
  人民日报: 1.0
  新华社: 1.0
  财新: 0.9
  # ... 更多媒体权重配置

risk_keywords:
  断供: 1.5
  罢工: 1.4
  停产: 1.4
  # ... 更多风险关键词配置

ranking:
  timeliness:
    lambda_decay: 0.05  # 衰减系数（天级：0.05，小时级：0.1）
    unit: days          # 衰减单位（days 或 hours）
```

### 2. 基本使用

#### 2.1 快速开始

```python
from news_rank import news_ranking_service

# 准备输入数据
user_query = "宁德时代最新的供应链风险"
target_entity = "宁德时代"
news_candidates = [
    {
        "id": 1,
        "news_id": "news_001",
        "title": "某锂矿产地发生罢工，原料出口受阻",
        "news_body": "受多重因素影响...",
        "source_platform": "财新",
        "publish_time": "2024-12-19 13:15:00",
        # ... 其他字段
    },
    # ... 更多新闻
]

# 调用排序服务
result = news_ranking_service(
    user_query=user_query,
    target_entity=target_entity,
    news_candidates=news_candidates,
    user_pref=None,  # 可选：用户偏好字典
    top_k=10  # 返回Top K条新闻
)

# 查看结果
print(f"状态: {result['status']}")
print(f"处理总数: {result['total_processed']}")
for news in result['top_ranked_news']:
    print(f"排名 {news['rank']}: {news['title']}")
    print(f"得分: {news['final_score']:.4f}")
    print(f"推理: {news['reasoning']}\n")
```

#### 2.2 输入数据格式

**必需字段**：
- `id`: 新闻ID（数字或字符串）
- `title`: 新闻标题
- `news_body` 或 `content`: 新闻正文内容

**推荐字段**：
- `source_platform`: 新闻来源平台（用于权威性评分）
- `publish_time`: 发布时间（格式：`YYYY-MM-DD` 或 `YYYY-MM-DD HH:MM:SS`）
- `news_id`: 新闻唯一标识

**可选字段**：
- `description`: 新闻摘要
- `url`: 新闻链接
- `tags`: 新闻标签列表
- `crawl_time`: 爬取时间

#### 2.3 用户偏好配置

支持通过 `user_pref` 参数传入用户偏好：

```python
user_pref = {
    "科技": 0.8,      # 偏好权重
    "金融": 0.6,
    "供应链": 0.9
}

result = news_ranking_service(
    user_query=user_query,
    target_entity=target_entity,
    news_candidates=news_candidates,
    user_pref=user_pref,  # 传入用户偏好
    top_k=10
)
```

系统会优先使用 Embedding 语义相似度匹配用户偏好，支持语义相近匹配（如"芯片"≈"半导体"）。

### 3. 输出结果说明

#### 3.1 输出结构

```json
{
  "status": "success",
  "total_processed": 150,
  "top_ranked_news": [
    {
      "rank": 1,
      "id": "news_001",
      "title": "新闻标题",
      "reasoning": "排序推理理由",
      "breakdown": {
        "relevance_score": 0.95,
        "timeliness_score": 0.90,
        "authority_score": 0.4,
        "preference_score": 0.5
      },
      "base_score": 0.83,
      "K_boost": 1.4,
      "textrank_boost": 1.15,
      "is_core_event": true,
      "total_score": 0.996,
      "final_score": 0.996
    }
  ],
  "discarded_count": 140,
  "quality_threshold": 0.3,
  "core_events_count": 5
}
```

#### 3.2 关键字段说明

- `status`: 处理状态（`"success"` 或 `"no_high_quality_results"`）
- `reasoning`: 排序推理理由，解释为什么该新闻被排在这个位置
- `breakdown`: 各维度得分详情
- `is_core_event`: 是否为核心事件（TextRank权重 > 0.7）
- `final_score`: 最终综合得分（0-1）

### 4. 性能优化建议

#### 4.1 大规模数据处理

对于大规模候选集（>1000条），建议：

1. **上游粗排筛选**：在调用本系统前，先进行粗排筛选（如使用BM25快速筛选Top 500）
2. **批量处理**：将新闻分批处理，避免一次性处理过多数据
3. **缓存策略**：对相同查询结果进行缓存（如缓存10分钟）

#### 4.2 模型加载优化

首次运行需要下载模型，可能需要较长时间。建议：

1. **预加载模型**：在服务启动时预加载模型，避免首次请求延迟
2. **模型缓存**：模型会自动缓存到本地，后续运行无需重新下载

## 七、测试说明

### 1. 测试覆盖范围

系统提供了全面的测试套件 `test_comprehensive.py`，包含 **76个测试用例**，覆盖以下15个测试组：

1. **配置管理** (5个测试)
   - 配置加载、配置访问、媒体权重、风险关键词、默认值处理

2. **归一化函数** (6个测试)
   - MinMax归一化、Z-score归一化、边界情况处理

3. **BM25分数计算** (5个测试)
   - 基本功能、分数范围验证、边界情况

4. **时效性得分计算** (6个测试)
   - 当前时间、历史时间、日期格式、异常处理

5. **权威性权重获取** (5个测试)
   - 国家级官媒、行业权威媒体、平台来源、模糊匹配

6. **偏好得分计算** (5个测试)
   - 完全匹配、无匹配、空标签、部分匹配

7. **知识图谱增强** (6个测试)
   - 直接提及目标实体、风险关键词匹配、隐性风险传导

8. **新闻相似度计算** (5个测试)
   - 相关新闻相似度、不相关新闻相似度、带嵌入向量的相似度

9. **新闻图构建** (4个测试)
   - 基本图构建、相似新闻连接、高阈值处理

10. **TextRank加权** (4个测试)
    - 权重数量、权重范围、空图处理

11. **MMR多样性控制** (4个测试)
    - 基本功能、边界情况、结果字段完整性

12. **完整排序服务** (8个测试)
    - 返回结构验证、处理数量、得分递减、时效性查询

13. **时间线分组** (4个测试)
    - 基本功能、时间线结构、持续事件识别

14. **边界情况** (6个测试)
    - 空新闻列表、单条新闻、缺失字段、超长文本、特殊字符

15. **性能测试** (3个测试)
    - 批量编码性能、图构建性能、完整流程性能

### 2. 运行测试

#### 2.1 运行完整测试套件

```bash
python test_comprehensive.py
```

#### 2.2 运行基础功能测试

```bash
python test_basic_functions.py
```

#### 2.3 运行新闻排序测试

```bash
python test_news_rank.py
```

#### 2.4 使用示例数据测试

```bash
python test_with_sample_data.py
```

### 3. 测试结果查看

测试完成后，会在 `test_results/` 目录下生成以下文件：

- **`test_summary.png`**: 测试摘要可视化图表
  - 测试通过率饼图
  - 各测试组通过情况柱状图
  - 性能测试结果
  - 得分分布直方图

- **`test_details.png`**: 详细测试结果表格
  - 所有测试用例的详细状态
  - 通过/失败标记
  - 执行耗时

- **`test_report.txt`**: 文本格式的测试报告
  - 测试摘要统计
  - 详细测试结果列表
  - 性能数据

### 4. 测试结果解读

#### 4.1 测试通过率

- **100%**: 所有功能正常，系统运行良好
- **90-99%**: 大部分功能正常，需要检查失败的测试用例
- **<90%**: 存在较多问题，需要重点检查

#### 4.2 性能指标

正常情况下：
- 配置加载: < 0.1秒
- 批量BM25: < 5秒
- 图构建: < 10秒
- 完整流程: < 30秒
- 100条新闻: < 60秒

### 5. 故障排查

#### 问题1: matplotlib 导入失败

**错误信息**: `ModuleNotFoundError: No module named 'matplotlib'`

**解决方案**:
```bash
pip install matplotlib
```

#### 问题2: 测试失败

如果某些测试失败，请：

1. 查看 `test_results/test_report.txt` 了解详细错误信息
2. 检查 `config.yaml` 配置是否正确
3. 确认所有依赖已正确安装
4. 检查模型文件是否已下载（首次运行需要下载模型）

#### 问题3: 性能测试超时

如果性能测试超时，可能是：

1. 系统资源不足
2. 模型首次加载需要时间
3. 网络问题（下载模型）

可以适当调整测试中的超时阈值。

### 6. 扩展测试

#### 添加新的测试用例

在 `test_comprehensive.py` 中添加新的测试函数：

```python
def test_new_feature():
    """测试新功能"""
    print("\n" + "="*60)
    print("测试组 X: 新功能")
    print("="*60)
    
    # 测试用例
    assert condition, "测试描述"
    # ...
```

然后在 `run_all_tests()` 函数中调用：

```python
test_new_feature()  # 添加到测试列表
```

### 7. 测试注意事项

1. **首次运行**: 首次运行需要下载模型，可能需要较长时间
2. **资源消耗**: 完整测试会消耗一定的CPU和内存资源
3. **测试数据**: 测试使用的是模拟数据，实际性能可能因数据而异
4. **并发测试**: 不建议同时运行多个测试实例

## 八、LLM优化

为了将排序系统的输出结果传递给大语言模型（LLM）作为上下文，需要对输出文件进行优化，以减少token消耗并提高LLM的理解效率

### 1. 主要优化点

#### 1.1 移除冗余字段

**问题**: 存在重复的得分字段
- `total_score` 和 `final_score` 是重复的
- `base_score` 对LLM理解不是必需的

**解决方案**: 
- 只保留 `final_score`（重命名为 `score`）
- 移除 `base_score`

#### 1.2 降低数值精度

**问题**: 浮点数精度过高（如 `0.5608599048564794`）
- 占用token数量
- 对LLM理解没有额外价值

**解决方案**: 
- 将分数四舍五入到4位小数（如 `0.5609`）
- 增强系数保留2位小数即可

#### 1.3 简化技术细节

**问题**: 技术性字段名不够语义化
- `K_boost` → 应改为 `knowledge_graph_boost`
- `textrank_boost` → 保持不变（已足够清晰）

**解决方案**: 
- 使用更语义化的字段名
- 将增强信息放在可选的 `enhancements` 对象中

#### 1.4 优化结构层次

**问题**: 信息分散，缺少元数据说明

**解决方案**: 
- 添加 `metadata` 部分，包含处理统计信息
- 添加 `summary` 部分，提供快速摘要
- 重新组织新闻项，突出核心内容

#### 1.5 增强可读性

**问题**: 字段名不够直观

**解决方案**: 
- `news_body` → `content`（更简洁）
- `source_platform` → `source`（更简洁）
- 添加清晰的层次结构

### 2. 优化后的结构示例

```json
{
  "metadata": {
    "description": "新闻排序系统输出结果（已优化为LLM友好格式）",
    "status": "success",
    "total_processed": 15,
    "returned_count": 10,
    "discarded_count": 5,
    "quality_threshold": 0.3,
    "core_events_count": 6
  },
  "summary": {
    "top_news": {
      "rank": 1,
      "title": "供应链断供风险引发市场担忧",
      "score": 0.5609,
      "reasoning": "目标主体宁德时代直接关联高风险关键词(断供)。"
    },
    "core_events": [
      {"rank": 1, "title": "..."},
      {"rank": 2, "title": "..."}
    ]
  },
  "ranked_news": [
    {
      "rank": 1,
      "title": "供应链断供风险引发市场担忧",
      "content": "受多重因素影响...",
      "source": "财新",
      "publish_time": "2024-12-19 13:15:00",
      "score": 0.5609,
      "is_core_event": true,
      "reasoning": "目标主体宁德时代直接关联高风险关键词(断供)。",
      "scores": {
        "relevance": 0.7082,
        "timeliness": 0.0,
        "authority": 0.9,
        "preference": 0.6351
      },
      "tags": ["供应链", "风险", "市场"],
      "enhancements": {
        "knowledge_graph_boost": 1.1,
        "textrank_boost": 1.2
      }
    }
  ]
}
```

### 3. 使用方法

#### 方法1: 使用优化脚本（推荐）

运行提供的优化脚本：

```bash
python optimize_for_llm.py
```

这将生成两个文件：
- `test_output_llm.json` - 优化的JSON格式
- `test_output_llm.md` - Markdown格式摘要（更易读）

#### 方法2: 手动修改

如果需要手动修改，参考以下步骤：

1. **移除冗余字段**:
   ```python
   # 移除 base_score, total_score（只保留 final_score）
   del news['base_score']
   del news['total_score']
   ```

2. **简化数值精度**:
   ```python
   # 四舍五入到4位小数
   news['final_score'] = round(news['final_score'], 4)
   ```

3. **重命名字段**:
   ```python
   news['content'] = news.pop('news_body', news.pop('content', ''))
   news['source'] = news.pop('source_platform', news.pop('source', ''))
   ```

4. **重组结构**:
   ```python
   # 将增强信息移到单独对象
   if news.get('K_boost', 1.0) != 1.0:
       news['enhancements'] = {
           'knowledge_graph_boost': round(news.pop('K_boost', 1.0), 2)
       }
   ```

### 4. 优化效果对比

#### 优化前
- 文件大小: ~15KB
- Token数量: ~2000 tokens
- 冗余字段: 3个（total_score, base_score, final_score）
- 数值精度: 16位小数

#### 优化后
- 文件大小: ~12KB（减少20%）
- Token数量: ~1500 tokens（减少25%）
- 冗余字段: 0个
- 数值精度: 4位小数
- 可读性: 显著提升

### 5. 额外建议

#### 5.1 创建Markdown版本

对于需要LLM进行文本理解的任务，Markdown格式更友好：

```markdown
# 新闻排序结果

## 处理统计
- 状态: success
- 处理总数: 15
- 返回数量: 10

## 排序结果详情

### [1] 供应链断供风险引发市场担忧
**得分**: 0.5609
**推理**: 目标主体宁德时代直接关联高风险关键词(断供)。
...
```

#### 5.2 添加上下文说明

在传递给LLM时，可以添加系统提示：

```
以下是新闻排序系统的输出结果。每条新闻包含：
- rank: 排名
- title: 标题
- content: 正文内容
- score: 综合得分（0-1）
- reasoning: 排序推理
- scores: 各维度得分
```

#### 5.3 按需选择格式

- **JSON格式**: 适合需要结构化数据处理的场景
- **Markdown格式**: 适合需要文本理解和分析的场景
- **简化版本**: 如果只需要核心信息，可以进一步精简

### 6. 注意事项

1. **保留关键信息**: 确保 `reasoning` 字段被保留，这对LLM理解排序逻辑很重要
2. **保留核心事件标识**: `is_core_event` 对识别重要事件很有价值
3. **保留细分得分**: `breakdown` 中的各维度得分有助于理解排序依据
4. **时间格式**: 保持时间格式一致，便于LLM理解时间关系

### 7. 优化总结

主要优化包括：
1. ✅ 移除冗余字段（total_score, base_score）
2. ✅ 降低数值精度（4位小数）
3. ✅ 简化字段名（更语义化）
4. ✅ 添加元数据和摘要
5. ✅ 优化结构层次
6. ✅ 提供Markdown格式选项

这些优化可以显著减少token消耗，提高LLM的理解效率。

## 九、主程序使用说明(.new)

为了简化新闻排序系统的使用流程，整合了数据库操作、排序服务调用和结果优化输出等功能，创建了一个统一的主程序 `news_ranking_main.py`。该程序提供了一站式的新闻排序解决方案，从数据获取到结果输出的完整工作流。

### 1. 主要特性

1. **一体化流程**：整合了从MySQL数据库读取数据、调用排序服务到结果优化输出的完整流程
2. **环境变量配置**：通过 `.env` 文件管理数据库配置，提高安全性
3. **多格式输出**：生成原始JSON、优化的LLM友好JSON和Markdown格式摘要
4. **模块化设计**：代码按功能划分为数据库操作、输出优化、文件保存等模块
5. **便捷接口**：提供 `News_ranking()` 函数作为对外接口

### 2. 文件结构

```
news_ranking_main.py
├── 数据库操作模块
│   └── rank_news_from_mysql()
├── 输出优化模块
│   ├── round_score()
│   ├── optimize_news_item()
│   ├── optimize_ranking_result()
│   └── create_markdown_summary()
├── 文件保存模块
│   └── save_output()
├── 对外接口模块
│   └── News_ranking()
└── 主程序
    └── main()
```

### 3. 使用方法

#### 3.1 直接运行主程序

```bash
python news_ranking_main.py
```

运行后将生成以下文件：
- `test_output.json` - 原始排序结果
- `test_output_llm.json` - 优化的LLM友好格式
- `test_output_llm.md` - Markdown格式摘要
- `test_output_summary.txt` - 文本格式摘要

#### 3.2 作为模块导入使用

```python
from news_ranking_main import News_ranking

result = News_ranking("宁德时代供应链风险", top_k=10)
```

#### 3.3 调用主函数

```python
from news_ranking_main import main

main()
```

### 4. 配置说明

主程序通过 `.env` 文件读取数据库配置，确保敏感信息不硬编码在源码中：

```env
# MySQL数据库配置
DB_HOST=10.108.13.3
DB_PORT=3306
DB_USER=root
DB_PASS=wabm1314520
DB_NAME=news_spider
TABLE_NAME=news
```

### 5. 输出文件说明

1. **test_output.json** - 原始排序结果，包含完整的排序信息和得分细节
2. **test_output_llm.json** - 为大语言模型优化的JSON格式，减少冗余字段，降低数值精度
3. **test_output_llm.md** - Markdown格式摘要，更适合人类阅读和LLM理解
4. **test_output_summary.txt** - 文本格式摘要，便于快速查看排序结果

### 6. 工作流程

```mermaid
graph TD
    A[开始] --> B[从MySQL加载数据]
    B --> C[调用排序服务]
    C --> D[保存原始JSON结果]
    D --> E[生成优化的LLM友好格式]
    E --> F[创建Markdown摘要]
    F --> G[生成文本摘要]
    G --> H[输出结果文件]
    H --> I[结束]
```

## 十、后续优化

### 0. 漏斗模型完整实现计划

#### 阶段一：清洗与去重（待实现）

**目标**：实现物理层面的数据清洗，提升输入数据质量

**计划内容**：

- **HTML 解析**：集成 `beautifulsoup4` 或 `html2text`，自动提取正文内容
- **指纹去重 (SimHash)**：实现 SimHash 算法，识别重复新闻（支持配置相似度阈值）
- **物理时效过滤**：添加时间窗口过滤功能（可配置，如默认过滤1年前的旧闻）

**预期收益**：

- 减少无效数据对排序系统的干扰
- 提升系统处理效率（减少重复计算）
- 改善用户体验（避免重复新闻）

#### 阶段二：粗排/召回（待优化）

**目标**：实现独立的粗排筛选步骤，支持大规模候选集（>1000条）

**计划内容**：

- **粗排筛选**：在精排前添加粗排步骤，从海量候选集中快速筛选 Top $K_1$（如100-500）
- **混合召回**：结合 BM25 和向量检索，分别召回 Top $K_1/2$，合并去重后进入精排
- **负例过滤**：基于 BM25 得分过滤与查询完全无关键词重叠的噪声数据
- **性能优化**：使用轻量级 Embedding 模型（如 `all-MiniLM-L6-v2`）进行粗排，降低计算成本

**预期收益**：

- 支持处理大规模候选集（万级、十万级）
- 降低精排阶段的计算成本
- 提升整体系统响应速度

### 1. 关键优化技巧

#### 1. 精度优化

- 长新闻处理：用 ColBERT 多向量匹配（替代单向量），捕捉段落级关键信息
- 关键词增强：用户问题含 "最新""今日""政策" 等词时，动态提升时效性 / 权威性权重（如 "最新"→时效性权重从 0.2→0.3）
- 负例过滤：用 BM25 过滤与用户问题无关键词重叠的新闻（避免语义嵌入误匹配）

#### 2. 效率优化（支持大规模新闻）

- 粗排 + 精排架构：
  - 粗排：用 BM25 + 轻量 Embedding（如 all-MiniLM-L6-v2）快速筛选 Top1000，耗时 < 10ms
  - 精排：用 BGE-base/ColBERT 计算综合得分，耗时 < 50ms
- 向量数据库优化：FAISS GPU 索引（检索速度提升 10 倍）、Milvus 分布式部署（支持亿级新闻）
- 缓存策略：缓存高频用户问题的排序结果（如 "今日股市行情"），缓存有效期 10 分钟（兼顾实时性和效率）
- 批量编码：离线批量生成新闻 Embedding，避免在线实时编码（节省算力）
- 多样性控制 (MMR)：在最终输出前，使用 Maximal Marginal Relevance 算法去重，避免Top 5全是关于同一个事件的重复报道。

#### 3. 权重调优（让排序更贴合用户感知）

- 人工标注：标注 1000 + 用户问题与新闻的 "重要性标签"（1~5 分），用线性回归 / 梯度提升树（XGBoost）学习各维度权重（替代人工设定）；
- A/B 测试：上线不同权重组合，根据用户点击转化率（CTR）、停留时长调整（如提升相关性权重后 CTR 上升，则保留）；
- 动态权重：根据新闻类型调整（如突发新闻→时效性权重 0.3，行业报告→权威性权重 0.25）。

### 2. 主程序功能增强

1. **命令行参数支持**：为 `news_ranking_main.py` 添加命令行参数解析功能，允许用户在运行时指定关键词、返回数量等参数
2. **配置文件扩展**：支持通过命令行参数指定不同的配置文件，便于在不同环境间切换
3. **日志系统集成**：集成 Python 的 logging 模块，提供更详细的运行日志记录
4. **错误处理优化**：增强异常处理机制，提供更友好的错误提示信息

### 3. 性能优化

1. **数据库连接池**：实现数据库连接池，提高频繁访问场景下的性能
2. **结果缓存机制**：添加结果缓存功能，对于相同查询可直接返回缓存结果
3. **并发处理支持**：支持多线程或多进程处理，提高大批量数据处理效率

### 4. 功能扩展

1. **多种数据源支持**：除了MySQL，还支持从文件、API等其他数据源获取新闻数据
2. **Web界面开发**：开发Web界面，提供图形化操作和结果展示
3. **定时任务支持**：集成定时任务功能，定期执行新闻排序任务

### 5. 文档完善

1. **API文档**：为主程序的各个函数添加详细的API文档
2. **使用示例**：提供更多使用示例，涵盖各种常见应用场景
3. **故障排除指南**：完善故障排除指南，帮助用户解决常见问题

### 6. 代码改进历史

#### 2024-11-29: 基于 [liuhuanyong/ImportantEventExtractor: An exploration for Eventline ](https://github.com/liuhuanyong/ImportantEventExtractor) 的改进

**改进目标**：结合 TextRank 图算法思想，增强新闻排序系统的全局视角和鲁棒性。

**核心改进点**：

1. **Z-score 归一化增强**（参考 doc_rank.py 第 56-66 行）
   - 在 `normalize_scores()` 中新增 `zscore` 方法选项
   - 用于处理 BM25 分数的长尾分布，避免极端值影响
   - 使用与 doc_rank.py 相同的归一化策略：`(s - min_s/10.0) / (max_s - min_s/10.0)`

2. **TextRank 全局重要性计算**（参考 doc_rank.py 第 27-68 行）
   - 新增 `build_news_graph()`: 构建新闻相似度图
   - 新增 `apply_textrank_boost()`: 使用 PageRank 算法计算全局重要性
   - 识别被多篇新闻引用的"核心事件"（如重大供应链风险事件）
   - 在最终得分中应用 TextRank 加权（最多提升 20%）

3. **新闻间相似度计算**（参考 doc_rank.py 第 108-113 行）
   - 新增 `calculate_inter_news_similarity()`: 优先使用 Embedding 余弦相似度，回退到 Jaccard 相似度
   - 用于改进 MMR 多样性控制，不仅考虑语义相似度，还考虑关键词重叠度
   - 在 `maximal_marginal_relevance()` 中融合语义相似度（70%）和关键词相似度（30%）

4. **质量阈值过滤**（参考 doc_rank.py 第 134 行）
   - 在精排后增加质量阈值过滤（threshold=0.3）
   - 当无高质量新闻时，返回明确的提示信息而非强行凑数
   - 避免返回低价值或不相关的新闻结果

5. **时间线事件追踪**（doc_rank.py 第 116-147 行）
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

#### 2025-12-01: 构图效率优化（Top50 + FAISS ANN）

改进目标：避免 O(N^2) 两两相似度比较在大候选集下的计算爆炸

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

- 将 `calculate_inter_news_similarity` 改为优先使用 `SentenceTransformer` 嵌入余弦相似度，直接利用候选新闻的 `embedding` 字段，无需分词
- 当缺少 `embedding` 时，回退到原 `jieba` + Jaccard，保持兼容性
- 影响：更高的语义准确性与稳定性，同时减少分词开销；在 `maximal_marginal_relevance` 的关键词相似度分量中也同步受益

#### 2025-12-01: 用户偏好从标签精确匹配升级为Embedding语义偏好

- 将 `calculate_preference_score` 改为优先使用 `SentenceTransformer` 生成的用户兴趣向量与新闻向量做余弦相似度
- 用户兴趣向量通过对 `user_pref_dict` 中的偏好标签做加权编码并加权平均获得，自动支持“芯片”≈“半导体”这类语义相近匹配
- 当缺少新闻向量或编码异常时，回退到原有的标签精确匹配逻辑，保持兼容性
- 影响：偏好维度从“严格标签匹配”升级为连续的语义偏好得分，更贴近真实用户兴趣
