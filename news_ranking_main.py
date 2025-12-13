# coding: utf-8

"""
新闻排序系统 - 主程序

整合MySQL数据源读取、新闻排序服务调用、结果优化输出等功能。
提供完整的从数据获取到结果输出的工作流。
"""

import json
import os
from datetime import datetime
from typing import Dict, Any, List
import pymysql
from dotenv import load_dotenv
from news_rank import news_ranking_service

# 加载环境变量
load_dotenv()


# ========================
# MySQL 数据库配置(从环境变量读取)
# ========================
DB_HOST = os.getenv('DB_HOST', 'localhost')  # 数据库主机地址
DB_PORT = int(os.getenv('DB_PORT', '3306'))  # 数据库端口
DB_USER = os.getenv('DB_USER', 'root')       # 数据库用户名
DB_PASS = os.getenv('DB_PASS', '')           # 数据库密码
DB_NAME = os.getenv('DB_NAME', 'news_spider')  # 数据库名称
TABLE_NAME = os.getenv('TABLE_NAME', 'news')   # 新闻数据表名

# ========================
# 默认用户偏好配置
# ========================
DEFAULT_USER_PREF = {
    "科技": 0.8,
    "供应链": 0.9,
    "风险": 1.0
}


# ========================
# 数据库操作模块
# ========================

def rank_news_from_mysql(keyword: str, top_k: int = 20, user_pref: dict = None):
    """从MySQL数据库读取新闻并调用排序服务。
    
    根据关键词从数据库筛选新闻，组装为排序系统所需格式，
    调用news_ranking_service进行评分排序。
    
    Args:
        keyword: 新闻关键词，用于数据库筛选和作为user_query传入排序服务
        top_k: 返回的新闻条数，默认20条
        user_pref: 用户偏好字典，格式如{"科技": 0.8}，为None时使用默认配置

    Returns:
        dict: 排序结果字典，包含以下字段：
            - status: 状态码（success/no_data/error）
            - top_ranked_news: 排序后的新闻列表
            - total_processed: 处理的新闻总数
            - discarded_count: 过滤的新闻数量
            - message: 状态信息（可选）
    
    Raises:
        pymysql.Error: 数据库连接或查询失败时抛出
    """

    # 使用默认用户偏好配置
    if user_pref is None:
        user_pref = DEFAULT_USER_PREF
    
    # 建立数据库连接
    conn = pymysql.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASS,
        database=DB_NAME,
        charset='utf8mb4'  # 支持emoji和特殊字符
    )
    cursor = conn.cursor(pymysql.cursors.DictCursor)  # 返回字典格式结果

    try:
        # 从数据库查询符合关键词的新闻
        # 表结构包含：id, title, content, source, pub_time, keyword
        # 按发布时间倒序，限制200条以控制处理量
        sql = f"""
            SELECT id, title, content, source, pub_time
            FROM {TABLE_NAME}
            WHERE keyword = %s
            ORDER BY pub_time DESC
            LIMIT 200
        """
        cursor.execute(sql, (keyword,))  # 使用参数化查询防止SQL注入
        rows = cursor.fetchall()
    finally:
        # 确保资源释放
        cursor.close()
        conn.close()

    # 检查是否查询到数据
    if not rows:
        return {
            "status": "no_data",
            "message": f"数据库中不存在 keyword={keyword} 的记录",
            "top_ranked_news": []
        }
    
    print(f"✓ 成功从数据库加载数据")
    print(f"  - 用户查询: {keyword}")
    print(f"  - 目标实体: （空）")
    print(f"  - 候选新闻数量: {len(rows)}")
    print(f"  - 返回数量: {top_k}")
    print()

    # 将数据库记录转换为排序服务所需的数据格式
    news_candidates = []
    for row in rows:
        news_candidates.append({
            "id": row["id"],
            "news_id": str(row["id"]),  # 转为字符串保持与JSON格式一致
            "title": row["title"],
            "news_body": row["content"],  # 数据库content字段映射为news_body
            "source_platform": row["source"],  # 数据库source字段映射为source_platform
            "publish_time": row["pub_time"].strftime("%Y-%m-%d %H:%M:%S"),  # 格式化时间
            "tags": []  # 标签字段暂为空列表
        })

    # 调用新闻排序服务
    print("步骤 2: 调用新闻排序系统...")

    try:
        result = news_ranking_service(
            user_query=keyword,
            target_entity="",  # 目标实体为空
            news_candidates=news_candidates,
            user_pref=user_pref,
            top_k=top_k
        )
        print(f"✓ 排序完成")
        print(f"  - 状态: {result.get('status')}")
        print(f"  - 处理数量: {result.get('total_processed', 0)}")
        print(f"  - 返回数量: {len(result.get('top_ranked_news', []))}")
        print()
    except Exception as e:
        print(f"✗ 排序系统调用失败: {e}")
        return {
            "status": "error",
            "message": str(e),
            "top_ranked_news": []
        }

    return result


# ========================
# 输出优化模块
# ========================

def round_score(score: float, decimals: int = 4) -> float:
    """四舍五入分数到指定小数位。
    
    Args:
        score: 原始分数
        decimals: 保留小数位数，默认4位
    
    Returns:
        float: 四舍五入后的分数
    """
    return round(score, decimals)


def optimize_news_item(news: Dict[str, Any]) -> Dict[str, Any]:
    """优化单条新闻项为LLM友好格式。
    
    简化冗余字段、降低数值精度、增强可读性。
    
    Args:
        news: 原始新闻项字典
        
    Returns:
        dict: 优化后的新闻项，包含核心内容、得分、推理等信息
    """
    optimized = {
        # 核心内容（最重要）
        "rank": news.get("rank", 0),
        "title": news.get("title", ""),
        "content": news.get("news_body", news.get("content", "")),
        "source": news.get("source_platform", news.get("source", "未知")),
        "publish_time": news.get("publish_time", news.get("crawl_time", "")),
        
        # 得分信息（简化）
        "score": round_score(news.get("final_score", news.get("total_score", 0))),
        "is_core_event": news.get("is_core_event", False),
        
        # 推理信息（对LLM理解很重要）
        "reasoning": news.get("reasoning", ""),
        
        # 细分得分（保留，但简化精度）
        "scores": {
            "relevance": round_score(news.get("breakdown", {}).get("relevance_score", 0)),
            "timeliness": round_score(news.get("breakdown", {}).get("timeliness_score", 0)),
            "authority": round_score(news.get("breakdown", {}).get("authority_score", 0)),
            "preference": round_score(news.get("breakdown", {}).get("preference_score", 0))
        },
        
        # 标签（如果有）
        "tags": news.get("tags", [])
    }
    
    # 可选：添加增强信息（如果对理解有帮助）
    if news.get("K_boost", 1.0) != 1.0 or news.get("textrank_boost", 1.0) != 1.0:
        optimized["enhancements"] = {
            "knowledge_graph_boost": round_score(news.get("K_boost", 1.0), 2),
            "textrank_boost": round_score(news.get("textrank_boost", 1.0), 2)
        }
    
    return optimized


def optimize_ranking_result(data: Dict[str, Any]) -> Dict[str, Any]:
    """优化排序结果为LLM友好格式。
    
    Args:
        data: 原始排序结果字典
        
    Returns:
        dict: 优化后的数据结构，包含元数据、排序结果和摘要
    """
    # 构建优化后的结构
    optimized = {
        # 元数据说明
        "metadata": {
            "description": "新闻排序系统输出结果（已优化为LLM友好格式）",
            "status": data.get("status", "unknown"),
            "total_processed": data.get("total_processed", 0),
            "returned_count": len(data.get("top_ranked_news", [])),
            "discarded_count": data.get("discarded_count", 0),
            "quality_threshold": data.get("quality_threshold", 0.3),
            "core_events_count": data.get("core_events_count", 0)
        },
        
        # 排序结果
        "ranked_news": [
            optimize_news_item(news) 
            for news in data.get("top_ranked_news", [])
        ]
    }
    
    # 添加摘要信息
    if optimized["ranked_news"]:
        optimized["summary"] = {
            "top_news": {
                "rank": optimized["ranked_news"][0]["rank"],
                "title": optimized["ranked_news"][0]["title"],
                "score": optimized["ranked_news"][0]["score"],
                "reasoning": optimized["ranked_news"][0]["reasoning"]
            },
            "core_events": [
                {
                    "rank": news["rank"],
                    "title": news["title"]
                }
                for news in optimized["ranked_news"]
                if news.get("is_core_event", False)
            ]
        }
    
    return optimized


def create_markdown_summary(optimized_data: Dict[str, Any]) -> str:
    """创建Markdown格式的摘要。
    
    生成更适合LLM阅读的Markdown格式摘要文本。
    
    Args:
        optimized_data: 优化后的排序结果数据
        
    Returns:
        str: Markdown格式的摘要字符串
    """
    md_lines = []
    
    # 标题
    md_lines.append("# 新闻排序结果")
    md_lines.append("")
    
    # 元数据
    # metadata = optimized_data.get("metadata", {})
    # md_lines.append("## 处理统计")
    # md_lines.append("")
    # md_lines.append(f"- **状态**: {metadata.get('status', 'unknown')}")
    # md_lines.append(f"- **处理总数**: {metadata.get('total_processed', 0)}")
    # md_lines.append(f"- **返回数量**: {metadata.get('returned_count', 0)}")
    # md_lines.append(f"- **过滤数量**: {metadata.get('discarded_count', 0)}")
    # md_lines.append(f"- **核心事件数**: {metadata.get('core_events_count', 0)}")
    # md_lines.append("")
    
    # 摘要
    if "summary" in optimized_data:
        summary = optimized_data["summary"]
        # md_lines.append("## 结果摘要")
        md_lines.append("")
        md_lines.append(f"### 排名第一的新闻")
        md_lines.append(f"- **标题**: {summary['top_news']['title']}")
        md_lines.append(f"- **得分**: {summary['top_news']['score']}")
        # md_lines.append(f"- **推理**: {summary['top_news']['reasoning']}")
        md_lines.append("")
        
        if summary.get("core_events"):
            md_lines.append(f"### 核心事件 ({len(summary['core_events'])}个)")
            for event in summary["core_events"]:
                md_lines.append(f"- [{event['rank']}] {event['title']}")
            md_lines.append("")
    
    # 详细结果
    md_lines.append("## 排序结果详情")
    md_lines.append("")
    
    for news in optimized_data.get("ranked_news", []):
        md_lines.append(f"### [{news['rank']}] {news['title']}")
        md_lines.append("")
        md_lines.append(f"**得分**: {news['score']}")
        md_lines.append(f"**核心事件**: {'是' if news.get('is_core_event') else '否'}")
        # md_lines.append(f"**推理**: {news['reasoning']}")
        md_lines.append("")
        md_lines.append("**内容**:")
        md_lines.append(f"> {news['content']}")
        md_lines.append("")
        md_lines.append("**来源**: " + news['source'])
        md_lines.append("**发布时间**: " + news['publish_time'])
        md_lines.append("")
        # md_lines.append("**细分得分**:")
        # scores = news.get("scores", {})
        # md_lines.append(f"- 相关性: {scores.get('relevance', 0)}")
        # md_lines.append(f"- 时效性: {scores.get('timeliness', 0)}")
        # md_lines.append(f"- 权威性: {scores.get('authority', 0)}")
        # md_lines.append(f"- 偏好度: {scores.get('preference', 0)}")
        # md_lines.append("")
        
        # if "enhancements" in news:
        #     enh = news["enhancements"]
        #     md_lines.append("**增强系数**:")
        #     md_lines.append(f"- 知识图谱: {enh.get('knowledge_graph_boost', 1.0)}")
        #     md_lines.append(f"- TextRank: {enh.get('textrank_boost', 1.0)}")
        #     md_lines.append("")
        
        md_lines.append("---")
        md_lines.append("")
    
    return "\n".join(md_lines)


def format_output_summary(result: dict) -> str:
    """格式化排序结果为可读的文本摘要。
    
    包含测试基本信息、统计数据和每条新闻的详细得分信息。
    
    Args:
        result: 排序系统返回的结果字典，包含status、top_ranked_news等字段
        
    Returns:
        str: 格式化后的摘要字符串，包含完整的排序结果信息
    """
    summary_lines = []
    summary_lines.append("=" * 70)
    summary_lines.append("新闻排序系统测试结果摘要")
    summary_lines.append("=" * 70)
    summary_lines.append(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary_lines.append("")
    
    # 基本信息
    summary_lines.append(f"状态: {result.get('status', 'unknown')}")
    summary_lines.append(f"处理新闻总数: {result.get('total_processed', 0)}")
    summary_lines.append(f"返回新闻数量: {len(result.get('top_ranked_news', []))}")
    summary_lines.append(f"过滤数量: {result.get('discarded_count', 0)}")
    
    if 'quality_threshold' in result:
        summary_lines.append(f"质量阈值: {result['quality_threshold']}")
    
    if 'core_events_count' in result:
        summary_lines.append(f"核心事件数量: {result['core_events_count']}")
    
    summary_lines.append("")
    
    # 排序结果详情
    if result.get('top_ranked_news'):
        summary_lines.append("排序结果详情:")
        summary_lines.append("-" * 70)
        for i, news in enumerate(result['top_ranked_news'], 1):
            summary_lines.append(f"\n[{news.get('rank', i)}] {news.get('title', '无标题')}")
            summary_lines.append(f"  最终得分: {news.get('final_score', 0):.4f}")
            summary_lines.append(f"  基础得分: {news.get('base_score', 0):.4f}")
            summary_lines.append(f"  K_boost: {news.get('K_boost', 1.0):.2f}")
            summary_lines.append(f"  TextRank加权: {news.get('textrank_boost', 1.0):.2f}")
            summary_lines.append(f"  核心事件: {'是' if news.get('is_core_event') else '否'}")
            summary_lines.append(f"  理由: {news.get('reasoning', '无')}")
            
            if 'breakdown' in news:
                bd = news['breakdown']
                summary_lines.append(f"  细分得分:")
                summary_lines.append(f"    - 相关性: {bd.get('relevance_score', 0):.4f}")
                summary_lines.append(f"    - 时效性: {bd.get('timeliness_score', 0):.4f}")
                summary_lines.append(f"    - 权威性: {bd.get('authority_score', 0):.4f}")
                summary_lines.append(f"    - 偏好度: {bd.get('preference_score', 0):.4f}")
            
            summary_lines.append(f"  来源: {news.get('source_platform', news.get('source', '未知'))}")
            summary_lines.append(f"  发布时间: {news.get('publish_time', news.get('crawl_time', '未知'))}")
    else:
        summary_lines.append("未返回排序结果")
        if result.get('status') == 'no_high_quality_results':
            summary_lines.append(f"提示: {result.get('message', '无')}")
    
    summary_lines.append("")
    summary_lines.append("=" * 70)
    
    return "\n".join(summary_lines)


# ========================
# 文件保存模块
# ========================

def save_output(result: dict, output_path: str = "test_output.json"):
    """保存测试输出结果到JSON文件。
    
    Args:
        result: 排序系统返回的结果字典
        output_path: 输出文件路径，默认为"test_output.json"
    
    Returns:
        None
    """
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else "."
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 保存JSON格式结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 输出结果已保存到: {output_path}")


# ========================
# 对外接口模块
# ========================

def News_ranking(keyword: str, top_k: int = 10):
    """新闻排序的便捷调用函数。
    
    对外提供的简化接口，内部调用rank_news_from_mysql完成排序。
    
    Args:
        keyword: 新闻关键词
        top_k: 返回的新闻条数，默认10条
    
    Returns:
        dict: 排序结果字典，结构同rank_news_from_mysql返回值
    """
    print("=" * 70)
    print("新闻排序系统 - MySQL数据源测试")
    print("=" * 70)
    print()
    
    print("步骤 1: 从数据库加载数据...")
    result = rank_news_from_mysql(
        keyword=keyword,
        top_k=top_k,
        user_pref=DEFAULT_USER_PREF  # 使用默认用户偏好配置
    )
    
    print()
    print("=" * 70)
    print("新闻重排序完成！")
    print("=" * 70)

    return result


# ========================
# 主程序
# ========================

def main():
    """主函数：执行完整的新闻排序工作流。
    
    工作流程：
    1. 从MySQL数据库加载新闻数据
    2. 调用排序服务进行评分排序
    3. 保存原始JSON结果
    4. 生成优化的LLM友好格式
    5. 创建Markdown摘要
    6. 生成文本摘要
    
    Returns:
        None
    """
    print("=" * 70)
    print("新闻排序系统 - 完整工作流")
    print("=" * 70)
    print()
    
    # 步骤1: 从数据库加载数据并调用排序服务
    print("步骤 1: 从数据库加载数据...")
    result = rank_news_from_mysql(
        keyword="宁德时代供应链风险",
        top_k=10,
        user_pref=DEFAULT_USER_PREF
    )

    # 步骤2: 保存原始输出结果
    print("步骤 2: 保存原始输出结果...")
    output_json_path = "test_output.json"
    save_output(result, output_json_path)
    
    # 步骤3: 生成优化的LLM友好格式
    print("\n步骤 3: 优化为LLM友好格式...")
    optimized_data = optimize_ranking_result(result)
    
    # 保存优化后的JSON
    optimized_json_path = "test_output_llm.json"
    with open(optimized_json_path, 'w', encoding='utf-8') as f:
        json.dump(optimized_data, f, ensure_ascii=False, indent=2)
    print(f"✓ 优化JSON已保存到: {optimized_json_path}")
    
    # 步骤4: 创建Markdown摘要
    print("\n步骤 4: 创建Markdown摘要...")
    md_text = create_markdown_summary(optimized_data)
    md_path = "test_output_llm.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_text)
    print(f"✓ Markdown摘要已保存到: {md_path}")
    
    # 步骤5: 保存文本摘要
    print("\n步骤 5: 生成文本摘要...")
    summary_text = format_output_summary(result)
    summary_path = "test_output_summary.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    print(f"✓ 文本摘要已保存到: {summary_path}")
    
    # 在控制台打印摘要信息
    print()
    print(summary_text)
    
    # 最终输出
    print()
    print("=" * 70)
    print("完整工作流执行完成！")
    print("=" * 70)
    print(f"\n生成的文件:")
    print(f"  - {output_json_path}       (原始JSON结果)")
    print(f"  - {optimized_json_path}    (优化的LLM友好JSON)")
    print(f"  - {md_path}        (Markdown格式摘要)")
    print(f"  - {summary_path}    (文本格式摘要)")
    print()
    print("使用建议:")
    print("  - 对于结构化数据需求，使用原始JSON或优化JSON")
    print("  - 对于LLM文本理解，推荐使用Markdown格式")
    print("  - 对于快速查看结果，查看文本摘要")


if __name__ == "__main__":
    main()
