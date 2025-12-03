
# coding: utf-8
"""
使用样例数据测试新闻排序系统
读取样例数据文件，调用排序系统，保存最终输出
"""

import json
import os
from datetime import datetime
from news_rank import news_ranking_service

def load_sample_data(file_path: str = "sample_input_data.json") -> dict:
    """
    加载样例数据文件
    
    Args:
        file_path: 样例数据文件路径
        
    Returns:
        包含查询参数和新闻候选的字典
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"样例数据文件不存在: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data

def save_output(result: dict, output_path: str = "test_output.json"):
    """
    保存测试输出结果
    
    Args:
        result: 排序系统返回的结果
        output_path: 输出文件路径
    """
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else "."
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 保存JSON格式结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 输出结果已保存到: {output_path}")

def format_output_summary(result: dict) -> str:
    """
    格式化输出摘要信息
    
    Args:
        result: 排序系统返回的结果
        
    Returns:
        格式化的摘要字符串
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

def main():
    """主函数"""
    print("=" * 70)
    print("新闻排序系统 - 样例数据测试")
    print("=" * 70)
    print()
    
    # 1. 加载样例数据
    print("步骤 1: 加载样例数据...")
    try:
        sample_data = load_sample_data("sample_input_data.json")
        print(f"✓ 成功加载样例数据")
        print(f"  - 用户查询: {sample_data.get('user_query')}")
        print(f"  - 目标实体: {sample_data.get('target_entity')}")
        print(f"  - 候选新闻数量: {len(sample_data.get('news_candidates', []))}")
        print(f"  - 返回数量: {sample_data.get('top_k', 10)}")
        print()
    except Exception as e:
        print(f"✗ 加载样例数据失败: {e}")
        return
    
    # 2. 调用排序系统
    print("步骤 2: 调用新闻排序系统...")
    try:
        result = news_ranking_service(
            user_query=sample_data.get('user_query', ''),
            target_entity=sample_data.get('target_entity', ''),
            news_candidates=sample_data.get('news_candidates', []),
            user_pref=sample_data.get('user_pref'),
            top_k=sample_data.get('top_k', 10)
        )
        print(f"✓ 排序完成")
        print(f"  - 状态: {result.get('status')}")
        print(f"  - 处理数量: {result.get('total_processed', 0)}")
        print(f"  - 返回数量: {len(result.get('top_ranked_news', []))}")
        print()
    except Exception as e:
        print(f"✗ 排序系统调用失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 3. 保存输出结果
    print("步骤 3: 保存输出结果...")
    
    # 保存JSON格式的完整结果
    output_json_path = "test_output.json"
    save_output(result, output_json_path)
    
    # 保存格式化的文本摘要
    summary_text = format_output_summary(result)
    summary_path = "test_output_summary.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    print(f"✓ 输出摘要已保存到: {summary_path}")
    
    # 打印摘要到控制台
    print()
    print(summary_text)
    
    print()
    print("=" * 70)
    print("测试完成！")
    print("=" * 70)
    print(f"输出文件:")
    print(f"  - JSON格式: {output_json_path}")
    print(f"  - 文本摘要: {summary_path}")

if __name__ == "__main__":
    main()

