"""
Crawl4AI Research Crawler - 主入口

递归式智能研究爬虫：
1. 像人一样打开Bing搜索引擎检索信息
2. 剔除广告，获取URL池(100条)
3. 逐个访问URL，提取Markdown内容
4. LLM分析内容，拓展新搜索方向
5. 递归3层后停止
6. 生成研究报告 + 数据源附录

用法:
    python -m crawl4ai_research_crawler.main "你的研究主题"
    python -m crawl4ai_research_crawler.main "人工智能在医疗领域的应用"

环境变量:
    OPENAI_API_KEY    - OpenAI API密钥 (用于内容分析)
    OPENAI_BASE_URL   - API基础URL (可选, 支持兼容API)
    LLM_MODEL         - 模型名称 (默认: gpt-4o-mini)
"""

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime

from .config import CrawlerConfig
from .orchestrator import ResearchOrchestrator
from .report_generator import ReportGenerator


def setup_logging(verbose: bool = False) -> None:
    """配置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Crawl4AI 递归式智能研究爬虫",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s "人工智能在医疗领域的应用"
  %(prog)s "量子计算最新进展" --depth 2 --urls 50
  %(prog)s "新能源汽车市场趋势" --output ./my_research --verbose
        """,
    )

    parser.add_argument(
        "topic",
        type=str,
        help="研究主题/搜索关键词",
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=3,
        help="递归搜索层数 (默认: 3)",
    )

    parser.add_argument(
        "--urls",
        type=int,
        default=100,
        help="每次搜索获取的URL数 (默认: 100)",
    )

    parser.add_argument(
        "--concurrent",
        type=int,
        default=5,
        help="并发爬取数 (默认: 5)",
    )

    parser.add_argument(
        "--expand",
        type=int,
        default=3,
        help="每层拓展的新搜索方向数 (默认: 3)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="research_output",
        help="输出目录 (默认: research_output)",
    )

    parser.add_argument(
        "--no-headless",
        action="store_true",
        help="显示浏览器窗口(调试用)",
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细日志",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM模型名称 (默认从环境变量LLM_MODEL读取, 或gpt-4o-mini)",
    )

    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API密钥 (或设置OPENAI_API_KEY环境变量)",
    )

    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="API基础URL (或设置OPENAI_BASE_URL环境变量)",
    )

    return parser.parse_args()


async def run_research(args: argparse.Namespace) -> None:
    """执行研究流程"""
    # 构建配置
    config = CrawlerConfig(
        recursion_depth=args.depth,
        urls_per_search=args.urls,
        concurrent_crawls=args.concurrent,
        new_queries_per_layer=args.expand,
        output_dir=args.output,
        headless=not args.no_headless,
    )

    if args.model:
        config.llm_model = args.model
    if args.api_key:
        config.llm_api_key = args.api_key
    if args.base_url:
        config.llm_base_url = args.base_url

    # 打印配置信息
    print(f"\n{'=' * 60}")
    print(f"  Crawl4AI 递归式智能研究爬虫")
    print(f"{'=' * 60}")
    print(f"  研究主题: {args.topic}")
    print(f"  递归深度: {config.recursion_depth} 层")
    print(f"  每层URL数: {config.urls_per_search}")
    print(f"  并发数: {config.concurrent_crawls}")
    print(f"  每层拓展方向: {config.new_queries_per_layer}")
    print(f"  LLM模型: {config.llm_model}")
    print(f"  输出目录: {config.output_dir}")
    print(f"{'=' * 60}\n")

    # 执行研究
    orchestrator = ResearchOrchestrator(config)
    research_result = await orchestrator.research(args.topic)

    # 生成报告
    generator = ReportGenerator(config)
    output_files = generator.generate(research_result)

    # 打印结果
    print(f"\n{'=' * 60}")
    print(f"  研究完成!")
    print(f"{'=' * 60}")
    print(f"  主题: {args.topic}")
    print(f"  总耗时: {research_result.total_duration:.1f}秒")
    print(f"  搜索URL总数: {research_result.total_urls_found}")
    print(f"  有效页面数: {research_result.total_successful_pages}")
    print(f"  搜索层数: {len(research_result.layers)}")
    print(f"")
    print(f"  输出文件:")
    print(f"    研究报告: {output_files['report_path']}")
    print(f"    数据附录: {output_files['appendix_path']}")
    print(f"{'=' * 60}\n")


def main():
    """主入口函数"""
    args = parse_args()
    setup_logging(verbose=args.verbose)

    try:
        asyncio.run(run_research(args))
    except KeyboardInterrupt:
        print("\n\n用户中断，研究已停止。")
        sys.exit(1)
    except Exception as e:
        logging.error(f"研究过程出错: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
