"""
递归搜索编排器 - 核心控制逻辑

工作流程：
Layer 0 (初始搜索):
  1. 用户输入主题 -> Bing搜索 -> 获取URL池(100条)
  2. 爬取URL内容 -> 获取Markdown
  3. LLM分析内容 -> 提炼关键信息 + 生成3个新搜索方向

Layer 1 (第一层拓展):
  4. 对每个新方向重复步骤1-3
  5. LLM综合分析 -> 再生成新的搜索方向

Layer 2 (第二层拓展):
  6. 再次重复，但不再生成新方向（最后一层）

最终: 汇总所有层级的数据 -> 生成研究报告
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from .config import CrawlerConfig, SearchTask
from .search_engine import BingSearchEngine
from .content_crawler import ContentCrawler, CrawledPage
from .analyzer import ContentAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class LayerResult:
    """单层搜索结果"""

    depth: int
    query: str
    parent_query: Optional[str] = None
    reason: str = ""
    search_results_count: int = 0
    crawled_pages: list = field(default_factory=list)
    analysis: dict = field(default_factory=dict)
    new_queries: list = field(default_factory=list)
    duration: float = 0.0


@dataclass
class ResearchResult:
    """完整研究结果"""

    topic: str
    total_urls_found: int = 0
    total_pages_crawled: int = 0
    total_successful_pages: int = 0
    layers: list = field(default_factory=list)  # list[LayerResult]
    all_crawled_pages: list = field(default_factory=list)  # list[CrawledPage]
    total_duration: float = 0.0


class ResearchOrchestrator:
    """递归研究搜索编排器"""

    def __init__(self, config: Optional[CrawlerConfig] = None):
        self.config = config or CrawlerConfig()
        self.search_engine = BingSearchEngine(self.config)
        self.content_crawler = ContentCrawler(self.config)
        self.analyzer = ContentAnalyzer(self.config)
        self._all_queries: set = set()

    async def research(self, topic: str) -> ResearchResult:
        """
        执行完整的递归研究流程

        Args:
            topic: 研究主题

        Returns:
            ResearchResult: 完整研究结果
        """
        logger.info(f"{'=' * 60}")
        logger.info(f"开始研究: {topic}")
        logger.info(f"递归深度: {self.config.recursion_depth} 层")
        logger.info(f"每层URL目标: {self.config.urls_per_search}")
        logger.info(f"每层拓展方向: {self.config.new_queries_per_layer}")
        logger.info(f"{'=' * 60}")

        start_time = time.time()
        result = ResearchResult(topic=topic)

        # 初始搜索任务
        initial_task = SearchTask(query=topic, depth=0, reason="初始研究主题")
        tasks_queue = [initial_task]

        while tasks_queue:
            current_task = tasks_queue.pop(0)

            # 检查是否已搜索过相同/近似的查询
            if current_task.query in self._all_queries:
                logger.info(f"跳过重复查询: '{current_task.query}'")
                continue

            self._all_queries.add(current_task.query)

            logger.info(f"\n{'─' * 50}")
            logger.info(
                f"Layer {current_task.depth}: "
                f"搜索 '{current_task.query}'"
            )
            if current_task.reason:
                logger.info(f"  搜索原因: {current_task.reason}")
            if current_task.parent_query:
                logger.info(f"  父查询: '{current_task.parent_query}'")
            logger.info(f"{'─' * 50}")

            layer_result = await self._process_layer(current_task)
            result.layers.append(layer_result)

            # 收集所有成功的页面
            successful_pages = [
                p for p in layer_result.crawled_pages if p.success
            ]
            result.all_crawled_pages.extend(successful_pages)
            result.total_urls_found += layer_result.search_results_count
            result.total_pages_crawled += len(layer_result.crawled_pages)
            result.total_successful_pages += len(successful_pages)

            # 将新的搜索方向加入队列
            for new_task in layer_result.new_queries:
                if (
                    new_task.depth < self.config.recursion_depth
                    and new_task.query not in self._all_queries
                ):
                    tasks_queue.append(new_task)
                    logger.info(
                        f"  新增搜索方向 (depth={new_task.depth}): "
                        f"'{new_task.query}'"
                    )

        result.total_duration = time.time() - start_time
        logger.info(f"\n{'=' * 60}")
        logger.info(f"研究完成: {topic}")
        logger.info(f"总耗时: {result.total_duration:.1f}s")
        logger.info(f"搜索URL总数: {result.total_urls_found}")
        logger.info(f"爬取页面总数: {result.total_pages_crawled}")
        logger.info(f"有效页面总数: {result.total_successful_pages}")
        logger.info(f"搜索层数: {len(result.layers)}")
        logger.info(f"{'=' * 60}")

        return result

    async def _process_layer(self, task: SearchTask) -> LayerResult:
        """处理单层搜索任务"""
        layer_start = time.time()
        layer = LayerResult(
            depth=task.depth,
            query=task.query,
            parent_query=task.parent_query,
            reason=task.reason,
        )

        # Step 1: 搜索引擎搜索
        logger.info(f"  Step 1: Bing搜索 '{task.query}'...")
        try:
            search_results = await self.search_engine.search(
                query=task.query,
                max_urls=self.config.urls_per_search,
            )
            layer.search_results_count = len(search_results)
            logger.info(f"  搜索到 {len(search_results)} 个URL")
        except Exception as e:
            logger.error(f"  搜索失败: {e}")
            search_results = []

        if not search_results:
            layer.duration = time.time() - layer_start
            return layer

        # Step 2: 批量爬取内容
        logger.info(f"  Step 2: 批量爬取 {len(search_results)} 个URL的内容...")
        try:
            crawled_pages = await self.content_crawler.crawl_urls(
                url_items=search_results,
                max_concurrent=self.config.concurrent_crawls,
            )
            layer.crawled_pages = crawled_pages
            successful = sum(1 for p in crawled_pages if p.success)
            logger.info(f"  成功爬取 {successful}/{len(crawled_pages)} 个页面")
        except Exception as e:
            logger.error(f"  批量爬取失败: {e}")
            crawled_pages = []

        successful_pages = [p for p in crawled_pages if p.success]

        if not successful_pages:
            layer.duration = time.time() - layer_start
            return layer

        # Step 3: LLM分析内容 + 生成新搜索方向
        is_last_layer = task.depth >= self.config.recursion_depth - 1
        max_new = 0 if is_last_layer else self.config.new_queries_per_layer

        logger.info(
            f"  Step 3: 分析内容并{'生成新方向' if max_new > 0 else '总结'}..."
        )
        try:
            analysis = self.analyzer.analyze_and_expand(
                original_query=task.query,
                crawled_pages=successful_pages,
                current_depth=task.depth,
                max_new_queries=max_new,
            )
            layer.analysis = analysis
            layer.new_queries = analysis.get("new_queries", [])

            if analysis.get("summary"):
                logger.info(f"  分析摘要: {analysis['summary'][:200]}...")
            logger.info(
                f"  关键发现: {len(analysis.get('key_findings', []))} 条"
            )
            logger.info(f"  新搜索方向: {len(layer.new_queries)} 个")
        except Exception as e:
            logger.error(f"  内容分析失败: {e}")

        layer.duration = time.time() - layer_start
        logger.info(f"  本层耗时: {layer.duration:.1f}s")

        return layer
