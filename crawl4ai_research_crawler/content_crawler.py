"""
内容爬取模块 - 批量访问URL并提取Markdown内容

功能：
1. 并发访问URL池中的每个链接
2. 使用crawl4ai提取清洁的Markdown内容
3. 处理超时、错误、反爬等异常情况
4. 返回结构化的内容数据
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode

from .config import CrawlerConfig

logger = logging.getLogger(__name__)


@dataclass
class CrawledPage:
    """爬取的页面数据"""

    url: str
    title: str = ""
    markdown_content: str = ""
    snippet: str = ""  # 来自搜索结果的摘要
    success: bool = False
    error: str = ""
    crawl_time: float = 0.0
    content_length: int = 0
    links_found: list = field(default_factory=list)


class ContentCrawler:
    """批量内容爬取器"""

    def __init__(self, config: CrawlerConfig):
        self.config = config
        self._crawled_urls: set = set()

    async def crawl_urls(
        self,
        url_items: list[dict],
        max_concurrent: int = 5,
    ) -> list[CrawledPage]:
        """
        批量爬取URL列表中的内容

        Args:
            url_items: [{"url": str, "title": str, "snippet": str}, ...]
            max_concurrent: 最大并发数

        Returns:
            list[CrawledPage]: 爬取结果列表
        """
        logger.info(f"开始批量爬取 {len(url_items)} 个URL, 并发数: {max_concurrent}")

        # 过滤已爬取的URL
        new_items = [
            item for item in url_items
            if item["url"] not in self._crawled_urls
        ]
        logger.info(f"过滤重复后剩余 {len(new_items)} 个新URL")

        results = []
        semaphore = asyncio.Semaphore(max_concurrent)

        browser_config = BrowserConfig(
            headless=self.config.headless,
            user_agent=self.config.user_agent,
            java_script_enabled=True,
            verbose=False,
        )

        async with AsyncWebCrawler(config=browser_config) as crawler:
            tasks = [
                self._crawl_single_with_semaphore(
                    crawler, item, semaphore
                )
                for item in new_items
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        crawled_pages = []
        success_count = 0
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"爬取任务异常: {r}")
                continue
            if isinstance(r, CrawledPage):
                crawled_pages.append(r)
                if r.success:
                    success_count += 1
                    self._crawled_urls.add(r.url)

        logger.info(
            f"批量爬取完成: 成功 {success_count}/{len(new_items)}, "
            f"有效内容 {sum(1 for p in crawled_pages if p.success)}"
        )
        return crawled_pages

    async def _crawl_single_with_semaphore(
        self,
        crawler: AsyncWebCrawler,
        item: dict,
        semaphore: asyncio.Semaphore,
    ) -> CrawledPage:
        """带信号量控制的单URL爬取"""
        async with semaphore:
            return await self._crawl_single(crawler, item)

    async def _crawl_single(
        self,
        crawler: AsyncWebCrawler,
        item: dict,
    ) -> CrawledPage:
        """
        爬取单个URL的内容

        Args:
            crawler: AsyncWebCrawler实例
            item: {"url": str, "title": str, "snippet": str}

        Returns:
            CrawledPage: 爬取结果
        """
        url = item["url"]
        page = CrawledPage(
            url=url,
            title=item.get("title", ""),
            snippet=item.get("snippet", ""),
        )

        start_time = time.time()
        logger.debug(f"  开始爬取: {url}")

        try:
            run_config = CrawlerRunConfig(
                cache_mode=CacheMode.BYPASS,
                page_timeout=self.config.page_timeout,
                word_count_threshold=10,
                delay_before_return_html=1.0,
            )

            result = await crawler.arun(url=url, config=run_config)
            page.crawl_time = time.time() - start_time

            if result.success:
                # 获取markdown内容
                markdown = result.markdown or ""

                # 如果有fit_markdown(过滤后的精简版)，优先使用
                if hasattr(result, "fit_markdown") and result.fit_markdown:
                    markdown = result.fit_markdown

                # 截断过长内容
                if len(markdown) > self.config.max_content_length:
                    markdown = markdown[: self.config.max_content_length]
                    markdown += "\n\n[... 内容被截断 ...]"

                # 检查内容是否有价值
                if len(markdown.strip()) >= self.config.min_content_length:
                    page.markdown_content = markdown
                    page.content_length = len(markdown)
                    page.success = True

                    # 提取页面标题(如果搜索结果没提供)
                    if not page.title and hasattr(result, "metadata"):
                        metadata = result.metadata or {}
                        page.title = metadata.get("title", "")

                    # 提取页面中的链接
                    if hasattr(result, "links"):
                        links = result.links or {}
                        external = links.get("external", [])
                        if isinstance(external, list):
                            page.links_found = [
                                link.get("href", "") if isinstance(link, dict) else str(link)
                                for link in external[:50]
                            ]

                    logger.debug(
                        f"  成功: {url} ({page.content_length} 字符, "
                        f"{page.crawl_time:.1f}s)"
                    )
                else:
                    page.error = f"内容过短 ({len(markdown.strip())} 字符)"
                    logger.debug(f"  跳过(内容过短): {url}")
            else:
                page.error = result.error_message or "未知错误"
                logger.debug(f"  失败: {url} - {page.error}")

        except asyncio.TimeoutError:
            page.crawl_time = time.time() - start_time
            page.error = "超时"
            logger.debug(f"  超时: {url}")
        except Exception as e:
            page.crawl_time = time.time() - start_time
            page.error = str(e)
            logger.debug(f"  异常: {url} - {e}")

        return page

    def get_crawled_urls(self) -> set:
        """获取已爬取的URL集合"""
        return self._crawled_urls.copy()
