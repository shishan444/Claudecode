"""
搜索引擎模块 - 模拟人类使用Bing搜索引擎

使用crawl4ai的AsyncWebCrawler模拟人类操作：
1. 打开Bing搜索引擎
2. 在搜索框中输入关键词
3. 提交搜索
4. 解析搜索结果，剔除广告
5. 翻页获取更多结果
6. 返回去重后的URL池
"""

import asyncio
import json
import logging
import re
from typing import Optional
from urllib.parse import quote_plus, urljoin, urlparse

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode

from .config import CrawlerConfig

logger = logging.getLogger(__name__)


class BingSearchEngine:
    """Bing搜索引擎爬取器 - 模拟真人搜索行为"""

    def __init__(self, config: CrawlerConfig):
        self.config = config
        self._visited_urls: set = set()

    async def search(
        self, query: str, max_urls: int = 100
    ) -> list[dict]:
        """
        执行Bing搜索并返回去广告的URL列表

        Args:
            query: 搜索关键词
            max_urls: 期望获取的最大URL数

        Returns:
            list of dict: [{"url": str, "title": str, "snippet": str}, ...]
        """
        logger.info(f"开始Bing搜索: '{query}', 目标URL数: {max_urls}")
        all_results = []
        seen_urls = set()

        browser_config = BrowserConfig(
            headless=self.config.headless,
            user_agent=self.config.user_agent,
            java_script_enabled=True,
            verbose=False,
        )

        async with AsyncWebCrawler(config=browser_config) as crawler:
            # 策略1: 通过URL参数直接搜索 (更稳定)
            pages_to_fetch = min(
                self.config.max_pages_per_search,
                (max_urls + 9) // 10,  # 每页约10条结果
            )

            for page_num in range(pages_to_fetch):
                if len(all_results) >= max_urls:
                    break

                offset = page_num * 10
                search_url = (
                    f"{self.config.search_engine_url}/search"
                    f"?q={quote_plus(query)}&first={offset + 1}"
                )

                logger.info(
                    f"  抓取搜索结果页 {page_num + 1}/{pages_to_fetch}: {search_url}"
                )

                try:
                    # 构建JS：移除广告元素，然后提取搜索结果
                    js_extract_results = self._build_extraction_js()

                    run_config = CrawlerRunConfig(
                        cache_mode=CacheMode.BYPASS,
                        js_code=[js_extract_results],
                        wait_for="css:li.b_algo",
                        page_timeout=self.config.page_timeout,
                        delay_before_return_html=2.0,
                    )

                    result = await crawler.arun(
                        url=search_url, config=run_config
                    )

                    if result.success:
                        page_results = self._parse_search_results(
                            result.html, result.markdown
                        )
                        for item in page_results:
                            url = item["url"]
                            if url not in seen_urls and self._is_valid_url(url):
                                seen_urls.add(url)
                                all_results.append(item)
                        logger.info(
                            f"  第{page_num + 1}页获取到 {len(page_results)} 条结果, "
                            f"累计: {len(all_results)}"
                        )
                    else:
                        logger.warning(
                            f"  第{page_num + 1}页抓取失败: {result.error_message}"
                        )

                except Exception as e:
                    logger.error(f"  搜索页 {page_num + 1} 出错: {e}")

                # 模拟人类翻页间隔
                if page_num < pages_to_fetch - 1:
                    await asyncio.sleep(1.5 + (page_num * 0.5))

        # 截取到最大URL数
        all_results = all_results[:max_urls]
        logger.info(f"搜索 '{query}' 完成, 获取 {len(all_results)} 个有效URL")
        return all_results

    def _build_extraction_js(self) -> str:
        """构建用于提取搜索结果的JavaScript"""
        ad_selectors = ", ".join(
            f'"{sel}"' for sel in self.config.ad_selectors
        )
        return f"""
        (function() {{
            // 移除广告元素
            var adSelectors = [{ad_selectors}];
            adSelectors.forEach(function(selector) {{
                document.querySelectorAll(selector).forEach(function(el) {{
                    el.remove();
                }});
            }});

            // 提取搜索结果
            var results = [];
            document.querySelectorAll('li.b_algo').forEach(function(item) {{
                var linkEl = item.querySelector('h2 a');
                var snippetEl = item.querySelector('.b_caption p, .b_lineclamp2');
                if (linkEl && linkEl.href) {{
                    results.push({{
                        url: linkEl.href,
                        title: linkEl.textContent.trim(),
                        snippet: snippetEl ? snippetEl.textContent.trim() : ''
                    }});
                }}
            }});

            // 将结果存入页面数据属性
            var dataEl = document.createElement('div');
            dataEl.id = 'crawl4ai_extracted_results';
            dataEl.setAttribute('data-results', JSON.stringify(results));
            dataEl.style.display = 'none';
            document.body.appendChild(dataEl);
        }})();
        """

    def _parse_search_results(
        self, html: str, markdown: str
    ) -> list[dict]:
        """从HTML和Markdown中解析搜索结果"""
        results = []

        # 尝试从JS注入的数据中提取
        json_match = re.search(
            r'data-results="([^"]*)"',
            html or "",
        )
        if json_match:
            try:
                data = json.loads(
                    json_match.group(1)
                    .replace("&quot;", '"')
                    .replace("&amp;", "&")
                )
                if isinstance(data, list):
                    results.extend(data)
            except (json.JSONDecodeError, AttributeError):
                pass

        # 如果JS提取失败，使用HTML正则解析作为后备
        if not results and html:
            results = self._parse_from_html(html)

        # 如果HTML也失败了，从markdown中提取链接
        if not results and markdown:
            results = self._parse_from_markdown(markdown)

        return results

    def _parse_from_html(self, html: str) -> list[dict]:
        """从HTML中直接解析搜索结果"""
        results = []
        # 匹配 Bing 搜索结果链接
        pattern = re.compile(
            r'<li[^>]*class="b_algo"[^>]*>.*?'
            r'<h2>\s*<a\s+href="([^"]+)"[^>]*>(.*?)</a>'
            r'.*?(?:<p[^>]*>(.*?)</p>)?',
            re.DOTALL,
        )
        for match in pattern.finditer(html):
            url = match.group(1)
            title = re.sub(r"<[^>]+>", "", match.group(2)).strip()
            snippet = ""
            if match.group(3):
                snippet = re.sub(r"<[^>]+>", "", match.group(3)).strip()
            results.append({"url": url, "title": title, "snippet": snippet})
        return results

    def _parse_from_markdown(self, markdown: str) -> list[dict]:
        """从Markdown中提取链接作为后备方案"""
        results = []
        # 匹配 markdown 链接 [title](url)
        link_pattern = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
        for match in link_pattern.finditer(markdown):
            title = match.group(1).strip()
            url = match.group(2).strip()
            if self._is_valid_url(url):
                results.append({"url": url, "title": title, "snippet": ""})
        return results

    def _is_valid_url(self, url: str) -> bool:
        """
        验证URL有效性，过滤广告和无关链接

        过滤规则：
        - 排除搜索引擎自身页面
        - 排除广告跟踪链接
        - 排除常见无用页面
        """
        if not url or not url.startswith("http"):
            return False

        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        # 排除搜索引擎自身和广告域名
        blocked_domains = {
            "bing.com", "www.bing.com", "cn.bing.com",
            "www.bing.com.cn",
            "google.com", "www.google.com",
            "microsoft.com", "go.microsoft.com",
            "microsofttranslator.com",
            "login.live.com", "account.live.com",
            "ads.microsoft.com",
            "click.microsoft.com",
            # 广告追踪
            "doubleclick.net", "googleadservices.com",
            "googlesyndication.com",
        }

        for blocked in blocked_domains:
            if domain == blocked or domain.endswith("." + blocked):
                return False

        # 排除明显的广告/追踪URL模式
        blocked_patterns = [
            "/aclk?", "/adurl?", "//ad.", "/ads/",
            "click.php", "redirect.", "tracker.",
        ]
        url_lower = url.lower()
        for pattern in blocked_patterns:
            if pattern in url_lower:
                return False

        return True
