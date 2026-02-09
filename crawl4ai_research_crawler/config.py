"""研究爬虫配置模块"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CrawlerConfig:
    """爬虫核心配置"""

    # 搜索引擎配置
    search_engine_url: str = "https://www.bing.com"
    search_input_selector: str = 'input[name="q"]'
    search_submit_selector: str = "#search_icon"
    search_results_selector: str = "#b_results"
    search_result_link_selector: str = "li.b_algo h2 a"

    # 广告过滤选择器 (Bing 广告元素)
    ad_selectors: list = field(default_factory=lambda: [
        "li.b_ad",
        "li.b_adLastChild",
        ".ad_sc",
        "[data-ad-domain]",
        ".b_adProvider",
        "li.b_ans.b_mop",  # Bing 推广模块
    ])

    # 爬取参数
    urls_per_search: int = 100  # 每次搜索获取的URL数
    max_pages_per_search: int = 10  # 每次搜索翻页数(Bing每页约10条)
    recursion_depth: int = 3  # 递归搜索层数
    new_queries_per_layer: int = 3  # 每层拓展的新搜索方向数
    concurrent_crawls: int = 5  # 并发爬取数

    # 浏览器配置
    headless: bool = True
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
    page_timeout: int = 30000  # 页面加载超时 (ms)
    wait_after_search: int = 3000  # 搜索后等待时间 (ms)

    # 内容处理
    max_content_length: int = 50000  # 单页最大内容长度(字符)
    min_content_length: int = 200  # 最小有效内容长度(字符)

    # LLM 配置 (用于内容分析和方向拓展)
    llm_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY", "")
    )
    llm_base_url: Optional[str] = field(
        default_factory=lambda: os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", "gpt-4o-mini")
    )

    # 输出配置
    output_dir: str = "research_output"
    report_filename: str = "research_report.md"
    appendix_filename: str = "appendix_data_sources.md"


@dataclass
class SearchTask:
    """搜索任务定义"""

    query: str
    depth: int = 0
    parent_query: Optional[str] = None
    reason: str = ""  # 为什么要搜索这个方向
