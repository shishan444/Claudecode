"""
内容分析模块 - 基于LLM的智能分析与搜索方向拓展

功能：
1. 分析爬取的内容，提取关键信息和洞察
2. 基于专业角度判断新的搜索方向
3. 生成搜索查询建议
4. 对内容进行价值评估和分类
"""

import json
import logging
from typing import Optional

from .config import CrawlerConfig, SearchTask

logger = logging.getLogger(__name__)

# LLM客户端延迟导入
_openai_client = None


def _get_llm_client(config: CrawlerConfig):
    """获取或创建LLM客户端"""
    global _openai_client
    if _openai_client is None:
        try:
            from openai import OpenAI
            _openai_client = OpenAI(
                api_key=config.llm_api_key,
                base_url=config.llm_base_url,
            )
        except ImportError:
            logger.error("需要安装openai库: pip install openai")
            raise
    return _openai_client


class ContentAnalyzer:
    """基于LLM的内容分析器"""

    def __init__(self, config: CrawlerConfig):
        self.config = config

    def analyze_and_expand(
        self,
        original_query: str,
        crawled_pages: list,
        current_depth: int,
        max_new_queries: int = 3,
    ) -> dict:
        """
        分析爬取内容并生成新的搜索方向

        Args:
            original_query: 原始搜索词
            crawled_pages: 已爬取的页面列表
            current_depth: 当前递归深度
            max_new_queries: 最多生成的新搜索方向数

        Returns:
            dict: {
                "summary": str,           # 当前内容摘要
                "key_findings": list,      # 关键发现列表
                "new_queries": list[SearchTask],  # 新搜索方向
                "content_ratings": list,   # 内容评级
            }
        """
        logger.info(
            f"分析内容 (depth={current_depth}): "
            f"{len(crawled_pages)} 个页面, 原始查询: '{original_query}'"
        )

        # 准备内容摘要给LLM
        content_summaries = self._prepare_content_for_analysis(crawled_pages)

        if not content_summaries:
            logger.warning("没有有效内容可供分析")
            return {
                "summary": "未获取到有效内容",
                "key_findings": [],
                "new_queries": [],
                "content_ratings": [],
            }

        # 调用LLM进行分析
        analysis = self._llm_analyze(
            original_query, content_summaries, current_depth, max_new_queries
        )

        return analysis

    def _prepare_content_for_analysis(
        self, crawled_pages: list
    ) -> list[dict]:
        """准备内容供LLM分析"""
        summaries = []
        for page in crawled_pages:
            if not page.success or not page.markdown_content:
                continue

            # 截取内容前部分(避免token过多)
            content_preview = page.markdown_content[:3000]
            summaries.append({
                "url": page.url,
                "title": page.title,
                "snippet": page.snippet,
                "content_preview": content_preview,
                "content_length": page.content_length,
            })

        return summaries

    def _llm_analyze(
        self,
        original_query: str,
        content_summaries: list[dict],
        current_depth: int,
        max_new_queries: int,
    ) -> dict:
        """使用LLM分析内容"""
        try:
            client = _get_llm_client(self.config)
        except Exception as e:
            logger.error(f"LLM客户端初始化失败: {e}")
            return self._fallback_analysis(
                original_query, content_summaries, current_depth
            )

        # 构建上下文
        content_text = ""
        for i, item in enumerate(content_summaries[:20], 1):
            content_text += (
                f"\n--- 文档 {i} ---\n"
                f"标题: {item['title']}\n"
                f"URL: {item['url']}\n"
                f"摘要: {item['snippet']}\n"
                f"内容预览:\n{item['content_preview']}\n"
            )

        remaining_depth = self.config.recursion_depth - current_depth

        prompt = f"""你是一位专业的研究分析师。请分析以下关于「{original_query}」的搜索结果内容，
并以严谨的学术态度完成以下任务：

## 当前搜索深度
第 {current_depth + 1} 层 / 共 {self.config.recursion_depth} 层
剩余可拓展层数: {remaining_depth}

## 已获取的内容
{content_text}

## 请完成以下分析任务

请以JSON格式返回结果：

{{
    "summary": "基于所有文档的综合分析摘要(200-500字,中文)",
    "key_findings": [
        {{
            "finding": "关键发现描述",
            "source_url": "来源URL",
            "importance": "high/medium/low",
            "category": "分类标签"
        }}
    ],
    "content_ratings": [
        {{
            "url": "URL",
            "title": "标题",
            "relevance_score": 0.0-1.0,
            "quality_score": 0.0-1.0,
            "reason": "评分理由"
        }}
    ],
    "new_search_directions": [
        {{
            "query": "建议的新搜索关键词",
            "reason": "为什么需要搜索这个方向(基于当前内容的gap分析)",
            "expected_value": "期望获得什么新信息",
            "priority": "high/medium/low"
        }}
    ]
}}

## 拓展搜索方向的要求
1. 最多生成 {max_new_queries} 个新搜索方向
2. 新方向应该是当前内容的深化或补充,避免重复已有内容
3. 从专业角度判断哪些信息缺口需要填补
4. 搜索词应该具体、专业,能获取到高质量结果
5. 如果当前内容已经足够全面,可以返回空的搜索方向列表
6. 优先关注: 最新数据/趋势、权威来源、对立观点、案例研究、技术细节

只返回JSON,不要其他文本。"""

        try:
            response = client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是专业研究分析师，擅长信息综合分析和研究方向规划。"
                            "请严格按照JSON格式返回结果。"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=4000,
            )

            response_text = response.choices[0].message.content.strip()

            # 清理可能的markdown代码块标记
            if response_text.startswith("```"):
                response_text = response_text.split("\n", 1)[-1]
            if response_text.endswith("```"):
                response_text = response_text.rsplit("```", 1)[0]
            response_text = response_text.strip()

            analysis = json.loads(response_text)

            # 将搜索方向转为SearchTask
            new_queries = []
            for direction in analysis.get("new_search_directions", []):
                if remaining_depth > 0:
                    task = SearchTask(
                        query=direction["query"],
                        depth=current_depth + 1,
                        parent_query=original_query,
                        reason=direction.get("reason", ""),
                    )
                    new_queries.append(task)

            return {
                "summary": analysis.get("summary", ""),
                "key_findings": analysis.get("key_findings", []),
                "new_queries": new_queries[:max_new_queries],
                "content_ratings": analysis.get("content_ratings", []),
            }

        except json.JSONDecodeError as e:
            logger.error(f"LLM返回的JSON解析失败: {e}")
            return self._fallback_analysis(
                original_query, content_summaries, current_depth
            )
        except Exception as e:
            logger.error(f"LLM分析调用失败: {e}")
            return self._fallback_analysis(
                original_query, content_summaries, current_depth
            )

    def _fallback_analysis(
        self,
        original_query: str,
        content_summaries: list[dict],
        current_depth: int,
    ) -> dict:
        """LLM不可用时的降级分析方案"""
        logger.info("使用降级分析方案(无LLM)")

        # 基于关键词频率的简单分析
        all_text = " ".join(
            item.get("content_preview", "") + " " + item.get("title", "")
            for item in content_summaries
        )

        # 简单的内容评级
        content_ratings = []
        for item in content_summaries:
            relevance = min(1.0, len(item.get("content_preview", "")) / 2000)
            content_ratings.append({
                "url": item["url"],
                "title": item["title"],
                "relevance_score": round(relevance, 2),
                "quality_score": round(relevance * 0.8, 2),
                "reason": "基于内容长度的自动评分",
            })

        # 生成基本的拓展方向
        new_queries = []
        remaining_depth = self.config.recursion_depth - current_depth
        if remaining_depth > 0:
            suffixes = ["最新进展", "技术原理", "应用案例"]
            for suffix in suffixes[: self.config.new_queries_per_layer]:
                new_queries.append(
                    SearchTask(
                        query=f"{original_query} {suffix}",
                        depth=current_depth + 1,
                        parent_query=original_query,
                        reason=f"自动拓展方向: {suffix}",
                    )
                )

        return {
            "summary": (
                f"关于「{original_query}」共获取了 {len(content_summaries)} 篇有效文档。"
                f"(注: LLM分析不可用，使用降级分析方案)"
            ),
            "key_findings": [],
            "new_queries": new_queries,
            "content_ratings": content_ratings,
        }

    def rate_content_value(self, page) -> float:
        """评估单个页面的内容价值 (0.0-1.0)"""
        if not page.success:
            return 0.0

        score = 0.0

        # 内容长度评分
        if page.content_length > 5000:
            score += 0.3
        elif page.content_length > 1000:
            score += 0.2
        elif page.content_length > 300:
            score += 0.1

        # 有标题
        if page.title:
            score += 0.1

        # 有链接(说明是富内容页面)
        if page.links_found:
            score += 0.1

        # 内容不是太短
        if page.content_length >= self.config.min_content_length:
            score += 0.2

        # 爬取速度合理(不太快说明有实际内容加载)
        if 1.0 < page.crawl_time < 15.0:
            score += 0.1

        return min(1.0, score)
