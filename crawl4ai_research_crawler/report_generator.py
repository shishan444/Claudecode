"""
研究报告生成器 - 将爬取和分析的数据编撰为结构化研究报告

输出：
1. research_report.md - 主研究报告
2. appendix_data_sources.md - 数据源附录(所有链接和详细数据)
"""

import json
import logging
import os
from datetime import datetime
from typing import Optional

from .config import CrawlerConfig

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
            raise
    return _openai_client


class ReportGenerator:
    """研究报告生成器"""

    def __init__(self, config: CrawlerConfig):
        self.config = config

    def generate(self, research_result) -> dict:
        """
        生成完整的研究报告

        Args:
            research_result: ResearchResult 对象

        Returns:
            dict: {"report_path": str, "appendix_path": str}
        """
        logger.info("开始生成研究报告...")

        # 确保输出目录存在
        os.makedirs(self.config.output_dir, exist_ok=True)

        # 生成主报告
        report_content = self._generate_main_report(research_result)
        report_path = os.path.join(
            self.config.output_dir, self.config.report_filename
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        logger.info(f"主报告已保存: {report_path}")

        # 生成附录
        appendix_content = self._generate_appendix(research_result)
        appendix_path = os.path.join(
            self.config.output_dir, self.config.appendix_filename
        )
        with open(appendix_path, "w", encoding="utf-8") as f:
            f.write(appendix_content)
        logger.info(f"附录已保存: {appendix_path}")

        return {"report_path": report_path, "appendix_path": appendix_path}

    def _generate_main_report(self, research_result) -> str:
        """生成主研究报告"""

        # 收集所有层的分析结果
        all_summaries = []
        all_findings = []
        layer_info = []

        for layer in research_result.layers:
            analysis = layer.analysis or {}
            if analysis.get("summary"):
                all_summaries.append({
                    "depth": layer.depth,
                    "query": layer.query,
                    "summary": analysis["summary"],
                })
            for finding in analysis.get("key_findings", []):
                finding["layer_query"] = layer.query
                finding["layer_depth"] = layer.depth
                all_findings.append(finding)
            layer_info.append({
                "depth": layer.depth,
                "query": layer.query,
                "reason": layer.reason,
                "urls_found": layer.search_results_count,
                "pages_crawled": len(layer.crawled_pages),
                "successful": sum(1 for p in layer.crawled_pages if p.success),
                "new_directions": len(layer.new_queries),
            })

        # 尝试使用LLM生成报告
        try:
            report = self._llm_generate_report(
                research_result.topic,
                all_summaries,
                all_findings,
                layer_info,
                research_result,
            )
        except Exception as e:
            logger.warning(f"LLM报告生成失败，使用模板生成: {e}")
            report = self._template_generate_report(
                research_result.topic,
                all_summaries,
                all_findings,
                layer_info,
                research_result,
            )

        return report

    def _llm_generate_report(
        self,
        topic: str,
        summaries: list,
        findings: list,
        layer_info: list,
        research_result,
    ) -> str:
        """使用LLM生成研究报告"""
        client = _get_llm_client(self.config)

        # 准备数据
        summaries_text = ""
        for s in summaries:
            summaries_text += (
                f"\n### 搜索词: {s['query']} (第{s['depth']+1}层)\n"
                f"{s['summary']}\n"
            )

        findings_text = ""
        for i, f in enumerate(findings[:30], 1):
            findings_text += (
                f"\n{i}. [{f.get('importance', 'medium')}] "
                f"{f.get('finding', '')} "
                f"(来源: {f.get('source_url', 'N/A')}, "
                f"搜索词: {f.get('layer_query', '')})"
            )

        layers_text = ""
        for info in layer_info:
            layers_text += (
                f"\n- 第{info['depth']+1}层 '{info['query']}': "
                f"找到{info['urls_found']}个URL, "
                f"成功爬取{info['successful']}/{info['pages_crawled']}页, "
                f"拓展{info['new_directions']}个方向"
            )

        prompt = f"""请基于以下研究数据，撰写一份关于「{topic}」的专业研究报告。

## 研究概览
- 研究主题: {topic}
- 搜索层数: {len(layer_info)}
- 总URL数: {research_result.total_urls_found}
- 有效页面数: {research_result.total_successful_pages}
- 总耗时: {research_result.total_duration:.1f}秒

## 各层搜索统计
{layers_text}

## 各层分析摘要
{summaries_text}

## 关键发现
{findings_text}

## 请生成以下格式的Markdown研究报告

报告要求：
1. 标题和元信息
2. 摘要/Executive Summary (300-500字)
3. 研究方法说明
4. 核心发现与分析 (分主题展开, 每个主题用二级标题)
5. 数据与趋势分析
6. 不同观点与争议
7. 结论与建议
8. 研究局限性
9. 参考说明 (提示读者查看附录获取完整数据源)

要求：
- 语言专业严谨，有学术报告风格
- 引用具体数据和来源时标注
- 客观呈现多方观点
- 报告总长度2000-5000字
- 使用中文撰写

请直接输出Markdown格式的报告内容，不要加额外说明。"""

        response = client.chat.completions.create(
            model=self.config.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是资深研究报告撰写专家，擅长将零散信息整合为"
                        "结构清晰、逻辑严密的研究报告。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=8000,
        )

        return response.choices[0].message.content.strip()

    def _template_generate_report(
        self,
        topic: str,
        summaries: list,
        findings: list,
        layer_info: list,
        research_result,
    ) -> str:
        """使用模板生成研究报告(LLM不可用时的降级方案)"""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        report = f"""# 研究报告: {topic}

**生成时间:** {now}
**研究方法:** Crawl4AI 递归式智能搜索爬虫

---

## 摘要

本报告通过递归式网络搜索方法，对「{topic}」进行了系统性研究。
共进行了 {len(layer_info)} 轮搜索，发现 {research_result.total_urls_found} 个相关URL，
成功爬取并分析了 {research_result.total_successful_pages} 个网页的内容。
研究总耗时 {research_result.total_duration:.1f} 秒。

---

## 研究方法

本研究采用三层递归搜索策略：
1. **初始搜索**: 以研究主题为关键词在Bing搜索引擎进行检索
2. **内容爬取**: 批量访问搜索结果URL，提取Markdown格式内容
3. **智能拓展**: 分析已获取内容，识别信息缺口，生成新的搜索方向
4. **递归深入**: 对新方向重复上述过程，最多递归 {self.config.recursion_depth} 层

### 搜索统计

| 层级 | 搜索词 | URL数 | 成功爬取 | 拓展方向 |
|------|--------|-------|---------|---------|
"""
        for info in layer_info:
            report += (
                f"| 第{info['depth']+1}层 | {info['query'][:30]} | "
                f"{info['urls_found']} | "
                f"{info['successful']}/{info['pages_crawled']} | "
                f"{info['new_directions']} |\n"
            )

        report += """
---

## 各层分析结果

"""
        for s in summaries:
            report += f"""### 第{s['depth']+1}层: {s['query']}

{s['summary']}

"""

        if findings:
            report += """---

## 关键发现

"""
            # 按重要性排序
            high = [f for f in findings if f.get("importance") == "high"]
            medium = [f for f in findings if f.get("importance") == "medium"]
            low = [f for f in findings if f.get("importance") == "low"]
            other = [
                f for f in findings
                if f.get("importance") not in ("high", "medium", "low")
            ]

            if high:
                report += "### 高重要性发现\n\n"
                for f in high:
                    report += (
                        f"- **{f.get('finding', '')}**\n"
                        f"  - 来源: {f.get('source_url', 'N/A')}\n"
                        f"  - 分类: {f.get('category', 'N/A')}\n\n"
                    )

            if medium:
                report += "### 中等重要性发现\n\n"
                for f in medium:
                    report += (
                        f"- {f.get('finding', '')}\n"
                        f"  - 来源: {f.get('source_url', 'N/A')}\n\n"
                    )

            if low or other:
                report += "### 其他发现\n\n"
                for f in low + other:
                    report += f"- {f.get('finding', '')}\n"

        report += f"""
---

## 结论

关于「{topic}」的研究涵盖了 {len(layer_info)} 个搜索层级，
共处理 {research_result.total_successful_pages} 个有效信息源。
详细的数据源列表和原始链接请参见附录文件。

---

## 参考说明

完整的数据源链接和原始内容记录请参见:
[附录: 数据源与参考链接](./{self.config.appendix_filename})

---

*本报告由 Crawl4AI Research Crawler 自动生成*
*生成时间: {now}*
"""
        return report

    def _generate_appendix(self, research_result) -> str:
        """生成数据源附录"""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        appendix = f"""# 附录: 数据源与参考链接

**研究主题:** {research_result.topic}
**生成时间:** {now}

---

## 概览统计

- 搜索引擎: Bing
- 搜索总轮数: {len(research_result.layers)}
- 发现URL总数: {research_result.total_urls_found}
- 爬取页面总数: {research_result.total_pages_crawled}
- 有效页面总数: {research_result.total_successful_pages}
- 研究总耗时: {research_result.total_duration:.1f}秒

---

"""

        # 按层级组织数据源
        for layer in research_result.layers:
            appendix += f"""## 第{layer.depth + 1}层: {layer.query}

**搜索原因:** {layer.reason or '初始搜索'}
**父查询:** {layer.parent_query or 'N/A'}
**搜索结果数:** {layer.search_results_count}
**成功爬取:** {sum(1 for p in layer.crawled_pages if p.success)}/{len(layer.crawled_pages)}
**耗时:** {layer.duration:.1f}秒

### 成功获取的页面

| # | 标题 | URL | 内容长度 | 爬取耗时 |
|---|------|-----|---------|---------|
"""
            idx = 1
            for page in layer.crawled_pages:
                if page.success:
                    title = (page.title or "无标题")[:50]
                    appendix += (
                        f"| {idx} | {title} | "
                        f"[链接]({page.url}) | "
                        f"{page.content_length}字符 | "
                        f"{page.crawl_time:.1f}s |\n"
                    )
                    idx += 1

            # 内容评级信息
            analysis = layer.analysis or {}
            ratings = analysis.get("content_ratings", [])
            if ratings:
                appendix += "\n### 内容质量评级\n\n"
                appendix += "| URL | 相关性 | 质量 | 评价 |\n"
                appendix += "|-----|--------|------|------|\n"
                for r in ratings[:20]:
                    appendix += (
                        f"| [{r.get('title', 'N/A')[:30]}]({r.get('url', '')}) | "
                        f"{r.get('relevance_score', 'N/A')} | "
                        f"{r.get('quality_score', 'N/A')} | "
                        f"{r.get('reason', '')[:50]} |\n"
                    )

            # 失败的页面
            failed = [p for p in layer.crawled_pages if not p.success]
            if failed:
                appendix += f"\n### 未成功获取的页面 ({len(failed)}个)\n\n"
                for page in failed[:20]:
                    appendix += f"- {page.url} — 原因: {page.error}\n"

            appendix += "\n---\n\n"

        # 所有URL汇总
        appendix += "## 全部URL汇总\n\n"
        all_successful = [p for p in research_result.all_crawled_pages if p.success]
        appendix += f"共 {len(all_successful)} 个有效数据源:\n\n"
        for i, page in enumerate(all_successful, 1):
            title = page.title or "无标题"
            appendix += f"{i}. [{title}]({page.url})\n"

        appendix += f"""
---

*本附录由 Crawl4AI Research Crawler 自动生成*
*生成时间: {now}*
"""
        return appendix
