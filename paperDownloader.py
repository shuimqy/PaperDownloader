#!/usr/bin/env python3
"""
PaperDownloader - 论文批量下载工具

提供三个主要函数供 agent 调用:
- arxiv_downloader: 从 arXiv 下载论文
- open_papers_downloader: 从 Semantic Scholar 下载论文
- paper_downloader: agent 调用的统一入口，通过 source 参数选择来源

也可作为命令行工具交互式运行: python paperDownloader.py
"""

import arxiv
import requests
import os
import json
import time
from datetime import datetime
from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from enum import Enum
from pathlib import Path
from contextlib import suppress


# ============================================================
# 数据模型
# ============================================================

class SortOrder(Enum):
    """排序方式"""
    RELEVANCE = "relevance"
    SUBMITTED_DATE = "submitted_date"
    LAST_UPDATED = "last_updated"
    CITATIONS = "citations"
    CITATIONS_PER_YEAR = "citations_per_year"
    RECENT_CITATIONS = "recent_citations"
    TITLE = "title"
    AUTHOR = "author"
    CROSS_LISTED = "cross_listed"
    ASCENDING_DATE = "ascending_date"


# Semantic Scholar API 使用的排序值映射
_SS_SORT_MAP = {
    SortOrder.RELEVANCE: "relevance",
    SortOrder.CITATIONS: "citations",
    SortOrder.SUBMITTED_DATE: "year",
    SortOrder.LAST_UPDATED: "lastUpdated",
    SortOrder.CITATIONS_PER_YEAR: "citationsPerYear",
    SortOrder.RECENT_CITATIONS: "recentCitations",
    SortOrder.TITLE: "title",
    SortOrder.AUTHOR: "author",
}


@dataclass
class SearchCriteria:
    """搜索条件"""
    keywords: Optional[str] = None
    title: Optional[str] = None
    authors: Optional[List[str]] = None
    abstract_keywords: Optional[str] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    categories: Optional[List[str]] = None
    min_citations: Optional[int] = None
    max_citations: Optional[int] = None
    exclude_keywords: Optional[List[str]] = None
    include_keywords: Optional[List[str]] = None
    sort_by: SortOrder = SortOrder.RELEVANCE
    max_results: int = 20


# ============================================================
# 配置加载
# ============================================================

def _load_config() -> dict:
    """加载 config.yaml，缺失时返回默认值"""
    config_path = Path(__file__).resolve().parent / "config.yaml"
    if not config_path.exists():
        return {
            "download_dir": "papers",
            "db_path": "papers_db.json",
            "arxiv": {"download_subdir": "arxiv_papers"},
            "semantic_scholar": {"download_subdir": "semantic_scholar_papers"},
        }
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    cfg.setdefault("download_dir", "papers")
    cfg.setdefault("db_path", "papers_db.json")
    cfg.setdefault("arxiv", {}).setdefault("download_subdir", "arxiv_papers")
    cfg.setdefault("semantic_scholar", {}).setdefault("download_subdir", "semantic_scholar_papers")
    return cfg


def _resolve_download_dir(source: str, override: Optional[str] = None) -> str:
    """根据 source 解析下载目录"""
    if override:
        return override
    config = _load_config()
    base = config["download_dir"]
    if source == "arxiv":
        sub = config["arxiv"]["download_subdir"]
    else:
        sub = config["semantic_scholar"]["download_subdir"]
    return os.path.join(base, sub)


def _resolve_db_path(override: Optional[str] = None) -> str:
    """解析数据库路径"""
    if override:
        return override
    return _load_config()["db_path"]


# ============================================================
# 共享工具函数
# ============================================================

def _load_paper_database(db_path: str) -> dict:
    """加载论文数据库"""
    if os.path.exists(db_path):
        with open(db_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"papers": {}}


def _save_paper_database(db_path: str, data: dict) -> None:
    """保存论文数据库"""
    with open(db_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _get_user_input(prompt: str, default: str = "", allow_null: bool = False) -> Optional[str]:
    """获取用户输入"""
    if allow_null:
        prompt = f"{prompt} (输入'null'表示不限制)"

    if default:
        user_input = input(f"{prompt} [默认: {default}]: ").strip()
    else:
        user_input = input(f"{prompt}: ").strip()

    if allow_null and user_input.lower() == "null":
        return None
    return user_input if user_input else default


def _get_year_input(prompt: str) -> Optional[int]:
    """获取年份输入"""
    year = _get_user_input(prompt)
    if year and year.isdigit():
        return int(year)
    return None


def _get_multiple_input(prompt: str) -> List[str]:
    """获取多个输入，逗号分隔"""
    items = _get_user_input(prompt)
    return [item.strip() for item in items.split(",")] if items else []


# ============================================================
# arXiv 内部函数
# ============================================================

def _arxiv_get_citation_count(title: str, authors: list, max_retries: int = 3) -> dict:
    """从 Semantic Scholar 获取论文引用次数"""
    try:
        base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
        headers = {"Accept": "application/json"}

        for _ in range(max_retries):
            try:
                params = {
                    "query": title,
                    "fields": "title,authors,citationCount,year",
                    "limit": 1,
                }
                response = requests.get(base_url, headers=headers, params=params)
                response.raise_for_status()
                data = response.json()

                if data.get("data") and len(data["data"]) > 0:
                    paper_data = data["data"][0]
                    if title.lower() in paper_data["title"].lower():
                        return {
                            "citation_count": paper_data.get("citationCount", 0),
                            "semantic_scholar_url": f"https://www.semanticscholar.org/paper/{paper_data['paperId']}",
                        }
                return {"citation_count": 0, "semantic_scholar_url": None}
            except Exception:
                continue
    except Exception:
        pass
    return {"citation_count": 0, "semantic_scholar_url": None}


def _arxiv_get_safe_filename(authors, title: str) -> str:
    """生成安全的文件名"""
    first_author = str(authors[0]) if authors else "Unknown"
    last_name = first_author.split()[-1]
    safe_title = "".join(
        c for c in title if c.isalnum() or c in (" ", "-", "_")
    ).rstrip()
    max_length = 100
    if len(safe_title) > max_length:
        safe_title = safe_title[:max_length] + "..."
    return f"{last_name}-{safe_title}"


def _arxiv_filter_paper(paper, criteria: SearchCriteria, citation_info: dict) -> bool:
    """根据条件过滤论文"""
    citation_count = citation_info.get("citation_count", 0)
    if criteria.min_citations is not None and citation_count < criteria.min_citations:
        return False
    if criteria.max_citations is not None and citation_count > criteria.max_citations:
        return False

    if criteria.abstract_keywords:
        if not any(
            kw.lower() in paper.summary.lower()
            for kw in criteria.abstract_keywords.split()
        ):
            return False

    if criteria.exclude_keywords:
        for kw in criteria.exclude_keywords:
            if kw.lower() in paper.title.lower() or kw.lower() in paper.summary.lower():
                return False

    if criteria.include_keywords:
        for kw in criteria.include_keywords:
            if (
                kw.lower() not in paper.title.lower()
                and kw.lower() not in paper.summary.lower()
            ):
                return False

    return True


def _arxiv_build_query(criteria: SearchCriteria) -> str:
    """构建 arXiv 搜索查询字符串"""
    query_parts = []

    if criteria.keywords is not None:
        if criteria.keywords:
            keywords = criteria.keywords.replace(",", " OR ")
            query_parts.append(f"(ti:({keywords}) OR abs:({keywords}))")

    if criteria.title:
        query_parts.append(f'ti:"{criteria.title}"')

    if criteria.authors:
        author_queries = [f'au:"{author}"' for author in criteria.authors]
        query_parts.append("(" + " AND ".join(author_queries) + ")")

    if criteria.abstract_keywords:
        abstract_terms = criteria.abstract_keywords.split()
        abstract_query = " AND ".join(f'abs:"{term}"' for term in abstract_terms)
        query_parts.append(f"({abstract_query})")

    if criteria.include_keywords:
        include_query = " AND ".join(
            f'(ti:"{kw}" OR abs:"{kw}")' for kw in criteria.include_keywords
        )
        query_parts.append(f"({include_query})")

    if criteria.exclude_keywords:
        exclude_query = " AND ".join(
            f'NOT (ti:"{kw}" OR abs:"{kw}")' for kw in criteria.exclude_keywords
        )
        query_parts.append(f"({exclude_query})")

    if criteria.year_from or criteria.year_to:
        if criteria.year_from and criteria.year_to:
            query_parts.append(
                f"submittedDate:[{criteria.year_from}0101 TO {criteria.year_to}1231]"
            )
        elif criteria.year_from:
            query_parts.append(f"submittedDate:[{criteria.year_from}0101 TO 99991231]")
        elif criteria.year_to:
            query_parts.append(f"submittedDate:[00000101 TO {criteria.year_to}1231]")

    if criteria.categories:
        cat_queries = [f"cat:{cat.strip()}" for cat in criteria.categories]
        query_parts.append("(" + " OR ".join(cat_queries) + ")")

    final_query = " AND ".join(f"({part})" for part in query_parts if part)
    if not final_query:
        final_query = "*:*"
    print(f"\n生成的查询语句: {final_query}")
    return final_query


def _arxiv_sort_papers(papers: List[tuple], sort_by: SortOrder) -> List[tuple]:
    """对 arXiv 论文排序"""
    current_year = datetime.now().year

    if sort_by == SortOrder.CITATIONS:
        return sorted(papers, key=lambda x: x[1]["citation_count"], reverse=True)
    elif sort_by == SortOrder.CITATIONS_PER_YEAR:
        def get_citations_per_year(paper_tuple):
            paper, citation_info = paper_tuple
            years = current_year - paper.published.year + 1
            return citation_info["citation_count"] / years
        return sorted(papers, key=get_citations_per_year, reverse=True)
    elif sort_by == SortOrder.RECENT_CITATIONS:
        return sorted(papers, key=lambda x: x[1]["citation_count"], reverse=True)
    elif sort_by == SortOrder.TITLE:
        return sorted(papers, key=lambda x: x[0].title.lower())
    elif sort_by == SortOrder.AUTHOR:
        return sorted(
            papers, key=lambda x: str(x[0].authors[0]).lower() if x[0].authors else ""
        )
    elif sort_by == SortOrder.CROSS_LISTED:
        return sorted(papers, key=lambda x: len(x[0].categories), reverse=True)
    elif sort_by == SortOrder.ASCENDING_DATE:
        return sorted(papers, key=lambda x: x[0].published)
    elif sort_by == SortOrder.SUBMITTED_DATE:
        return sorted(papers, key=lambda x: x[0].published, reverse=True)
    elif sort_by == SortOrder.LAST_UPDATED:
        return sorted(papers, key=lambda x: x[0].updated, reverse=True)
    return papers


def _arxiv_create_session_dir(base_dir: str, criteria: SearchCriteria) -> tuple:
    """创建 arXiv 下载会话目录"""
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    if criteria.keywords:
        topic = (
            criteria.keywords.replace('"', "").replace("AND", "&").replace("OR", "-")
        )
        topic = "".join(c for c in topic if c.isalnum() or c in ("&", "-", "_", " "))
        if len(topic) > 50:
            topic = topic[:47] + "..."
    else:
        topic = "all_papers"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = f"{topic}_{timestamp}"
    session_dir = os.path.join(base_dir, session_name)
    os.makedirs(session_dir)

    readme_path = os.path.join(session_dir, "download_info.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("# arXiv论文下载会话信息\n\n")
        f.write(f"下载时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## 搜索条件\n\n")
        f.write(f"- 关键词: {criteria.keywords or '不限'}\n")
        f.write(f"- 标题关键词: {criteria.title or '无'}\n")
        f.write(f"- 作者: {', '.join(criteria.authors) if criteria.authors else '无'}\n")
        f.write(f"- 摘要关键词: {criteria.abstract_keywords or '无'}\n")
        f.write(f"- 必须包含关键词: {', '.join(criteria.include_keywords) if criteria.include_keywords else '无'}\n")
        f.write(f"- 排除关键词: {', '.join(criteria.exclude_keywords) if criteria.exclude_keywords else '无'}\n")
        f.write(f"- 引用数范围: {criteria.min_citations or '不限'} - {criteria.max_citations or '不限'}\n")
        f.write(f"- 年份范围: {criteria.year_from or '不限'} - {criteria.year_to or '不限'}\n")
        f.write(f"- 分类: {', '.join(criteria.categories) if criteria.categories else '所有'}\n")
        f.write(f"- 排序方式: {criteria.sort_by.value}\n")
        f.write(f"- 最大下载数量: {criteria.max_results}\n\n")
        f.write("## 下载的论文\n\n")
        f.write("| 序号 | 标题 | 作者 | 发布日期 | 引用数 |\n")
        f.write("|------|------|------|----------|--------|\n")

    return session_dir, readme_path


def _arxiv_update_download_info(readme_path: str, paper, citation_info: dict, index: int):
    """更新 arXiv 下载信息文件"""
    with open(readme_path, "a", encoding="utf-8") as f:
        authors = ", ".join([str(author) for author in paper.authors])
        pub_date = paper.published.strftime("%Y-%m-%d")
        citations = citation_info.get("citation_count", 0)
        f.write(f"| {index} | {paper.title} | {authors} | {pub_date} | {citations} |\n")


def _arxiv_download_paper_file(url: str, filepath: str, max_retries: int = 3) -> bool:
    """下载 arXiv PDF"""
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            if "application/pdf" in response.headers.get("content-type", ""):
                with open(filepath, "wb") as f:
                    f.write(response.content)
                return True
            else:
                print(f"下载的文件不是PDF格式")
                return False
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                print(f"下载失败，正在重试 ({attempt + 1}/{max_retries})")
                time.sleep(2 ** attempt)
            else:
                print(f"下载PDF失败: {str(e)}")
                return False
    return False


def _arxiv_download_papers(
    criteria: SearchCriteria, download_dir: str = "arxiv_papers", db_path: str = "papers_db.json"
):
    """根据搜索条件从 arXiv 下载论文（原始核心逻辑）"""
    session_dir, readme_path = _arxiv_create_session_dir(download_dir, criteria)
    db = _load_paper_database(db_path)

    try:
        query = _arxiv_build_query(criteria)
        client = arxiv.Client()
        search_max_results = max(criteria.max_results * 50, 2000)

        search = arxiv.Search(
            query=query,
            max_results=search_max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        print(f"正在搜索论文...")
        papers_with_info = []
        total_searched = 0
        skipped_papers = []

        filtered_count = {
            "already_downloaded": 0,
            "citation_filter": 0,
            "keyword_filter": 0,
        }

        try:
            results_iterator = client.results(search)
            for paper in results_iterator:
                try:
                    total_searched += 1
                    print(
                        f"\r已搜索 {total_searched} 篇论文，找到 {len(papers_with_info)} 篇新论文...",
                        end="",
                    )

                    paper_id = paper.get_short_id()
                    if paper_id in db["papers"]:
                        skipped_papers.append(f"已下载: {paper.title}")
                        filtered_count["already_downloaded"] += 1
                        continue

                    citation_info = _arxiv_get_citation_count(
                        paper.title, [str(author) for author in paper.authors]
                    )
                    if (
                        criteria.min_citations is not None
                        and citation_info["citation_count"] < criteria.min_citations
                    ) or (
                        criteria.max_citations is not None
                        and citation_info["citation_count"] > criteria.max_citations
                    ):
                        filtered_count["citation_filter"] += 1
                        continue

                    if not _arxiv_filter_paper(paper, criteria, citation_info):
                        filtered_count["keyword_filter"] += 1
                        continue

                    papers_with_info.append((paper, citation_info))
                    print(f"\n找到新论文: {paper.title}")

                    if len(papers_with_info) >= criteria.max_results:
                        break

                except Exception as e:
                    print(f"\n处理论文信息时出错 {paper.title}: {str(e)}")
                    continue

                if total_searched >= 1000:
                    break

        except Exception as e:
            print(f"\n搜索过程中出错: {str(e)}")
            print("请检查网络连接或稍后重试")

        print("\n")

        if not papers_with_info:
            print("\n没有找到新的符合条件的论文")
            return

        print(f"\n共找到 {len(papers_with_info)} 篇新论文")

        print(f"\n正在按{criteria.sort_by.value}排序...")
        papers_with_info = _arxiv_sort_papers(papers_with_info, criteria.sort_by)

        papers_to_download = papers_with_info[: criteria.max_results]

        print(f"\n开始下载 {len(papers_to_download)} 篇论文...")

        for paper, citation_info in tqdm(papers_to_download, desc="下载进度"):
            try:
                paper_id = paper.get_short_id()

                if paper_id in db["papers"]:
                    print(f"\n论文已存在数据库中，跳过: {paper.title}")
                    continue

                safe_filename = _arxiv_get_safe_filename(paper.authors, paper.title)
                filename = f"{safe_filename}.pdf"
                filepath = os.path.join(session_dir, filename)

                if os.path.exists(filepath):
                    filename = f"{safe_filename}_{paper_id}.pdf"
                    filepath = os.path.join(session_dir, filename)

                if _arxiv_download_paper_file(paper.pdf_url, filepath):
                    print(f"\n成功下载论文: {paper.title}")

                    _arxiv_update_download_info(
                        readme_path, paper, citation_info,
                        papers_to_download.index((paper, citation_info)) + 1,
                    )

                try:
                    db["papers"][paper_id] = {
                        "title": paper.title,
                        "authors": [str(author) for author in paper.authors],
                        "abstract": paper.summary,
                        "citation_count": citation_info["citation_count"],
                        "semantic_scholar_url": citation_info["semantic_scholar_url"],
                        "published_date": paper.published.strftime("%Y-%m-%d"),
                        "downloaded_date": datetime.now().strftime("%Y-%m-%d"),
                        "filename": filename,
                        "arxiv_url": paper.pdf_url,
                        "categories": paper.categories,
                    }
                    _save_paper_database(db_path, db)
                except Exception as e:
                    print(f"保存元数据失败: {str(e)}")

            except Exception as e:
                print(f"\n处理论文时出错 {paper.title}: {str(e)}")
                continue

        if skipped_papers:
            print("\n\n跳过的论文:")
            for paper in skipped_papers:
                print(f"- {paper}")

        print("\n搜索统计:")
        print(f"总共搜索论文数: {total_searched}")
        print(f"已下载过的论文: {filtered_count['already_downloaded']}")
        print(f"因引用数过滤掉: {filtered_count['citation_filter']}")
        print(f"因关键词过滤掉: {filtered_count['keyword_filter']}")
        print(f"符合条件的新论文: {len(papers_with_info)}")

        if total_searched < search_max_results:
            print("\n注意: 搜索结果少于预期，可能原因:")
            print("1. 搜索条件可能过于严格")
            print("2. 关键词可能需要调整")
            print("3. 可以尝试添加更多的分类")
            print("4. 考虑放宽年份或引用数限制")

    except Exception as e:
        print(f"\n搜索过程中出错: {str(e)}")
        print("请检查网络连接或稍后重试")


# ============================================================
# Semantic Scholar 内部函数
# ============================================================

def _ss_validate_pdf(filepath: str) -> bool:
    """验证 PDF 文件头"""
    try:
        with open(filepath, "rb") as f:
            return f.read(4).startswith(b"%PDF")
    except Exception:
        return False


def _ss_download_paper_file(url: str, filepath: str, timeout: int = 30) -> bool:
    """下载论文 PDF，带重试和验证"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()

            if "application/pdf" not in response.headers.get("content-type", ""):
                print(f"警告：响应不是PDF格式 (Content-Type: {response.headers.get('content-type')})")
                return False

            with open(filepath, "wb") as f:
                f.write(response.content)

            if not _ss_validate_pdf(filepath):
                print("警告：下载的文件不是有效的PDF格式")
                os.remove(filepath)
                return False

            return True
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                print(f"下载失败 (尝试 {attempt + 1}/{max_retries}): {str(e)}")
                return False
            print(f"下载失败，正在重试 ({attempt + 1}/{max_retries})...")
            time.sleep(2 ** attempt)
    return False


def _ss_build_search_query(criteria: SearchCriteria) -> str:
    """构建 Semantic Scholar 搜索查询"""
    query_parts = []

    if criteria.keywords:
        keywords = [k.strip('"').strip() for k in criteria.keywords.split(" OR ")]
        keyword_parts = []
        for keyword in keywords:
            if " " in keyword:
                keyword = f'"{keyword}"'
            keyword_parts.append(f"({keyword})")
        if keyword_parts:
            query_parts.append("(" + " OR ".join(keyword_parts) + ")")

    if criteria.title:
        title_parts = [f'title:"{t.strip()}"' for t in criteria.title.split(" OR ")]
        query_parts.append("(" + " OR ".join(title_parts) + ")")

    if criteria.authors:
        author_parts = [f'author:"{author.strip()}"' for author in criteria.authors]
        query_parts.append("(" + " OR ".join(author_parts) + ")")

    if criteria.abstract_keywords:
        abstract_parts = [
            f'abstract:"{k.strip()}"' for k in criteria.abstract_keywords.split(" OR ")
        ]
        query_parts.append("(" + " OR ".join(abstract_parts) + ")")

    if criteria.year_from or criteria.year_to:
        year_from = criteria.year_from or 1900
        year_to = criteria.year_to or datetime.now().year
        query_parts.append(f"year:[{year_from} TO {year_to}]")

    final_query = " AND ".join(f"({part})" for part in query_parts) if query_parts else "*"
    print(f"\n生成的查询语句: {final_query}")
    return final_query


def _ss_create_session_dir(base_dir: str, criteria: SearchCriteria) -> tuple:
    """创建 Semantic Scholar 下载会话目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(base_dir, f"semantic_scholar_{timestamp}")
    os.makedirs(session_dir, exist_ok=True)

    readme_path = os.path.join(session_dir, "download_info.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("# Semantic Scholar论文下载会话信息\n\n")
        f.write(f"下载时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## 搜索条件\n\n")
        f.write(f"- 关键词: {criteria.keywords or '不限'}\n")
        f.write(f"- 标题关键词: {criteria.title or '无'}\n")
        f.write(f"- 作者: {', '.join(criteria.authors) if criteria.authors else '无'}\n")
        f.write(f"- 摘要关键词: {criteria.abstract_keywords or '无'}\n")
        f.write(f"- 必须包含关键词: {', '.join(criteria.include_keywords) if criteria.include_keywords else '无'}\n")
        f.write(f"- 排除关键词: {', '.join(criteria.exclude_keywords) if criteria.exclude_keywords else '无'}\n")
        f.write(f"- 引用数范围: {criteria.min_citations or '不限'} - {criteria.max_citations or '不限'}\n")
        f.write(f"- 年份范围: {criteria.year_from or '不限'} - {criteria.year_to or '不限'}\n")
        f.write(f"- 排序方式: {criteria.sort_by.value}\n")
        f.write(f"- 最大下载数量: {criteria.max_results}\n\n")
        f.write("## 下载的论文\n\n")
        f.write("| 序号 | 标题 | 作者 | 年份 | 引用数 | 来源 | 下载状态 |\n")
        f.write("|------|------|------|------|--------|------|----------|\n")

    return session_dir, readme_path


def _ss_update_download_info(readme_path: str, paper: dict, index: int, status: str = "成功"):
    """更新 Semantic Scholar 下载信息文件"""
    with open(readme_path, "a", encoding="utf-8") as f:
        authors = ", ".join(paper["authors"][:3])
        if len(paper["authors"]) > 3:
            authors += " et al."
        f.write(
            f"| {index} | {paper['title']} | {authors} | {paper['year']} | "
            f"{paper['citations']} | {paper.get('venue', 'N/A')} | {status} |\n"
        )


def _ss_search_semantic_scholar(criteria: SearchCriteria) -> List[Dict]:
    """从 Semantic Scholar API 搜索论文"""
    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    headers = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }

    query = _ss_build_search_query(criteria)
    all_papers = []
    total_results = 0
    page_size = 100
    max_pages = 10

    # Semantic Scholar 的排序参数
    ss_sort_value = _SS_SORT_MAP.get(criteria.sort_by, "relevance")

    for page in range(max_pages):
        offset = page * page_size
        params = {
            "query": query,
            "limit": page_size,
            "offset": offset,
            "fields": "title,authors,year,abstract,citationCount,openAccessPdf,venue,references",
            "sort": ss_sort_value,
        }

        try:
            print(f"\r正在获取第 {page + 1} 页结果...", end="")
            response = requests.get(base_url, headers=headers, params=params, timeout=30)

            if response.status_code == 429:
                wait_time = int(response.headers.get("Retry-After", 5))
                print(f"\n达到API访问限制，等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            data = response.json()

            if total_results == 0:
                total_results = data.get("total", 0)
                print(f"\n找到 {total_results} 篇相关论文")

            current_papers = []
            for paper in data.get("data", []):
                paper_info = {
                    "title": paper.get("title"),
                    "authors": [author.get("name") for author in paper.get("authors", [])],
                    "year": paper.get("year"),
                    "citations": paper.get("citationCount", 0),
                    "abstract": paper.get("abstract"),
                    "venue": paper.get("venue"),
                    "source_id": paper.get("paperId"),
                    "has_pdf": bool(paper.get("openAccessPdf")),
                }
                if paper.get("openAccessPdf"):
                    paper_info["pdf_url"] = paper["openAccessPdf"].get("url")
                current_papers.append(paper_info)

            all_papers.extend(current_papers)

            if len(all_papers) >= criteria.max_results * 2:
                break
            if len(data.get("data", [])) < page_size:
                break

            time.sleep(1)

        except requests.exceptions.RequestException as e:
            print(f"\n搜索论文时出错: {str(e)}")
            break

    print(f"\n共获取到 {len(all_papers)} 篇论文")
    return all_papers


def _ss_filter_papers(papers: List[Dict], criteria: SearchCriteria) -> List[Dict]:
    """过滤 Semantic Scholar 论文"""
    filtered_count = {
        "total": len(papers),
        "year_filter": 0,
        "citation_filter": 0,
        "keyword_filter": 0,
        "no_pdf": 0,
        "final": 0,
    }

    filtered = []
    for paper in papers:
        if not paper.get("has_pdf"):
            filtered_count["no_pdf"] += 1
            continue

        if criteria.year_from and paper.get("year", 0) < criteria.year_from:
            filtered_count["year_filter"] += 1
            continue
        if criteria.year_to and paper.get("year", 9999) > criteria.year_to:
            filtered_count["year_filter"] += 1
            continue

        if criteria.min_citations and paper.get("citations", 0) < criteria.min_citations:
            filtered_count["citation_filter"] += 1
            continue
        if criteria.max_citations and paper.get("citations", 0) > criteria.max_citations:
            filtered_count["citation_filter"] += 1
            continue

        text = f"{paper.get('title', '')} {paper.get('abstract', '')}"
        if criteria.include_keywords and not all(
            k.lower() in text.lower() for k in criteria.include_keywords
        ):
            filtered_count["keyword_filter"] += 1
            continue
        if criteria.exclude_keywords and any(
            k.lower() in text.lower() for k in criteria.exclude_keywords
        ):
            filtered_count["keyword_filter"] += 1
            continue

        filtered.append(paper)

    filtered_count["final"] = len(filtered)

    print("\n过滤统计:")
    print(f"初始论文数: {filtered_count['total']}")
    print(f"无PDF下载链接: {filtered_count['no_pdf']}")
    print(f"因年份过滤: {filtered_count['year_filter']}")
    print(f"因引用数过滤: {filtered_count['citation_filter']}")
    print(f"因关键词过滤: {filtered_count['keyword_filter']}")
    print(f"符合条件的论文: {filtered_count['final']}")

    return filtered[: criteria.max_results]


def _ss_sort_papers(papers: List[Dict], sort_by: SortOrder) -> List[Dict]:
    """对 Semantic Scholar 论文排序"""
    if sort_by == SortOrder.CITATIONS:
        return sorted(papers, key=lambda x: x.get("citations", 0), reverse=True)
    elif sort_by == SortOrder.SUBMITTED_DATE:
        return sorted(papers, key=lambda x: x.get("year", 0), reverse=True)
    elif sort_by == SortOrder.CITATIONS_PER_YEAR:
        current_year = datetime.now().year
        return sorted(
            papers,
            key=lambda x: x.get("citations", 0) / (current_year - x.get("year", current_year) + 1)
            if x.get("year", current_year) < current_year else 0,
            reverse=True,
        )
    elif sort_by == SortOrder.TITLE:
        return sorted(papers, key=lambda x: x.get("title", "").lower())
    elif sort_by == SortOrder.AUTHOR:
        return sorted(
            papers,
            key=lambda x: x.get("authors", [""])[0].lower() if x.get("authors") else "",
        )
    else:
        return papers


def _ss_search_papers(criteria: SearchCriteria) -> List[Dict]:
    """Semantic Scholar 统一搜索函数"""
    papers = _ss_search_semantic_scholar(criteria)
    filtered_papers = _ss_filter_papers(papers, criteria)
    sorted_papers = _ss_sort_papers(filtered_papers, criteria.sort_by)
    return sorted_papers[: criteria.max_results]


# ============================================================
# 预设关键词
# ============================================================

def _arxiv_get_preset_keywords() -> dict:
    """arXiv 预设关键词（50个）"""
    return {
        "1": {"name": "通用AI", "keywords": "Artificial Intelligence, AI, Machine Learning, Deep Learning, Neural Network"},
        "2": {"name": "AGI与智能体", "keywords": "Artificial General Intelligence, AGI, Autonomous Agent, Multi-agent System, Intelligent Agent"},
        "3": {"name": "大语言模型", "keywords": "Large Language Model, LLM, GPT, ChatGPT, Transformer, BERT"},
        "4": {"name": "计算机视觉", "keywords": "Computer Vision, CV, Image Processing, Object Detection, CNN, Vision Transformer"},
        "5": {"name": "强化学习", "keywords": "Reinforcement Learning, RL, Deep RL, Policy Learning, Q-Learning, DQN"},
        "6": {"name": "商业AI", "keywords": "Business AI, Enterprise AI, Commercial AI, AI in Business, Business Intelligence"},
        "7": {"name": "信息系统", "keywords": "Information Systems, AI Information System, Knowledge Management, Information Processing"},
        "8": {"name": "金融AI", "keywords": "Financial AI, AI in Finance, Algorithmic Trading, Financial Technology, FinTech AI"},
        "9": {"name": "法律AI", "keywords": "Legal AI, AI in Law, Legal Intelligence, Legal Tech, AI Legal Assistant"},
        "10": {"name": "营销AI", "keywords": "Marketing AI, AI Marketing, Customer Analytics, Marketing Intelligence, AI Advertisement"},
        "11": {"name": "医疗AI", "keywords": "Medical AI, Healthcare AI, Clinical AI, Medical Diagnosis, AI in Medicine"},
        "12": {"name": "教育AI", "keywords": "Educational AI, AI in Education, Intelligent Tutoring, Learning Analytics"},
        "13": {"name": "工业AI", "keywords": "Industrial AI, Manufacturing AI, Industry 4.0, Smart Manufacturing, Industrial Intelligence"},
        "14": {"name": "农业AI", "keywords": "Agricultural AI, Smart Agriculture, AI Farming, Precision Agriculture"},
        "15": {"name": "能源AI", "keywords": "Energy AI, Smart Grid, Energy Management, AI in Power Systems"},
        "16": {"name": "自然语言处理", "keywords": "Natural Language Processing, NLP, Text Mining, Information Extraction, Text Generation"},
        "17": {"name": "知识图谱", "keywords": "Knowledge Graph, Knowledge Base, Ontology Learning, Semantic Network"},
        "18": {"name": "人机交互", "keywords": "Human-AI Interaction, AI Interface, Human-centered AI, Interactive AI"},
        "19": {"name": "AI系统集成", "keywords": "AI Integration, System Integration, Enterprise AI System, AI Platform"},
        "20": {"name": "生成式AI", "keywords": "Generative AI, GAN, Diffusion Model, Text-to-Image, Stable Diffusion"},
        "21": {"name": "元宇宙AI", "keywords": "Metaverse AI, Virtual World AI, Digital Twin, AI Simulation, Virtual Reality AI"},
        "22": {"name": "Web3与AI", "keywords": "Web3 AI, Blockchain AI, Decentralized AI, AI DAO, Smart Contract AI"},
        "23": {"name": "量子AI", "keywords": "Quantum AI, Quantum Machine Learning, Quantum Neural Network, Quantum Computing AI"},
        "24": {"name": "边缘AI", "keywords": "Edge AI, Edge Computing, Edge Intelligence, Distributed AI, Edge Learning"},
        "25": {"name": "物联网AI", "keywords": "IoT AI, Internet of Things AI, Smart IoT, Intelligent IoT, AIoT"},
        "26": {"name": "AI理论", "keywords": "AI Theory, Theoretical AI, Mathematical AI, Statistical Learning, Learning Theory"},
        "27": {"name": "神经科学与AI", "keywords": "Neuroscience AI, Brain-inspired AI, Neural Computing, Cognitive Computing"},
        "28": {"name": "概率图模型", "keywords": "Probabilistic Models, Bayesian Networks, Graphical Models, Probabilistic AI"},
        "29": {"name": "优化方法", "keywords": "AI Optimization, Neural Architecture Search, AutoML, Hyperparameter Optimization"},
        "30": {"name": "表示学习", "keywords": "Representation Learning, Feature Learning, Embedding Learning, Manifold Learning"},
        "31": {"name": "AI安全", "keywords": "AI Safety, Safe AI, Robust AI, AI Security, Trustworthy AI"},
        "32": {"name": "AI伦理", "keywords": "AI Ethics, Ethical AI, Responsible AI, AI Governance, AI Policy"},
        "33": {"name": "隐私保护", "keywords": "Privacy-preserving AI, Federated Learning, Secure AI, Confidential Computing"},
        "34": {"name": "可解释性", "keywords": "Explainable AI, XAI, Interpretable AI, AI Interpretation, Model Understanding"},
        "35": {"name": "公平性", "keywords": "AI Fairness, Bias in AI, Fair ML, Ethical ML, AI Accountability"},
        "36": {"name": "机器人AI", "keywords": "Robotics AI, Robot Learning, Intelligent Robotics, Robot Intelligence"},
        "37": {"name": "自动驾驶", "keywords": "Autonomous Driving, Self-driving Car, Autonomous Vehicle, Intelligent Vehicle"},
        "38": {"name": "智慧城市", "keywords": "Smart City AI, Urban Intelligence, City Intelligence, Urban Computing"},
        "39": {"name": "环境AI", "keywords": "Environmental AI, Climate AI, Sustainable AI, Green AI, Eco-friendly AI"},
        "40": {"name": "创意AI", "keywords": "Creative AI, AI Art, AI Music, AI Design, Computational Creativity"},
        "41": {"name": "AI编程助手", "keywords": "AI Code Assistant, Code Generation, Programming Assistant, Code Completion, Code Synthesis"},
        "42": {"name": "智能IDE", "keywords": "Intelligent IDE, AI IDE, Smart Code Editor, Intelligent Programming Environment"},
        "43": {"name": "代码理解", "keywords": "Code Understanding, Program Comprehension, Code Intelligence, Source Code Analysis"},
        "44": {"name": "程序修复", "keywords": "Program Repair, Automated Bug Fixing, Code Debugging, Automated Program Repair"},
        "45": {"name": "程序员增强", "keywords": "Developer Productivity, Programmer Assistance, Software Development AI, Developer Tools"},
        "46": {"name": "程序员技能演变", "keywords": "Programming Skills Evolution, Developer Skills, AI Impact on Programming, Future of Programming"},
        "47": {"name": "工作效率研究", "keywords": "Developer Productivity, Programming Efficiency, Coding Speed, Development Performance"},
        "48": {"name": "编程学习变革", "keywords": "Programming Education, Learning to Code with AI, AI-assisted Learning, Programming Teaching"},
        "49": {"name": "人机协作编程", "keywords": "Human-AI Programming, Collaborative Coding, AI-Human Collaboration, Pair Programming with AI"},
        "50": {"name": "AI对程序员职业影响", "keywords": "AI Impact on Programming Jobs, Software Engineer Future, Programming Career AI Impact, Developer Job Transformation, AI Replace Programmer, Coding Career Evolution, Programming Profession AI, Developer Employment AI, Software Engineering Future, Programming Job Market AI"},
    }


def _ss_get_preset_keywords() -> dict:
    """Semantic Scholar 预设关键词（50个，与 arXiv 版本略有差异）"""
    return {
        "1": {"name": "通用AI", "keywords": "Artificial Intelligence, AI, Machine Learning, Deep Learning, Neural Network"},
        "2": {"name": "大语言模型", "keywords": "Large Language Model, LLM, GPT, ChatGPT, Transformer, BERT, Language Model"},
        "3": {"name": "计算机视觉", "keywords": "Computer Vision, CV, Image Processing, Object Detection, CNN, Vision Transformer"},
        "4": {"name": "强化学习", "keywords": "Reinforcement Learning, RL, Deep RL, Policy Learning, Q-Learning, DQN"},
        "5": {"name": "自然语言处理", "keywords": "Natural Language Processing, NLP, Text Mining, Information Extraction, Text Generation"},
        "6": {"name": "商业AI", "keywords": "Business AI, Enterprise AI, Commercial AI, AI in Business, Business Intelligence"},
        "7": {"name": "信息系统", "keywords": "Information Systems, AI Information System, Knowledge Management, Information Processing"},
        "8": {"name": "金融AI", "keywords": "Financial AI, AI in Finance, Algorithmic Trading, Financial Technology, FinTech AI"},
        "9": {"name": "法律AI", "keywords": "Legal AI, AI in Law, Legal Intelligence, Legal Tech, AI Legal Assistant"},
        "10": {"name": "营销AI", "keywords": "Marketing AI, AI Marketing, Customer Analytics, Marketing Intelligence, AI Advertisement"},
        "11": {"name": "元宇宙AI", "keywords": "Metaverse AI, Virtual World AI, Digital Twin, AI Simulation, Virtual Reality AI"},
        "12": {"name": "Web3与AI", "keywords": "Web3 AI, Blockchain AI, Decentralized AI, AI DAO, Smart Contract AI"},
        "13": {"name": "量子AI", "keywords": "Quantum AI, Quantum Machine Learning, Quantum Neural Network, Quantum Computing AI"},
        "14": {"name": "边缘AI", "keywords": "Edge AI, Edge Computing, Edge Intelligence, Distributed AI, Edge Learning"},
        "15": {"name": "物联网AI", "keywords": "IoT AI, Internet of Things AI, Smart IoT, Intelligent IoT, AIoT"},
        "16": {"name": "AI理论", "keywords": "AI Theory, Theoretical AI, Mathematical AI, Statistical Learning, Learning Theory"},
        "17": {"name": "神经科学与AI", "keywords": "Neuroscience AI, Brain-inspired AI, Neural Computing, Cognitive Computing"},
        "18": {"name": "概率图模型", "keywords": "Probabilistic Models, Bayesian Networks, Graphical Models, Probabilistic AI"},
        "19": {"name": "优化方法", "keywords": "AI Optimization, Neural Architecture Search, AutoML, Hyperparameter Optimization"},
        "20": {"name": "表示学习", "keywords": "Representation Learning, Feature Learning, Embedding Learning, Manifold Learning"},
        "21": {"name": "AI安全", "keywords": "AI Safety, Safe AI, Robust AI, AI Security, Trustworthy AI"},
        "22": {"name": "AI伦理", "keywords": "AI Ethics, Ethical AI, Responsible AI, AI Governance, AI Policy"},
        "23": {"name": "隐私保护", "keywords": "Privacy-preserving AI, Federated Learning, Secure AI, Confidential Computing"},
        "24": {"name": "可解释性", "keywords": "Explainable AI, XAI, Interpretable AI, AI Interpretation, Model Understanding"},
        "25": {"name": "公平性", "keywords": "AI Fairness, Bias in AI, Fair ML, Ethical ML, AI Accountability"},
        "26": {"name": "机器人AI", "keywords": "Robotics AI, Robot Learning, Intelligent Robotics, Robot Intelligence"},
        "27": {"name": "自动驾驶", "keywords": "Autonomous Driving, Self-driving Car, Autonomous Vehicle, Intelligent Vehicle"},
        "28": {"name": "智慧城市", "keywords": "Smart City AI, Urban Intelligence, City Intelligence, Urban Computing"},
        "29": {"name": "环境AI", "keywords": "Environmental AI, Climate AI, Sustainable AI, Green AI, Eco-friendly AI"},
        "30": {"name": "创意AI", "keywords": "Creative AI, AI Art, AI Music, AI Design, Computational Creativity"},
        "31": {"name": "Agent AI", "keywords": "AI Agent, Autonomous Agent, Multi-agent System, Agent Learning, Intelligent Agent"},
        "32": {"name": "医疗AI", "keywords": "Medical AI, Healthcare AI, Clinical AI, Medical Diagnosis, AI in Medicine"},
        "33": {"name": "教育AI", "keywords": "Educational AI, AI in Education, Intelligent Tutoring, Learning Analytics"},
        "34": {"name": "推荐系统", "keywords": "Recommender System, Recommendation AI, Personalization, Collaborative Filtering"},
        "35": {"name": "知识图谱", "keywords": "Knowledge Graph, Knowledge Base, Ontology Learning, Semantic Network"},
        "36": {"name": "企业AI", "keywords": "Enterprise AI, Business Intelligence, Corporate AI, AI Solution, AI Strategy"},
        "37": {"name": "AI系统", "keywords": "AI System, Machine Learning System, AI Infrastructure, AI Platform"},
        "38": {"name": "AI工具", "keywords": "AI Tools, AI Development, AI Framework, AI Library, AI SDK"},
        "39": {"name": "AI服务", "keywords": "AI Service, AI as a Service, Cloud AI, AI Platform as a Service"},
        "40": {"name": "AI集成", "keywords": "AI Integration, AI Deployment, AI Implementation, Enterprise AI Integration"},
        "41": {"name": "AI编程助手", "keywords": "AI Code Assistant, Code Generation, Programming Assistant, Code Completion, Code Synthesis"},
        "42": {"name": "智能IDE", "keywords": "Intelligent IDE, AI IDE, Smart Code Editor, Intelligent Programming Environment"},
        "43": {"name": "代码理解", "keywords": "Code Understanding, Program Comprehension, Code Intelligence, Source Code Analysis"},
        "44": {"name": "程序修复", "keywords": "Program Repair, Automated Bug Fixing, Code Debugging, Automated Program Repair"},
        "45": {"name": "程序员增强", "keywords": "Developer Productivity, Programmer Assistance, Software Development AI, Developer Tools"},
        "46": {"name": "程序员技能演变", "keywords": "Programming Skills Evolution, Developer Skills, AI Impact on Programming, Future of Programming"},
        "47": {"name": "工作效率研究", "keywords": "Developer Productivity, Programming Efficiency, Coding Speed, Development Performance"},
        "48": {"name": "编程学习变革", "keywords": "Programming Education, Learning to Code with AI, AI-assisted Learning, Programming Teaching"},
        "49": {"name": "人机协作编程", "keywords": "Human-AI Programming, Collaborative Coding, AI-Human Collaboration, Pair Programming with AI"},
        "50": {"name": "AI对程序员职业影响", "keywords": "AI Impact on Programming Jobs, Software Engineer Future, Programming Career AI Impact, Developer Job Transformation, AI Replace Programmer, Coding Career Evolution, Programming Profession AI, Developer Employment AI, Software Engineering Future, Programming Job Market AI"},
    }


# ============================================================
# arXiv CLI 交互函数
# ============================================================

def _arxiv_get_keywords_input() -> Optional[str]:
    """arXiv 获取关键词输入"""
    presets = _arxiv_get_preset_keywords()

    print("\n=== 选择搜索关键词 ===")
    print("预设关键词组合:")
    for key, value in presets.items():
        print(f"{key}. {value['name']}: {value['keywords']}")

    print("\n选项:")
    print("- 输入数字(1-50)选择预设关键词组合")
    print("- 输入'c'自定义关键词")
    print("- 输入'null'搜索所有论文")
    print("- 直接回车使用默认值")

    choice = _get_user_input("请选择", "1")

    if choice.lower() == "null":
        return None
    elif choice.lower() == "c":
        print("\n=== 搜索语法说明 ===")
        print("1. 基本运算符:")
        print("   - AND: 同时包含两个关键词")
        print("   - OR:  包含任意一个关键词")
        print("   - NOT: 不包含某个关键词")
        print("\n2. 使用示例:")
        print('   - 简单搜索: "machine learning"')
        print('   - AND搜索: "hidden markov" AND "reinforcement learning"')
        print('   - OR搜索:  "multi arms bandit" OR "thompson sampling"')
        print('   - NOT搜索: "machine learning" NOT "deep learning"')
        print('   - 组合搜索: ("hidden markov" OR "markov chain") AND "reinforcement learning"')
        print("\n3. 注意事项:")
        print("   - 包含空格的短语用引号括起来")
        print("   - 可以使用括号组合多个条件")
        print("   - AND、OR、NOT 需要大写")
        print("   - 不加运算符时默认用 OR 连接")

        custom_keywords = _get_user_input("\n请输入自定义关键词（按照上述语法）")
        return custom_keywords if custom_keywords else None
    else:
        try:
            return presets[choice]["keywords"]
        except KeyError:
            print("无效选择，使用默认值")
            return presets["1"]["keywords"]


def _arxiv_get_sort_order() -> SortOrder:
    """arXiv 获取排序方式"""
    print("\n=== 选择排序方式 ===")
    print("基础排序:")
    print("1.  相关度排序（默认）")
    print("2.  最新提交优先")
    print("3.  最近更新优先")
    print("4.  总引用次数")
    print("\n高级排序:")
    print("5.  年均引用次数（影响力）")
    print("6.  最近引用热度")
    print("7.  标题字母顺序")
    print("8.  第一作者字母顺序")
    print("9.  跨领域引用数")
    print("10. 从旧到新排序")

    print("\n排序说明:")
    print("- 相关度排序：根据搜索关键词的匹配程度")
    print("- 年均引用：总引用数除以论文发表年限")
    print("- 最近引用热度：近期引用次数权重更高")
    print("- 跨领域引用：来自不同领域的引用数量")

    choice = _get_user_input("请输入选项编号", "1")
    sort_mapping = {
        "1": SortOrder.RELEVANCE, "2": SortOrder.SUBMITTED_DATE,
        "3": SortOrder.LAST_UPDATED, "4": SortOrder.CITATIONS,
        "5": SortOrder.CITATIONS_PER_YEAR, "6": SortOrder.RECENT_CITATIONS,
        "7": SortOrder.TITLE, "8": SortOrder.AUTHOR,
        "9": SortOrder.CROSS_LISTED, "10": SortOrder.ASCENDING_DATE,
    }
    return sort_mapping.get(choice, SortOrder.RELEVANCE)


def _arxiv_interactive_search():
    """arXiv 交互式搜索"""
    print("\n=== arXiv论文下载工具 ===")
    print("(提示：直接按回车使用默认值或跳过，输入'null'表示不限制)")

    keywords = _arxiv_get_keywords_input()
    title = _get_user_input("请输入论文标题关键词（可选）")
    authors = _get_multiple_input("请输入作者姓名，多个作者用逗号分隔（可选）")
    abstract_keywords = _get_user_input("请输入摘要必须包含的关键词，用空格分隔（可选）")
    include_keywords = _get_multiple_input("请输入论文必须包含的关键词，多个关键词用逗号分隔（可选）")
    exclude_keywords = _get_multiple_input("请输入要排除的关键词，多个关键词用逗号分隔（可选）")

    min_citations = None
    max_citations = None
    if _get_user_input("是否按引用数过滤？(y/n)", "n").lower() == "y":
        min_citations_input = _get_user_input("请输入最小引用数（可选）")
        max_citations_input = _get_user_input("请输入最大引用数（可选）")
        if min_citations_input.isdigit():
            min_citations = int(min_citations_input)
        if max_citations_input.isdigit():
            max_citations = int(max_citations_input)

    year_from = _get_year_input("请输入起始年份（可选）")
    year_to = _get_year_input("请输入结束年份（可选）")

    # arXiv 分类代码参考
    print("\n=== arXiv分类代码 ===")
    print("\n计算机科学类:")
    print("cs.AI  - 人工智能"); print("cs.LG  - 机器学习"); print("cs.CL  - 计算语言学")
    print("cs.CV  - 计算机视觉"); print("cs.NE  - 神经与进化计算"); print("cs.RO  - 机器人")
    print("cs.IR  - 信息检索"); print("cs.DL  - 数字图书馆"); print("cs.HC  - 人机交互")
    print("cs.DB  - 数据库"); print("cs.DC  - 分布式计算"); print("cs.DS  - 数据结构与算法")
    print("cs.CR  - 密码学与安全"); print("cs.GT  - 博弈论"); print("cs.SE  - 软件工程")
    print("cs.PL  - 编程语言"); print("cs.NI  - 网络与互联网架构")
    print("cs.SD  - 声音"); print("cs.MM  - 多媒体")
    print("\n数学类:")
    print("math.PR - 概率论"); print("math.ST - 统计理论"); print("math.OC - 优化与控制")
    print("math.NA - 数值分析"); print("math.LO - 逻辑学")
    print("\n统计学类:")
    print("stat.ML - 统计机器学习"); print("stat.TH - 统计理论"); print("stat.AP - 应用统计")
    print("stat.CO - 计算统计"); print("stat.ME - 方法论")
    print("\n定量生物学:")
    print("q-bio.QM - 定量方法"); print("q-bio.NC - 神经科学"); print("q-bio.GN - 基因组学")
    print("\n定量金融:")
    print("q-fin.ST - 统计金融"); print("q-fin.RM - 风险管理")
    print("q-fin.PM - 投资组合管理"); print("q-fin.TR - 交易与做市")
    print("\n物理学类:")
    print("physics.comp-ph - 计算物理"); print("physics.data-an - 数据分析")
    print("physics.soc-ph - 社会物理与复杂系统")
    print("\n跨学科类:")
    print("eess.SP - 信号处理"); print("eess.AS - 音频与语音处理")
    print("eess.IV - 图像与视频处理")
    print("\n提示：可以输入多个分类，用逗号分隔；直接回车表示搜索所有分类")

    categories = _get_multiple_input("请输入论文分类，多个分类用逗号分隔（可选）")

    sort_by = _arxiv_get_sort_order()
    max_results = int(_get_user_input("请输入最大下载数量", "20"))
    download_dir = _get_user_input("请输入下载目录名称", "arxiv_papers")

    criteria = SearchCriteria(
        keywords=keywords, title=title, authors=authors,
        abstract_keywords=abstract_keywords, year_from=year_from, year_to=year_to,
        categories=categories, min_citations=min_citations, max_citations=max_citations,
        exclude_keywords=exclude_keywords, include_keywords=include_keywords,
        sort_by=sort_by, max_results=max_results,
    )

    print("\n=== 搜索条件确认 ===")
    print(f"关键词: {keywords}")
    print(f"标题: {title if title else '无'}")
    print(f"作者: {', '.join(authors) if authors else '无'}")
    print(f"摘要关键词: {abstract_keywords if abstract_keywords else '无'}")
    print(f"必须包含关键词: {', '.join(include_keywords) if include_keywords else '无'}")
    print(f"排除关键词: {', '.join(exclude_keywords) if exclude_keywords else '无'}")
    print(f"引用数范围: {min_citations or '不限'} - {max_citations or '不限'}")
    print(f"年份范围: {year_from or '不限'} - {year_to or '不限'}")
    print(f"分类: {', '.join(categories) if categories else '所有'}")
    print(f"排序方式: {sort_by.value}")
    print(f"最大下载数量: {max_results}")
    print(f"下载目录: {download_dir}")

    if _get_user_input("\n确认开始下载？(y/n)", "y").lower() == "y":
        _arxiv_download_papers(criteria, download_dir=download_dir)
    else:
        print("已取消下载")


# ============================================================
# Semantic Scholar CLI 交互函数
# ============================================================

def _ss_get_keywords_input() -> Optional[str]:
    """Semantic Scholar 获取关键词输入"""
    presets = _ss_get_preset_keywords()

    print("\n=== 选择搜索关键词 ===")
    print("预设关键词组合:")
    for key, value in presets.items():
        print(f"{key}. {value['name']}: {value['keywords']}")

    print("\n选项:")
    print("- 输入数字(1-50)选择预设关键词组合")
    print("- 输入'c'自定义关键词(用逗号分隔)")
    print("- 输入'null'搜索所有论文")
    print("- 直接回车使用默认值")

    choice = _get_user_input("请选择", "1")

    if choice.lower() == "null":
        return None
    elif choice.lower() == "c":
        return _get_user_input(
            "请输入自定义关键词，多个关键词用逗号分隔",
            "Artificial Intelligence, AI, Machine Learning",
        )
    else:
        try:
            return presets[choice]["keywords"]
        except KeyError:
            print("无效选择，使用默认值")
            return presets["1"]["keywords"]


def _ss_get_sort_order() -> SortOrder:
    """Semantic Scholar 获取排序方式"""
    print("\n=== 选择排序方式 ===")
    print("基础排序:")
    print("1. 相关度排序（默认）")
    print("2. 引用次数")
    print("3. 发表时间")
    print("4. 最近更新")
    print("\n高级排序:")
    print("5. 年均引用次数")
    print("6. 最近引用热度")
    print("7. 标题字母顺序")
    print("8. 作者字母顺序")
    print("\n排序说明:")
    print("- 相关度排序：根据搜索关键词的匹配程度")
    print("- 年均引用：总引用数除以论文发表年限")
    print("- 最近引用热度：近期引用次数权重更高")

    choice = _get_user_input("请选择排序方式", "1")
    sort_mapping = {
        "1": SortOrder.RELEVANCE, "2": SortOrder.CITATIONS,
        "3": SortOrder.SUBMITTED_DATE, "4": SortOrder.LAST_UPDATED,
        "5": SortOrder.CITATIONS_PER_YEAR, "6": SortOrder.RECENT_CITATIONS,
        "7": SortOrder.TITLE, "8": SortOrder.AUTHOR,
    }
    return sort_mapping.get(choice, SortOrder.RELEVANCE)


def _ss_get_paper_categories() -> List[str]:
    """返回论文分类列表"""
    return [
        "Computer Science", "Mathematics", "Physics", "Engineering",
        "Biology", "Medicine", "Economics", "Business",
        "Psychology", "Social Sciences",
    ]


def _ss_interactive_search():
    """Semantic Scholar 交互式搜索"""
    print("\n=== Semantic Scholar论文下载工具 ===")
    print("(提示：直接按回车使用默认值或跳过，输入'null'表示不限制)")
    print("(关键词提示：使用 OR 连接多个关键词，如 'AI OR Artificial Intelligence')")

    keywords = _ss_get_keywords_input()
    title = _get_user_input("请输入论文标题关键词（可选）")
    authors = _get_multiple_input("请输入作者姓名，多个作者用逗号分隔（可选）")
    abstract_keywords = _get_user_input("请输入摘要关键词（可选）")

    print("\n可用的论文分类:")
    categories = _ss_get_paper_categories()
    for i, category in enumerate(categories, 1):
        print(f"{i}. {category}")
    _get_multiple_input("请输入分类编号，多个分类用逗号分隔（可选）")

    include_keywords = _get_multiple_input("请输入必须包含的关键词，用逗号分隔（可选）")
    exclude_keywords = _get_multiple_input("请输入要排除的关键词，用逗号分隔（可选）")

    year_from = _get_user_input("请输入起始年份（可选）")
    year_to = _get_user_input("请输入结束年份（可选）")
    min_citations = _get_user_input("请输入最小引用数（可选）")
    max_citations = _get_user_input("请输入最大引用数（可选）")
    max_results = int(_get_user_input("请输入最大下载数量", "20"))
    sort_by = _ss_get_sort_order()

    print("\n=== 搜索条件确认 ===")
    print(f"关键词: {keywords}")
    print(f"标题: {title if title else '无'}")
    print(f"作者: {', '.join(authors) if authors else '无'}")
    print(f"摘要关键词: {abstract_keywords if abstract_keywords else '无'}")
    print(f"必须包含关键词: {', '.join(include_keywords) if include_keywords else '无'}")
    print(f"排除关键词: {', '.join(exclude_keywords) if exclude_keywords else '无'}")
    print(f"引用数范围: {min_citations or '不限'} - {max_citations or '不限'}")
    print(f"年份范围: {year_from or '不限'} - {year_to or '不限'}")
    print(f"排序方式: {sort_by.value}")
    print(f"最大下载数量: {max_results}")

    if _get_user_input("\n确认开始搜索？(y/n)", "y").lower() != "y":
        print("已取消搜索")
        return

    base_dir = "semantic_scholar_papers"
    session_dir, readme_path = _ss_create_session_dir(base_dir, SearchCriteria(
        keywords=keywords, title=title, authors=authors,
        abstract_keywords=abstract_keywords,
        year_from=int(year_from) if year_from and year_from.isdigit() else None,
        year_to=int(year_to) if year_to and year_to.isdigit() else None,
        min_citations=int(min_citations) if min_citations and min_citations.isdigit() else None,
        max_citations=int(max_citations) if max_citations and max_citations.isdigit() else None,
        include_keywords=include_keywords, exclude_keywords=exclude_keywords,
        sort_by=sort_by, max_results=max_results,
    ))
    db_path = "papers_db.json"
    db = _load_paper_database(db_path)

    print("\n正在搜索论文...")
    criteria = SearchCriteria(
        keywords=keywords, title=title, authors=authors,
        abstract_keywords=abstract_keywords,
        year_from=int(year_from) if year_from and year_from.isdigit() else None,
        year_to=int(year_to) if year_to and year_to.isdigit() else None,
        min_citations=int(min_citations) if min_citations and min_citations.isdigit() else None,
        max_citations=int(max_citations) if max_citations and max_citations.isdigit() else None,
        include_keywords=include_keywords, exclude_keywords=exclude_keywords,
        sort_by=sort_by, max_results=max_results,
    )

    papers = _ss_search_papers(criteria)

    if not papers:
        print("没有找到符合条件的论文")
        return

    print(f"\n找到 {len(papers)} 篇符合条件的论文")

    if _get_user_input("\n确认开始下载？(y/n)", "y").lower() != "y":
        print("已取消下载")
        return

    print("\n开始下载论文...")
    success_count = 0
    skip_count = 0
    fail_count = 0

    for i, paper in enumerate(tqdm(papers), 1):
        if paper["source_id"] in db["papers"]:
            print(f"\n论文已存在数据库中，跳过: {paper['title']}")
            _ss_update_download_info(readme_path, paper, i, "已存在")
            skip_count += 1
            continue

        title_str = paper["title"]
        safe_title = "".join(c for c in title_str if c.isalnum() or c in (" ", "-", "_")).rstrip()
        filename = f"{i:02d}-{safe_title[:100]}.pdf"
        filepath = os.path.join(session_dir, filename)

        if _ss_download_paper_file(paper["pdf_url"], filepath):
            _ss_update_download_info(readme_path, paper, i, "成功")
            success_count += 1

            db["papers"][paper["source_id"]] = {
                "title": paper["title"],
                "authors": paper["authors"],
                "year": paper["year"],
                "citations": paper["citations"],
                "abstract": paper.get("abstract"),
                "venue": paper.get("venue"),
                "filename": filename,
                "downloaded_date": datetime.now().strftime("%Y-%m-%d"),
                "source": "semantic_scholar",
            }
            _save_paper_database(db_path, db)
            print(f"\n成功下载: {title_str}")
        else:
            _ss_update_download_info(readme_path, paper, i, "失败")
            fail_count += 1
            print(f"\n下载失败: {title_str}")

    with open(readme_path, "a", encoding="utf-8") as f:
        f.write("\n## 下载统计\n\n")
        f.write(f"- 总论文数: {len(papers)}\n")
        f.write(f"- 成功下载: {success_count}\n")
        f.write(f"- 已存在跳过: {skip_count}\n")
        f.write(f"- 下载失败: {fail_count}\n")


# ============================================================
# 公开 API 函数（供 agent 调用）
# ============================================================

def _build_result(
    source: str, total_found: int = 0, downloaded: int = 0,
    skipped: int = 0, failed: int = 0, session_dir: str = "",
    papers: Optional[List[dict]] = None, error: Optional[str] = None,
    success: bool = True,
) -> Dict[str, Any]:
    return {
        "success": success,
        "source": source,
        "total_found": total_found,
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "session_dir": session_dir,
        "papers": papers or [],
        "error": error,
    }


def arxiv_downloader(
    criteria: SearchCriteria,
    download_dir: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    从 arXiv 下载论文（程序化调用接口）

    参数:
        criteria: SearchCriteria 搜索条件
        download_dir: 下载目录（None 则使用 config.yaml 配置）
        db_path: 数据库路径（None 则使用 config.yaml 配置）

    返回:
        Dict 包含下载结果统计
    """
    resolved_dir = _resolve_download_dir("arxiv", download_dir)
    resolved_db = _resolve_db_path(db_path)

    try:
        _arxiv_download_papers(criteria, download_dir=resolved_dir, db_path=resolved_db)
    except Exception as e:
        return _build_result("arxiv", success=False, error=str(e))

    # 扫描 session 目录和数据库，构建返回结果
    db = _load_paper_database(resolved_db)
    papers_list = []

    # 找到最新的 session 目录
    if os.path.exists(resolved_dir):
        subdirs = sorted(
            [d for d in os.listdir(resolved_dir)
             if os.path.isdir(os.path.join(resolved_dir, d))],
            reverse=True,
        )
        if subdirs:
            session_dir = os.path.join(resolved_dir, subdirs[0])
            # 统计下载的 PDF
            for f in sorted(os.listdir(session_dir)):
                if f.endswith(".pdf"):
                    fpath = os.path.join(session_dir, f)
                    # 从 DB 中查找对应论文
                    for pid, pdata in db["papers"].items():
                        if pdata.get("filename") == f:
                            papers_list.append({
                                "title": pdata.get("title", ""),
                                "authors": pdata.get("authors", []),
                                "year": int(pdata.get("published_date", "0")[:4]) if pdata.get("published_date") else None,
                                "citations": pdata.get("citation_count", 0),
                                "filename": f,
                                "status": "downloaded",
                            })
                            break
                    else:
                        papers_list.append({
                            "title": f.replace(".pdf", ""),
                            "authors": [],
                            "year": None,
                            "citations": 0,
                            "filename": f,
                            "status": "downloaded",
                        })
            return _build_result(
                "arxiv",
                total_found=len(papers_list),
                downloaded=len([p for p in papers_list if p["status"] == "downloaded"]),
                session_dir=session_dir,
                papers=papers_list,
            )

    return _build_result("arxiv", total_found=0, papers=[])


def open_papers_downloader(
    criteria: SearchCriteria,
    download_dir: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    从 Semantic Scholar 下载论文（程序化调用接口）

    参数:
        criteria: SearchCriteria 搜索条件
        download_dir: 下载目录（None 则使用 config.yaml 配置）
        db_path: 数据库路径（None 则使用 config.yaml 配置）

    返回:
        Dict 包含下载结果统计
    """
    resolved_dir = _resolve_download_dir("semantic_scholar", download_dir)
    resolved_db = _resolve_db_path(db_path)

    result = _build_result("semantic_scholar")

    # 搜索
    try:
        papers = _ss_search_papers(criteria)
    except Exception as e:
        result["error"] = f"搜索失败: {str(e)}"
        return result

    result["total_found"] = len(papers)
    if not papers:
        result["success"] = True
        return result

    # 创建会话目录
    try:
        session_dir, readme_path = _ss_create_session_dir(resolved_dir, criteria)
        result["session_dir"] = session_dir
    except Exception as e:
        result["error"] = f"无法创建下载目录: {str(e)}"
        return result

    # 加载数据库并下载
    db = _load_paper_database(resolved_db)

    for i, paper in enumerate(papers, 1):
        paper_entry = {
            "title": paper["title"],
            "authors": paper["authors"],
            "year": paper.get("year"),
            "citations": paper.get("citations", 0),
        }

        if paper["source_id"] in db["papers"]:
            _ss_update_download_info(readme_path, paper, i, "已存在")
            paper_entry["status"] = "skipped"
            paper_entry["filename"] = db["papers"][paper["source_id"]].get("filename", "")
            result["skipped"] += 1
            result["papers"].append(paper_entry)
            continue

        safe_title = "".join(
            c for c in paper["title"] if c.isalnum() or c in (" ", "-", "_")
        ).rstrip()
        filename = f"{i:02d}-{safe_title[:100]}.pdf"
        filepath = os.path.join(session_dir, filename)

        if _ss_download_paper_file(paper.get("pdf_url", ""), filepath):
            _ss_update_download_info(readme_path, paper, i, "成功")
            result["downloaded"] += 1
            paper_entry["status"] = "downloaded"
            paper_entry["filename"] = filename

            db["papers"][paper["source_id"]] = {
                "title": paper["title"],
                "authors": paper["authors"],
                "year": paper["year"],
                "citations": paper["citations"],
                "abstract": paper.get("abstract"),
                "venue": paper.get("venue"),
                "filename": filename,
                "downloaded_date": datetime.now().strftime("%Y-%m-%d"),
                "source": "semantic_scholar",
            }
            _save_paper_database(resolved_db, db)
        else:
            _ss_update_download_info(readme_path, paper, i, "失败")
            paper_entry["status"] = "failed"
            result["failed"] += 1

        result["papers"].append(paper_entry)

    result["success"] = True
    return result


def paper_downloader(
    source: str,
    *,
    keywords: Optional[str] = None,
    title: Optional[str] = None,
    authors: Optional[List[str]] = None,
    abstract_keywords: Optional[str] = None,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    categories: Optional[List[str]] = None,
    min_citations: Optional[int] = None,
    max_citations: Optional[int] = None,
    exclude_keywords: Optional[List[str]] = None,
    include_keywords: Optional[List[str]] = None,
    sort_by: str = "relevance",
    max_results: int = 20,
    download_dir: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Agent 调用的论文下载统一入口

    参数:
        source: "arxiv" 或 "semantic_scholar"
        keywords: 搜索关键词（逗号分隔 → OR 连接）
        title: 标题关键词
        authors: 作者列表
        abstract_keywords: 摘要关键词
        year_from: 起始年份
        year_to: 结束年份
        categories: arXiv 分类列表（仅 arxiv 支持）
        min_citations: 最小引用数
        max_citations: 最大引用数
        exclude_keywords: 排除的关键词列表
        include_keywords: 必须包含的关键词列表
        sort_by: 排序方式 (relevance/submitted_date/last_updated/citations/citations_per_year/recent_citations/title/author/cross_listed/ascending_date)
        max_results: 最大下载数量
        download_dir: 下载目录（None 使用 config.yaml）
        db_path: 数据库路径（None 使用 config.yaml）

    返回:
        Dict 包含 success, total_found, downloaded, skipped, failed, session_dir, papers, error
    """
    # 校验 source
    source_lower = source.strip().lower()
    if source_lower not in ("arxiv", "semantic_scholar"):
        return _build_result(
            source, success=False,
            error=f"无效的 source: '{source}'。必须是 'arxiv' 或 'semantic_scholar'",
        )

    # 校验 sort_by
    try:
        sort_order = SortOrder(sort_by)
    except ValueError:
        valid_values = [e.value for e in SortOrder]
        return _build_result(
            source_lower, success=False,
            error=f"无效的 sort_by: '{sort_by}'。有效值: {valid_values}",
        )

    # 构建 SearchCriteria
    criteria = SearchCriteria(
        keywords=keywords,
        title=title,
        authors=authors,
        abstract_keywords=abstract_keywords,
        year_from=year_from,
        year_to=year_to,
        categories=categories,
        min_citations=min_citations,
        max_citations=max_citations,
        exclude_keywords=exclude_keywords,
        include_keywords=include_keywords,
        sort_by=sort_order,
        max_results=max_results,
    )

    # 分发
    if source_lower == "arxiv":
        return arxiv_downloader(criteria, download_dir=download_dir, db_path=db_path)
    else:
        return open_papers_downloader(criteria, download_dir=download_dir, db_path=db_path)


# ============================================================
# __main__ 交互入口
# ============================================================

if __name__ == "__main__":
    print("=== PaperGuru 论文下载工具 ===")
    print("选择搜索来源:")
    print("1. arXiv")
    print("2. Semantic Scholar")
    choice = input("请选择 (1/2) [默认: 1]: ").strip() or "1"

    try:
        if choice == "1":
            _arxiv_interactive_search()
        elif choice == "2":
            _ss_interactive_search()
        else:
            print("无效选择，使用 arXiv")
            _arxiv_interactive_search()
    except KeyboardInterrupt:
        print("\n\n程序已被用户中断")
    except Exception as e:
        print(f"\n程序出错: {str(e)}")
