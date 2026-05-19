# PaperDownloader

> 本项目基于 [PaperGuru](https://github.com/DrUsagi/PaperGuru) 重构而来。
> 感谢原作者的出色工作！PaperGuru 提供了完整的 arXiv / Semantic Scholar 搜索与下载核心逻辑，
> 本项目在此基础上将其封装为 Agent 可调用的工具函数。

学术论文批量下载工具，支持 **arXiv** 和 **Semantic Scholar** 两个来源，可作为独立 CLI 使用，也可作为 LangChain Agent 工具由 AI 自动调用。

## 功能

- **双源搜索**：arXiv（预印本，更新最快）和 Semantic Scholar（已发表论文，开放获取 PDF）
- **50 个预设关键词**：覆盖 AI 各大子领域（LLM、CV、RL、NLP、AI 安全、自动驾驶等）
- **高级过滤**：年份范围、引用数、标题/摘要关键词、分类代码、排除/包含关键词
- **10 种排序方式**：相关度、引用数、年均引用、提交日期、标题、作者等
- **自动去重**：本地数据库记录已下载论文，避免重复
- **Agent 友好**：提供 `paper_downloader()` 函数，AI Agent 可直接传参调用

## 项目结构

```
PaperDownloader/
    config.yaml           # 配置文件（保存路径等）
    paperDownloader.py    # 主模块（CLI + API）
    example_agent.py      # LangChain Agent 示例
    pyproject.toml        # 项目依赖
```

## 快速开始

### 1. 安装

```bash
# 使用 uv（推荐）
uv sync

# 或使用 pip
pip install arxiv tqdm pyyaml requests
```

### 2. 交互式命令行

```bash
python paperDownloader.py
```

选择来源（arXiv / Semantic Scholar），然后按提示输入搜索条件即可。

### 3. 编程调用

```python
from paperDownloader import paper_downloader, SearchCriteria

# --- 方式一：最简单的 agent 接口 ---
result = paper_downloader(
    "arxiv",
    keywords="deep learning, transformer",
    year_from=2023,
    max_results=5,
    sort_by="citations",
)
print(result["downloaded"])   # 成功下载数量
print(result["session_dir"])  # PDF 保存路径
for p in result["papers"]:
    print(p["title"], p["citations"])

# --- 方式二：使用 SearchCriteria 对象 ---
from paperDownloader import arxiv_downloader, open_papers_downloader

criteria = SearchCriteria(
    keywords="large language model",
    year_from=2024,
    min_citations=10,
    max_results=10,
)

result = arxiv_downloader(criteria)
# 或
result = open_papers_downloader(criteria)
```

### 返回值结构

```python
{
    "success": True,
    "source": "arxiv",
    "total_found": 5,
    "downloaded": 4,
    "skipped": 1,
    "failed": 0,
    "session_dir": "papers/arxiv_papers/...",
    "papers": [
        {
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani", ...],
            "year": 2017,
            "citations": 123456,
            "filename": "Vaswani-Attention Is All You Need.pdf",
            "status": "downloaded"   # downloaded | skipped | failed
        }
    ],
    "error": None   # 失败时包含错误信息
}
```

## 配置

编辑 `config.yaml`：

```yaml
download_dir: "papers"           # 论文保存根目录
db_path: "papers_db.json"        # 去重数据库
arxiv:
  download_subdir: "arxiv_papers"
semantic_scholar:
  download_subdir: "semantic_scholar_papers"
```

配置缺失时会自动使用以上默认值，无需必须存在。

## paper_downloader 参数说明

| 参数 | 类型 | 说明 |
|------|------|------|
| `source` | `str` | **必填**。`"arxiv"` 或 `"semantic_scholar"` |
| `keywords` | `str` | 搜索关键词，逗号分隔（如 `"deep learning, transformer"`） |
| `title` | `str` | 标题关键词 |
| `authors` | `list` | 作者列表 |
| `year_from` | `int` | 起始年份 |
| `year_to` | `int` | 结束年份 |
| `categories` | `list` | arXiv 分类代码（仅 arxiv 支持） |
| `min_citations` | `int` | 最小引用数 |
| `max_citations` | `int` | 最大引用数 |
| `include_keywords` | `list` | 标题/摘要中必须包含的关键词 |
| `exclude_keywords` | `list` | 标题/摘要中排除的关键词 |
| `sort_by` | `str` | 排序方式：`relevance`、`citations`、`citations_per_year`、`submitted_date`、`last_updated`、`title`、`author` |
| `max_results` | `int` | 最大下载数量，默认 20 |

## Agent 集成

使用 LangChain Agent 自动调用下载工具：

```python
from langchain.agents import create_agent
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from paperDownloader import paper_downloader

download_tool = StructuredTool.from_function(
    func=paper_downloader,
    name="download_papers",
    description="从 arXiv 或 Semantic Scholar 搜索并下载学术论文",
)

agent = create_agent(
    ChatOpenAI(model="deepseek-chat", base_url="https://api.deepseek.com"),
    tools=[download_tool],
)
```

注意：使用 DeepSeek 时请用 `deepseek-chat`（V3），不要用 `deepseek-v4-pro`。V4 Pro 的 thinking mode 与 LangChain 消息序列化存在兼容性问题。

完整示例见 `example_agent.py`。

## arXiv 分类代码参考

| 代码 | 领域 | | 代码 | 领域 |
|------|------|-|------|------|
| `cs.AI` | 人工智能 | | `cs.LG` | 机器学习 |
| `cs.CL` | 计算语言学 | | `cs.CV` | 计算机视觉 |
| `cs.RO` | 机器人 | | `cs.NE` | 神经与进化计算 |
| `cs.IR` | 信息检索 | | `cs.HC` | 人机交互 |
| `cs.SE` | 软件工程 | | `cs.CR` | 密码学与安全 |
| `stat.ML` | 统计机器学习 | | `math.OC` | 优化与控制 |

## License

GPL-3.0
