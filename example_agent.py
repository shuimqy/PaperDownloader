"""
PaperDownloader Agent 示例

使用 LangChain Agent 调用 paper_downloader 工具。
Agent 根据用户指令自动选择 arXiv 或 Semantic Scholar，提取搜索条件并下载论文。
"""

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from paperDownloader import paper_downloader


# ============================================================
# Tool: 直接包装 paper_downloader
# ============================================================

download_tool = StructuredTool.from_function(
    func=paper_downloader,
    name="download_papers",
    description=(
        "从 arXiv 或 Semantic Scholar 搜索并下载学术论文。"
        "参数 source='arxiv' 适合预印本/CS/物理/数学；"
        "source='semantic_scholar' 适合有开放获取 PDF 的已发表论文。"
        "keywords 用逗号分隔多个关键词。"
        "用户未指定数量时 max_results 设 5。"
    ),
)

tools = [download_tool]


# ============================================================
# System Prompt
# ============================================================

SYSTEM_PROMPT = """你是一个学术论文下载助手。

工作流程:
1. 根据用户需求判断来源: arxiv（预印本、最新研究）或 semantic_scholar（正式发表、有PDF）
2. 从用户指令中提取搜索条件（关键词、年份、引用数等）
3. 调用 download_papers 工具
4. 汇报结果：下载数量、保存目录、论文标题和引用数

注意:
- 用户未指定数量时默认下载 5 篇
- 中文关键词应翻译为英文以获得更好搜索结果
"""


# ============================================================
# Agent
# ============================================================

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key="",
    base_url="https://api.deepseek.com",
)

agent = create_agent(
    llm,
    system_prompt=SYSTEM_PROMPT,
    tools=tools,
)


# ============================================================
# 入口函数
# ============================================================


def download_papers_by_query(query: str) -> str:
    """根据自然语言查询下载论文，返回 agent 回复内容。"""
    result = agent.invoke({"messages": [HumanMessage(content=query)]})
    return result["messages"][-1].content


# ============================================================
# 示例
# ============================================================

if __name__ == "__main__":
    query = "帮我下载3篇关于 large language model 的论文"
    print(f"用户: {query}\n")
    response = download_papers_by_query(query)
    print(f"Agent:\n{response}")
