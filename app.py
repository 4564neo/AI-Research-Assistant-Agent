import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel

# ── 框架设置 ──
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_LENGTH = 2000
MAX_REFLECT_ROUNDS = 1

# ── LLM 配置 ──
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://opencode.ai/zen/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-v4-flash-free")


def get_llm():
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENCODE_API_KEY")
    if not key:
        raise RuntimeError("请设置 LLM_API_KEY 或 OPENCODE_API_KEY 环境变量")
    return OpenAI(api_key=key, base_url=LLM_BASE_URL, timeout=120)


class Input(BaseModel):
    text: str


# ── 工具函数 ──

def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _parse_json(text: str) -> dict | list:
    text = re.sub(r"^```json\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# ═══════════════════════════════════════════════
# Stage 1: 接收与预处理
# ═══════════════════════════════════════════════

def stage1_clean(text: str) -> str:
    if not text or not text.strip():
        raise ValueError("输入不能为空，请重新输入")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"输入超过{MAX_LENGTH}字上限，请精简后重试")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^\w\s\u4e00-\u9fff\u3000-\u303f\uff00-\uffef.,!?;:()\-]", "", text)
    return text


# ═══════════════════════════════════════════════
# Stage 2: 任务分解
# ═══════════════════════════════════════════════

DECOMPOSE_PROMPT = """当前时间：{now}

你是一个研究助手。请将以下研究问题拆解为 3-6 个可独立搜索的子问题。
每个子问题应该：
- 覆盖问题的不同方面
- 可以通过网络搜索获取答案
- 互不重叠

输出格式为 JSON 列表，每个元素包含：
- id: 子问题编号
- question: 子问题描述
- rationale: 为什么需要研究这个子问题

注意：当前时间是 {now}，涉及年份/月份等时间信息时，必须基于当前时间生成。

只输出 JSON，不要额外文字。"""


def stage2_decompose(text: str) -> list:
    client = get_llm()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": DECOMPOSE_PROMPT.format(now=_now_str())},
            {"role": "user", "content": text},
        ],
        temperature=0.3,
    )
    return _parse_json(resp.choices[0].message.content)


# ═══════════════════════════════════════════════
# Stage 3: 搜索计划生成
# ═══════════════════════════════════════════════

SEARCH_PLAN_PROMPT = """当前时间：{now}

你是一个研究助手。请为以下子问题生成搜索计划。
子问题：{question}
研究目的：{rationale}

搜索计划应包含：
- keyword_groups: 2-3 组不同角度的搜索关键词（每组一个字符串）
- sources: 期望的信息来源类型列表（如：通用网页、技术博客、官方文档、社区讨论）
- strategy: 搜索策略说明

输出格式为 JSON，包含 keyword_groups、sources、strategy 三个字段。

注意：当前时间是 {now}，涉及年份/月份等时间信息时，必须基于当前时间生成。

只输出 JSON，不要额外文字。"""


def stage3_plan(subproblems: list) -> list:
    client = get_llm()
    results = [None] * len(subproblems)

    def plan_one(i: int, sp: dict) -> tuple[int, dict]:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SEARCH_PLAN_PROMPT.format(
                    now=_now_str(),
                    question=sp["question"],
                    rationale=sp["rationale"],
                )},
            ],
            temperature=0.3,
        )
        plan = _parse_json(resp.choices[0].message.content)
        return i, {**sp, "search_plan": plan}

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(plan_one, i, sp) for i, sp in enumerate(subproblems)]
        for f in as_completed(futures):
            i, result = f.result()
            results[i] = result
    return results


# ═══════════════════════════════════════════════
# Stage 4: 信息采集 (确定性执行)
# ═══════════════════════════════════════════════
# 不再使用 LLM 驱动的 ReAct 循环，改为：
#   1. 并发预采所有子问题的首批关键词
#   2. 对每个子问题，依次执行剩余 keyword_groups
#   3. 零 LLM 调用，纯网络请求
# ═══════════════════════════════════════════════

_search_cache: dict[str, list[dict]] = {}
_domain_blacklist: set[str] = set()


def _domain(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return urlparse(url).hostname or ""
    except Exception:
        return ""


def web_search(query: str, max_results: int = 5) -> list[dict]:
    if query in _search_cache:
        return _search_cache[query]
    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
        results = []
        for r in raw:
            results.append({
                "title": r.get("title", ""),
                "snippet": r.get("body", ""),
                "url": r.get("href", ""),
            })
        _search_cache[query] = results
        return results
    except Exception as e:
        return [{"title": "[搜索失败]", "snippet": f"搜索出错: {e}", "url": ""}]


def web_fetch(url: str) -> tuple[str, bool]:
    d = _domain(url)
    if d in _domain_blacklist:
        return f"[跳过] {d} 已被加入黑名单", False
    try:
        resp = requests.get(url, timeout=10, headers={
            "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"
        })
        if resp.status_code == 403:
            _domain_blacklist.add(d)
            return f"[403 被拒] {d} 已加入黑名单", False
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()
        return _summarize(text, query=""), True
    except Exception as e:
        if "403" in str(e):
            _domain_blacklist.add(d)
        return f"[抓取失败] {url}: {e}", False


def _summarize(text: str, query: str = "", max_chars: int = 500) -> str:
    head = text[:200]
    if len(text) <= 200:
        return head
    tail_lines = []
    if query:
        words = query.lower().split()
        for line in text[200:].split("\n"):
            if any(w in line.lower() for w in words):
                tail_lines.append(line.strip()[:150])
                if len(tail_lines) >= 3:
                    break
    result = head
    if tail_lines:
        result += "\n…(关键段落)…\n" + "\n".join(tail_lines)
    return result[:max_chars]


def web_search_and_fetch(query: str) -> str:
    results = web_search(query)
    lines = [f"搜索结果: {len(results)} 条"]
    for r in results[:5]:
        d = _domain(r.get("url", ""))
        tag = " ⛔ 黑名单" if d in _domain_blacklist else ""
        lines.append(f"  - {r['title']} [{d}]{tag}")
        lines.append(f"    {r['snippet'][:150]}")
    for r in results:
        d = _domain(r.get("url", ""))
        if r.get("url") and d not in _domain_blacklist:
            body, ok = web_fetch(r["url"])
            lines.append(f"\n--- 抓取: {r['title']} ({r['url']}) ---")
            lines.append(body)
            break
    else:
        lines.append("\n(无可抓取的有效链接)")
    return "\n".join(lines)


def stage4_collect(subproblems_with_plan: list) -> dict:
    """确定性采集：并行预采 + 逐子问题执行剩余关键词，零 LLM 调用"""
    kb: dict = {sp["id"]: [] for sp in subproblems_with_plan}

    def harvest(sp: dict, kw: str) -> tuple[int, str, str]:
        obs = web_search_and_fetch(kw)
        return sp["id"], kw, obs

    # 并发预采所有子问题的首批关键词
    first_kws = []
    for sp in subproblems_with_plan:
        keywords = (sp.get("search_plan") or {}).get("keyword_groups", [])
        kw = keywords[0] if keywords else sp["question"]
        first_kws.append((sp, kw))

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(harvest, sp, kw) for sp, kw in first_kws]
        for f in as_completed(futures):
            sp_id, kw, obs = f.result()
            kb[sp_id].append({"source": f"[预采] {kw}", "content": obs})

    # 对每个子问题，执行剩余关键词
    for sp in subproblems_with_plan:
        keywords = (sp.get("search_plan") or {}).get("keyword_groups", [])
        for kw in keywords[1:]:
            obs = web_search_and_fetch(kw)
            kb[sp["id"]].append({"source": kw, "content": obs})

    covered = [sp["id"] for sp in subproblems_with_plan]
    return {
        "knowledge_base": {str(k): v for k, v in kb.items()},
        "total_steps": 0,
        "covered_subproblems": covered,
    }


# ═══════════════════════════════════════════════
# Stage 5: 信息整理与评估 (Reflection)
# ═══════════════════════════════════════════════

REFLECT_PROMPT = """当前时间：{now}

你是一个研究助手，需要评估已收集的研究信息是否足以回答研究问题。

## 研究问题
{question}

## 子问题与已收集信息
{knowledge_summary}

## 已知反爬域名（不要用它们的关键词）
{blacklist}

请对每个子问题评估信息完整性，从以下维度判断：
- 覆盖率：信息是否覆盖了子问题的各个方面
- 深度：信息是否有足够细节
- 一致性：不同来源的信息是否一致
- 时效性：信息是否基于当前时间 {now}

输出格式为 JSON：
- all_sufficient: boolean
- assessment: 列表，每个元素包含：
  - id: 子问题编号
  - status: "足够" / "部分足够" / "不足"
  - gaps: 不足时说明缺少什么（足够时为 null）
  - action: 具体下一步搜索方向（不足时填写，如："搜索 XXX 相关文章"、"从 YYY 角度再查"），而不是只列关键词

只输出 JSON，不要额外文字。"""


def _format_knowledge(kb: dict) -> str:
    lines = []
    for sp_id, obs in kb.items():
        if obs:
            lines.append(f"子问题 {sp_id}:")
            for o in obs[-3:]:
                lines.append(f"  - [{o['source']}] {o['content'][:200]}")
    return "\n".join(lines)


def stage5_reflect(question: str, knowledge_base: dict) -> dict:
    client = get_llm()
    knowledge_summary = _format_knowledge(knowledge_base)
    blacklist_str = ", ".join(sorted(_domain_blacklist)) or "无"

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": REFLECT_PROMPT.format(
                now=_now_str(),
                question=question,
                knowledge_summary=knowledge_summary or "暂无已收集信息",
                blacklist=blacklist_str,
            )},
        ],
        temperature=0.3,
    )
    return _parse_json(resp.choices[0].message.content)


# ═══════════════════════════════════════════════
# Stage 6: 报告生成 (Report Generation)
# ═══════════════════════════════════════════════

REPORT_PROMPT = """当前时间：{now}

你是一个研究助手，请基于所有已收集的研究信息生成结构化研究报告。

## 研究问题
{question}

## 子问题信息
{knowledge_full}

请生成包含以下结构的报告（JSON 格式）：
- title: 报告标题（基于研究问题生成）
- abstract: 摘要（300 字以内的核心结论）
- table_of_contents: 目录列表
- sections: 正文列表，每个元素：
  - id: 章节编号
  - title: 章节标题（对应子问题）
  - content: 章节正文（含核心观点、证据、引用）
  - sources: 该章节引用的来源 URL 列表
- comparison: 对比分析（如果涉及多个实体对比，否则为 null）
- conclusion: 结论与建议
- references: 所有引用过的 URL 列表

注意：引用来源时请在正文中用 [1][2] 标记，并在 references 中列出。

只输出 JSON，不要额外文字。"""


def stage6_report(question: str, knowledge_base: dict) -> dict:
    client = get_llm()
    knowledge_full = _format_knowledge_full(knowledge_base)

    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": REPORT_PROMPT.format(
                        now=_now_str(),
                        question=question,
                        knowledge_full=knowledge_full,
                    )},
                ],
                temperature=0.3,
            )
            return _parse_json(resp.choices[0].message.content)
        except Exception as e:
            if attempt == 0:
                knowledge_full = knowledge_full[:3000]
                continue
            raise


def _format_knowledge_full(kb: dict) -> str:
    lines = []
    total_chars = 0
    for sp_id, obs in kb.items():
        if total_chars > 4000:
            lines.append(f"\n## 子问题 {sp_id} (内容已截断)")
            break
        lines.append(f"\n## 子问题 {sp_id}")
        for i, o in enumerate(obs, 1):
            preview = o["content"][:300]
            total_chars += len(preview) + len(o["source"])
            if total_chars > 4000:
                break
            lines.append(f"  来源: {o['source']}")
            lines.append(f"  内容: {preview}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════
# 统一入口
# ═══════════════════════════════════════════════

@app.post("/research")
def research(inp: Input):
    _search_cache.clear()
    _domain_blacklist.clear()

    try:
        cleaned = stage1_clean(inp.text)
    except ValueError as e:
        return {"error": str(e)}

    try:
        subproblems = stage2_decompose(cleaned)
    except RuntimeError as e:
        return {"error": str(e)}

    subproblems_with_plan = []
    collect_result = {}
    assessment_history = []

    for round_num in range(1, MAX_REFLECT_ROUNDS + 1):
        try:
            subproblems_with_plan = stage3_plan(subproblems)
        except RuntimeError as e:
            return {"error": str(e)}

        try:
            collect_result = stage4_collect(subproblems_with_plan)
        except RuntimeError as e:
            return {"error": str(e)}

        try:
            assessment = stage5_reflect(cleaned, collect_result["knowledge_base"])
        except RuntimeError as e:
            return {"error": str(e)}

        assessment_history.append({"round": round_num, "assessment": assessment})

        if assessment.get("all_sufficient"):
            break

        gaps = [a for a in assessment.get("assessment", []) if a.get("status") != "足够"]
        if gaps:
            gap_ids = {g["id"] for g in gaps}
            subproblems = [sp for sp in subproblems if sp["id"] in gap_ids]

    try:
        report = stage6_report(cleaned, collect_result["knowledge_base"])
    except RuntimeError as e:
        return {"error": str(e)}

    return {
        "original": inp.text,
        "cleaned": cleaned,
        "subproblems": subproblems_with_plan,
        "collection": collect_result,
        "reflection": assessment_history,
        "report": report,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
