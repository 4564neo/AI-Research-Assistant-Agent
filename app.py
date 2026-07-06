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
MAX_REACT_STEPS = 15
MAX_REFLECT_ROUNDS = 2

# ── LLM 配置 ──
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://opencode.ai/zen/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-v4-flash-free")


def get_llm():
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENCODE_API_KEY")
    if not key:
        raise RuntimeError("请设置 LLM_API_KEY 或 OPENCODE_API_KEY 环境变量")
    return OpenAI(api_key=key, base_url=LLM_BASE_URL, timeout=60)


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
    results = []
    for sp in subproblems:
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
        results.append({**sp, "search_plan": plan})
    return results


# ═══════════════════════════════════════════════
# Stage 4: 信息采集 (优化版 v2)
# ═══════════════════════════════════════════════
#   P0 - 域名黑名单：403 域名记入黑名单，后续不再请求
#   P0 - 智能搜索：仅 fetch 非黑名单域名的链接
#   P1 - 子问题止损：同一子问题连续 N 步失败自动跳过
#   P1 - 观察摘要化：只存关键段落，不存全文
#   P2 - Reflection 输出具体搜索词，而非空泛建议
#   P3 - 并发预采
# ═══════════════════════════════════════════════

_search_cache: dict[str, list[dict]] = {}
_domain_blacklist: set[str] = set()
_stuck_subproblems: set[int] = set()
_subproblem_failures: dict[int, int] = {}
MAX_SUBPROBLEM_FAILURES = 2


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
    """返回 (正文摘要, 是否成功)"""
    d = _domain(url)
    if d in _domain_blacklist:
        return f"[跳过] {d} 已被加入黑名单", False

    try:
        resp = requests.get(url, timeout=10, headers={
            "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"
        })
        if resp.status_code == 403:
            _domain_blacklist.add(d)
            return f"[403 被拒] {d} 已加入黑名单，后续不再请求", False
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


def _summarize(text: str, query: str, max_chars: int = 800) -> str:
    """P1: 观察摘要化 — 前 400 字 + 含关键词的段落，控制上下文大小"""
    head = text[:400]
    if len(text) <= 400:
        return head
    tail = ""
    if query:
        words = query.lower().split()
        for line in text[400:].split("\n"):
            if any(w in line.lower() for w in words):
                tail += line.strip()[:200] + "\n"
    result = head
    if tail:
        result += "\n…(关键段落)…\n" + tail[:400]
    return result[:max_chars]


def web_search_only(query: str) -> str:
    """P0: 仅搜索，返回搜索结果摘要（不 fetch）"""
    results = web_search(query)
    lines = [f"搜索结果: {len(results)} 条"]
    for r in results[:5]:
        d = _domain(r.get("url", ""))
        tag = " ⛔ 黑名单" if d in _domain_blacklist else ""
        lines.append(f"  - {r['title']} [{d}]{tag}")
        lines.append(f"    {r['snippet'][:150]}")
    return "\n".join(lines)


def web_search_and_fetch(query: str) -> str:
    """P0: 搜索后智能抓取 — 跳过黑名单域名，只 fetch 可抓的链接"""
    results = web_search(query)
    lines = [f"搜索结果: {len(results)} 条"]
    for r in results[:5]:
        d = _domain(r.get("url", ""))
        tag = " ⛔ 黑名单" if d in _domain_blacklist else ""
        lines.append(f"  - {r['title']} [{d}]{tag}")
        lines.append(f"    {r['snippet'][:150]}")

    # 找第一条不在黑名单的有效链接抓取
    for r in results:
        d = _domain(r.get("url", ""))
        if r.get("url") and d not in _domain_blacklist:
            body, ok = web_fetch(r["url"])
            lines.append(f"\n--- 抓取: {r['title']} ({r['url']}) ---")
            lines.append(body)
            break
    else:
        lines.append("\n(无可抓取的有效链接，仅返回搜索结果)")

    return "\n".join(lines)


def _parallel_initial_harvest(subproblems_with_plan: list) -> dict:
    """P3: 并发搜索所有子问题的首批关键词"""
    kb: dict = {sp["id"]: [] for sp in subproblems_with_plan}

    def harvest_one(sp: dict) -> tuple[int, str, str]:
        keywords = (sp.get("search_plan") or {}).get("keyword_groups", [])
        kw = keywords[0] if keywords else sp["question"]
        obs = web_search_and_fetch(kw)
        return sp["id"], kw, obs

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(harvest_one, sp) for sp in subproblems_with_plan]
        for f in as_completed(futures):
            sp_id, kw, obs = f.result()
            kb[sp_id].append({"source": f"[并行预采] {kw}", "content": obs})

    return kb


REACT_SYSTEM_PROMPT = """当前时间：{now}

你是一个研究助手，正在通过 ReAct 循环收集信息来回答研究问题。

## 策略提示
- **智能抓取**: web_search_and_fetch 会自动跳过 G2、Capterra 等反爬域名，无需再试
- **避免重复**: 不要搜索已搜过的关键词（看历史记录）
- **止损**: 若某子问题连续搜不到有效新信息，直接标记它已 covered 并转向其他
- **搜到即用**: 搜索结果中的 snippet 已经有价值，不一定非要抓全文

## 研究问题
{question}

## 子问题列表
{subproblems}

## 黑名单域名
{blacklist}

## 已跳过的问题
{stuck}

## 可用工具

1. web_search_and_fetch: 搜索 + 自动抓取非黑名单域名的正文（推荐）
   输入: {{"action": "web_search_and_fetch", "action_input": "搜索关键词"}}

2. web_search_only: 仅搜索，不抓取，适合快速探索
   输入: {{"action": "web_search_only", "action_input": "搜索关键词"}}

3. web_fetch: 抓取指定 URL 正文
   输入: {{"action": "web_fetch", "action_input": "https://..."}}

4. finish: 信息收集完毕
   输入: {{"action": "finish", "action_input": "收集完成"}}

## 输出格式

JSON：
- thought: 思考过程
- action: web_search_and_fetch / web_search_only / web_fetch / finish
- action_input: 工具参数
- target_subproblem: 针对的子问题编号
- covered_subproblems: 已覆盖的子问题列表（action 为 finish 时必填）

只输出 JSON。"""


def _format_knowledge(kb: dict) -> str:
    lines = []
    for sp_id, obs in kb.items():
        if sp_id in _stuck_subproblems:
            continue
        if obs:
            lines.append(f"子问题 {sp_id}:")
            for o in obs[-3:]:
                preview = o["content"][:200]
                lines.append(f"  - [{o['source']}] {preview}")
    return "\n".join(lines)


def _format_history(history: list) -> str:
    lines = []
    for h in history[-5:]:
        lines.append(f"Step {h['step']}: {h['action']}({h['action_input'][:80]})")
    return "\n".join(lines)


def _store_observation(kb: dict, target_id: int | None, source: str, content: str):
    if target_id and target_id in kb:
        kb[target_id].append({"source": source, "content": content})
    else:
        for sp_id in kb:
            kb[sp_id].append({"source": source, "content": content})


def _check_stuck(target_id: int | None, observation: str):
    """P1: 同一子问题连续失败 → 标记 stuck"""
    if not target_id:
        return
    is_fail = "[403" in observation or "[跳过]" in observation or "[抓取失败]" in observation
    if is_fail:
        _subproblem_failures[target_id] = _subproblem_failures.get(target_id, 0) + 1
        if _subproblem_failures[target_id] >= MAX_SUBPROBLEM_FAILURES:
            _stuck_subproblems.add(target_id)
    else:
        _subproblem_failures[target_id] = 0


def stage4_react_loop(question: str, subproblems_with_plan: list) -> dict:
    client = get_llm()
    sub_summary = "\n".join(
        f"  {sp['id']}. {sp['question']} (目的: {sp['rationale']})"
        for sp in subproblems_with_plan
    )

    knowledge_base = _parallel_initial_harvest(subproblems_with_plan)
    history = []

    for step in range(1, MAX_REACT_STEPS + 1):
        stuck_str = ", ".join(str(s) for s in sorted(_stuck_subproblems)) or "无"
        blacklist_str = ", ".join(sorted(_domain_blacklist)) or "无"

        collected = _format_knowledge(knowledge_base)
        history_block = _format_history(history)

        user_prompt = f"""当前步骤: {step}/{MAX_REACT_STEPS}

## 已收集信息
{collected or '暂无'}

## 黑名单域名
{blacklist_str}

## 已跳过的问题
{stuck_str}

## 历史记录
{history_block or '暂无'}

请决定下一步行动。"""

        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": REACT_SYSTEM_PROMPT.format(
                    now=_now_str(),
                    question=question,
                    subproblems=sub_summary,
                    blacklist=blacklist_str,
                    stuck=stuck_str,
                )},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )

        decision = _parse_json(resp.choices[0].message.content)
        action = decision.get("action")
        action_input = decision.get("action_input", "")
        thought = decision.get("thought", "")
        target = decision.get("target_subproblem")
        if isinstance(target, list):
            target = target[0] if target else None
            covered = decision.get("covered_subproblems", [])
            break

        if action == "web_search_and_fetch":
            observation = web_search_and_fetch(action_input)
        elif action == "web_search_only":
            observation = web_search_only(action_input)
        elif action == "web_fetch":
            body, _ = web_fetch(action_input)
            observation = body
        else:
            observation = f"未知工具: {action}"

        step_record = {
            "step": step,
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "target_subproblem": target,
            "observation": observation,
        }
        history.append(step_record)
        _store_observation(knowledge_base, target, action_input, observation)
        _check_stuck(target, observation)

    else:
        covered = list(knowledge_base.keys())

    return {
        "knowledge_base": {str(k): v for k, v in knowledge_base.items()},
        "history": history,
        "total_steps": step,
        "covered_subproblems": covered,
        "stuck_subproblems": sorted(_stuck_subproblems),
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
            if attempt == 0 and "Connection" in str(e):
                knowledge_full = knowledge_full[:6000]
                continue
            raise


def _format_knowledge_full(kb: dict) -> str:
    lines = []
    total_chars = 0
    for sp_id, obs in kb.items():
        if total_chars > 8000:
            lines.append(f"\n## 子问题 {sp_id} (内容已截断)")
            break
        lines.append(f"\n## 子问题 {sp_id}")
        for i, o in enumerate(obs, 1):
            preview = o["content"][:400]
            total_chars += len(preview) + len(o["source"])
            if total_chars > 8000:
                break
            lines.append(f"  来源: {o['source']}")
            lines.append(f"  内容: {preview}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════
# 统一入口
# ═══════════════════════════════════════════════

@app.post("/research")
def research(inp: Input):
    # 重置模块级缓存，避免跨请求污染
    _search_cache.clear()
    _domain_blacklist.clear()
    _stuck_subproblems.clear()
    _subproblem_failures.clear()

    # Stage 1: 清洗校验
    try:
        cleaned = stage1_clean(inp.text)
    except ValueError as e:
        return {"error": str(e)}

    # Stage 2: 任务分解
    try:
        subproblems = stage2_decompose(cleaned)
    except RuntimeError as e:
        return {"error": str(e)}

    # Stage 3→4→5 循环：搜索计划 → 采集 → 评估，最多 MAX_REFLECT_ROUNDS 轮
    subproblems_with_plan = []
    react_result = {}
    assessment_history = []

    for round_num in range(1, MAX_REFLECT_ROUNDS + 1):
        # Stage 3: 搜索计划生成
        try:
            subproblems_with_plan = stage3_plan(subproblems)
        except RuntimeError as e:
            return {"error": str(e)}

        # Stage 4: ReAct 信息采集
        try:
            react_result = stage4_react_loop(cleaned, subproblems_with_plan)
        except RuntimeError as e:
            return {"error": str(e)}

        # Stage 5: 反思评估
        try:
            assessment = stage5_reflect(cleaned, react_result["knowledge_base"])
        except RuntimeError as e:
            return {"error": str(e)}

        assessment_history.append({
            "round": round_num,
            "assessment": assessment,
        })

        if assessment.get("all_sufficient"):
            break

        # 信息不足：按评估结果筛选出不足的子问题，更新 subproblems 后继续下一轮
        gaps = [a for a in assessment.get("assessment", []) if a.get("status") != "足够"]
        if gaps:
            gap_ids = {g["id"] for g in gaps}
            gap_ids -= _stuck_subproblems
            subproblems = [sp for sp in subproblems if sp["id"] in gap_ids]
    else:
        # 达到最大轮数仍不足，继续生成报告
        pass

    # Stage 6: 报告生成
    try:
        report = stage6_report(cleaned, react_result["knowledge_base"])
    except RuntimeError as e:
        return {"error": str(e)}

    return {
        "original": inp.text,
        "cleaned": cleaned,
        "subproblems": subproblems_with_plan,
        "react": react_result,
        "reflection": assessment_history,
        "report": report,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
