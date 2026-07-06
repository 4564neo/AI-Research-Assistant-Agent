# 优化方案文档

## 概述

本文档记录了 AI Research Assistant Agent 项目经历的优化迭代。每次优化针对运行中暴露的性能瓶颈或行为缺陷，按优先级排序。

---

## 优化总览

| 优先级 | 问题 | 方案 | 预估效果 |
|--------|------|------|----------|
| P0 | LLM 调用过多（14 次），17 分钟太长 | 去掉 ReAct LLM 循环 + Stage 3 并行化 + 1 轮反思 | LLM 调用 14→3 次 |
| P0 | 只搜不读 — 搜索后从不抓取正文 | 合并为 `web_search_and_fetch` 一步完成 | -50% 步骤 |
| P0 | 重复请求反爬域名（G2/Capterra 403） | 域名黑名单，首次 403 后永久跳过 | -53% 步骤 |
| P0 | 搜索后盲目抓取黑名单域名 | 智能判别域名，跳过黑名单 | -30% |
| P1 | 相同关键词反复搜索 | 搜索缓存 `_search_cache` 复用结果 | -20% 步骤 |
| P1 | 上下文过大拖慢 LLM 推理 | observation 摘要化（前 200 字 + 关键词段落） | 单步快 2-3 倍 |
| P1 | 连接超时/断连 | 超时 120s + 重试截断 | 消除偶发崩溃 |
| P2 | 全部串行执行 | 并发预采 `ThreadPoolExecutor` | -40% 总耗时 |
| P2 | Stage 3 串行生成计划 | 5 路并行 `ThreadPoolExecutor` | -80% Stage 3 耗时 |

---

## 详细优化记录

### 优化 1：搜到就抓（P0）

**问题**：15 步中 14 步全是 web_search，0 步 web_fetch。搜索结果只看 snippet，永远不读正文。

**方案**：将 `web_search` 和 `web_fetch` 合并为 `web_search_and_fetch`，搜索后自动抓取第一条非黑名单链接的正文。新增 `web_search_only` 作为轻量替代。

**代码位置**：`app.py:248` `web_search_and_fetch()`

---

### 优化 2：域名黑名单（P0）

**问题**：G2、Capterra 等反爬站点第一次 403 后仍重复请求 8 次，浪费 53% 步骤。

**方案**：`_domain_blacklist` 集合记录返回 403 的域名，后续 `web_fetch` 直接跳过。黑名单信息透传给 LLM prompt，避免 LLM 重复选择黑名单 URL。

**代码位置**：`app.py:160` `_domain_blacklist`、`app.py:193` `web_fetch()`

---

### 优化 3：搜索缓存（P1）

**问题**：同一关键词连续搜索多次，每次返回几乎一样的结果，agent 不记得"这个词搜过了"。

**方案**：`_search_cache` 字典缓存搜索结果，相同 `query` 直接返回缓存。

**代码位置**：`app.py:159` `_search_cache`、`app.py:174` `web_search()`

---

### 优化 4：子问题止损（P1）

**问题**：某子问题连续多次搜不到新信息，但仍持续分配步骤给它。

**方案**：`_subproblem_failures` 统计每个子问题的连续失败次数，达到 `MAX_SUBPROBLEM_FAILURES`（2 次）后加入 `_stuck_subproblems`，后续不再考虑。

**代码位置**：`app.py:162` `_subproblem_failures`、`app.py:367` `_check_stuck()`

---

### 优化 5：并发预采（P3）

**问题**：所有搜索串行执行，子问题 1 和子问题 2 完全可以并发。

**方案**：`_parallel_initial_harvest()` 用 `ThreadPoolExecutor(max_workers=5)` 并发执行所有子问题的首批关键词搜索。

**代码位置**：`app.py:272` `_parallel_initial_harvest()`

---

### 优化 6：Observation 摘要化（P1）

**问题**：每条 observation 存储完整的页面正文，15 步累计后 LLM 上下文膨胀，每步 thought 从 2 秒变 10-15 秒。

**方案**：`_summarize()` 只保留：
- 前 200 字正文开头
- 包含搜索关键词的相关段落（最多 3 段）
- 总长度不超过 500 字

**代码位置**：`app.py:219` `_summarize()`

---

### 优化 7：动态步骤上限（Rule 4）

**问题**：平行预采已覆盖 80%+ 子问题，但 ReAct 仍走满 15 步。

**方案**：预采后计算覆盖率，≥80% 时 `max_steps` 从 15 降为 5。

**代码位置**：`app.py:397-398`

---

### 优化 8：Prompt 规则强化（Rules 1-3）

**问题**：LLM 不记得过去的错误决策，重复犯同样错误（搜同一关键词、请求同一黑名单域名）。

**方案**：`REACT_SYSTEM_PROMPT` 加入三条严格规则：
1. **URL 失败记忆** — fetch 失败后该域名永久标记不可用
2. **搜索去重** — 重复关键词不消耗步骤
3. **及时收手** — 连续无收获立即转向

**代码位置**：`app.py:291` `REACT_SYSTEM_PROMPT`

---

### 优化 9：Stage 6 超时处理

**问题**：报告生成阶段 LLM 调用超时导致全流程失败。

**方案**：
- OpenAI client timeout 从默认提高到 120s
- 首次超时自动截断上下文到 3000 字符重试
- `_format_knowledge_full` 上限从 8000 降到 4000

**代码位置**：`app.py:34` `get_llm()`、`app.py:470` `stage6_report()`

---

### 优化 10：消除 ReAct LLM 循环 + Stage 3 并行化（P0）

**问题**：17 分钟响应时间，其中 14 次 LLM 调用占 15 分钟。Stage 3（5 次串行）+ Stage 4 ReAct（5 次）+ Stage 5（2 次）+ Stage 6（1 次）+ Stage 2（1 次）= 14 次。

**方案**：
- **Stage 3 并行化**：`ThreadPoolExecutor(max_workers=5)` 同时生成所有子问题的搜索计划
- **Stage 4 替换**：去掉 LLM 驱动的 ReAct 循环，改为确定性关键词执行（并发预采 + 逐组执行），零 LLM 调用
- **MAX_REFLECT_ROUNDS 降至 1**：默认只做 1 轮反思

**效果**：LLM 调用从 14 次降至约 3 次，预计从 17 分钟降至 ~3-4 分钟。

**代码位置**：`app.py` `stage3_plan()`、`stage4_collect()`

---

## 架构图

```
POST /research
  │
  ├─ Stage 1: 输入清洗
  │   判空 → 长度检查 → 去特殊字符
  │
  ├─ Stage 2: 任务分解
  │   LLM → 子问题列表 (id + question + rationale)
  │
  ├─ Stage 3: 搜索计划（并行 5 路）← 优化 10
  │   ThreadPoolExecutor → keyword_groups + sources + strategy
  │
  ├─ Stage 4: 确定性采集 ← 优化 10
  │   ├─ 并发预采（ThreadPoolExecutor）
  │   └─ 逐关键词执行 web_search_and_fetch
  │       搜索缓存 ← 优化 3
  │       黑名单过滤 ← 优化 2
  │       搜到即抓 ← 优化 1
  │       observation 摘要 ← 优化 6
  │       （零 LLM 调用）
  │
  ├─ Stage 5: 反思评估（最多 1 轮）← 优化 10
  │   LLM → 完整性评估
  │   不足 → 回 Stage 3
  │
  └─ Stage 6: 报告生成
       LLM → 结构化 JSON 报告
       超时重试 + 上下文截断 ← 优化 9
```

---

## 关键指标

| 指标 | 优化前（ReAct 时代） | 优化后（确定性采集） |
|------|--------|--------|
| 总 LLM 调用次数 | ~14 次 | ~3 次 |
| 预计响应时间 | ~17 分钟 | ~3-4 分钟 |
| 重复搜索率 | ~40% | ~5%（缓存命中） |
| 重复 403 请求 | 8 次/域名 | 1 次 |
| Stage 6 超时率 | ~30% | <5% |
