# AI Research Assistant Agent

自动将研究问题拆解 → 搜索 → 评估 → 生成结构化报告的研究助手。

## 快速开始

```bash
# 1. 创建虚拟环境
python3 -m venv ai-research
source ai-research/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置 API Key（当前使用 opencode Zen 免费模型）
export OPENCODE_API_KEY=你的API_KEY

# 4. 启动
python app.py
```

## API

| 接口 | 方法 | 说明 |
|------|------|------|
| `/research` | POST | 完整研究流程入口 |
| `/now` | GET | 返回当前时间 |

### 调用示例

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"text":"2026年主流工作流平台有哪些？"}'
```

## 完整流程

```
POST /research
  Stage 1: 清洗校验（判空/长度/去特殊字符）
  Stage 2: 任务分解（LLM 拆解为子问题）
  Stage 3→4→5 循环（最多 2 轮）:
      3. 搜索计划生成（关键词 + 来源 + 策略）
      4. ReAct 信息采集（搜索 + 自动抓取正文，带域名黑名单/缓存/并发）
      5. 反思评估（信息不足则回 Stage 3 补充）
  Stage 6: 报告生成（结构化 JSON）
```

## 配置

在 `app.py` 中直接修改：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `LLM_BASE_URL` | `https://opencode.ai/zen/v1` | API 地址 |
| `LLM_MODEL` | `deepseek-v4-flash-free` | 模型名称 |

例如改用 DeepSeek：

```python
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
```

API Key 通过环境变量 `OPENCODE_API_KEY` 设置，**不要直接写在代码中**。
