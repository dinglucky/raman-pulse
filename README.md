# RamanPulse · 凝聚态物理与拉曼光谱每日文献雷达

**RamanPulse** 是一套面向凝聚态物理与拉曼光谱研究者的极简全自动文献追踪与深度解析系统，聚焦 **GitHub Pages 每日网页雷达** 与 **飞书交互卡片晨报推送** 两大核心功能。

## 核心特性

1. **双频道严格隔离：20 本同行评审顶刊 + 独立 arXiv 凝聚态频道**
   - **同行评审期刊频道（20 刊，严禁混入 arXiv）**：覆盖 Nature / npj 系列、Science / NSR、APS 系列、ACS 系列、Wiley 系列、IOP / AIP 系列共 20 本核心期刊（详见 `config/journals.json`），协同抓取 **Crossref API** + **官方 RSS Feed** + **OpenAlex API** + **Europe PMC**。
   - **独立 arXiv 预印本频道**：采集 `cond-mat.mtrl-sci`、`cond-mat.mes-hall`、`cond-mat.str-el`、`cond-mat.supr-con`、`cond-mat.other`，数据归档（`data/arxiv_*`）与去重账本（`data/arxiv_seen.json`）完全隔离。
2. **四层去重、零遗漏防线与不可变云端归档**
   - 同日跨源字段融合；
   - 双键指纹拦截（`data/seen_papers.json` 规范化 DOI + 标题指纹 + 同期刊标题相似度 ≥ 0.92；`data/arxiv_seen.json` 按无版本号 arXiv ID 去重）；
   - **零遗漏补抓保障**：单篇解析超时、触发 429 限流中断或因 `ARXIV_LIMIT`（默认 12）截断顺延的候选论文**绝不写入已读账本**，由 `--days 3` 滑动窗口在次日自动补抓；
   - 见刊状态升级（`新接收` → `ASAP 上线 / Early View` → `在线发表` → `正式刊出`，以及预印本 `v1` → `v2`）静默更新历史归档，**不重复调用 Gemini、不重复推送晨报**；
   - 每日结果不可变归档至 `data/archive/YYYY-MM-DD.json` 与 `data/arxiv_archive/YYYY-MM-DD.json`。
3. **Gemini 双阶段深度解析与红线校验**
   - `GEMINI_FAST_MODEL` 初筛 → `GEMINI_PRO_MODEL` Structured Outputs 深度物理剖析；
   - 严格区分 `experimental`（实验拉曼）、`theoretical`（理论拉曼计算）、`mention`（仅讨论/提及）；`mention` 类型强制置 `ramanFeature = null` 并清空拉曼专题标签，杜绝幻觉编造。
4. **飞书晨报卡片推送 & GitHub Pages 网页雷达 (`index.html`)**
   - 飞书晨报卡片支持官方 HMAC-SHA256 签名、超长按拉曼评分优先截取核心必读，附带原文 DOI 与网页雷达直达按钮；
   - 网页雷达支持双频道切换、历史日期归档切换、全历史检索、深度精读抽屉、BibTeX 复制与收藏夹导入/导出。

---

## 快速开始（本地运行与调试）

### 1. 安装依赖

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入 GEMINI_API_KEY 与可选的 FEISHU_WEBHOOK_URL
```

### 3. 本地调试命令

```bash
# 仅跑抓取 + Gemini 解析归档（跳过飞书推送）
python scripts/run_pipeline.py --days 3 --limit 5 --no-push

# 试运行全流程（飞书卡片仅校验并打印摘要，不实际发送请求）
python scripts/run_pipeline.py --days 3 --limit 5 --dry-run

# 完整生产运行
python scripts/run_pipeline.py
```

---

## GitHub Actions & GitHub Pages 无人值守部署

项目内置 `.github/workflows/daily_radar.yml`（每日北京时间 **07:15** 自动执行并部署 GitHub Pages）：

1. 在 GitHub 仓库 **Settings → Pages** 中，将 **Source** 设置为 **GitHub Actions**；
2. 在 **Settings → Secrets and variables → Actions** 中：
   - **Secrets** 添加：`GEMINI_API_KEY`、`FEISHU_WEBHOOK_URL`（以及可选的 `FEISHU_WEBHOOK_SECRET`、`CROSSREF_MAILTO`）；
   - **Variables**（可选覆盖）添加：`ARXIV_LIMIT`（默认 `12`）、`GEMINI_FAST_MODEL`、`GEMINI_PRO_MODEL`、`SITE_URL`、`FEISHU_PUSH_ON_EMPTY`。
