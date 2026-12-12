# RamanPulse · 凝聚态物理与拉曼光谱每日文献雷达

**RamanPulse** 是一套面向凝聚态物理与拉曼光谱研究者的全自动文献追踪与深度解析系统，集成了 **GitHub Pages 每日雷达面板**、**飞书交互卡片晨报推送** 以及 **飞书多维表格云端双备份**。

## 核心特性

1. **20 本同行评审顶刊白名单（严格排除 arXiv）**
   - 覆盖 Nature / npj 系列、Science / NSR、APS 系列、ACS 系列、Wiley 系列、IOP / AIP 系列共 20 本核心期刊（详见 `config/journals.json`）。
   - 多源协同抓取：**Crossref API** + **官方 RSS Feed** + **OpenAlex API**（补全摘要与作者/通讯机构）+ **Europe PMC**。
2. **四层去重与不可变云端归档**
   - 同日跨源字段融合；
   - `data/seen_papers.json` 双键指纹拦截（规范化 DOI + 标题指纹 + 同期刊标题相似度 ≥ 0.92）；
   - 见刊状态升级（`新接收` → `ASAP 上线 / Early View` → `在线发表` → `正式刊出`）静默更新历史归档与多维表格，**不重复调用 Gemini、不重复推送晨报**；
   - 自动过滤 Erratum / Correction / Corrigendum / Retraction / Editorial / News & Views；
   - 每日结果不可变归档至 `data/archive/YYYY-MM-DD.json`，同步维护 `latest.json`、`index.json` 与全历史轻量索引 `catalog_light.json`。
3. **Gemini 双阶段深度解析与红线校验**
   - `GEMINI_FAST_MODEL`（默认 `gemini-2.5-flash`）凝聚态/拉曼初筛 → `GEMINI_PRO_MODEL`（默认 `gemini-2.5-pro`）Structured Outputs 深度物理剖析；
   - 严格区分 `experimental`（实验拉曼）、`theoretical`（理论拉曼计算）、`mention`（仅讨论/提及）；`mention` 类型强制置 `ramanFeature = null` 并清空拉曼专题标签，杜绝幻觉编造。
4. **飞书双通道联动与笔记保护**
   - **晨报卡片**：支持官方 HMAC-SHA256 签名、超长自动按拉曼评分截断、原文 DOI 与网页雷达直达按钮；
   - **多维表格**：自动自检并补建全部 20 列，按 DOI 幂等写入，**绝不覆盖用户在多维表格中手动填写的 `阅读状态` 与 `个人精读笔记`**。
5. **生产版前端雷达 (`index.html`)**
   - 100% 保留 `reference_ui.html` 的排版、字体（英文 Arial + 中文微软雅黑）、单行 KPI 栏与双维度多维筛选；
   - 支持历史日期归档切换、全历史检索并一键跳转完整精读抽屉、收藏夹 JSON 导出/导入以及 DOI 原文直达。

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
# 编辑 .env，至少填入 GEMINI_API_KEY（飞书配置留空会自动优雅跳过）
```

### 3. 本地调试命令

```bash
# 仅测试多源抓取与四层去重（回溯 3 天，限制 20 篇）
python scripts/fetch_papers.py --days 3 --limit 20

# 仅跑抓取 + Gemini 解析归档（跳过飞书推送与多维表格）
python scripts/run_pipeline.py --days 3 --limit 10 --no-push --no-bitable

# 试运行全流程（飞书卡片与多维表格仅打印摘要，不实际发送请求）
python scripts/run_pipeline.py --days 3 --limit 10 --dry-run

# 完整生产运行
python scripts/run_pipeline.py
```

### 4. 本地预览网页雷达

由于浏览器安全限制，请通过本地静态服务打开 `index.html`：

```bash
python -m http.server 8000
# 浏览器访问 http://localhost:8000
```

---

## 飞书配置指南

1. **飞书晨报卡片（群自定义机器人）**：
   - 在飞书群设置 → 群机器人 → 添加自定义机器人，复制 Webhook 地址填入 `FEISHU_WEBHOOK_URL`；
   - 如启用安全设置中的「签名校验」，复制密钥填入 `FEISHU_WEBHOOK_SECRET`。
2. **飞书多维表格云端双备份（自建应用）**：
   - 在飞书开放平台创建企业自建应用，开通权限：`bitable:app`、`bitable:app:readonly`（以及多维表格读写权限），发布应用版本；
   - 在目标多维表格右上角「...」→「添加文档应用」中授权该自建应用可编辑权限；
   - 从多维表格浏览器 URL `https://xxx.feishu.cn/base/{APP_TOKEN}?table={TABLE_ID}` 中提取 `FEISHU_BITABLE_APP_TOKEN` 与 `FEISHU_BITABLE_TABLE_ID`；
   - 首次运行会自动检测并补建全部 20 列，无需手动建表。

---

## GitHub Actions & GitHub Pages 无人值守部署

项目已内置 `.github/workflows/daily_pulse.yml`（每日北京时间 07:00 自动执行并部署 GitHub Pages）：

1. 在 GitHub 仓库 **Settings → Pages** 中，将 **Source** 设置为 **GitHub Actions**；
2. 在 **Settings → Secrets and variables → Actions** 中：
   - **Secrets** 添加：`GEMINI_API_KEY`，以及按需添加 `FEISHU_WEBHOOK_URL`、`FEISHU_WEBHOOK_SECRET`、`FEISHU_APP_ID`、`FEISHU_APP_SECRET`、`FEISHU_BITABLE_APP_TOKEN`、`FEISHU_BITABLE_TABLE_ID`、`CROSSREF_MAILTO`；
   - **Variables**（可选覆盖）添加：`GEMINI_FAST_MODEL`、`GEMINI_PRO_MODEL`、`SITE_URL`、`FEISHU_BITABLE_MIN_SCORE`、`FEISHU_PUSH_ON_EMPTY`；
3. 前往 **Actions** 标签页，手动点击 **Run workflow** 即可立即触发一次测试运行与 Pages 部署。

---

## 自动化测试

```bash
pytest -v tests/test_pipeline.py
```
