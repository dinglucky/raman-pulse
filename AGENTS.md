```
# RamanPulse 项目开发与内容硬性约束

1. **视觉与排版 100% 忠于 reference_ui.html**：
   - 严禁擅自重构 UI 风格或更改已定稿样式。
   - 字体严格保持：英文优先 `Arial`，简体中文优先 `"Microsoft YaHei"`（微软雅黑），启用 `font-variant-east-asian: simplified`。
   - 保持顶部单行紧凑 KPI 栏；不添加多余统计图；见刊状态（新接收/在线发表/ASAP 上线等）与日期共用同一字体与深色样式。
   - 中文题目、【核心机制与创新】正文、【拉曼关键特征】正文、【推荐理由】正文在浅色模式下保持纯黑色（`text-black`）；【拉曼关键特征】不使用闪电图标和蓝色边框；默认标题顺序为英文在上、中文在下（`en-zh`）。
   - 所有中文内容（界面文案、分类名、AI 输出、飞书推送与多维表格内容）必须严格使用规范**简体中文**。

2. **双频道数据源隔离与期刊白名单（「同行评审期刊频道（20 刊）」严禁混入 arXiv）**：
   - **「同行评审期刊频道（20 刊）」严禁混入 arXiv**：仅监控以下 20 本同行评审期刊，优先使用稳定公开接口（Crossref API、OpenAlex API、各期刊官方 RSS Feed、Europe PMC 及出版商公开元数据接口）：
     Nature, Science, Nature Physics, Nature Materials, Nature Nanotechnology, Nature Communications, Physical Review Letters, Physical Review X, Physical Review B, Physical Review Materials, Applied Physics Letters, Advanced Materials, Advanced Functional Materials, Nano Letters, ACS Nano, 2D Materials, npj 2D Materials and Applications, Journal of Raman Spectroscopy, ACS Photonics, National Science Review.
   - **允许在独立的「arXiv 预印本频道」中专门采集与展示 `cond-mat.*` 预印本**：使用官方 arXiv Atom API 或官方 RSS，聚焦 `cond-mat.mtrl-sci`、`cond-mat.mes-hall`、`cond-mat.str-el`、`cond-mat.supr-con`、`cond-mat.other`；两频道的数据文件（`data/arxiv_*`）、归档目录（`data/arxiv_archive/`）、去重账本（`data/arxiv_seen.json`）与多维表格（`FEISHU_BITABLE_ARXIV_TABLE_ID`）必须完全隔离，互不干扰。

3. **四层去重与不可变云端归档硬约束**：
   - 必须通过 `data/seen_papers.json` 维护**双键去重指纹**：规范化 DOI（小写、去 URL 前缀）+ 规范化标题指纹（去标点/HTML 标签/空格 + 期刊名 + 一作姓氏）。
   - 同一天跨数据源（Crossref / OpenAlex / RSS）抓到同一篇论文时，必须**融合补全字段**而非重复入库。
   - 同一篇论文若经历见刊状态升级（如 `新接收` → `ASAP 上线` → `正式刊出`），**严禁重新调用 Gemini 解析或重复推送晨报**，仅静默更新原归档文件与飞书多维表格中的 `见刊状态` 字段。
   - 每日结果必须独立归档为 `data/archive/YYYY-MM-DD.json`，**只追加不覆盖往期归档**，同步更新 `data/latest.json`、`data/index.json` 与 `data/catalog_light.json`。

4. **拉曼研究类型三分类与深度解析红线**：
   - 必须严格区分 `experimental`（实验拉曼）、`theoretical`（理论拉曼计算）、`mention`（仅讨论/提及）。
   - 不能仅凭关键词命中就判定为拉曼研究；若 `ramanRole === "mention"`，则 `ramanFeature` 必须为 `null`，严禁强行编造拉曼实验结果。
   - 【拉曼关键特征】不能停留在描述峰位变化，必须解释「为什么发生这种变化」及「揭示了什么新的物理信息」。
   - 若元数据未明确标注通讯作者，严禁编造，须注明「需全文确认（通常为末位作者）」。

5. **飞书双通道联动与用户笔记保护**：
   - 飞书晨报卡片须支持签名校验（可选）并附带 GitHub Pages 网页直达按钮与 DOI 链接；内容超长时按拉曼评分优先截取核心必读并在卡片底部提示前往网页查看全部。
   - 飞书多维表格同步必须以 `DOI` 为主键幂等查重；**绝对禁止覆盖用户在多维表格中手动填写的 `阅读状态` 与 `个人精读笔记` 字段**。

6. **密钥安全**：
   - 所有 API Key、飞书 Webhook/Secret、飞书 App ID/Secret 与 Bitable Token 一律通过 `.env` 或环境变量读取，严禁硬编码到代码或提交至 Git。
```
