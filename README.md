<div align="center">

# 🧪 Course Distill

**两阶段大学课程「提取 + 蒸馏」引擎：本地算力提取整学期 OCR / 语音转译，AI 跨讲蒸馏成考纲上下文与减负指南。**  
**老师讲课老旧听不懂？直接问 AI 又讲太多、讲偏、狂超纲？给通用 AI 戴上“本课考纲紧箍咒”——既听得懂，又只学真考的。**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Two-Stage Pipeline](https://img.shields.io/badge/Pipeline-Extraction_%2B_Distillation-10B981?style=flat-square)](#-核心方法论提取--蒸馏两阶段解耦)
[![5-Tier Hardware Adaptive](https://img.shields.io/badge/Hardware-NVIDIA_%7C_Apple_Silicon_%7C_CPU_Auto-76B900?style=flat-square&logo=nvidia&logoColor=white)](#-全平台五档硬件自适应不再挑电脑)
[![Timeline Multimodal Align](https://img.shields.io/badge/Multimodal-PPT_%E2%86%94_Speech_Timeline_Sync-F59E0B?style=flat-square)](#-阶段一提取extraction本地算力榨取无损语料)
[![AI Agent Skill](https://img.shields.io/badge/AI_Skill-Antigravity_%2F_Codex_Ready-6366F1?style=flat-square)](#-作为-ai-skill-使用一句话搞定整门课)

</div>

---

## 🎯 痛点直击：为什么大学自学总是“两边踩坑”？

每个大学生在复习专业课时，几乎都卡在同一个死循环里：

| 自学方式 | 真实体验 | 致命问题 |
| :--- | :--- | :--- |
| **死磕课堂录播 / 念经式讲课** | 很多专业课老师**授课方式老旧、照本宣科、PPT 十年不换、口音重或逻辑跳跃**，在教室里听不懂，回宿舍 2 倍速补 60 小时录播依然听不进去。 | 极度耗时，听得痛苦，且平台自带机翻字幕惨不忍睹（实测把 `Lamin A` 听成 `拉面`、`衰老` 听成 `摔倒`、`蒸馏水` 听成 `增值税`）。 |
| **看传统“单讲 AI 摘要”** | 很多笔记工具只会一节课写一篇 2000 字摘要，36 节课堆出 36 篇流水账。 | **没人看得完**，而且丢失最值钱的跨讲情报——老师在期末最后一讲随口砍掉 40% 考点、后讲推翻前讲旧口径、某页 PPT 印错字，单讲摘要根本看不出来。 |
| **直接把知识点丢给通用 AI 讲** | AI 确实比老旧课堂讲得清晰通俗——**但灾难在于它完全不知道你这个老师怎么考！** | **AI 极易讲太多、讲太深、讲偏了**：动不动按国外教材或考研竞赛难度展开一大堆本课不考的超纲推导，符号约定和课件打架，甚至把老师亲口删掉的章节当重点狂讲，越学越焦虑。 |

---

## 🔀 核心方法论：「提取 + 蒸馏」两阶段解耦

> **把繁重的媒体处理交给本地算力（提取），把高价值的考情判断交给 AI 跨讲精读（蒸馏），两部分彻底解耦、各司其职、可独立复用。**

| 阶段 | 英文 | 谁来做 | 核心动作 | 产出物 | 典型独立用法 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **⚙️ 阶段一：提取** | **Extraction** | 本地 CLI + CPU/GPU 算力 | 音视频拉取/解码、PPT 翻页去重与 **OCR**、PDF/PPTX 原生提取、五档自适应 **ASR 语音转译**、**时间轴多模态对齐**与异常体检 | `aligned/*.md`、`transcripts/*.txt`、`ppt_ocr/*.txt`、`courseware_text/*.md`、`manifest.json` | 批量挂机转完多门课；期末新增最后两讲做增量提取；对旧转译稿补跑 `align` |
| **🧪 阶段二：蒸馏** | **Distillation** | AI Agent（多子代理跨讲精读） | **把提取出的全部信息拿来用**：跨讲并行精读、视觉复核关键图表、可选挂载 MCP 补充作业/考务、消解前后讲矛盾与勘误、按真实考纲提纯 | **`AI上下文.md`**、**`期末考试TIP.md`**、规范重命名 **`全N讲完整转译稿.zip`**、**`课件与资料/`** | 直接把提取好的目录丢给 AI 蒸馏；拿到真题/新课件后免重转、秒级重蒸馏 |

```mermaid
flowchart LR
    subgraph S1["⚙️ 阶段一：提取 (Extraction · 本地 CLI 与算力)"]
        direction LR
        A["🌐 原始源<br/>在线录播 (AAC-Range + PPT图)<br/>或任意本地音视频/PDF (fetch-local)"] --> B["🧠 CPU 多进程池 (0 显存)<br/>dHash/垃圾屏去重 → 1280px 缩放<br/>多进程 RapidOCR / PyMuPDF (<0.1s)<br/>动画合并 + 图示标星 + 抽术语表"]
        B -- "注入本讲术语表" --> C["🚀 五档自适应 ASR 转译<br/>C++ Silero VAD 跳过课间静音<br/>1-ahead 预取 + 3 次重试/MP4 回退<br/>Qwen3-ASR (1.7B/0.6B) / SenseVoice / Whisper"]
        B --> D["⏱️ 时间轴多模态对齐<br/>将 [SLIDE k @ HH:MM:SS] 内嵌进 [R###]<br/>产出 aligned/*.md + manifest.json (含异常体检)"]
        C --> D
    end

    subgraph S2["🧪 阶段二：蒸馏 (Distillation · AI 把信息拿来用)"]
        direction LR
        E["🔌 可选 MCP / 本地补充<br/>官方课件 · 作业 · 考务 · 真题"] -.-> F
        F["🤖 多 Agent 跨讲并行精读<br/>按模块/主讲逐行通读 aligned/*.md<br/>视觉复核 diagram 关键图表<br/>消解跨讲矛盾 + 揪出全部勘误"] --> G["📦 标准四件套交付<br/>1. AI上下文.md (给 AI 戴紧箍咒)<br/>2. 期末考试TIP.md (先砍 30%-40% 不考)<br/>3. 规范重命名转译稿.zip<br/>4. 课件与资料/ (含缺漏审计)"]
    end

    D ==> F
```

---

## ⚙️ 阶段一：提取（Extraction）—— 本地算力榨取无损语料

提取阶段由 `course-distill` CLI 独立完成，不消耗任何云端大模型 Token，专为**高吞吐、零崩盘、时间轴对齐**设计：

### 1. 核心亮点：时间轴多模态对齐（`aligned/*.md`）
过去语音转译稿和 PPT OCR 是割裂的两个文件——老师在录音里说**「看这一页中间这个表，考试一定考」**时，AI 根本不知道老师指的哪一页。

提取阶段自动将课堂 PPT 翻页精确秒数 `created_sec` 与语音段落 `[R###]` 做**时间轴内联融合**，并自动合并渐进式动画页（`dedup_text_subset`，省去 30%–50% 冗余 Token）、为图示/公式页打视觉复核标记，同时在 `manifest.json` 中自动标出无 PPT 信号（如录屏 `NO SIGNAL`）或过短异常录音：

```markdown
> **[SLIDE 21 @ 00:52:04]** 细胞凋亡（Apoptosis）与细胞坏死（Necrosis）的比较 🖼️[图示/公式密集页，可视觉复核]
> 凋亡：单个细胞、皱缩、膜完整凋亡小体、180-200bp DNA ladder、Caspase 耗 ATP、无炎症
> 坏死：成群细胞、肿胀、膜破裂、DNA smear、不耗 ATP、剧烈炎症

[R029] (00:51:46-00:53:40) 这里呢是这个凋亡和坏死之间的比较表，大家一定要重点掌握……
```

### 2. 工业级稳健流水线
- **严格 1-ahead 重叠预取**：GPU 转译第 $N$ 讲时，后台单预取通道刚好并行完成第 $N+1$ 讲的 PPT 下载、CPU 多进程 OCR 与音频拉取，彻底消除双线程抢核与并发打爆 CDN 问题。
- **3 次自愈重试 + MP4 自动回退**：在线 AAC-Range 分片提取偶发网络断包时自动按 `aac_auto → aac_auto → mp4` 独立会话重试自愈，整学期 15–36 讲长跑不断链。
- **断点续传与增量提取**：已完成的单讲转译稿与 PPT OCR 自动命中缓存，支持 `--lectures "35,36"` 只提取最新新增讲次。

---

## 🧪 阶段二：蒸馏（Distillation）—— 把提取出的信息真正拿来用

提取完成后，AI Agent 按 [analyst_rubric.md](./references/analyst_rubric.md) 与 [output_schemas.md](./references/output_schemas.md) 对整门课执行**跨讲并行精读与考情蒸馏**（绝不写单讲流水账摘要！），直接产出标准四件套：

| 交付物 | 给谁用 | 核心价值 |
| :--- | :---: | :--- |
| **1. `AI上下文.md`**<br>*(AI Sovereign Context)* | 🤖 **任意 AI** | **给通用 AI 戴上本课考纲“紧箍咒”**。挂上它再让 ChatGPT / Claude / Gemini / Antigravity 讲课、答疑、出题或批改，AI 先查考核等级（`必考`/`掌握`/`了解`/`不考`），只讲真考的，严格对齐老师符号与扣分红线，主动纠偏 PPT/口误勘误。 |
| **2. `期末考试TIP.md`**<br>*(Human High-Signal Brief)* | 🧑‍🎓 **学生本人** | **开篇先砍 30%–40% 负担**：每条“明确不考/删减/不背推导”均附老师原话与 `[MM-DD R###]` 锚点；横向打通全书高频总表、英文名解词库、临床/工程靶点卡、扣分红线与勘误账本。 |
| **3. `全N讲完整转译稿.zip`**<br>*(Anchored Corpus)* | 🔍 **人 & RAG** | 按 `01_日期_实测教师_核心主题.txt` 规整命名，每段自带 `[R###] (HH:MM:SS-HH:MM:SS)` 锚点与 `README.txt`。任意结论 1 秒回溯老师原话，可直接喂 NotebookLM。 |
| **4. `课件与资料/`**<br>*(Courseware & Sync)* | 📚 **全量核验** | 收录 `ppt_ocr/`、`aligned/` 时间轴融合稿、官方 PDF/PPTX 原生提取文本、`manifest.json` 及缺漏核查清单（揪出换教室错录、无 PPT 信号、元数据标错老师、实验课隐藏理论模块）。 |

---

## 🖥️ 全平台五档硬件自适应（不再挑电脑！）

不管你是 RTX 50/40 系游戏本、老旧 4–6 GB 显卡、Apple Silicon MacBook，还是完全没独显的轻薄本，运行一条命令即可自动探测硬件、匹配对应 CUDA/MLX/ONNX 引擎并完成安装：

```powershell
# 1. 查看为你这台电脑自动匹配的档位与安装方案（演练模式，不动环境）
course-distill setup

# 2. 一键自适应安装匹配当前电脑的引擎与依赖（绝不乱装 5 GB 废包）
course-distill setup --apply

# 3. 环境全面体检（检查 ffmpeg、CUDA/ONNX、国内 ModelScope 测速、凭据状态）
course-distill doctor
```

| 自动识别档位 | 适用设备 | 默认引擎与策略 | 100 分钟大课提取耗时 |
| :--- | :--- | :--- | :---: |
| **Tier 1 (`cuda_high`)** | NVIDIA ≥12 GB（RTX 3060 12G / 4080 / 4090 / 5080+） | `Qwen3-ASR-1.7B` BF16 `B=16`（自动匹配 `cu128` / `cu124`）+ 多进程 CPU OCR | **~1.8–2.2 分钟** |
| **Tier 2 (`cuda_mid`)** | NVIDIA 8 GB（RTX 4060 / 4070 / **5070 Laptop**） | `Qwen3-ASR-1.7B` BF16 `B=12`（实测物理甜点，6.51 GB 峰值显存）+ 8 进程 0 显存 OCR | **~2.4 分钟** |
| **Tier 3 (`cuda_low`)** | NVIDIA 4–6 GB（GTX 1650 / RTX 2060 / 3050 / 4050） | 自动切 **`Qwen3-ASR-0.6B`** BF16 `B=8`（~2.8 GB 峰值显存，绝不 OOM） | **~1.5–2.5 分钟** |
| **Tier 4 (`apple_silicon`)** | MacBook M1 / M2 / M3 / M4 | 自动安装 `MLX` + `SenseVoice-ONNX`（零 CUDA 依赖，macOS Keychain 存凭据） | **~3–5 分钟** |
| **Tier 5 (`cpu_only`)** | 无独显轻薄本 / Intel & AMD 核显（Win / Linux） | **免装 5 GB PyTorch！** 自动走 `sherpa-onnx` **`SenseVoice-Small` INT8**（非自回归纯 CPU **15–30× 实时**） | **~4–6 分钟** |

> 🌐 **国内网络友好**：自动优先从 **ModelScope** 拉取模型权重，彻底告别 HuggingFace `hf-xet` 下载卡死问题；**通用本地源支持**：除内置复旦 iCourse 适配器外，提供 `course-distill fetch-local` 直接提取**任何学校/B站/网课的本地视频、录音与 PDF/PPTX**！

---

## ⚡ 提取阶段真机实测基准（RTX 5070 Laptop 8 GB + i9-14900HX）

同一段 **10 分钟中英混杂医学大课**（含 `progeria`、`senescence`、`Hayflick limitation`、`Lamin A`）与 **86 张实拍课堂 PPT** 实测结果：

| 模块与方案 | 实测耗时 | 倍率 / 提速 | 显存 | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| 平台自带官方字幕 | `0.39 s` | — | `0 GB` | ❌ 专业词误识 >40%，完全不可用 |
| 旧版串行 `Qwen3-ASR-1.7B` (`B=1~2`) | `~98 s` | `~6×` RT | `4.50 GB` | 锁死 batch 浪费 85% 算力（100 min 课 ~16.3 min） |
| `faster-whisper large-v3-turbo` (`INT8, B=24`) | `4.99 s` | **`120.4×`** RT | `~2.5 GB` | ⚠️ 极快但中文课堂易出字幕幻觉、漏弱音，**仅推荐纯英文课** |
| **🏆 `Course Distill` `Qwen3-ASR-1.7B` (`BF16+TF32, B=12`)** | **`14.49 s`** | **`41.4×`** RT | **`6.51 / 8 GB`** | **🏆 中文/中英混杂王者**：零幻觉、弱音全收、100 min 课 **~2.4 min**（**提速 ~7×**） |
| 旧版单进程 CPU RapidOCR（57 唯一页） | `138.5 s` | `1.0×` | `0 GB` | 严重瓶颈（2.43 s/页） |
| **🏆 8 进程 CPU RapidOCR + 动画页去重** | **`32.4 s`** | **`4.3×`** | **`0 GB`** | **🏆 与 GPU ASR 100% 并行零显存争抢 → 等效 OCR 耗时 0 秒！** |
| 官方 PDF / PPTX (`PyMuPDF` / `python-pptx`) | **`< 0.1 s` / 份** | — | `0 GB` | Tier-0 原生直出，扫描页自动回退 OCR |

> **整学期端到端实测**：连续批量提取 15 讲 108 分钟医学大课（46.3 万字语音 + 892 页去重 PPT OCR + 时间轴对齐）均摊仅 **~3.7–4.2 分钟/讲**；加上阶段二 6 路并行 AI 精读蒸馏，全流程 ~1 小时彻底吃透一门整学期专业课。

---

## 🚀 快速上手（提取 + 蒸馏分步操作）

### 准备环境（首次运行一次）
```powershell
git clone https://github.com/Ykuang771/course-distill.git
cd course-distill
uv pip install -e .
course-distill setup --apply
course-distill doctor
```

### ⚙️ 阶段一：提取（Extraction · CLI 产出标准语料）
```powershell
# 方式 A：【通用本地模式】任何大学/网课/B站的本地音视频 + PDF/PPTX 直接提取
course-distill fetch-local --media ".\recordings" --slides ".\slides" --title "MyCourse" --out ".\outputs\my_course"

# 方式 B：【在线课堂模式（以复旦 iCourse 为例）】加密登录 → 查课表 → 批量提取+对齐
course-distill login
course-distill list-courses
course-distill fetch-course --course-id <COURSE_ID> --out ".\outputs\my_course"

# 方式 C：【独立工具】单独极速提取本地 PDF/PPTX，或对已有转译稿 + PPT OCR 补做时间轴对齐
course-distill extract-slides --input ".\slides" --out ".\outputs\my_course\courseware_text"
course-distill align --transcripts ".\transcripts" --ppt-ocr ".\ppt_ocr" --out ".\aligned"
```

### 🧪 阶段二：蒸馏（Distillation · AI Agent 把语料拿来用）
将 [SKILL.md](./SKILL.md) 与 [references/](./references) 放入你的全局 Skills 目录后，在任意 AI Agent 对话里一句话即可调用（支持一键**提取+蒸馏**，也支持只**提取**或只**蒸馏**）：

- **一站式「提取 + 蒸馏」**：
  > 「用 `course-distill` 提取并蒸馏我的《示例专业课》，不要复习计划，尽量减负，四件套输出到指定目录。」
- **仅跑「提取」（批量挂机或增量更新）**：
  > 「用 `course-distill` 仅做提取：拉取《示例专业课》最新新增讲次的 OCR、语音转译和时间轴对齐稿。」
- **仅跑「蒸馏」（直接复用已有语料/补入真题重蒸馏）**：
  > 「`.\outputs\my_course` 已经提取好了，直接执行 `course-distill` 蒸馏阶段，结合我新放进去的往年真题生成 AI 上下文和期末 TIP。」

> 💡 **进阶可选项**：
> - **多账号隔离（可选）**：默认单账号直接运行即可；如需区分多个账号，在命令后加 `--account <别名>` 独立管理加密凭据与可选 MCP 开关。
> - **Windows 防重复占用 PyTorch 空间贴士**：把环境变量 `UV_CACHE_DIR` 设到与代码同盘（如 `D:\.uv-cache`），`uv` 会自动使用 NTFS 硬链接，多个项目共享**唯一一份** PyTorch 物理文件。

---

## 🔒 隐私与安全
- **零明文凭据入库**：`.gitignore` 严格排除 `config/accounts.local.json`、`.env*`、`*.private`、原始音视频（`.raw/.wav/.mp4`）与课程产物。
- **跨平台独立凭据存储**：Windows 使用当前用户 **DPAPI (`CryptProtectData`)** 加密存于 `%LOCALAPPDATA%\Course_Distill\accounts.private`；macOS/Linux 使用 `~/.config/course_distill/accounts.private`（`0600` 权限）。
- **自动清理大体积缓存**：每讲提取完成后默认自动释放临时 `.raw` 音频，彻底告别几十 GB 硬盘垃圾。

---

## 📁 项目结构
```text
Course_Distill/
├── SKILL.md                      # AI Agent Skill 入口：清晰拆分为「阶段一：提取」+「阶段二：蒸馏」
├── pyproject.toml                # 轻量核心依赖 + 按硬件分组的可选依赖 (qwen/whisper/mlx)
├── config/
│   └── accounts.example.json     # 账号与可选 MCP 配置模板
├── assets/models/
│   └── silero_vad.onnx           # 原生 C++ Silero VAD 语音活动检测模型
├── course_distill/               # 【阶段一 · 提取引擎】
│   ├── cli.py                    # CLI：[Setup] setup/doctor/login | [Extract] fetch-course/fetch-local/extract-slides/align
│   ├── hardware.py               # 五档跨平台硬件探测 (NVIDIA 12G/8G/4-6G | Apple Silicon | CPU-Only)
│   ├── setup_wizard.py           # 硬件自适应安装器、环境体检 doctor 与交互式 login
│   ├── accounts.py               # 跨平台加密凭据管理（支持单账号默认与可选多账号隔离）
│   ├── mcp_bridge.py             # 可插拔外部 MCP 桥接接口（按需在蒸馏前补充官方课件/考务）
│   ├── pipeline.py               # 1-ahead 重叠提取流水线（3x 音频重试/MP4 回退 + 异常体检）+ 本地源入口
│   ├── icourse/                  # 独立脱耦的复旦 CAS 2FA / WebVPN / iCourse / AAC-Range 层
│   └── engines/
│       ├── aligner.py            # 时间轴多模态对齐引擎（PPT 翻页内嵌进 [R###]）
│       ├── asr_qwen.py           # 分桶 Qwen3-ASR (1.7B / 0.6B 自动切换 + ModelScope 镜像)
│       ├── asr_onnx.py           # 纯 CPU / 低显存极速 SenseVoice-Small INT8 (sherpa-onnx)
│       ├── asr_whisper.py        # faster-whisper (纯英文课 120x 极速备选)
│       ├── ocr_fast.py           # PyMuPDF / PPTX 原生直出 + 多进程 RapidOCR + 动画合并 + 图示标星
│       └── vad.py                # 原生 C++ Silero VAD 静音裁剪与分块
└── references/                   # 【阶段二 · 蒸馏规范】
    ├── analyst_rubric.md         # 多 Agent 跨讲并行精读与勘误校验 SOP
    └── output_schemas.md         # 四件套标准交付物 Schema
```

---

<div align="center">
<sub>如果你也被「课堂老旧听不懂」和「直接问 AI 讲太多讲偏了」两头折磨过，欢迎 Star ⭐ / Fork 改造成你自己的课程「提取 + 蒸馏」流水线。</sub>
</div>
