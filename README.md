<div align="center">

# 🧪 Course Distill

**AI-First 大学课程「提取 + 蒸馏」引擎 —— 原生支持复旦 iCourse（自动认证/WebVPN/多账号绑定）与任意本地音视频。**  
**老师讲课老旧听不懂？直接问 AI 又讲太多、讲偏、狂超纲？**  
**本地算力把整学期录播与 PPT 提取成时间轴对齐语料，再由 AI 跨讲蒸馏出考纲紧箍咒与减负指南。**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Two-Stage Pipeline](https://img.shields.io/badge/Pipeline-Extraction_%2B_Distillation-10B981?style=flat-square)](#-核心方法论提取--蒸馏两阶段解耦)
[![Fudan iCourse Native](https://img.shields.io/badge/Fudan_iCourse-CAS_2FA_%7C_WebVPN_%7C_Multi--Account-0EA5E9?style=flat-square)](#-复旦-icourse-原生支持与账号绑定指南)
[![5-Tier Hardware Adaptive](https://img.shields.io/badge/Hardware-NVIDIA_%7C_Apple_Silicon_%7C_CPU_Auto-76B900?style=flat-square&logo=nvidia&logoColor=white)](#-全平台五档硬件自适应不再挑电脑)
[![Timeline Multimodal Align](https://img.shields.io/badge/Multimodal-PPT_%E2%86%94_Speech_Timeline_Sync-F59E0B?style=flat-square)](#-阶段一提取extraction本地算力榨取无损语料)
[![AI Agent Skill](https://img.shields.io/badge/AI_Skill-Antigravity_%2F_Codex_Ready-6366F1?style=flat-square)](#-阶段二蒸馏distillation把提取出的信息真正拿来用)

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
        A["🌐 双源采集<br/>复旦 iCourse (CAS 2FA/WebVPN + AAC-Range)<br/>或任意本地音视频/PDF (fetch-local)"] --> B["🧠 CPU 多进程池 (0 显存)<br/>dHash/垃圾屏去重 → 1280px 缩放<br/>多进程 RapidOCR / PyMuPDF (<0.1s)<br/>动画合并 + 图示标星 + 抽术语表"]
        B -- "注入本讲术语表" --> C["🚀 五档自适应 ASR 转译<br/>C++ Silero VAD 跳过课间静音<br/>1-ahead 预取 + 3 次重试/MP4 回退<br/>Qwen3-ASR (1.7B/0.6B) / SenseVoice / Whisper"]
        B --> D["⏱️ 时间轴多模态对齐<br/>将 [SLIDE k @ HH:MM:SS] 内嵌进 [R###]<br/>产出 aligned/*.md + manifest.json (含异常体检)"]
        C --> D
    end

    subgraph S2["🧪 阶段二：蒸馏 (Distillation · AI 把信息拿来用)"]
        direction LR
        E["🔌 可选 MCP / 本地补充<br/>eLearning 课件 · 作业 · 考务 · 真题"] -.-> F
        F["🤖 多 Agent 跨讲并行精读<br/>按模块/主讲逐行通读 aligned/*.md<br/>视觉复核 diagram 关键图表<br/>消解跨讲矛盾 + 揪出全部勘误"] --> G["📦 标准四件套交付<br/>1. AI上下文.md (给 AI 戴紧箍咒)<br/>2. 期末考试TIP.md (先砍 30%-40% 不考)<br/>3. 规范重命名转译稿.zip<br/>4. 课件与资料/ (含缺漏审计)"]
    end

    D ==> F
```

---

## 🏫 复旦 iCourse 原生支持与账号绑定指南

`Course Distill` 内置了完整脱耦的 **复旦智慧教学平台（`icourse.fudan.edu.cn`）采集适配器**，同时通过 `fetch-local` 完美兼容任意其他高校/网课本地音视频。

### ✨ 复旦 iCourse 专属原生能力
- **校内直连 / 校外 WebVPN 全自动切换**：默认 `access_mode: "auto"`，自动探测当前网络环境；在宿舍/教室直连校园网免代理，出校自动切复旦 WebVPN 隧道（也可手动锁死 `direct` 或 `webvpn`）。
- **UIS 统一身份认证 + TOTP 2FA 自动登录**：完整支持复旦 CAS RSA 加密登录；如已开启 UIS 身份验证器二次验证，录入 Base32 `otp_secret` 后自动生成动态验证码，全程无人值守。
- **课表拉取与多学期回溯**：`course-distill list-courses` 自动读取当前学期已选课程及有回放讲次；传 `--term-offset 1` / `2` 可直接拉取过往学期的课程。
- **AAC-Range 无损纯音频抽取（省流 10×–30×）**：通过 HTTP Range 精确读取 MP4 索引并仅抽取音频帧（100 分钟大课仅约 **40–90 MB**，告别下载 1.5 GB 整集视频），内置立体声反相相位检测自动修复录播无声故障，遇 CDN 抖动自动 `aac_auto → aac_auto → mp4` 3 次重试自愈。
- **教室 PPT 自动抓取与异常体检**：并行拉取全部课堂 PPT 翻页抓拍，自动剔除黑屏/桌面/广告垃圾帧与渐进动画冗余页，并在 `manifest.json` 中自动标记 `no_or_low_ppt_capture`（如教室录屏 `NO SIGNAL`）或异常短音频。
- **可选联动校园 MCP（如 `fudan-campus`）**：每个账号可独立配置 `mcp_enabled` 开关。开启后，在阶段二（蒸馏）可由 AI 顺手拉取 eLearning 官方课件、作业、教学大纲与考务通知，与 iCourse 录播交叉核验；关闭则作为纯独立 iCourse 账号运行。

### 🔐 账号绑定方式（3 种方式，凭据绝不入库）

#### 方式 1（推荐）：交互式加密绑定（`course-distill login`）
一条命令安全录入账号，密码输入全程不回显，自动加密存储到**仓库目录之外**：
```powershell
# 绑定默认主账号（account1）
course-distill login

# 按提示依次填入：
#   Student ID (学号): <你的学号>
#   UIS Password (密码，输入不回显): <UIS 密码>
#   TOTP 2FA Secret (可选，直接回车跳过): <身份验证器 Base32 密钥，未开 2FA 直接回车>
#   Enable VPS fudan-campus MCP hook for this account? [y/N]: <是否关联 eLearning MCP>
#   Default output directory (可选，直接回车跳过): <默认输出目录>
```
- **Windows 存储机制**：使用当前系统用户 **DPAPI (`CryptProtectData`)** 加密存于 `%LOCALAPPDATA%\Course_Distill\accounts.private`（其他用户/其他电脑无法解密）。
- **macOS / Linux 存储机制**：存于 `~/.config/course_distill/accounts.private`（目录 `0700`、文件 `0600` 严格权限隔离）。

#### 方式 2（可选）：多账号独立隔离绑定
大多数用户只需一个默认 `account1`。如需隔离多个账号（例如同时管理主修与辅修、或帮同学整理不同专业课，且只给主账号开启 MCP）：
```powershell
# 绑定第二个账号（名称可自定义，如 account2）
course-distill login --account account2

# 查看所有已绑定账号的就绪状态、凭据来源与 MCP 开关
course-distill accounts

# 使用指定账号查课表与提取课程
course-distill list-courses --account account2
course-distill fetch-course --account account2 --course-id <COURSE_ID> --out ".\outputs\course_x"
```

#### 方式 3（进阶/迁移）：本地配置文件或旧版迁移
- **本地 JSON 配置**：复制 [`config/accounts.example.json`](./config/accounts.example.json) 为 `config/accounts.local.json`（已被 `.gitignore` 严格忽略），可在其中自定义 `access_mode`（`auto` / `direct` / `webvpn`）、`mcp_enabled`、`mcp_server`、`default_output_dir` 等字段。
- **从旧版 `iCourseNotes` 一键迁移**：如果此前用过旧版 DPAPI 凭据库，直接运行 `course-distill migrate-secrets` 即可无痛导入独立凭据库。

> 💡 **如何获取 TOTP 2FA Secret？** 在复旦 UIS 安全设置绑定「身份验证器 App」时，点击「无法扫描二维码 / 手动输入」即可看到一串字母数字组成的 Base32 密钥；填入 `otp_secret` 后即可全自动通过二次认证。若账号未开启 2FA，直接回车留空即可。

---

## ⚙️ 阶段一：提取（Extraction）—— 本地算力榨取无损语料

语音转写和 OCR 都在本机执行。你可以自己运行，也可以让有终端权限的 AI Agent 启动、跟踪进度、排查失败并验收。CLI 本身不会启动 AI，使用云端 Agent 监管时会产生相应的模型用量。

### 1. 核心亮点：时间轴多模态对齐（`aligned/*.md`）
过去语音转译稿和 PPT OCR 是割裂的两个文件——老师在录音里说**「看这一页中间这个表，考试一定考」**时，AI 根本不知道老师指的哪一页。

提取阶段自动将课堂 PPT 翻页精确秒数 `created_sec` 与语音段落 `[R###]` 做**时间轴内联融合**，并自动合并渐进式动画页（`dedup_text_subset`，省去 30%–50% 冗余 Token）、为图示/公式页打视觉复核标记：

```markdown
> **[SLIDE 21 @ 00:52:04]** 细胞凋亡（Apoptosis）与细胞坏死（Necrosis）的比较 🖼️[图示/公式密集页，可视觉复核]
> 凋亡：单个细胞、皱缩、膜完整凋亡小体、180-200bp DNA ladder、Caspase 耗 ATP、无炎症
> 坏死：成群细胞、肿胀、膜破裂、DNA smear、不耗 ATP、剧烈炎症

[R029] (00:51:46-00:53:40) 这里呢是这个凋亡和坏死之间的比较表，大家一定要重点掌握……
```

新转写把切片时间保存在 `transcripts/*.timing.json`。如果老师在一段话中间翻页，对齐稿会在附近的切片边界拆段，各段沿用同一编号。翻回旧页时会插入「翻回此页」标记。重新运行 `align` 时保留同名时间文件即可复用切片。旧稿没有切片时间，只能整段对齐。

### 2. 预取与断点续跑
- **严格 1-ahead 重叠预取**：GPU 转译第 $N$ 讲时，后台单预取通道刚好并行完成第 $N+1$ 讲的 PPT 下载、多进程 CPU OCR 与音频拉取，消除双线程抢核与并发打爆 CDN 风险。
- **音频下载重试**按 `aac_auto → aac_auto → mp4` 最多尝试三次。在线提取连续三讲失败且还有后续讲次时暂停。本地提取遇到坏文件会继续处理后面的文件。
- **断点续传与增量提取**：已完成的单讲转译稿与 PPT OCR 自动命中缓存，支持 `--lectures "35,36"` 只提取最新新增讲次。
- **缓存校验**会排除空转写。本地录音按路径、文件大小和修改时间判断是否变化。在线补跑时，若其他已登记讲次的转写丢失，清单会标出 `MissingTranscript`，用 `--lectures` 补齐对应讲次即可。若原清单已损坏，请先恢复清单或改用新输出目录。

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

安装向导会探测硬件并匹配 CUDA 或 ONNX 引擎。Apple Silicon 和纯 CPU 设备默认使用 SenseVoice。

```powershell
# 1. 查看为你这台电脑自动匹配的档位、依赖安装与模型预拉取方案（演练模式，不动环境）
course-distill setup

# 2. 一键自适应部署：自动装匹配依赖 + 按档位从国内 ModelScope 自动预下载对应 ASR 模型（真·开箱即用！）
course-distill setup --apply

# 3. 单独检查或预下载指定引擎模型（如额外预装纯英文 whisper-turbo 或纯 CPU sensevoice-onnx）
course-distill download-models --check
course-distill download-models --engine sensevoice-onnx

# 4. 环境全面体检（检查 ffmpeg、CUDA/ONNX、模型缓存状态、国内 ModelScope 测速与账号状态）
course-distill doctor
```

| 自动识别档位 | 适用设备 | 默认引擎与策略 | 100 分钟大课提取耗时 |
| :--- | :--- | :--- | :---: |
| **Tier 1 (`cuda_high`)** | NVIDIA ≥12 GB（RTX 3060 12G / 4080 / 4090 / 5080+） | `Qwen3-ASR-1.7B` BF16 `B=16`（自动匹配 `cu128` / `cu124`）+ 多进程 CPU OCR | **~1.8–2.2 分钟** |
| **Tier 2 (`cuda_mid`)** | NVIDIA 8 GB（RTX 4060 / 4070 / **5070 Laptop**） | `Qwen3-ASR-1.7B` BF16 `B=12`（实测物理甜点，6.51 GB 峰值显存）+ 8 进程 0 显存 OCR | **~2.4 分钟** |
| **Tier 3 (`cuda_low`)** | NVIDIA 4–6 GB（GTX 1650 / RTX 2060 / 3050 / 4050） | 自动切 **`Qwen3-ASR-0.6B`** BF16 `B=8`（~2.8 GB 峰值显存，绝不 OOM） | **~1.5–2.5 分钟** |
| **Tier 4 (`apple_silicon`)** | MacBook M1 / M2 / M3 / M4 | 自动走 `SenseVoice-ONNX`（零 CUDA 依赖，免装 PyTorch） | **~3–5 分钟** |
| **Tier 5 (`cpu_only`)** | 无独显轻薄本 / Intel & AMD 核显（Win / Linux） | **免装 5 GB PyTorch！** 自动走 `sherpa-onnx` **`SenseVoice-Small` INT8**（非自回归纯 CPU **15–30× 实时**） | **~4–6 分钟** |

> 🌐 **国内网络友好**：自动优先从 **ModelScope** 拉取模型权重，告别 HuggingFace 下载卡死；**通用本地源支持**：除复旦 iCourse 外，`fetch-local` 可直接提取**任何学校 / B站 / 网课的本地视频、录音与 PDF/PPTX**！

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

> **整学期端到端实测**：连续批量提取 15 讲 108 分钟医学大课（46.3 万字语音 + 892 页去重 PPT OCR + 时间轴对齐）均摊仅 **~3.7–4.2 分钟/讲**；加上阶段二多路并行 AI 精读蒸馏，~1 小时即可彻底吃透一门整学期专业课。

---

## 🚀 快速上手与高频实战命令

### 0. 一键部署与环境自检（首次运行一次）
```powershell
git clone https://github.com/Ykuang771/course-distill.git
cd course-distill
uv pip install -e .
course-distill setup --apply      # 自动按硬件装依赖 + 从 ModelScope 预拉取对应 ASR 模型（可加 --skip-models 跳过模型）
course-distill doctor             # 检查 ffmpeg、CUDA/ONNX、模型缓存与账号就绪状态
```

### 让 AI 跟到提取完成（推荐）

用能操作本机终端、等待长任务的 Agent 打开本仓库，替换课程名和目录后直接发给它这段话。

> 按仓库里的 `SKILL.md` 帮我提取《示例专业课》所有可回放讲次，写到 `./outputs/my_course`。请先自检，自己启动并持续跟进，遇到错误先定位原因，再用原目录补跑。完成后核对讲次、转写、PPT、对齐稿和 ZIP，列出缺讲及原因。这次只做提取。

本地录音可以把第一句换成「提取 `./recordings` 的全部录音和 `./slides` 的课件，写到 `./outputs/local_course`」。需要四件套时，把最后一句换成「验收后继续蒸馏」。保持 Agent 会话可运行。会话中断后，先确认原进程是否仍在运行，同一目录只启动一个提取任务。

运行中可以在另一个终端查看进度。

```powershell
course-distill status --out ".\outputs\my_course"
```

- `run.completed`、`run.failed`、`run.pending` 分别列出本次已完成、失败和还没出结果的讲次。如果第 1 至 3 讲连续失败，第 4、5 讲因提前停止未处理，补跑时要覆盖全部 5 讲。
- 进度在进入讲次循环和每讲结束时更新。检查进程和日志才能判断任务是否还在运行。`run.finalized` 表示本次已收尾，仍要检查 `failed_lectures` 和 `stopped_early`。旧版清单会显示 `run: null`。
- `fetch-course` 和 `fetch-local` 在清单中仍有失败讲次时返回退出码 1。修复根因后用相同参数、相同输出目录重跑即可复用已完成的转写。在线增量更新会保留其他可回放讲次的记录，单独补跑时也要检查本次范围之外的历史失败。

### ⚙️ 阶段一：提取（Extraction · CLI 产出标准语料）
```powershell
# 1) 复旦 iCourse 在线课程提取（绑定账号 → 查课表 → 批量提取+对齐）
course-distill login
course-distill list-courses                           # 当前学期；加 --term-offset 1 查上学期
course-distill fetch-course --course-id <COURSE_ID> --out ".\outputs\my_course"

# 2) 增量更新（只补提最新两讲，已有讲次自动跳过）+ 顺带提取本地官方课件
course-distill fetch-course --course-id <COURSE_ID> --lectures "35,36" --courseware-dir ".\slides" --out ".\outputs\my_course"

# 3) 英文课程（Whisper 需要 CUDA，默认自动识别语言。Qwen 默认中文，SenseVoice 始终自动识别）
uv pip install -e ".[whisper]"                       # Whisper 为可选引擎，首次使用前安装
course-distill fetch-course --course-id <COURSE_ID> --engine whisper-turbo --language en --out ".\outputs\en_course"

# 4) 通用本地模式（任何高校 / B站 / 考研网课：本地音视频 + PDF/PPTX）
course-distill fetch-local --media ".\recordings" --slides ".\slides" --title "MyCourse" --out ".\outputs\my_course"

# 5) 独立工具：单提 PDF/PPTX，或对已有转译稿 + PPT OCR 补做时间轴对齐
course-distill extract-slides --input ".\slides" --out ".\outputs\my_course\courseware_text"
course-distill align --transcripts ".\transcripts" --ppt-ocr ".\ppt_ocr" --out ".\aligned"
```

### 🧪 阶段二：蒸馏（Distillation · AI Agent 把语料拿来用）
将 [SKILL.md](./SKILL.md) 与 [references/](./references) 放入你的全局 Skills 目录后，在任意 AI Agent 对话里一句话即可调用：

- **一站式「提取 + 蒸馏」**：
  > 「用 `course-distill` 提取并蒸馏我的《示例专业课》，不要复习计划，尽量减负，四件套输出到指定目录。」
- **仅跑「提取」（挂机批量转 / 期末增量补提）**：
  > 「用 `course-distill` 仅做提取：检查《示例专业课》有没有新增未转录讲次，把 OCR、转译和时间轴对齐稿补齐。」
- **仅跑「蒸馏」（复用已有提取语料 / 塞入真题重蒸馏）**：
  > 「`.\outputs\my_course` 已经提取好了，直接执行 `course-distill` 蒸馏阶段，结合我放进去的官方课件和往年真题生成 AI 上下文和期末 TIP。」

> 💡 **Windows 共享 PyTorch 省空间贴士**：把环境变量 `UV_CACHE_DIR` 设到与代码同盘（如 `D:\.uv-cache`），`uv` 会自动使用 NTFS 硬链接，多个项目共享**唯一一份** PyTorch 物理文件，零额外磁盘占用。

---

## ❓ 常见问题排查（FAQ）

<details>
<summary><b>1. 某讲教室录屏黑屏 / <code>NO SIGNAL</code> 没抓到 PPT 画面怎么办？</b></summary>

`manifest.json` 会在 `extraction_anomalies` 中自动标出 `no_or_low_ppt_capture`。该讲的音频转译依然 100% 完整，蒸馏阶段会直接用语音还原考点，并在 `课件缺漏与核查清单.md` 中提醒你从教学平台补下该讲原 PPT 核图。
</details>

<details>
<summary><b>2. 为什么我的某门课在 <code>list-courses</code> 里查不到？</b></summary>

- 若为往期课程，请加 `--term-offset 1`（上学期）或 `2`（上上学期）；
- 部分实验课、解剖实训课或未配备录播设备的教室本身不在 iCourse 录播系统中，这类课程可改用 `course-distill fetch-local` 处理手动录音/录屏与课件。
</details>

<details>
<summary><b>3. 提示 <code>ffmpeg not found</code> 或 RTX 50 系显卡 CUDA 报错？</b></summary>

运行 `course-distill doctor` 可一键诊断缺失项：
- Windows 装 ffmpeg：`winget install Gyan.FFmpeg`（macOS：`brew install ffmpeg`）；
- RTX 50 系（Blackwell `sm_120`）需要 `cu128` 版 PyTorch，`course-distill setup --apply` 会自动识别算力版本并拉取对应的 `cu128` / `cu124` wheel。
</details>

<details>
<summary><b>4. 为什么不直接抓平台自带的官方字幕？</b></summary>

实测在线平台机翻字幕对中英混杂专业术语的误识率超过 40%，且经常漏掉老师压低声音补充的考务/划重点内容，直接拿去备考极易背错；本地 `Qwen3-ASR` 配合本讲 PPT 术语表注入后几乎零幻觉。
</details>

<details>
<summary><b>5. 为什么仓库本身不直接打包 3.4 GB 的大模型文件？</b></summary>

仓库仅随仓附带 1.8 MB 的通用 `silero_vad.onnx`（OCR 权重由 `rapidocr-onnxruntime` 安装包自带），这样 `git clone` 几秒完成，且不会让轻薄本用户被迫拉取 3.4 GB 的 GPU 权重。运行 `course-distill setup --apply` 或 `course-distill download-models` 会自动按你的硬件档位，优先从国内 **ModelScope**（自动断点续传+完整性校验，失败自动回退 HuggingFace/GitHub）一键预下载唯一需要的那一个 ASR 模型。
</details>

---

## 🔒 隐私与安全
- **零明文凭据入库**：`.gitignore` 严格排除 `config/accounts.local.json`、`.env*`、`*.private`、原始音视频（`.raw/.wav/.mp4`）与课程产物。
- **跨平台独立加密存储**：Windows 使用当前用户 **DPAPI (`CryptProtectData`)** 加密存于 `%LOCALAPPDATA%\Course_Distill\accounts.private`；macOS/Linux 存于 `~/.config/course_distill/accounts.private`（`0600` 权限）。
- **自动清理大体积缓存**：每讲提取完成后默认自动释放临时 `.raw` 音频（如需保留可加 `--keep-audio`），彻底告别几十 GB 硬盘垃圾。

---

## 📁 项目结构
```text
Course_Distill/
├── SKILL.md                      # AI Agent Skill 入口：清晰拆分为「阶段一：提取」+「阶段二：蒸馏」
├── pyproject.toml                # 轻量核心依赖 + 按硬件分组的可选依赖 (qwen/whisper/mlx)
├── config/
│   └── accounts.example.json     # 账号、WebVPN 模式与可选 MCP 配置模板
├── assets/models/
│   └── silero_vad.onnx           # 原生 C++ Silero VAD 语音活动检测模型
├── course_distill/               # 【阶段一 · 提取引擎】
│   ├── cli.py                    # CLI：[Setup] setup/download-models/doctor/login/accounts | [Extract] list-courses/fetch-course/fetch-local/extract-slides/align
│   ├── hardware.py               # 五档跨平台硬件探测 (NVIDIA 12G/8G/4-6G | Apple Silicon | CPU-Only)
│   ├── setup_wizard.py           # 硬件自适应安装器、环境体检 doctor 与交互式 login
│   ├── accounts.py               # 跨平台加密凭据管理（单账号默认 + 可选多账号隔离 + 旧版迁移）
│   ├── mcp_bridge.py             # 可插拔外部 MCP 桥接接口（按账号独立开关）
│   ├── pipeline.py               # 1-ahead 重叠提取流水线（3x 音频重试/MP4 回退 + 异常体检）+ 本地源入口
│   ├── icourse/                  # 独立脱耦的复旦 UIS CAS 2FA / WebVPN / iCourse / AAC-Range 层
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
