# AI-PVT-Reviewer

> **面向高速时钟分发与模拟/定制 IC Sign-off 的「确定性判卷 + 双层 Eval + Reflection 反思」智能审查 Agent**  
> *Deterministic PVT Ground-Truth Engine + Dual-Tier Eval (Code Eval & Semiconductor Physics LLM-as-a-Judge) + Reflection Loop*

---

## 一、项目背景与解决的核心痛点

在芯片流片前的全 PVT（Process / Voltage / Temperature）与多串扰场景签核阶段，工程师常常面对数万行 Corner 仿真数据。若直接把原始数据交给通用大语言模型（LLM）做审查，会出现两类致命工程隐患：

1. **数值与余量幻觉**：LLM 心算余量出错、混淆倍数与差值、漏报最差 Corner 或把部分失效误判为 `PASS`。
2. **电路物理因果倒置**：即使数值全对，LLM 仍可能在自然语言改版建议中写出物理自相矛盾的结论（例如一边说 `fs` 角 PMOS 弱驱动，一边建议“减小 PMOS 宽度来补偿 PMOS 驱动不足”；或把“加宽金属线宽降串联电阻 $R$”混同于“降线间密勒耦合电容 $C_c$”）。

**`AI-PVT-Reviewer`** 通过 **确定性计算与大模型推理彻底解耦 + 双层自动评测（Dual-Tier Eval）+ 反思重写（Reflection）** 解决上述问题。

---

## 二、系统架构

```mermaid
flowchart LR
    DATA[PVT 仿真数据<br/>ranking / sizes / corners CSV] --> ENG[Python 确定性真值引擎<br/>精准算余量/失效分布/串扰量化]
    ENG --> RAG[Domain Physics RAG<br/>按失效特征检索 CMOS 物理知识卡]
    ENG --> REV[Reviewer Agent<br/>Pydantic Structured Output JSON]
    RAG --> REV
    REV --> T1[Tier-1 代码级 Eval<br/>6 项真值硬断言校验]
    REV --> T2A[Tier-2A 硬事实护栏<br/>拦截 fs 写反 / 奇偶极性 / 因果倒置]
    REV --> T2B[Tier-2B 物理裁判 LLM-as-a-Judge<br/>支持 --judge-model 异构强模型]
    T2A -->|命中直接强制 FAIL| REF[Reflection 反思重写 Agent<br/>保留真值 + 修复物理因果]
    T2B -->|score < 4| REF
    REF --> T1
    REF --> T2A
    REF --> T2B
    T2B -->|PASSED & 0 硬事实违规| OUT[最终 Sign-off 签核报告<br/>Markdown + Eval 评分卡]
```

---

## 三、核心实测消融实验（v0.1 → v0.2 → v0.3 演进对比）

在 45 PVT × 9 场景时钟树签核数据集上完整验证了「确定性真值引擎 + Domain Physics RAG + 双层 Eval + 硬事实护栏 + Reflection」的递进效果：

| 版本 / 策略 | Tier-1 代码 Eval | Tier-2 物理裁判分 | 物理审校状态 | 严重物理漏洞数 | 关键工程洞察 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **v0.1 单轮生成（无 RAG）** | 6 / 6 PASS | **2 / 5** | ❌ FAIL | 4 | 数值零幻觉，但出现 P/N 因果倒置、加宽线宽降 $C_c$ 混淆 |
| **v0.2 Reflection 反思（无 RAG）** | 6 / 6 PASS | **4 / 5** | ✅ PASS | 0（暴露同模型盲区） | 反思修掉主要漏洞，但人工红队仍抓出同模型裁判漏放的 `fs` 定义写反与奇偶极性错误 |
| **v0.3 Domain RAG + 硬事实护栏** | **6 / 6 PASS** | **5 / 5**（v1 一次通关） | ✅ PASS | **0** | 注入 6 张 CMOS 物理知识卡 + 否定词/分句正则护栏（0 误杀、3/3 拦截），**首轮即达满分并省去额外反思 Token** |

---

## 四、项目结构（遵循 `hello-agents/Co-creation-projects` 标准）

```text
AI-PVT-Reviewer/
├── README.md                 # 项目说明、架构图与实测指标
├── requirements.txt          # Python 依赖清单
├── .env.example              # OpenAI 兼容 API 环境变量模板
├── .gitignore                # 严防 .env 与 Foundry PDK (*.scs/*.gds等) 误提交
├── generate_demo_data.py     # 一键生成 100% 脱敏合成演示数据（4,860 行 PVT 工况）
├── demo_data/                # 公开合成数据集（无任何保密工艺信息）
├── knowledge/
│   └── cmos_clock_physics_cards.json  # 6 张精选 CMOS 工艺/极性/寄生/签核物理知识卡
└── src/
    ├── pvt_engine.py         # Tier-1 确定性真值引擎 + 6 项代码 Eval + Tier-2A 硬事实护栏
    ├── rag_retriever.py      # 轻量零依赖 Domain RAG 知识卡检索器
    └── reviewer_agent.py     # RAG + Reviewer + 异构物理裁判 + Reflection 反思端到端 CLI
```

---

## 五、快速开始（30 秒跑通）

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 生成脱敏公开演示数据、运行自动化单元测试与本地自检
```bash
python generate_demo_data.py
python -m unittest discover -s tests -v
python -m src.reviewer_agent --data-dir demo_data --dry-run
```

### 3. 配置 OpenAI 兼容 API Key 运行完整双层 Eval + Reflection 闭环

**Windows PowerShell：**
```powershell
$env:LLM_API_KEY="sk-your-api-key"
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-chat"
python -m src.reviewer_agent --data-dir demo_data --run
```

**macOS / Linux：**
```bash
export LLM_API_KEY="sk-your-api-key"
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-chat"
python -m src.reviewer_agent --data-dir demo_data --run
```

运行完成后，最终签核与反思前后评分对比报告自动保存在 `outputs/pvt_review_final.md`。

---

## 六、数据合规与安全说明

- 本仓库内置的 `demo_data/` 由 `generate_demo_data.py` 100% 算法合成，**不包含任何 Foundry PDK 模型文件或实测流片数据**。
- `.gitignore` 已默认屏蔽 `.env` 及 `*.scs`、`*.sp`、`*.lib`、`*.oa`、`*.gds`、`private_data/` 等敏感文件，本地接入私有仿真数据时请直接通过 `--data-dir <本地私有目录>` 指定。
