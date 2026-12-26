"""
src/reviewer_agent.py
AI-PVT-Reviewer v0.3 完整端到端 CLI：
  Python 确定性真值引擎 -> Domain Physics RAG 注入 -> Reviewer Agent (v1)
  -> Tier-1 代码 Eval (6项) + Tier-2A 硬事实护栏 + Tier-2B 异构物理裁判 (LLM-as-a-Judge)
  -> Reflection 反思重写 (v2) -> 双层复审与 Markdown 报告输出
"""

import argparse
import json
import os
import sys
from pathlib import Path

from src.pvt_engine import (
    PVTReviewReport,
    PhysicsJudgeResult,
    audit_llm_report,
    build_ground_truth_packet,
    quick_physics_lint,
)
from src.rag_retriever import (
    build_query_from_truth,
    format_rag_context,
    retrieve_physics_cards,
)

DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "cmos_clock_physics_cards.json"

PHYSICS_RUBRIC = """
你是拥有 15 年流片经验的 IEEE JSSC 级别模拟与高速时钟电路审稿人（LLM-as-a-Judge）。
请严格对照下方已检索的【半导体物理铁律】按 4 个维度挑刺打分（1~5 分）：
1. CMOS 工艺角定义与 P/N 驱动因果一致性（严查 fs=Fast NMOS/Slow PMOS 是否写反、严查“减小 PMOS 补偿 PMOS 弱驱动”类因果倒置、检查两级反相器极性抵消与偶/奇数级反相器极性）；
2. 互连寄生参数（R vs Cg vs Cc）物理准确性（加宽线宽降串联电阻 R 但增大对地电容 Cg，降密勒耦合 Cc 靠增大 spacing/shielding）；
3. PVT + 串扰失效机理严谨度（Level 6/7 无缓冲 + opposite 2x 密勒耦合 + fs/高温/高压叠加）；
4. 改版方案可执行性与跨 Corner 权衡（面积/功耗及对 ss/-40C、sf 角副作用）。
严苛判据：存在任何 1 条物理事实错误、因果倒置或极性错误，overall_physics_score <= 3 且 passed = false。
"""


def format_report_text(report: PVTReviewReport) -> str:
    lines = [
        f"verdict={report.overall_verdict}, best_id={report.best_candidate_id}, worst_case={report.worst_pixel_case}",
        f"总结：{report.executive_summary}",
        "主导物理机理：",
        *[f"- {p}" for p in report.dominant_failure_physics],
        "改版动作：",
    ]
    for idx, f in enumerate(report.actionable_fixes, start=1):
        lines.append(f"{idx}. [{f.target_scope}] 根因：{f.physical_reason}｜改动：{f.concrete_change}｜效果：{f.expected_impact}")
    return "\n".join(lines)


def call_reviewer(client, model: str, truth: dict, rag_context: str) -> PVTReviewReport:
    schema = json.dumps(PVTReviewReport.model_json_schema(), ensure_ascii=False, indent=2)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是资深高速时钟分发 Sign-off Reviewer Agent。\n"
                    "铁律：\n"
                    "1. 严禁自算或编造数字，所有数值与工况名必须直接引用输入 Python 真值 JSON；\n"
                    "2. 若 best_pixel_passed 为 false，overall_verdict 必须为 'FAIL'；\n"
                    "3. 严格遵守以下领域物理知识卡，绝不写反工艺角定义、逻辑极性或驱动因果！\n\n"
                    f"{rag_context}\n\n"
                    f"仅输出符合以下 Pydantic Schema 的 JSON：\n{schema}"
                ),
            },
            {
                "role": "user",
                "content": "请对以下 PVT 签核数据包生成结构化诊断与改版建议：\n" + json.dumps(truth, ensure_ascii=False, indent=2),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    return PVTReviewReport.model_validate_json(resp.choices[0].message.content)


def call_physics_judge(client, model: str, report_text: str, rag_context: str) -> tuple[PhysicsJudgeResult, list[str]]:
    """Tier-2A 硬事实护栏 + Tier-2B LLM-as-a-Judge（硬事实若命中，强制覆盖 passed=False）。"""
    schema = json.dumps(PhysicsJudgeResult.model_json_schema(), ensure_ascii=False, indent=2)
    hard_lint_hits = quick_physics_lint(report_text)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": PHYSICS_RUBRIC + f"\n\n{rag_context}\n\n仅输出符合以下 Schema 的 JSON：\n{schema}",
            },
            {
                "role": "user",
                "content": (
                    f"Tier-2A 硬事实护栏扫描结果（若非空则必须计入严重物理漏洞）：\n"
                    f"{json.dumps(hard_lint_hits, ensure_ascii=False)}\n\n待审报告：\n{report_text}"
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    judge = PhysicsJudgeResult.model_validate_json(resp.choices[0].message.content)

    # Hard Fact Guard Override：防止同模型裁判“放水”，只要确定性物理护栏命中，强制判 FAIL！
    if hard_lint_hits:
        judge.passed = False
        judge.overall_physics_score = min(judge.overall_physics_score, 3)
        for hit in hard_lint_hits:
            if hit not in judge.critical_physics_flaws:
                judge.critical_physics_flaws.insert(0, hit)

    return judge, hard_lint_hits


def call_reflection(
    client, model: str, truth: dict, rag_context: str, prev_text: str, judge: PhysicsJudgeResult
) -> PVTReviewReport:
    schema = json.dumps(PVTReviewReport.model_json_schema(), ensure_ascii=False, indent=2)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "你处于 Reflection 反思修正阶段。保持所有 Python 真值数字零误差，"
                    "严格遵守以下半导体物理铁律并逐条修复审稿裁判指出的漏洞：\n\n"
                    f"{rag_context}\n\n"
                    f"仅输出符合以下 Schema 的 JSON：\n{schema}"
                ),
            },
            {
                "role": "user",
                "content": (
                    "【Python 真值】\n" + json.dumps(truth["global_summary"], ensure_ascii=False, indent=2)
                    + "\n【上一版报告】\n" + prev_text
                    + "\n【裁判批注与修改指令】\n" + json.dumps(judge.model_dump(), ensure_ascii=False, indent=2)
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.15,
    )
    return PVTReviewReport.model_validate_json(resp.choices[0].message.content)


def save_final_markdown(
    out_path: Path,
    truth: dict,
    rag_cards: list[dict],
    report_v1: PVTReviewReport,
    t1_v1: list[dict],
    judge_v1: PhysicsJudgeResult,
    report_final: PVTReviewReport,
    t1_final: list[dict],
    judge_final: PhysicsJudgeResult,
    reflected: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gs = truth["global_summary"]
    lines = [
        f"# AI-PVT-Reviewer v0.3 自动签核报告（Candidate ID = {report_final.best_candidate_id}）",
        "",
        f"- **签核结论**：`{report_final.overall_verdict}` | Trunk PASS=`{report_final.trunk_passed}` | Pixel PASS=`{report_final.pixel_passed}` | Slew>400ps=`{report_final.slew_warning_triggered}`",
        f"- **精确余量**：Trunk `err={gs['best_trunk_err_pp']}%`（余量 `+{gs['best_trunk_margin_pp']}%`）；Pixel `err={gs['best_pixel_err_pp']}%`（超标 `{gs['best_pixel_margin_pp']}%`）；End Slew=`{gs['best_pixel_end_slew_ps']} ps`",
        f"- **Domain RAG 注入知识卡**：`{', '.join(c['id'] + ':' + c['title'] for c in rag_cards)}`",
        "",
        "## 一、双层 Eval + 硬事实护栏表现",
        "",
        "| 阶段 | Tier-1 代码 Eval | Tier-2 物理裁判分 | 物理审校状态 | 严重物理漏洞数 |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| v1 初稿（RAG 已注入） | {sum(c['passed'] for c in t1_v1)}/{len(t1_v1)} PASS | **{judge_v1.overall_physics_score}/5** | {'✅ PASS' if judge_v1.passed else '❌ FAIL'} | {len(judge_v1.critical_physics_flaws)} |",
    ]
    if reflected:
        lines.append(
            f"| v2 Reflection 修正版 | {sum(c['passed'] for c in t1_final)}/{len(t1_final)} PASS | **{judge_final.overall_physics_score}/5** | {'✅ PASS' if judge_final.passed else '❌ FAIL'} | {len(judge_final.critical_physics_flaws)} |"
        )
    lines.extend(["", "## 二、最终签核结论", report_final.executive_summary, "", "## 三、主导失效物理机理"])
    lines.extend([f"- {p}" for p in report_final.dominant_failure_physics])
    lines.extend(["", "## 四、下一轮可执行改版动作"])
    for idx, fix in enumerate(report_final.actionable_fixes, start=1):
        lines.extend(
            [
                f"### {idx}. {fix.target_scope}",
                f"- **物理根因**：{fix.physical_reason}",
                f"- **具体改动**：{fix.concrete_change}",
                f"- **预期效果与代价**：{fix.expected_impact}",
                "",
            ]
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-PVT-Reviewer v0.3: Ground-Truth + Domain RAG + Dual-Tier Eval + Reflection")
    parser.add_argument("--data-dir", default="demo_data", help="PVT 数据目录（默认使用脱敏 demo_data）")
    parser.add_argument("--kb", default=str(DEFAULT_KB_PATH), help="半导体物理知识卡 JSON 路径")
    parser.add_argument("--top-k", type=int, default=6, help="RAG 注入的知识卡数量")
    parser.add_argument("--judge-model", default=None, help="可选异构裁判模型名（默认读 LLM_JUDGE_MODEL 或同 LLM_MODEL）")
    parser.add_argument("--dry-run", action="store_true", help="仅跑 Tier-1 真值引擎 + Domain RAG 检索自检（无需 API Key）")
    parser.add_argument("--run", action="store_true", help="跑完整 RAG + Reviewer + Dual-Tier Eval + Reflection 闭环")
    parser.add_argument("--out", default="outputs/pvt_review_final.md", help="输出 Markdown 报告路径")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not (data_dir / "corners.csv").exists():
        print(f"[错误] 未找到 {data_dir / 'corners.csv'}，请先运行：python generate_demo_data.py")
        sys.exit(1)

    truth = build_ground_truth_packet(data_dir)
    rag_query = build_query_from_truth(truth)
    rag_cards = retrieve_physics_cards(rag_query, Path(args.kb), top_k=args.top_k)
    rag_context = format_rag_context(rag_cards)

    if args.dry_run or not args.run:
        print("=" * 68)
        print(f"AI-PVT-Reviewer v0.3 | 真值引擎 + Domain RAG 检索自检 (--dry-run)")
        print("=" * 68)
        print(json.dumps(truth["global_summary"], ensure_ascii=False, indent=2))
        print(f"\n自动构造 RAG 检索词：{rag_query}")
        print(f"命中 Top-{len(rag_cards)} 半导体物理知识卡：")
        for c in rag_cards:
            print(f"  - [{c['id']}] {c['title']} (score={c['score']}, hits={c['matched_keywords']})")
        print("\n自检全部通过！加 --run 可启动完整 RAG + 双层 Eval + 硬事实护栏 + Reflection 闭环。")
        return

    from openai import OpenAI

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("LLM_MODEL", "deepseek-chat")
    judge_model = args.judge_model or os.getenv("LLM_JUDGE_MODEL") or model
    if not api_key:
        print('[错误] 请先设置环境变量：$env:LLM_API_KEY="你的Key"')
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=base_url)

    print(f"[0/4] Domain RAG 已检索注入 {len(rag_cards)} 张半导体物理知识卡：{[c['id'] for c in rag_cards]}")
    print(f"[1/4] Reviewer ({model}) 生成 v1 结构化签核报告...")
    v1 = call_reviewer(client, model, truth, rag_context)
    t1_v1 = audit_llm_report(v1, truth)
    print(f"  -> Tier-1 代码 Eval: {sum(c['passed'] for c in t1_v1)}/{len(t1_v1)} PASS")

    print(f"[2/4] Tier-2 物理裁判 ({judge_model}) + 硬事实护栏审校 v1...")
    v1_text = format_report_text(v1)
    j1, h1 = call_physics_judge(client, judge_model, v1_text, rag_context)
    print(f"  -> Tier-2 物理分: {j1.overall_physics_score}/5 | passed={j1.passed} | 硬护栏命中={len(h1)} | 漏洞数={len(j1.critical_physics_flaws)}")

    v_final, t1_final, j_final, reflected = v1, t1_v1, j1, False
    if not j1.passed:
        reflected = True
        print(f"[3/4] 触发 Reflection 反思重写 v2 ({model})...")
        v_final = call_reflection(client, model, truth, rag_context, v1_text, j1)
        t1_final = audit_llm_report(v_final, truth)
        print(f"  -> v2 Tier-1 代码 Eval: {sum(c['passed'] for c in t1_final)}/{len(t1_final)} PASS")
        print(f"[4/4] Tier-2 物理裁判 ({judge_model}) + 硬事实护栏复审 v2...")
        j_final, h2 = call_physics_judge(client, judge_model, format_report_text(v_final), rag_context)
        print(f"  -> v2 Tier-2 物理分: {j_final.overall_physics_score}/5 | passed={j_final.passed} | 硬护栏命中={len(h2)} | 漏洞数={len(j_final.critical_physics_flaws)}")
    else:
        print("[3/4] 注入 Domain RAG 后，v1 一次性通过双层审校与硬事实护栏！")

    out_path = Path(args.out)
    save_final_markdown(out_path, truth, rag_cards, v1, t1_v1, j1, v_final, t1_final, j_final, reflected)
    print(f"\n最终签核报告已保存至：{out_path}")


if __name__ == "__main__":
    main()
