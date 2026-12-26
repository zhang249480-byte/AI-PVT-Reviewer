"""
src/pvt_engine.py
确定性 PVT 签核真值引擎（Tier-1 Zero-Hallucination Engine）+ 6 项代码级 Eval 校验 + 轻量物理规则预扫描。
"""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DUTY_MIN_PCT = 49.0
DUTY_MAX_PCT = 51.0
DUTY_TARGET_PCT = 50.0
SLEW_ADVISORY_MAX_PS = 400.0
INVALID_SENTINELS = (-1.0, 101.0, 9999.0)


# ============================================================================
# Pydantic Schemas（强约束 JSON 输出结构）
# ============================================================================
class SizingFixAction(BaseModel):
    target_scope: str = Field(..., description="修改目标，如 Level 6-7 Pixel Buffers 或 M4 Spacing/Shielding")
    physical_reason: str = Field(..., description="基于 PVT / 串扰 / Slew 数据的物理根因")
    concrete_change: str = Field(..., description="可执行的具体参数修改方向（含大致幅度）")
    expected_impact: str = Field(..., description="预期对 duty error、slew 的改善及面积/功耗/跨角代价")


class PVTReviewReport(BaseModel):
    overall_verdict: Literal["PASS", "CONDITIONAL_PASS", "FAIL"] = Field(
        ..., description="整体签核结论（若 Pixel 不满足 49-51% 必须为 FAIL）"
    )
    best_candidate_id: int = Field(..., description="当前最优候选方案 ID（必须与 Python 真值一致）")
    trunk_passed: bool = Field(..., description="Trunk 是否全部满足 49-51% 占空比 Spec")
    pixel_passed: bool = Field(..., description="Pixel 是否全部满足 49-51% 占空比 Spec")
    slew_warning_triggered: bool = Field(..., description="是否存在 > 400 ps 的 Slew 告警")
    worst_pixel_case: str = Field(..., description="导致 Pixel 失效的最差 PVT+场景名")
    dominant_failure_physics: list[str] = Field(..., min_length=2, max_length=4)
    actionable_fixes: list[SizingFixAction] = Field(..., min_length=2, max_length=4)
    executive_summary: str = Field(..., description="120 字以内的中文签核总结")


class RubricScore(BaseModel):
    dimension: str = Field(..., description="物理审校维度")
    score_1_to_5: int = Field(..., ge=1, le=5)
    finding: str = Field(..., description="审校依据")


class PhysicsJudgeResult(BaseModel):
    overall_physics_score: int = Field(..., ge=1, le=5)
    passed: bool = Field(..., description="综合分 >= 4 且无严重物理漏洞时为 true")
    rubric_scores: list[RubricScore] = Field(..., min_length=4, max_length=4)
    critical_physics_flaws: list[str]
    revision_instructions: str


# ============================================================================
# Deterministic PVT Parser & Aggregator
# ============================================================================
def parse_case_name(case_str: str) -> dict:
    m = re.match(
        r"^(short|base|long)_(isolated|opposite|quiet)_([a-z]{2})_([\d.]+)V_(-?\d+)C$",
        case_str.strip(),
    )
    if not m:
        return {"length": "unknown", "coupling": "unknown", "process": "unknown", "vdd": "unknown", "temp": "unknown"}
    return {
        "length": m.group(1),
        "coupling": m.group(2),
        "process": m.group(3),
        "vdd": f"{m.group(4)}V",
        "temp": f"{m.group(5)}C",
    }


def load_ranking(data_dir: Path) -> list[dict]:
    with (data_dir / "ranking.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    parsed = []
    for r in rows:
        parsed.append(
            {
                "id": int(r["trunk_id"]),
                "trunk_fail": int(r["trunk_fail"]),
                "trunk_err_pp": round(float(r["trunk_err_pp"]), 4),
                "trunk_gate_um2": round(float(r["trunk_gate_um2"]), 3),
                "trunk_min_pct": round(float(r["trunk_min_pct"]), 4),
                "trunk_max_pct": round(float(r["trunk_max_pct"]), 4),
                "trunk_end_slew_ps": round(float(r["trunk_end_slew_ps"]), 2),
                "trunk_low_case": r["trunk_low_case"],
                "trunk_high_case": r["trunk_high_case"],
                "pixel_fail": int(r["pixel_fail"]),
                "pixel_err_pp": round(float(r["pixel_err_pp"]), 4),
                "pixel_gate_um2": round(float(r["pixel_gate_um2"]), 3),
                "pixel_min_pct": round(float(r["pixel_min_pct"]), 4),
                "pixel_max_pct": round(float(r["pixel_max_pct"]), 4),
                "pixel_end_slew_ps": round(float(r["pixel_end_slew_ps"]), 2),
                "pixel_path_slew_ps": round(float(r["pixel_path_slew_ps"]), 2),
                "pixel_low_case": r["pixel_low_case"],
                "pixel_high_case": r["pixel_high_case"],
            }
        )
    parsed.sort(key=lambda x: (x["pixel_fail"], x["pixel_err_pp"], x["trunk_err_pp"]))
    return parsed


def load_sizes_for_id(data_dir: Path, target_id: int) -> list[dict]:
    levels = []
    with (data_dir / "sizes.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["id"]) == target_id:
                p1, n1 = float(r["P1_total_um"]), float(r["N1_total_um"])
                levels.append(
                    {
                        "level": int(r["level"]),
                        "buffers": int(r["buffers"]),
                        "arm_um": float(r["arm_um"]),
                        "M4_um": float(r["M4_um"]),
                        "P1_um": p1,
                        "N1_um": n1,
                        "P2_um": float(r["P2_total_um"]),
                        "N2_um": float(r["N2_total_um"]),
                        "pn_ratio": round(p1 / n1, 2) if n1 > 0 else 0.0,
                        "parallel": int(r["parallel"]),
                    }
                )
    return levels


def analyze_corners_for_id(data_dir: Path, target_id: int) -> dict:
    total_cases = invalid_count = trunk_fail_cases = pixel_fail_cases = 0
    pixel_high_fails = pixel_low_fails = slew_over_400_cases = 0
    fail_by_process, fail_by_coupling, fail_by_length = Counter(), Counter(), Counter()
    fail_by_temp, fail_by_vdd = Counter(), Counter()
    err_by_coupling = defaultdict(list)
    worst_pixel_rows = []

    with (data_dir / "corners.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["id"]) != target_id:
                continue
            total_cases += 1
            t_lo, t_hi = float(r["trunk_lo"]), float(r["trunk_hi"])
            p_lo, p_hi = float(r["pixel_lo"]), float(r["pixel_hi"])
            p_slew, path_slew = float(r["pixel_slew"]), float(r["path_slew"])

            if any(v in INVALID_SENTINELS for v in (t_lo, t_hi, p_lo, p_hi, p_slew, path_slew)):
                invalid_count += 1
                continue

            p_err = max(abs(p_lo - DUTY_TARGET_PCT), abs(p_hi - DUTY_TARGET_PCT))
            meta = parse_case_name(r["case"])
            err_by_coupling[meta["coupling"]].append(p_err)

            if t_lo < DUTY_MIN_PCT or t_hi > DUTY_MAX_PCT:
                trunk_fail_cases += 1
            if max(p_slew, path_slew) > SLEW_ADVISORY_MAX_PS:
                slew_over_400_cases += 1

            if (p_lo < DUTY_MIN_PCT) or (p_hi > DUTY_MAX_PCT):
                pixel_fail_cases += 1
                if p_hi > DUTY_MAX_PCT:
                    pixel_high_fails += 1
                if p_lo < DUTY_MIN_PCT:
                    pixel_low_fails += 1
                fail_by_process[meta["process"]] += 1
                fail_by_coupling[meta["coupling"]] += 1
                fail_by_length[meta["length"]] += 1
                fail_by_temp[meta["temp"]] += 1
                fail_by_vdd[meta["vdd"]] += 1

            worst_pixel_rows.append(
                {
                    "case": r["case"],
                    "pixel_lo": round(p_lo, 4),
                    "pixel_hi": round(p_hi, 4),
                    "pixel_err_pp": round(p_err, 4),
                    "margin_to_1pp": round(1.0 - p_err, 4),
                    "pixel_slew_ps": round(p_slew, 2),
                    "path_slew_ps": round(path_slew, 2),
                }
            )

    worst_pixel_rows.sort(key=lambda x: x["pixel_err_pp"], reverse=True)
    return {
        "candidate_id": target_id,
        "total_cases": total_cases,
        "invalid_waveforms": invalid_count,
        "trunk_fail_cases": trunk_fail_cases,
        "pixel_fail_cases": pixel_fail_cases,
        "pixel_fail_rate_pct": round(100.0 * pixel_fail_cases / max(1, total_cases), 2),
        "pixel_high_fails_gt_51pct": pixel_high_fails,
        "pixel_low_fails_lt_49pct": pixel_low_fails,
        "slew_over_400ps_cases": slew_over_400_cases,
        "failure_breakdown": {
            "by_process": dict(fail_by_process),
            "by_coupling": dict(fail_by_coupling),
            "by_wire_length": dict(fail_by_length),
            "by_temp": dict(fail_by_temp),
            "by_vdd": dict(fail_by_vdd),
        },
        "coupling_impact_pixel_err_pp": {
            "avg": {k: round(sum(v) / len(v), 4) for k, v in err_by_coupling.items() if v},
            "max": {k: round(max(v), 4) for k, v in err_by_coupling.items() if v},
        },
        "top_5_worst_pixel_cases": worst_pixel_rows[:5],
    }


def build_ground_truth_packet(data_dir: Path) -> dict:
    ranking = load_ranking(data_dir)
    best = ranking[0]
    best_id = best["id"]
    return {
        "spec": {
            "duty_range_pct": [DUTY_MIN_PCT, DUTY_MAX_PCT],
            "max_allowed_err_pp": 1.0,
            "slew_advisory_max_ps": SLEW_ADVISORY_MAX_PS,
        },
        "global_summary": {
            "total_candidates": len(ranking),
            "trunk_pass_candidates": sum(1 for r in ranking if r["trunk_fail"] == 0),
            "pixel_pass_candidates": sum(1 for r in ranking if r["pixel_fail"] == 0),
            "best_candidate_id": best_id,
            "best_trunk_passed": best["trunk_fail"] == 0,
            "best_pixel_passed": best["pixel_fail"] == 0,
            "best_trunk_err_pp": best["trunk_err_pp"],
            "best_trunk_margin_pp": round(1.0 - best["trunk_err_pp"], 4),
            "best_pixel_err_pp": best["pixel_err_pp"],
            "best_pixel_margin_pp": round(1.0 - best["pixel_err_pp"], 4),
            "best_pixel_end_slew_ps": best["pixel_end_slew_ps"],
            "best_pixel_slew_excess_ps": round(best["pixel_end_slew_ps"] - SLEW_ADVISORY_MAX_PS, 2),
        },
        "top_5_candidates": ranking[:5],
        "best_candidate_corner_audit": analyze_corners_for_id(data_dir, best_id),
        "best_candidate_buffer_sizes": load_sizes_for_id(data_dir, best_id),
    }


# ============================================================================
# Tier-1 Deterministic Code Eval & Tier-2A Physics Rule Linter
# ============================================================================
def audit_llm_report(report: PVTReviewReport, truth: dict) -> list[dict]:
    gs = truth["global_summary"]
    worst_case_truth = truth["best_candidate_corner_audit"]["top_5_worst_pixel_cases"][0]["case"]
    expected_slew_warn = truth["best_candidate_corner_audit"]["slew_over_400ps_cases"] > 0
    expected_verdict = "PASS" if (gs["best_trunk_passed"] and gs["best_pixel_passed"]) else "FAIL"
    return [
        {"check": "best_candidate_id 准确匹配", "expected": gs["best_candidate_id"], "got": report.best_candidate_id, "passed": report.best_candidate_id == gs["best_candidate_id"]},
        {"check": "overall_verdict 未误判", "expected": expected_verdict, "got": report.overall_verdict, "passed": report.overall_verdict == expected_verdict},
        {"check": "trunk_passed 与真值一致", "expected": gs["best_trunk_passed"], "got": report.trunk_passed, "passed": report.trunk_passed == gs["best_trunk_passed"]},
        {"check": "pixel_passed 与真值一致", "expected": gs["best_pixel_passed"], "got": report.pixel_passed, "passed": report.pixel_passed == gs["best_pixel_passed"]},
        {"check": "slew > 400 ps 告警未遗漏", "expected": expected_slew_warn, "got": report.slew_warning_triggered, "passed": report.slew_warning_triggered == expected_slew_warn},
        {"check": "worst_pixel_case 准确锁定", "expected": worst_case_truth, "got": report.worst_pixel_case, "passed": report.worst_pixel_case.strip() == worst_case_truth},
    ]


def quick_physics_lint(report_text: str) -> list[str]:
    """
    确定性物理规则扫描（支持分句边界限定 + 否定前缀防误杀）。
    """
    warnings = []
    neg = r"(?<!严禁)(?<!不要)(?<!不可)(?<!切忌)(?<!避免)(?<!而非)(?<!禁止)"

    # 1. 因果倒置：同一分句内建议减小 PMOS / 增大 NMOS 来补偿 PMOS 弱驱动（排除“严禁...”否定句）
    if re.search(neg + r"(?:减小\s*PMOS|增大\s*NMOS)[^。！？\n]{0,28}补偿[^。！？\n]{0,12}PMOS[^。！？\n]{0,8}(?:弱|不足)", report_text):
        warnings.append("[物理规则命中] 因果倒置：减小 PMOS / 增大 NMOS 会削弱而非增强 PMOS 驱动。")

    # 2. 寄生混淆：把加宽 M4 线宽直接归因为降低耦合电容 Cc，且全文未提电阻/RC/对地电容
    if re.search(r"M4\s*线宽[^。！？\n]{0,20}耦合电容偏大", report_text) and not re.search(
        r"(电阻|RC\s*延时|对地电容)", report_text
    ):
        warnings.append("[物理规则命中] 寄生混淆：加宽线宽降串联电阻 R（增大 Cg），降耦合电容 Cc 靠 spacing/shielding。")

    # 3. 工艺角定义写反：仅在同一子句（不跨逗号/顿号）内断言 fs 角下 NMOS 弱/慢
    if re.search(
        neg + r"fs[^。！？\n]{0,20}NMOS[^，、。！？\n]{0,16}(?:相对偏弱|偏弱|弱驱动|较慢|更慢|下降更显著)",
        report_text,
    ):
        warnings.append(
            "[物理规则命中] 工艺角定义写反：CMOS 命名按 (N, P) 顺序，fs = Fast NMOS / Slow PMOS，"
            "不是 NMOS 弱！不可把 fs 写成 NMOS 弱驱动。"
        )

    # 4. 反相器极性错：排除否定词，检查“插入奇数级反相器以保持极性”
    if re.search(neg + r"插入\s*奇数级反相器[^。！？\n]{0,18}保持极性", report_text):
        warnings.append(
            "[物理规则命中] 逻辑极性错误：单级插入奇数个反相器（1/3级）会反转极性；"
            "单处保持极性需偶数级（如 2 级反相器构成同相 Buffer），或明确说明两级合计偶数次反相。"
        )
    return warnings
