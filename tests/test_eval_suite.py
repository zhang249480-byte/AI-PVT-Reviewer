"""
tests/test_eval_suite.py
AI-PVT-Reviewer 零成本离线自动化回归与 Eval 测试套件（无需 API Key，0.5 秒跑完）。

验证四大核心工程模块：
  1. Tier-1 Python 确定性真值引擎 (demo_data 精确指标与最差工况锁定)
  2. Domain Physics RAG 检索器 (特征自动建词、词边界防 buffers->ff 误命中)
  3. Tier-2A 硬事实物理护栏 (正例 100% 拦截 + 负例/否定句 0 误杀)
  4. Tier-1 Code Eval (拦截篡改后的虚假 PASS / 错 ID / 漏告警报告)

运行：
  python -m unittest discover -s tests -v
"""

import unittest
from pathlib import Path

from src.pvt_engine import (
    PVTReviewReport,
    SizingFixAction,
    audit_llm_report,
    build_ground_truth_packet,
    quick_physics_lint,
)
from src.rag_retriever import build_query_from_truth, retrieve_physics_cards

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DATA_DIR = PROJECT_ROOT / "demo_data"
KB_PATH = PROJECT_ROOT / "knowledge" / "cmos_clock_physics_cards.json"


class TestAIPVTReviewerEvalSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.truth = build_ground_truth_packet(DEMO_DATA_DIR)

    # ------------------------------------------------------------------
    # 1. Tier-1 确定性真值引擎验证
    # ------------------------------------------------------------------
    def test_ground_truth_engine_accuracy(self) -> None:
        gs = self.truth["global_summary"]
        self.assertEqual(gs["total_candidates"], 12)
        self.assertEqual(gs["trunk_pass_candidates"], 12)
        self.assertEqual(gs["pixel_pass_candidates"], 0)
        self.assertEqual(gs["best_candidate_id"], 6)
        self.assertTrue(gs["best_trunk_passed"])
        self.assertFalse(gs["best_pixel_passed"])
        self.assertAlmostEqual(gs["best_pixel_margin_pp"], round(1.0 - gs["best_pixel_err_pp"], 4))

        worst = self.truth["best_candidate_corner_audit"]["top_5_worst_pixel_cases"][0]
        self.assertEqual(worst["case"], "long_opposite_fs_1.98V_125C")
        self.assertGreater(worst["pixel_err_pp"], 1.0)

    # ------------------------------------------------------------------
    # 2. Domain Physics RAG 词边界与召回验证
    # ------------------------------------------------------------------
    def test_rag_retriever_word_boundary_no_false_ff(self) -> None:
        query = build_query_from_truth(self.truth)
        cards = retrieve_physics_cards(query, KB_PATH, top_k=6)
        ids = [c["id"] for c in cards]
        self.assertIn("PHY-01", ids)
        self.assertIn("PHY-04", ids)
        self.assertIn("PHY-05", ids)

        # 关键防回归：query 中含 "buffers=0"，但 PHY-01 的 matched_keywords 绝不能误命中 "ff"！
        phy01 = next(c for c in cards if c["id"] == "PHY-01")
        self.assertIn("fs", phy01["matched_keywords"])
        self.assertNotIn("ff", phy01["matched_keywords"])

    # ------------------------------------------------------------------
    # 3. Tier-2A 硬事实物理护栏：真漏洞 100% 拦截 + 好报告 0 误杀
    # ------------------------------------------------------------------
    def test_physics_lint_catches_all_real_flaws(self) -> None:
        bad_cases = [
            "建议减小 PMOS 宽度来补偿 fs 角 PMOS 驱动不足。",
            "在 fs 角下 NMOS 迁移率相对 PMOS 下降更显著，导致高占空比。",
            "在 Level 6 插入奇数级反相器以保持极性。",
            "M4 线宽 0.6um 耦合电容偏大，建议直接加宽线宽。",
        ]
        for text in bad_cases:
            with self.subTest(bad_text=text):
                hits = quick_physics_lint(text)
                self.assertGreaterEqual(len(hits), 1, f"应拦截物理漏洞但漏放：{text}")

    def test_physics_lint_zero_false_positives_on_valid_text(self) -> None:
        good_text = (
            "fs 工艺角（Fast NMOS + Slow PMOS）下 NMOS 快、PMOS 慢。"
            "在 Level 6 与 Level 7 各插入 2 级反相器构成的同相 Buffer 以保持时钟极性。"
            "严禁减小 PMOS 宽度以补偿 PMOS 驱动不足；应增大 PMOS 宽度增强驱动。"
            "加宽 M4 线宽主要降串联电阻 R（会增大对地电容 Cg），降低 opposite 耦合电容 Cc 靠增大 spacing 或 shielding。"
        )
        hits = quick_physics_lint(good_text)
        self.assertEqual(hits, [], f"正确物理表述不应被误杀，却命中了：{hits}")

    # ------------------------------------------------------------------
    # 4. Tier-1 Code Eval：拦截篡改/幻觉报告
    # ------------------------------------------------------------------
    def test_tier1_eval_detects_hallucinated_report(self) -> None:
        dummy_fix = SizingFixAction(
            target_scope="Level 6-7 Buffers",
            physical_reason="Level 6/7 buffers=0 导致 slew 退化",
            concrete_change="插入两级同相 Buffer",
            expected_impact="降低 slew，代价为面积略增",
        )
        # 故意构造一个把 Pixel 失效谎报成 PASS、且 ID 写错的幻觉报告
        hallucinated = PVTReviewReport(
            overall_verdict="PASS",
            best_candidate_id=99,
            trunk_passed=True,
            pixel_passed=True,
            slew_warning_triggered=False,
            worst_pixel_case="fake_corner_tt_1.8V_27C",
            dominant_failure_physics=["a", "b"],
            actionable_fixes=[dummy_fix, dummy_fix],
            executive_summary="虚假的 PASS 报告",
        )
        checks = audit_llm_report(hallucinated, self.truth)
        failed_count = sum(1 for c in checks if not c["passed"])
        # 6 项里除 trunk_passed=True 外，其余 5 项必须全部判 FAIL！
        self.assertEqual(failed_count, 5)


if __name__ == "__main__":
    unittest.main()
