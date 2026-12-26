r"""
公开演示数据生成器（100% 合成脱敏数据，不含任何 Foundry PDK 保密信息）

生成与真实 H-Tree 时钟树 Sign-off 流程同构的演示数据集 (demo_data/)：
  - 12 组候选缓冲器尺寸架构 (id=0..11, 7 级 H-Tree) -> sizes.csv
  - 每组候选覆盖 45 PVT (5 工艺角 x 3 电压 x 3 温度) x 9 串扰/线长场景 = 405 工况 -> corners.csv (共 4,860 行)
  - 汇总排名表 -> ranking.csv

物理特征保真：
  - Trunk 全部满足 49%-51% 占空比 Spec；
  - Pixel 末端由于 Level 6/7 buffers=0 + long_opposite 密勒串扰 + fs/125C/1.98V 偏斜，
    最优候选存在少量 >51% 占空比违例与 >400 ps 的 slew 告警，便于完整演示 Tier-1 + Tier-2 + Reflection 闭环！

运行：
  python generate_demo_data.py
"""

import csv
import math
from pathlib import Path

PROCESSES = ["tt", "ss", "ff", "fs", "sf"]
VDDS = [1.62, 1.8, 1.98]
TEMPS = [-40, 27, 125]
LENGTHS = ["short", "base", "long"]
COUPLINGS = ["isolated", "quiet", "opposite"]

BASE_ARMS = [3200, 1600, 800, 400, 200, 100, 50]


def build_candidate_sizes(cid: int) -> list[dict]:
    """构造 12 组不同主干强度与 P/N 比的 7 级 H-Tree 候选结构。"""
    trunk_scale = 1.0 + 0.35 * (cid % 4)
    pn_ratio = 2.1 + 0.1 * (cid // 4)  # 2.1, 2.2, 2.3
    m4_l1 = 1.0 if (cid % 4) >= 2 else 0.6
    levels = []
    base_n1 = [12.0, 12.0, 2.0, 1.0, 1.2, 0.0, 0.0]
    bufs = [1, 2, 4, 8, 16, 0, 0]
    for lv_idx in range(7):
        lv = lv_idx + 1
        scale = trunk_scale if lv <= 2 else (1.0 + 0.1 * (cid % 3))
        n1 = round(base_n1[lv_idx] * scale, 2)
        p1 = round(n1 * pn_ratio, 2)
        n2 = round(n1 * 3.0, 2)
        p2 = round(n2 * pn_ratio, 2)
        levels.append(
            {
                "id": cid,
                "level": lv,
                "buffers": bufs[lv_idx],
                "fanout": 2,
                "arm_um": BASE_ARMS[lv_idx],
                "M4_um": m4_l1 if lv == 1 else 0.6,
                "P1_total_um": p1,
                "N1_total_um": n1,
                "P2_total_um": p2,
                "N2_total_um": n2,
                "parallel": 3 if (lv <= 2 and cid % 4 >= 2) else 1,
                "L_um": 0.18,
            }
        )
    return levels


def simulate_synthetic_case(cid: int, length: str, coupling: str, proc: str, vdd: float, temp: int) -> dict:
    """合成具物理趋势的 Trunk / Pixel 占空比与 Slew 数据（确定性、可复现）。"""
    strength = 1.0 + 0.35 * (cid % 4)
    pn_offset = (cid // 4 - 1) * 0.18  # cid 组 4..7 最均衡，id=6 为最优候选

    # 工艺角与温压偏置
    proc_bias = {"tt": 0.0, "ss": -0.32, "ff": 0.18, "fs": 0.56, "sf": -0.36}[proc]
    temp_bias = {-40: -0.14, 27: 0.0, 125: 0.24}[temp]
    vdd_bias = {1.62: -0.08, 1.8: 0.0, 1.98: 0.14}[vdd]
    len_mult = {"short": 0.55, "base": 0.85, "long": 1.18}[length]
    coup_bias = {"isolated": 0.0, "quiet": 0.05, "opposite": 0.28}[coupling]

    # Trunk 占空比（全部满足 49-51%）
    trunk_shift = (proc_bias * 0.32 + temp_bias * 0.2 + coup_bias * 0.25) / (0.8 + 0.25 * strength)
    trunk_lo = 50.0 + min(0.0, trunk_shift) - 0.04
    trunk_hi = 50.0 + max(0.0, trunk_shift) + 0.04

    # Pixel 占空比（在 fs + opposite + 125C + long 下略超 51%）
    cand_penalty = abs(cid - 6) * 0.065
    pixel_shift = (
        (proc_bias + temp_bias + vdd_bias) * (0.72 + 0.22 * len_mult)
        + coup_bias * len_mult
        + pn_offset
        + (cand_penalty if proc == "fs" else -0.25 * cand_penalty)
    )
    pixel_lo = 50.0 + min(-0.03, pixel_shift - 0.05)
    pixel_hi = 50.0 + max(0.03, pixel_shift + 0.05)

    # Slew (ps)
    proc_slew = {"tt": 1.0, "ss": 1.28, "ff": 0.82, "fs": 1.08, "sf": 1.06}[proc]
    vdd_slew = {1.62: 1.16, 1.8: 1.0, 1.98: 0.90}[vdd]
    temp_slew = {-40: 0.88, 27: 1.0, 125: 1.15}[temp]
    coup_slew = {"isolated": 1.0, "quiet": 1.04, "opposite": 1.24}[coupling]

    trunk_slew = (520.0 / (0.85 + 0.32 * strength)) * proc_slew * vdd_slew * temp_slew
    pixel_slew = (
        (360.0 + 135.0 * len_mult) * proc_slew * vdd_slew * temp_slew * coup_slew
        + abs(cid - 6) * 8.0
    )
    path_slew = max(trunk_slew, pixel_slew)

    return {
        "trunk_lo": round(trunk_lo, 6),
        "trunk_hi": round(trunk_hi, 6),
        "trunk_slew": round(trunk_slew, 4),
        "trunk_path_slew": round(trunk_slew, 4),
        "pixel_lo": round(pixel_lo, 6),
        "pixel_hi": round(pixel_hi, 6),
        "pixel_slew": round(pixel_slew, 4),
        "path_slew": round(path_slew, 4),
    }


def main() -> None:
    out_dir = Path(__file__).parent / "demo_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    size_rows = []
    corner_rows = []
    ranking_rows = []

    for cid in range(12):
        levels = build_candidate_sizes(cid)
        size_rows.extend(levels)

        trunk_gate = round(sum((lv["P1_total_um"] + lv["N1_total_um"] + lv["P2_total_um"] + lv["N2_total_um"]) * lv["L_um"] for lv in levels[:2]), 4)
        pixel_gate = round(sum((lv["P1_total_um"] + lv["N1_total_um"] + lv["P2_total_um"] + lv["N2_total_um"]) * lv["L_um"] * max(1, lv["buffers"]) for lv in levels), 4)

        t_min, t_max, t_low_c, t_high_c, t_slew_max = 100.0, 0.0, "", "", 0.0
        p_min, p_max, p_low_c, p_high_c, p_slew_max, path_slew_max = 100.0, 0.0, "", "", 0.0, 0.0

        for length in LENGTHS:
            for coupling in COUPLINGS:
                for proc in PROCESSES:
                    for vdd in VDDS:
                        for temp in TEMPS:
                            case_name = f"{length}_{coupling}_{proc}_{vdd}V_{temp}C"
                            sim = simulate_synthetic_case(cid, length, coupling, proc, vdd, temp)
                            corner_rows.append({"phase": "synthetic", "id": cid, "case": case_name, **sim})

                            if sim["trunk_lo"] < t_min:
                                t_min, t_low_c = sim["trunk_lo"], case_name
                            if sim["trunk_hi"] > t_max:
                                t_max, t_high_c = sim["trunk_hi"], case_name
                            t_slew_max = max(t_slew_max, sim["trunk_slew"])

                            if sim["pixel_lo"] < p_min:
                                p_min, p_low_c = sim["pixel_lo"], case_name
                            if sim["pixel_hi"] > p_max:
                                p_max, p_high_c = sim["pixel_hi"], case_name
                            p_slew_max = max(p_slew_max, sim["pixel_slew"])
                            path_slew_max = max(path_slew_max, sim["path_slew"])

        t_err = max(abs(t_min - 50.0), abs(t_max - 50.0))
        p_err = max(abs(p_min - 50.0), abs(p_max - 50.0))
        ranking_rows.append(
            {
                "trunk_fail": int(t_err > 1.0),
                "trunk_drivers": 1,
                "trunk_err_pp": round(t_err, 6),
                "trunk_gate_um2": trunk_gate,
                "trunk_id": cid,
                "trunk_min_pct": round(t_min, 6),
                "trunk_max_pct": round(t_max, 6),
                "trunk_span_pp": round(t_max - t_min, 6),
                "trunk_low_case": t_low_c,
                "trunk_high_case": t_high_c,
                "trunk_end_slew_ps": round(t_slew_max, 4),
                "trunk_path_slew_ps": round(t_slew_max, 4),
                "pixel_fail": int(p_err > 1.0),
                "pixel_drivers": 31,
                "pixel_err_pp": round(p_err, 6),
                "pixel_gate_um2": pixel_gate,
                "pixel_id": cid,
                "pixel_min_pct": round(p_min, 6),
                "pixel_max_pct": round(p_max, 6),
                "pixel_span_pp": round(p_max - p_min, 6),
                "pixel_low_case": p_low_c,
                "pixel_high_case": p_high_c,
                "pixel_end_slew_ps": round(p_slew_max, 4),
                "pixel_path_slew_ps": round(path_slew_max, 4),
            }
        )

    for fname, rows in [("sizes.csv", size_rows), ("corners.csv", corner_rows), ("ranking.csv", ranking_rows)]:
        with (out_dir / fname).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"已生成 100% 脱敏公开演示数据集至：{out_dir}")
    print(f"  - ranking.csv: {len(ranking_rows)} 组候选")
    print(f"  - sizes.csv  : {len(size_rows)} 行层级尺寸")
    print(f"  - corners.csv: {len(corner_rows)} 行 PVT x 场景工况")


if __name__ == "__main__":
    main()
