"""
src/rag_retriever.py
轻量级零依赖半导体物理知识库检索器（Domain RAG，对标 hello-agents 第 8 章 & StowageAgent）。
根据 Python 真值引擎提取出的失效特征关键词，精准检索最相关的 CMOS 电路物理知识卡并注入上下文。
"""

import json
import re
from pathlib import Path


def load_physics_cards(kb_path: Path) -> list[dict]:
    with kb_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_query_from_truth(truth: dict) -> str:
    """从 Python 真值数据包自动构造领域检索查询词（无需人工写检索词）。"""
    audit = truth["best_candidate_corner_audit"]
    gs = truth["global_summary"]
    bd = audit["failure_breakdown"]

    tokens = []
    tokens.extend(bd.get("by_process", {}).keys())
    tokens.extend(bd.get("by_coupling", {}).keys())
    tokens.extend(bd.get("by_wire_length", {}).keys())
    tokens.extend(bd.get("by_temp", {}).keys())
    if audit.get("slew_over_400ps_cases", 0) > 0:
        tokens.extend(["slew", "400", "pixel"])
    if any(lv["buffers"] == 0 for lv in truth["best_candidate_buffer_sizes"]):
        tokens.extend(["buffers=0", "Level 6", "Level 7", "buffer", "极性"])
    if not gs.get("best_pixel_passed", True):
        tokens.extend(["duty", "占空比", "pn_ratio", "M4", "spacing", "shielding", "对立角"])
    return " ".join(tokens)


def retrieve_physics_cards(query: str, kb_path: Path, top_k: int = 4) -> list[dict]:
    """按关键词命中权重 + 文本匹配度排序返回 Top-K 半导体物理知识卡。"""
    cards = load_physics_cards(kb_path)
    q_lower = query.lower()
    scored = []
    for card in cards:
        score = 0
        matched = []
        for kw in card.get("keywords", []):
            kw_l = kw.lower()
            # 对纯 ASCII 短词（如 fs/ff/W）使用边界匹配，避免 "buffers" 误命中 "ff"
            if kw_l.isascii() and kw_l.isalnum():
                if re.search(rf"(?<![a-z0-9]){re.escape(kw_l)}(?![a-z0-9])", q_lower):
                    score += 2
                    matched.append(kw)
            elif kw_l in q_lower:
                score += 2
                matched.append(kw)
        if score > 0:
            scored.append((score, card, matched))

    scored.sort(key=lambda x: (-x[0], x[1]["id"]))
    return [
        {
            "id": card["id"],
            "title": card["title"],
            "score": score,
            "matched_keywords": matched,
            "content": card["content"],
        }
        for score, card, matched in scored[:top_k]
    ]


def format_rag_context(cards: list[dict]) -> str:
    lines = ["【已通过 Domain RAG 检索注入的半导体物理铁律（严禁违背以下任一条）】"]
    for c in cards:
        lines.append(f"- [{c['id']}] {c['title']}：{c['content']}")
    return "\n".join(lines)
