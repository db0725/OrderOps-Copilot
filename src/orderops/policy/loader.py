"""中文企业售后 SOP Markdown 条款级解析器（按 POL-XXX-NNN 切分并校验唯一性）。"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

CLAUSE_HEADING_RE = re.compile(r"^##\s+\[(POL-[A-Z]+-\d{3})\]\s+(.+?)\s*$")


class PolicyClause(BaseModel):
    """单条结构化售后政策条款。"""

    clause_id: str = Field(..., description="唯一条款编号，如 POL-ORD-001")
    category: str = Field(..., description="所属文档分类")
    title: str = Field(..., description="条款标题")
    content: str = Field(..., description="条款完整正文")
    source_file: str = Field(..., description="来源文件名")

    def to_search_text(self) -> str:
        """拼接条款编号、标题与正文用于混合检索索引。"""
        return f"[{self.clause_id}] {self.title}\n{self.content}"


def load_sop_clauses(sop_dir: Path | str) -> list[PolicyClause]:
    """从 SOP 目录读取全部 *.md 文档并切分为结构化条款列表，严格校验唯一性与非空。"""
    directory = Path(sop_dir)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"SOP 目录不存在: {directory}")

    md_files = sorted(directory.glob("*.md"))
    if not md_files:
        raise ValueError(f"SOP 目录中未找到任何 Markdown 文档: {directory}")

    clauses: list[PolicyClause] = []
    seen_ids: set[str] = set()

    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        category = md_file.stem
        current_id: str | None = None
        current_title: str | None = None
        buffer: list[str] = []

        for raw_line in text.splitlines():
            match = CLAUSE_HEADING_RE.match(raw_line.strip())
            if match:
                _flush_clause(
                    clauses=clauses,
                    seen_ids=seen_ids,
                    clause_id=current_id,
                    title=current_title,
                    buffer=buffer,
                    category=category,
                    source_file=md_file.name,
                )
                current_id = match.group(1)
                current_title = match.group(2)
                buffer = []
            elif current_id is not None:
                buffer.append(raw_line)

        _flush_clause(
            clauses=clauses,
            seen_ids=seen_ids,
            clause_id=current_id,
            title=current_title,
            buffer=buffer,
            category=category,
            source_file=md_file.name,
        )

    if not clauses:
        raise ValueError(f"未能从 {directory} 解析出任何有效 [POL-XXX-NNN] 条款")

    return clauses


def _flush_clause(
    *,
    clauses: list[PolicyClause],
    seen_ids: set[str],
    clause_id: str | None,
    title: str | None,
    buffer: list[str],
    category: str,
    source_file: str,
) -> None:
    if clause_id is None or title is None:
        return
    body = "\n".join(buffer).strip()
    if not body:
        raise ValueError(f"条款 {clause_id} 正文为空（文件: {source_file}）")
    if clause_id in seen_ids:
        raise ValueError(f"检测到重复政策条款编号: {clause_id}")
    seen_ids.add(clause_id)
    clauses.append(
        PolicyClause(
            clause_id=clause_id,
            category=category,
            title=title,
            content=body,
            source_file=source_file,
        )
    )


def get_clause_map(sop_dir: Path | str) -> dict[str, PolicyClause]:
    """按 clause_id 返回条款索引字典。"""
    return {clause.clause_id: clause for clause in load_sop_clauses(sop_dir)}
