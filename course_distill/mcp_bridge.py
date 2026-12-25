"""Optional MCP Bridge specification for Course_Distill.

When an account sets ``mcp_enabled: true``, the distillation workflow also queries
the configured MCP server (e.g., an eLearning/academic portal MCP) for official
courseware, assignments, syllabus, and exam schedules. When disabled (default),
Course_Distill operates fully standalone using video/audio + PPT OCR + optional
local courseware folders.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CourseSupplementalSpec:
    """Checklist of supplemental data an AI agent should pull via MCP when enabled."""

    mcp_enabled: bool
    mcp_server: str = ""
    vps_endpoint: str = ""
    recommended_tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mcp_enabled": self.mcp_enabled,
            "mcp_server": self.mcp_server,
            "vps_endpoint": self.vps_endpoint,
            "recommended_tools": self.recommended_tools,
        }


DEFAULT_ELEARNING_MCP_TOOLS = [
    "fudan_elearning_courses",
    "fudan_elearning_course_files",
    "fudan_elearning_course_updates",
    "fudan_elearning_assignment_detail",
    "fudan_jw_syllabus",
    "fudan_course_exams",
]


def build_mcp_spec(account) -> CourseSupplementalSpec:
    if not account.mcp_enabled:
        return CourseSupplementalSpec(mcp_enabled=False, mcp_server="", recommended_tools=[])
    server = account.mcp_server or "fudan-campus"
    tools = list(DEFAULT_ELEARNING_MCP_TOOLS) if server == "fudan-campus" else []
    return CourseSupplementalSpec(
        mcp_enabled=True,
        mcp_server=server,
        vps_endpoint=account.vps_endpoint or "",
        recommended_tools=tools,
    )
