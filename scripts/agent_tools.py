"""M6 import entry. Pass a pinned Queries object as the first argument to each tool."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thunder.agent.tools import (
    assess_line_risk,
    build_report,
    get_data_capabilities,
    query_grid_probability,
    query_lightning,
    rank_risk_lines,
    search_measures,
)

CORE_TOOLS = {
    f.__name__: f
    for f in (
        get_data_capabilities,
        query_lightning,
        query_grid_probability,
        assess_line_risk,
        rank_risk_lines,
        search_measures,
        build_report,
    )
}

__all__ = [
    "CORE_TOOLS",
    "assess_line_risk",
    "build_report",
    "get_data_capabilities",
    "query_grid_probability",
    "query_lightning",
    "rank_risk_lines",
    "search_measures",
]
