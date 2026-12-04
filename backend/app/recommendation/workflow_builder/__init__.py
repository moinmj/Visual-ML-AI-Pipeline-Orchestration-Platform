"""
Recommend AI v2: the source-first pipeline builder behind POST /api/v1/recommend/pipeline.

The user picks and configures one or more source nodes, then describes the pipeline. The builder
reads the sources (columns and masked summaries, never secrets or raw rows), asks the LLM for a
plan in stages, checks the plan deterministically, repairs it, and returns a draft pipeline wired
onto the user's sources. See the design doc "Recommend AI v2 - Source-First Pipeline Builder".

    context.py   sources: readiness check, secret stripping, columns, masked summaries
    catalog.py   which recipes the LLM may use for a request, as compact one-line entries
    planner.py   the LLM stages: understand the request, plan, repair
    checker.py   deterministic checks and safe automatic fixes
    layout.py    canvas positions and edge ids/handles
    builder.py   build_pipeline(): runs the stages and shapes the response
"""
from backend.app.recommendation.workflow_builder.builder import build_pipeline  # noqa: F401
