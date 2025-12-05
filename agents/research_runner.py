# research_runner.py — FAST RESEARCH PIPELINE (arXiv only)

from .research_agent import run_research_fast

def run_research_pipeline(topic: str):
    """
    Very fast research pipeline:
    - Fetches 1–3 papers from arXiv only
    - Summaries extracted from abstracts (no Gemini, no PDFs)
    - Always returns quickly
    """
    return run_research_fast(topic)
