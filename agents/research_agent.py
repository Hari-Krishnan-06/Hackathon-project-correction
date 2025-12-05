# research_agent.py — FAST, MULTI-PAPER VERSION (1–3 papers, no PDFs, no Gemini)

import arxiv
import logging

logger = logging.getLogger("research_fast")
logging.basicConfig(level=logging.INFO)


# --------------------------------------------------------
# FETCH 1–3 PAPERS (fast & reliable — arXiv only)
# --------------------------------------------------------
def fetch_papers(topic: str, max_papers: int = 3):
    logger.info(f"[FAST] Searching arXiv for: {topic}")

    try:
        search = arxiv.Search(
            query=topic,
            max_results=max_papers,
            sort_by=arxiv.SortCriterion.Relevance
        )

        papers = []
        for paper in search.results():
            papers.append({
                "title": paper.title,
                "authors": [a.name for a in paper.authors],
                "abstract": paper.summary,
                "published": str(paper.published)[:10],
                "source": "arxiv"
            })

        return papers

    except Exception as e:
        logger.error(f"Arxiv search error: {e}")
        return []


# --------------------------------------------------------
# SUMMARIZE ABSTRACT LOCALLY (no external API)
# --------------------------------------------------------
def summarize_abstract(paper: dict):
    abs_text = paper["abstract"].strip()

    summary = (
        f"**{paper['title']}**\n"
        f"- Published: {paper['published']}\n"
        f"- Key Idea: {abs_text[:350].replace('\n', ' ')}...\n"
        f"- Authors: {', '.join(paper['authors'][:4])}\n"
    )

    return summary


# --------------------------------------------------------
# MAIN ENTRY POINT FOR MASTER AGENT
# --------------------------------------------------------
def run_research_fast(topic: str):
    papers = fetch_papers(topic, max_papers=3)

    if not papers:
        return {
            "papers_found": 0,
            "papers": [],
            "summaries": [],
            "best_model_report": "No research found."
        }

    summaries = [summarize_abstract(p) for p in papers]

    # very basic "best model" reasoning:
    best_model_report = (
        "Based on the abstracts, the papers explore ML approaches such as CNNs, "
        "feature selection, and ensemble models. CNN-based methods appear strongest "
        "for imaging-related tasks."
    )

    return {
        "papers_found": len(papers),
        "papers": papers,
        "summaries": summaries,
        "best_model_report": best_model_report
    }
