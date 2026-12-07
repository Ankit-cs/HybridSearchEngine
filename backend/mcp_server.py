"""Model Context Protocol (MCP) server connector for Docudex Knowledge Hub."""

from typing import Any, Dict, List
from src.storage.knowledge_hub import KnowledgeHubStore

_hub = KnowledgeHubStore()


def search_kb(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Search the private Docudex Knowledge Hub using Hybrid BM25 + Semantic RRF."""
    return _hub.search(query, top_k=top_k)


def read_passage(doc_or_chunk_id: str) -> Dict[str, Any]:
    """Read a specific passage and its surrounding cross-page context."""
    for c in _hub.chunks:
        if c["chunk_id"] == doc_or_chunk_id or c["doc_id"] == doc_or_chunk_id:
            return {
                "chunk_id": c["chunk_id"],
                "source_name": c["source_name"],
                "page": c["page"],
                "text": c["text"],
                "expanded_context": _hub._get_adjacent_context(c["doc_id"], c["chunk_index"]),
            }
    return {"error": "Passage not found"}


def list_documents() -> List[Dict[str, Any]]:
    """List all indexed documents in the Knowledge Hub."""
    return _hub.list_documents()


if __name__ == "__main__":
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore

        mcp = FastMCP("docudex-kb")
        mcp.tool()(search_kb)
        mcp.tool()(read_passage)
        mcp.tool()(list_documents)
        mcp.run()
    except ImportError:
        print("Install 'mcp' package to run stdio MCP server: pip install mcp")
