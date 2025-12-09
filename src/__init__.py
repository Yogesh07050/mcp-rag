"""
RAG System Package.
Multi-domain retrieval-augmented generation system with LLM integration.
"""

from src.config import Config, UserInputHandler
from src.pdf_to_embeddings import PDFProcessor, EmbeddingManager
from src.vector_store import (
    VectorStore,
    SentenceTransformerEmbeddingsWrapper,
    load_all_subject_vectorstores,
)
from src.mcp_client import MCPClient
from src.graph_pipeline import GraphPipeline, AgentState
from src.gradio_app import GradioApp
from src.main import RAGSystem

__all__ = [
    "Config",
    "UserInputHandler",
    "PDFProcessor",
    "EmbeddingManager",
    "VectorStore",
    "SentenceTransformerEmbeddingsWrapper",
    "load_all_subject_vectorstores",
    "MCPClient",
    "GraphPipeline",
    "AgentState",
    "GradioApp",
    "RAGSystem",
]

__version__ = "1.0.0"
