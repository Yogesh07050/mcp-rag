"""
PDF Processing and Embeddings Generation Module.
Handles loading PDFs, chunking text, and generating embeddings.
"""

from pathlib import Path
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import Config


class PDFProcessor:
    """Handles PDF loading and chunking operations."""

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        """
        Initialize PDFProcessor.
        
        Args:
            chunk_size: Size of text chunks (default from config)
            chunk_overlap: Overlap between chunks (default from config)
        """
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP

    def process_pdf(self, file_path: str) -> List[Document]:
        """
        Load all pages from a PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            List of Document objects
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            loader = PyMuPDFLoader(str(file_path))
            documents = loader.load()
        except Exception as e:
            raise RuntimeError(f"Failed to load PDF: {e}")

        for doc in documents:
            doc.metadata["source"] = file_path.name
            doc.metadata["file_path"] = str(file_path)

        print(f"[INFO] Loaded {len(documents)} pages from {file_path.name}")
        return documents

    def split_documents(
        self,
        documents: List[Document],
    ) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        split_docs = text_splitter.split_documents(documents)
        print(f"[INFO] Split into {len(split_docs)} chunks")

        if split_docs:
            print(f"[INFO] Example chunk length: {len(split_docs[0].page_content)} chars")

        return split_docs


class EmbeddingManager:
    """Handles document embedding generation using SentenceTransformer."""

    def __init__(self, model_name: str = None):
        """
        Initialize EmbeddingManager.
        
        Args:
            model_name: HuggingFace model name (default from config)
        """
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the SentenceTransformer model."""
        try:
            print(f"[INFO] Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            embedding_dim = self.model.get_sentence_embedding_dimension()
            print(f"[INFO] Model loaded. Embedding dimension: {embedding_dim}")
        except Exception as e:
            raise RuntimeError(f"Failed to load embedding model: {e}")

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim)
            
        Raises:
            ValueError: If model not loaded or texts is empty
        """
        if not self.model:
            raise ValueError("Model not loaded")

        if not texts:
            raise ValueError("Cannot generate embeddings for empty text list")

        print(f"[INFO] Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"[INFO] Generated embeddings with shape: {embeddings.shape}")

        return embeddings
