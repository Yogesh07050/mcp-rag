"""
Vector Store Management Module.
Handles FAISS operations, persistence, and retrieval.
"""

import pickle
import uuid
from pathlib import Path
from typing import List, Dict, Optional, Any
import numpy as np
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from .config import Config


class SentenceTransformerEmbeddingsWrapper(Embeddings):
    """Wrapper to make SentenceTransformer compatible with LangChain."""

    def __init__(self, model):
        """
        Initialize wrapper with a loaded SentenceTransformer model.
        
        Args:
            model: Loaded SentenceTransformer model instance
        """
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a query."""
        embedding = self.model.encode([text], show_progress_bar=False)[0]
        return embedding.tolist()

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Async embed documents."""
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        """Async embed query."""
        return self.embed_query(text)


class VectorStore:
    """Manages FAISS vector store operations and persistence."""

    def __init__(
        self,
        embedding_function: Embeddings,
        base_dir: str = None,
    ):
        """
        Initialize VectorStore.
        
        Args:
            embedding_function: LangChain Embeddings instance
            base_dir: Base directory for vector store (default from config)
        """
        self.embedding_function = embedding_function
        self.base_dir = Path(base_dir or Config.VECTOR_STORES_DIR)
        self.vectorstore: Optional[FAISS] = None
        self.metadata: List[dict] = []
        self.subject: Optional[str] = None
        self.doc_name: Optional[str] = None
        self.store_dir: Optional[Path] = None
        self.index_file: Optional[Path] = None
        self.docstore_file: Optional[Path] = None
        self.metadata_file: Optional[Path] = None

    def _setup_paths(self) -> None:
        """Setup file paths for vector store persistence."""
        if not self.subject or not self.doc_name:
            raise ValueError("subject and doc_name must be set before _setup_paths()")

        self.store_dir = self.base_dir / self.subject / self.doc_name
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.store_dir / f"{self.doc_name}.faiss"
        self.docstore_file = self.store_dir / f"{self.doc_name}.pkl"
        self.metadata_file = self.store_dir / f"{self.doc_name}_metadata.pkl"

    def _load_faiss(self) -> Optional[FAISS]:
        """
        Load existing FAISS index.
        
        Returns:
            FAISS instance or None if doesn't exist
        """
        if not self.index_file or not self.index_file.exists():
            return None

        try:
            index = FAISS.load_local(
                folder_path=str(self.store_dir),
                embeddings=self.embedding_function,
                index_name=self.doc_name,
                allow_dangerous_deserialization=True,
            )

            if self.docstore_file and self.docstore_file.exists():
                with open(self.docstore_file, "rb") as f:
                    docstore, index_to_docstore_id = pickle.load(f)
                    index.docstore = docstore
                    index.index_to_docstore_id = index_to_docstore_id

            return index
        except Exception as e:
            print(f"[WARN] Failed to load existing FAISS index: {e}")
            return None

    def _initialize_store(self) -> None:
        """Initialize vector store from disk or create new."""
        self.vectorstore = self._load_faiss()

        if self.metadata_file and self.metadata_file.exists():
            try:
                with open(self.metadata_file, "rb") as f:
                    self.metadata = pickle.load(f)
            except Exception as e:
                print(f"[WARN] Failed to load metadata: {e}")
                self.metadata = []
        else:
            self.metadata = []

    def add_documents(
        self,
        documents: List[Document],
        embeddings: np.ndarray,
        subject: str,
        file_path: str,
    ) -> None:
        """
        Add documents with embeddings to vector store.
        
        Args:
            documents: List of Document objects
            embeddings: numpy array of embeddings
            subject: Subject domain (maths, physics, social)
            file_path: Original PDF file path
            
        Raises:
            ValueError: If documents and embeddings length mismatch
        """
        self.subject = subject.lower()
        self.doc_name = Path(file_path).stem.lower()
        self._setup_paths()
        self._initialize_store()

        if len(documents) != len(embeddings):
            raise ValueError(
                f"Documents length ({len(documents)}) != Embeddings length ({len(embeddings)})"
            )

        ids, texts, metadatas = [], [], []

        for i, doc in enumerate(documents):
            uid = f"{self.doc_name}_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(uid)
            texts.append(doc.page_content)

            meta = dict(doc.metadata)
            meta["doc_id"] = uid
            metadatas.append(meta)

        embeddings = embeddings.astype(np.float32)
        text_embedding_pairs = list(zip(texts, embeddings.tolist()))

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_embeddings(
                text_embeddings=text_embedding_pairs,
                embedding=self.embedding_function,
                metadatas=metadatas,
                ids=ids,
            )
        else:
            self.vectorstore.add_embeddings(
                text_embeddings=text_embedding_pairs,
                metadatas=metadatas,
                ids=ids,
            )

        self.metadata.extend(metadatas)

        self.vectorstore.save_local(
            folder_path=str(self.store_dir),
            index_name=self.doc_name,
        )

        with open(self.docstore_file, "wb") as f:
            pickle.dump(
                (self.vectorstore.docstore, self.vectorstore.index_to_docstore_id),
                f,
            )

        with open(self.metadata_file, "wb") as f:
            pickle.dump(self.metadata, f)

        print(f"[INFO] Added {len(documents)} documents to vector store")

    def search_similar(
        self,
        query: str,
        k: int = 5,
    ) -> List[tuple]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            k: Number of results to return
            
        Returns:
            List of (Document, distance) tuples
            
        Raises:
            RuntimeError: If vectorstore not initialized
        """
        if not self.vectorstore:
            raise RuntimeError("Vector store not initialized")

        return self.vectorstore.similarity_search_with_score(query, k=k)


_vectorstore_cache = None

def load_all_subject_vectorstores(base_dir: str = None, force_reload: bool = False) -> Dict[str, List[VectorStore]]:
    """
    Load all vector stores from folder structure, using cache unless force_reload is True.
    """
    global _vectorstore_cache
    if _vectorstore_cache is not None and not force_reload:
        return _vectorstore_cache

    base_path = Path(base_dir or Config.VECTOR_STORES_DIR)
    subject_vs: Dict[str, List[VectorStore]] = {}

    if not base_path.exists():
        print(f"[WARN] Base directory '{base_dir}' does not exist.")
        _vectorstore_cache = subject_vs
        return subject_vs

    for subject_dir in base_path.iterdir():
        if not subject_dir.is_dir():
            continue
        subject = subject_dir.name.lower()
        subject_vs[subject] = []
        for doc_dir in subject_dir.iterdir():
            if not doc_dir.is_dir():
                continue
            try:
                from .pdf_to_embeddings import EmbeddingManager
                embedding_manager = EmbeddingManager()
                embedding_wrapper = SentenceTransformerEmbeddingsWrapper(
                    embedding_manager.model
                )
                vs = VectorStore(
                    embedding_function=embedding_wrapper,
                    base_dir=base_dir or Config.VECTOR_STORES_DIR,
                )
                vs.subject = subject
                vs.doc_name = doc_dir.name.lower()
                vs._setup_paths()
                vs._initialize_store()
                if vs.vectorstore is not None:
                    subject_vs[subject].append(vs)
                    print(f"[INFO] Loaded vector store: {subject}/{doc_dir.name}")
            except Exception as e:
                print(f"[WARN] Failed to load vector store {subject}/{doc_dir.name}: {e}")
    print(f"[INFO] Loaded subjects: {list(subject_vs.keys())}")
    _vectorstore_cache = subject_vs
    return subject_vs

def clear_vectorstore_cache():
    """Clear the cached vector stores."""
    global _vectorstore_cache
    _vectorstore_cache = None
