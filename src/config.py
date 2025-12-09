"""
Configuration module for RAG system.
Handles environment variables, paths, and user inputs.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Central configuration management for the RAG system."""

    # ============= PATHS =============
    PROJECT_ROOT = Path(__file__).parent.parent
    SRC_ROOT = Path(__file__).parent
    VECTOR_STORES_DIR = PROJECT_ROOT / "vector_stores"
    SERVERS_CONFIG_PATH = SRC_ROOT / "servers_config.yaml"
    SERVERS_DIR = PROJECT_ROOT / "servers"

    # ============= LLM =============
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    LLM_MODEL = "gpt-4o"
    LLM_TEMPERATURE = 0

    # ============= EMBEDDINGS =============
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"

    # ============= RETRIEVAL =============
    DEFAULT_TOP_K = 3
    DEFAULT_SCORE_THRESHOLD = 0.3
    CHUNK_SIZE = 700
    CHUNK_OVERLAP = 150

    # ============= DOMAINS =============
    AVAILABLE_DOMAINS = ["maths", "physics", "social"]

    @classmethod
    def validate(cls) -> bool:
        """Validate critical configuration."""
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        if not cls.SERVERS_CONFIG_PATH.exists():
            raise FileNotFoundError(f"Config file not found: {cls.SERVERS_CONFIG_PATH}")
        if not cls.SERVERS_DIR.exists():
            raise FileNotFoundError(f"Servers directory not found: {cls.SERVERS_DIR}")
        return True

    @classmethod
    def ensure_dirs(cls) -> None:
        """Ensure all required directories exist."""
        cls.VECTOR_STORES_DIR.mkdir(parents=True, exist_ok=True)


class UserInputHandler:
    """Handles user inputs for PDF paths and queries."""

    @staticmethod
    def get_pdf_path() -> str:
        """
        Get PDF file path from user with validation.
        If input is empty, use cached vector store and skip PDF loading.
        Returns:
            str or None: Validated absolute path to PDF file, or None if skipping
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If not a PDF file
        """
        while True:
            path_input = input(
                "Enter PDF file path (press Enter to use existing vector store, or 'q' to quit): "
            ).strip()

            if path_input.lower() == 'q':
                raise KeyboardInterrupt("User cancelled PDF selection")

            if not path_input:
                print("Using existing vector store. Skipping PDF loading.")
                return None

            pdf_path = Path(path_input).expanduser().absolute()

            if not pdf_path.exists():
                print(f"Error: File not found - {pdf_path}")
                continue

            if not pdf_path.suffix.lower() == ".pdf":
                print("Error: File must be a PDF (.pdf)")
                continue

            print(f"Using PDF: {pdf_path}")
            return str(pdf_path)

    @staticmethod
    def get_query() -> str:
        """
        Get query/question from user with validation.
        
        Returns:
            str: User's query question
        """
        while True:
            query = input("\nEnter your question (or 'q' to quit): ").strip()

            if query.lower() == 'q':
                raise KeyboardInterrupt("User cancelled query")

            if not query:
                print("Query cannot be empty. Try again.")
                continue

            return query

    @staticmethod
    def get_retrieval_params() -> dict:
        """
        Get retrieval parameters from user.
        
        Returns:
            dict: {top_k, score_threshold}
        """
        print("\n--- Retrieval Settings ---")

        while True:
            try:
                top_k = input(
                    f"Number of documents to retrieve [default: {Config.DEFAULT_TOP_K}]: "
                ).strip()
                top_k = int(top_k) if top_k else Config.DEFAULT_TOP_K

                if top_k < 1 or top_k > 20:
                    print("Top K should be between 1 and 20")
                    continue

                break
            except ValueError:
                print("Invalid input. Enter a number.")

        while True:
            try:
                threshold = input(
                    f"Similarity threshold [0.0-1.0, default: {Config.DEFAULT_SCORE_THRESHOLD}]: "
                ).strip()
                threshold = (
                    float(threshold)
                    if threshold
                    else Config.DEFAULT_SCORE_THRESHOLD
                )

                if threshold < 0 or threshold > 1:
                    print("Threshold should be between 0.0 and 1.0")
                    continue

                break
            except ValueError:
                print("Invalid input. Enter a decimal number.")

        return {"top_k": top_k, "score_threshold": threshold}

    @staticmethod
    def get_subject() -> str:
        """
        Get subject domain from user.
        
        Returns:
            str: Subject domain (maths, physics, social)
        """
        print(f"\nAvailable subjects: {', '.join(Config.AVAILABLE_DOMAINS)}")
        while True:
            subject = input("Enter subject (or 'q' to quit): ").strip().lower()

            if subject == 'q':
                raise KeyboardInterrupt("User cancelled subject selection")

            if subject in Config.AVAILABLE_DOMAINS:
                return subject

            print(f"Invalid subject. Choose from: {', '.join(Config.AVAILABLE_DOMAINS)}")
