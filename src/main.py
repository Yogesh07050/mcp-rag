"""
Main Entry Point for RAG System.
Orchestrates PDF loading, vectorstore setup, and UI launch.
"""

import sys
from pathlib import Path
from .config import Config, UserInputHandler
from .pdf_to_embeddings import PDFProcessor, EmbeddingManager
from .vector_store import (
    VectorStore,
    SentenceTransformerEmbeddingsWrapper,
)
from .mcp_client import MCPClient
from .graph_pipeline import GraphPipeline
from .gradio_app import GradioApp


class RAGSystem:
    """Main RAG system orchestrator."""

    def __init__(self):
        """Initialize RAG system."""
        self.mcp_client = None
        self.pipeline = None
        self.app = None

    def setup_system(self) -> None:
        """Setup and validate system configuration."""
        print("\n[INFO] Initializing RAG System...\n")

        try:
            Config.validate()
            Config.ensure_dirs()
            print("[INFO] Configuration validated")
        except Exception as e:
            print(f"[ERROR] Configuration error: {e}")
            sys.exit(1)

    def load_pdf_and_create_vectorstore(self) -> None:
        """Load PDF, generate embeddings, and create vector store, or use cached store if no PDF path."""
        print("\n[INFO] Starting PDF Processing Pipeline...\n")
        try:
            pdf_path = UserInputHandler.get_pdf_path()
            if pdf_path is None:
                print("[INFO] Skipping PDF processing. Using cached vector stores.")
                return  # Do not reload or process, just use cache
            subject = UserInputHandler.get_subject()
            pdf_processor = PDFProcessor()
            embedding_manager = EmbeddingManager()
            print("\n[INFO] Processing PDF...")
            documents = pdf_processor.process_pdf(pdf_path)
            chunks = pdf_processor.split_documents(documents)
            print("\n[INFO] Generating embeddings...")
            texts = [doc.page_content for doc in chunks]
            embeddings = embedding_manager.generate_embeddings(texts)
            print("\n[INFO] Creating vector store...")
            embedding_wrapper = SentenceTransformerEmbeddingsWrapper(
                embedding_manager.model
            )
            vectorstore = VectorStore(embedding_wrapper)
            vectorstore.add_documents(chunks, embeddings, subject, pdf_path)
            print("[INFO] Vector store created successfully")
        except KeyboardInterrupt:
            print("\n[INFO] PDF processing cancelled")
        except Exception as e:
            print(f"[ERROR] PDF processing failed: {e}")
            sys.exit(1)

    def initialize_mcp_servers(self) -> None:
        """Initialize MCP servers for tool execution."""
        print("\n[INFO] Starting MCP Servers...\n")

        try:
            self.mcp_client = MCPClient()
            self.mcp_client.start_all()
            print("[INFO] MCP servers initialized")
        except Exception as e:
            print(f"[WARN] MCP initialization: {e}")

    def initialize_pipeline(self) -> None:
        """Initialize the LangGraph pipeline."""
        print("\n[INFO] Initializing LangGraph Pipeline...\n")

        try:
            if not self.mcp_client:
                self.mcp_client = MCPClient()

            self.pipeline = GraphPipeline(self.mcp_client)
            print("[INFO] Pipeline initialized")
        except Exception as e:
            print(f"[ERROR] Pipeline initialization failed: {e}")
            sys.exit(1)

    def launch_ui(self, share: bool = False) -> None:
        """Launch the Gradio UI."""
        print("\n[INFO] Launching Gradio UI...\n")

        if not self.pipeline:
            self.initialize_pipeline()

        try:
            self.app = GradioApp(self.pipeline)
            self.app.build_interface()
            print("[INFO] UI ready. Opening in browser...")
            self.app.launch(
                share=share,
                server_name="127.0.0.1",
                server_port=None,
            )
        except Exception as e:
            print(f"[ERROR] UI launch failed: {e}")
            sys.exit(1)
        finally:
            if self.mcp_client:
                self.mcp_client.stop_all()

    def run_interactive_mode(self) -> None:
        """Run in interactive query mode."""
        if not self.pipeline:
            self.initialize_pipeline()

        print("\n" + "=" * 60)
        print("INTERACTIVE MODE - Type questions (or 'q' to quit)")
        print("=" * 60 + "\n")

        while True:
            try:
                question = UserInputHandler.get_query()
                retrieval_params = UserInputHandler.get_retrieval_params()

                print("\n[INFO] Processing query...\n")
                result = self.pipeline.run_query(
                    question,
                    top_k=retrieval_params["top_k"],
                    score_threshold=retrieval_params["score_threshold"],
                )

                print("\n" + "=" * 60)
                print("ANSWER")
                print("=" * 60)
                print(f"\n{result.get('answer', 'No answer generated')}\n")

                domains = ", ".join(result.get("domains", []))
                print(f"Domains: {domains}")
                print(f"Confidence: {result.get('confidence', 0):.2f}")

                sources = result.get("sources", [])
                if sources:
                    print("\nSources:")
                    for src in sources:
                        print(f"  - {src}")

                print("\n")

            except KeyboardInterrupt:
                print("\n[INFO] Query cancelled")
                break

    def run(
        self,
        mode: str = "ui",
        skip_pdf: bool = False,
        share: bool = False,
    ) -> None:
        """
        Run the RAG system.
        
        Args:
            mode: 'ui' for Gradio, 'interactive' for CLI, 'setup' for just loading PDF
            skip_pdf: Skip PDF loading (use existing vectorstores)
            share: Create public Gradio link (ui mode only)
        """
        self.setup_system()

        if not skip_pdf and mode != "setup":
            self.load_pdf_and_create_vectorstore()

        if mode == "setup":
            print("[INFO] PDF setup complete")
            return

        self.initialize_mcp_servers()
        self.initialize_pipeline()

        if mode == "ui":
            self.launch_ui(share=share)
        elif mode == "interactive":
            self.run_interactive_mode()
        else:
            print(f"[ERROR] Unknown mode: {mode}")
            sys.exit(1)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Multi-Domain RAG System",
    )
    parser.add_argument(
        "--mode",
        choices=["ui", "interactive", "setup"],
        default="ui",
        help="Run mode (default: ui)",
    )
    parser.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Skip PDF processing (use existing vectorstores)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create public Gradio link",
    )

    args = parser.parse_args()

    system = RAGSystem()
    system.run(
        mode=args.mode,
        skip_pdf=args.skip_pdf,
        share=args.share,
    )


if __name__ == "__main__":
    main()
