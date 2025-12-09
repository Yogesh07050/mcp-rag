"""
Gradio UI Module.
Provides web interface for the RAG system.
"""

import json
import gradio as gr
from .graph_pipeline import GraphPipeline
from .config import Config


class GradioApp:
    """Gradio interface for the RAG system."""

    def __init__(self, pipeline: GraphPipeline = None):
        """
        Initialize GradioApp.
        
        Args:
            pipeline: GraphPipeline instance
        """
        self.pipeline = pipeline or GraphPipeline()
        self.demo = None

    def make_json_safe(self, data):
        """Convert Python objects to JSON-safe format."""
        try:
            return json.loads(json.dumps(data, default=str))
        except:
            return str(data)

    def format_retrieved_chunks(self, retrieved_docs):
        """Format retrieved chunks for display."""
        retrieved_docs = self.make_json_safe(retrieved_docs)

        if not retrieved_docs:
            return "No documents retrieved."

        output = []
        for domain, docs in retrieved_docs.items():
            output.append(f"\n### {domain.upper()} Domain\n")
            output.append("-" * 60)

            for i, doc in enumerate(docs, 1):
                output.append(f"\n**Chunk {i}:**")

                score = doc.get("similarity_score", "0")
                output.append(f"- **Similarity Score:** {score:.4f}")

                metadata = doc.get("metadata", {})
                output.append(f"- **Source:** {metadata.get('source', 'Unknown')}")

                if "page" in metadata:
                    output.append(f"- **Page:** {metadata['page']}")

                content = str(doc.get("content", ""))[:300]
                output.append(f"\n**Content Preview:**\n{content}...")
                output.append("\n" + "-" * 60)

        return "\n".join(output)

    def format_tool_selections(self, tool_selections, domain_results):
        """Format tool selection information."""
        tool_selections = self.make_json_safe(tool_selections)
        domain_results = self.make_json_safe(domain_results)

        if not tool_selections:
            return "No tools were selected."

        output = []
        for domain, tool_info in tool_selections.items():
            output.append(f"\n### {domain.upper()} Domain")

            output.append(f"- **Tool Selected:** {tool_info.get('tool', 'Unknown')}")
            output.append(f"- **Reasoning:** {tool_info.get('reasoning', 'No reasoning')}")
            output.append(
                f"- **Documents Used:** {len(tool_info.get('docs', []))}"
            )

            if domain in domain_results:
                ans = str(domain_results[domain].get("answer", ""))
                status = "Success" if "Error" not in ans else "Error"
                output.append(f"- **Result Status:** {status}")

            output.append("")

        return "\n".join(output)

    def query_rag_system(self, question, top_k, score_threshold):
        """Main query function."""
        if not question.strip():
            return "Please enter a question.", "", "", "", ""

        try:
            result = self.pipeline.run_query(
                question,
                top_k=int(top_k),
                score_threshold=float(score_threshold),
            )

            answer = result.get("answer", "No answer generated")
            confidence = result.get("confidence", 0.0)
            domains = ", ".join(result.get("domains", []))
            sources = "\n".join(
                [f"- {src}" for src in result.get("sources", [])]
            )

            chunks_display = self.format_retrieved_chunks(
                result.get("retrieved_docs", {})
            )

            tool_selections = result.get("tool_selections", {})
            domain_results = result.get("domain_results", {})
            tools_display = self.format_tool_selections(
                tool_selections,
                domain_results,
            )

            total_docs = sum(
                len(docs)
                for docs in result.get("retrieved_docs", {}).values()
            )
            is_multi_domain = len(result.get("domains", [])) > 1

            summary = f"""**Query Information:**
- **Domains Identified:** {domains if domains else 'None'}
- **Total Documents Retrieved:** {total_docs}
- **Multi-Domain Synthesis:** {'Yes' if is_multi_domain else 'No'}
- **Confidence Score:** {confidence:.2f}
"""

            return answer, summary, chunks_display, tools_display, sources

        except Exception as e:
            error_msg = f"Error processing query: {str(e)}"
            return error_msg, "", "", "", ""

    def build_interface(self):
        """Build the Gradio interface."""
        with gr.Blocks(title="Multi-Domain RAG System") as demo:

            gr.Markdown(
                """
            # 🎓 Multi-Domain RAG System
            Ask questions about **Mathematics**, **Physics**, or **Social Studies**.
            The system will automatically detect the domain(s) and retrieve information.
            """
            )

            with gr.Row():
                with gr.Column(scale=2):
                    question_input = gr.Textbox(
                        label="Enter your question",
                        placeholder="e.g., 'Explain petroleum' or 'What are sets?'",
                        lines=3,
                    )

                    with gr.Row():
                        top_k_slider = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=Config.DEFAULT_TOP_K,
                            step=1,
                            label="Top K Documents",
                        )

                        threshold_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=Config.DEFAULT_SCORE_THRESHOLD,
                            step=0.05,
                            label="Similarity Threshold",
                        )

                    submit_btn = gr.Button(
                        "🔍 Search",
                        variant="primary",
                        size="lg",
                    )
                    clear_btn = gr.Button(
                        "Clear",
                        variant="secondary",
                    )

                with gr.Column(scale=1):
                    summary_output = gr.Markdown(label="Query Summary")

            with gr.Tab("Answer"):
                answer_output = gr.Markdown(label="Generated Answer")
                sources_output = gr.Markdown(label="Sources")

            with gr.Tab("Retrieved Documents"):
                chunks_output = gr.Markdown(label="Retrieved Chunks")

            with gr.Tab("Tool Selection"):
                tools_output = gr.Markdown(label="Selected Tools & Reasoning")

            gr.Examples(
                examples=[
                    ["What is petroleum?", Config.DEFAULT_TOP_K, Config.DEFAULT_SCORE_THRESHOLD],
                    ["Explain the concept of sets in mathematics", Config.DEFAULT_TOP_K, Config.DEFAULT_SCORE_THRESHOLD],
                    ["What are Newton's laws of motion?", Config.DEFAULT_TOP_K, Config.DEFAULT_SCORE_THRESHOLD],
                    ["Tell me about biogas", Config.DEFAULT_TOP_K, Config.DEFAULT_SCORE_THRESHOLD],
                ],
                inputs=[question_input, top_k_slider, threshold_slider],
            )

            submit_btn.click(
                fn=self.query_rag_system,
                inputs=[question_input, top_k_slider, threshold_slider],
                outputs=[
                    answer_output,
                    summary_output,
                    chunks_output,
                    tools_output,
                    sources_output,
                ],
            )

            clear_btn.click(
                fn=lambda: ("", "", "", "", ""),
                outputs=[
                    answer_output,
                    summary_output,
                    chunks_output,
                    tools_output,
                    sources_output,
                ],
            )

            question_input.submit(
                fn=self.query_rag_system,
                inputs=[question_input, top_k_slider, threshold_slider],
                outputs=[
                    answer_output,
                    summary_output,
                    chunks_output,
                    tools_output,
                    sources_output,
                ],
            )

        self.demo = demo
        return demo

    def launch(
        self,
        share: bool = False,
        server_name: str = "127.0.0.1",
        server_port: int = None,
    ):
        """
        Launch the Gradio interface.
        
        Args:
            share: Whether to create a public link
            server_name: Server hostname
            server_port: Server port
        """
        if not self.demo:
            self.build_interface()

        self.demo.launch(
            share=share,
            server_name=server_name,
            server_port=server_port,
        )
