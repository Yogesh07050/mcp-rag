"""
LangGraph Pipeline Module.
Orchestrates the RAG workflow with domain detection, retrieval, and generation.
"""

import json
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from .config import Config
from .vector_store import load_all_subject_vectorstores
from .mcp_client import MCPClient


class AgentState(TypedDict):
    """State schema for the LangGraph workflow."""

    question: str
    domains: List[str]
    retrieved_docs: Dict[str, List[Dict[str, Any]]]
    query: str
    context: str
    sources: List[str]
    confidence: float
    answer: str
    llm: Any
    top_k: int
    score_threshold: float
    return_context: bool
    stop_workflow: bool
    domain_results: Dict[str, Dict[str, Any]]
    tool_selections: Dict[str, Dict[str, Any]]


class GraphPipeline:
    """Main LangGraph pipeline for RAG workflow."""

    def __init__(self, mcp_client: MCPClient = None):
        """
        Initialize GraphPipeline.
        
        Args:
            mcp_client: MCPClient instance for tool execution
        """
        self.mcp_client = mcp_client or MCPClient()
        self.llm = ChatOpenAI(
            model=Config.LLM_MODEL,
            temperature=Config.LLM_TEMPERATURE,
            api_key=Config.OPENAI_API_KEY,
        )
        self.workflow = None
        self.app = None
        self._build_graph()

    def _build_graph(self) -> None:
        """Build the LangGraph workflow."""
        self.workflow = StateGraph(AgentState)

        self.workflow.add_node("decide_domain", self._decide_domain)
        self.workflow.add_node("retrieve", self._retrieve_documents)
        self.workflow.add_node("generate", self._generation_state)

        self.workflow.set_entry_point("decide_domain")
        self.workflow.add_edge("decide_domain", "retrieve")
        self.workflow.add_edge("retrieve", "generate")
        self.workflow.add_edge("generate", END)

        self.app = self.workflow.compile()

    def _decide_domain(self, state: AgentState) -> dict:
        """Decide relevant domains for the question."""
        question = state["question"]

        response = self.llm.invoke(
            f"""Decide the relevant subject domains for the question:
"{question}"

Available domains: {', '.join(Config.AVAILABLE_DOMAINS)}.

If NOT relevant to any domain, respond with "none".
If relevant, respond with comma-separated list (e.g., "maths" or "physics, social").
Respond with ONLY the domain names, nothing else."""
        ).content.strip().lower()

        domains = [d.strip() for d in response.split(",") if d.strip()]

        if not domains or "none" in domains:
            return {
                "domains": [],
                "answer": "This question is not relevant to available domains. Ask about maths, physics, or social studies.",
                "sources": [],
                "confidence": 0.0,
                "stop_workflow": True,
                "domain_results": {},
                "tool_selections": {},
            }

        return {
            "domains": domains,
            "stop_workflow": False,
        }

    def _retrieve_documents(self, state: AgentState) -> dict:
        """Retrieve documents from vector stores."""
        if state.get("stop_workflow", False):
            return state

        question = state["question"]
        requested_domains = state.get("domains", [])
        top_k = state.get("top_k", Config.DEFAULT_TOP_K)
        score_threshold = state.get("score_threshold", Config.DEFAULT_SCORE_THRESHOLD)

        if score_threshold is None or score_threshold < 0 or score_threshold > 1:
            score_threshold = Config.DEFAULT_SCORE_THRESHOLD

        all_vectorstores = load_all_subject_vectorstores()

        if not requested_domains:
            requested_domains = list(all_vectorstores.keys())

        retrieved_by_domain: Dict[str, List[Dict[str, Any]]] = {}

        for domain in requested_domains:
            if domain not in all_vectorstores:
                continue

            stores = all_vectorstores[domain]
            domain_docs: List[Dict[str, Any]] = []
            seen_content = set()

            for idx, store in enumerate(stores):
                if not store.vectorstore:
                    continue

                try:
                    docs_and_scores = store.vectorstore.similarity_search_with_score(
                        question,
                        k=top_k,
                    )
                except Exception as e:
                    print(f"[WARN] Retrieval error in {domain}: {e}")
                    continue

                for rank, (doc, distance) in enumerate(docs_and_scores):
                    similarity_score = 1 / (1 + distance)

                    if similarity_score < score_threshold:
                        continue

                    content_hash = hash(
                        (doc.page_content, doc.metadata.get("page"))
                    )
                    if content_hash in seen_content:
                        continue
                    seen_content.add(content_hash)

                    domain_docs.append(
                        {
                            "id": doc.metadata.get("id", f"{domain}_{idx}_{rank}"),
                            "content": doc.page_content,
                            "metadata": doc.metadata,
                            "similarity_score": float(similarity_score),
                            "distance": float(distance),
                            "rank": len(domain_docs) + 1,
                            "domain": domain,
                        }
                    )

            if domain_docs:
                domain_docs.sort(
                    key=lambda x: x["similarity_score"],
                    reverse=True,
                )
                retrieved_by_domain[domain] = domain_docs[:top_k]

        return {"retrieved_docs": retrieved_by_domain}

    def _generation_state(self, state: AgentState) -> dict:
        """Generate answer using LLM and MCP tools."""
        retrieved_by_domain = state.get("retrieved_docs", {})
        question = state.get("question", "")

        if not retrieved_by_domain:
            return {
                "answer": "No documents found to answer your question.",
                "sources": [],
                "confidence": 0.0,
                "domain_results": {},
                "tool_selections": {},
            }

        domain_tool_selections = {}

        for domain, docs in retrieved_by_domain.items():
            if not docs:
                continue

            context_preview = "\n".join(
                [f"- {doc.get('content', '')[:100]}..." for doc in docs[:2]]
            )

            domain_tools = self._get_domain_tools(domain)

            try:
                tool_selection = self.llm.invoke(
                    f"""**Question:** {question}

**Domain:** {domain.upper()}

**Sample Documents:**
{context_preview}

**Available Tools:**
{domain_tools}

Decide the best tool. Respond with JSON only:
{{"tool": "tool_name", "reasoning": "brief explanation"}}"""
                ).content.strip()

                # Extract JSON from response (handle markdown code blocks)
                if "```" in tool_selection:
                    tool_selection = tool_selection.split("```")[1]
                    if tool_selection.startswith("json"):
                        tool_selection = tool_selection[4:]
                    tool_selection = tool_selection.strip()

                decision = json.loads(tool_selection)
                domain_tool_selections[domain] = {
                    "tool": decision.get("tool", ""),
                    "reasoning": decision.get("reasoning", ""),
                    "docs": docs,
                }

            except json.JSONDecodeError as e:
                print(f"[WARN] Tool selection error for {domain}: Invalid JSON - {e}")
                print(f"[DEBUG] LLM response was: {repr(tool_selection)}")
                continue
            except Exception as e:
                print(f"[WARN] Tool selection error for {domain}: {e}")
                print(f"[DEBUG] Tool selection response: {repr(tool_selection)}")
                continue

        if not domain_tool_selections:
            return {
                "answer": "Could not select tools for any domain.",
                "sources": [],
                "confidence": 0.0,
                "domain_results": {},
                "tool_selections": {},
            }

        domain_results = {}

        for domain, tool_info in domain_tool_selections.items():
            try:
                tool_name = tool_info["tool"]
                clean_parameters = {"chunks": tool_info["docs"]}

                tool_param_mapping = {
                    "solve_equation": "equation",
                    "summarize_topic": "topic",
                    "solve_physics_problem": "problem",
                    "explain_physical_concept": "concept",
                    "analyze_social_concept": "concept",
                    "explain_society": "topic",
                }

                if tool_name in tool_param_mapping:
                    param_name = tool_param_mapping[tool_name]
                    clean_parameters[param_name] = question

                result = self.mcp_client.call_tool(domain, tool_name, clean_parameters)

                if isinstance(result, dict) and "answer" in result:
                    domain_results[domain] = {
                        "answer": result["answer"],
                        "tool": tool_name,
                        "reasoning": tool_info["reasoning"],
                        "doc_count": len(tool_info["docs"]),
                    }
                else:
                    domain_results[domain] = {
                        "answer": str(result),
                        "tool": tool_name,
                        "reasoning": tool_info["reasoning"],
                        "doc_count": len(tool_info["docs"]),
                    }

            except Exception as e:
                print(f"[WARN] Tool execution error for {domain}: {e}")
                domain_results[domain] = {
                    "answer": f"Error: {str(e)}",
                    "tool": tool_info.get("tool", "unknown"),
                    "reasoning": tool_info.get("reasoning", ""),
                    "doc_count": 0,
                }

        if len(domain_results) == 1:
            single_domain = list(domain_results.keys())[0]
            final_answer = domain_results[single_domain]["answer"]
            all_sources = self._extract_sources(
                retrieved_by_domain[single_domain]
            )
            confidence = self._calculate_confidence(
                retrieved_by_domain[single_domain]
            )
        else:
            final_answer = self._synthesize_multi_domain(
                question,
                domain_results,
                retrieved_by_domain,
            )
            all_sources = []
            for domain, docs in retrieved_by_domain.items():
                all_sources.extend(self._extract_sources(docs))

            total_confidence = sum(
                self._calculate_confidence(docs)
                for docs in retrieved_by_domain.values()
            )
            confidence = total_confidence / len(retrieved_by_domain)

        return {
            "answer": final_answer,
            "sources": all_sources[:5],
            "confidence": confidence,
            "domain_results": domain_results,
            "tool_selections": domain_tool_selections,
        }

    def _get_domain_tools(self, domain: str) -> str:
        """Get available tools for a domain."""
        tool_mapping = {
            "maths": '1. "solve_equation" - Solve mathematical equations\n2. "summarize_topic" - Explain concepts',
            "physics": '1. "solve_physics_problem" - Solve physics problems\n2. "explain_physical_concept" - Explain concepts',
            "social": '1. "analyze_social_concept" - Analyze social concepts\n2. "explain_society" - Explain topics',
        }
        return tool_mapping.get(domain, tool_mapping["maths"])

    def _extract_sources(self, docs: List[Dict]) -> List[str]:
        """Extract source information from documents."""
        sources = []
        for doc in docs[:3]:
            source = doc.get("metadata", {}).get("source", "Unknown")
            page = doc.get("metadata", {}).get("page", "")
            source_str = f"{source}" + (f" (Page {page})" if page else "")
            if source_str not in sources:
                sources.append(source_str)
        return sources

    def _calculate_confidence(self, docs: List[Dict]) -> float:
        """Calculate average confidence score."""
        if not docs:
            return 0.0
        return sum(doc.get("similarity_score", 0) for doc in docs) / len(docs)

    def _synthesize_multi_domain(
        self,
        question: str,
        domain_results: Dict[str, Dict],
        retrieved_by_domain: Dict[str, List[Dict]],
    ) -> str:
        """Synthesize results from multiple domains."""
        domain_summaries = [
            f"**{domain.upper()}:** {result['answer'][:300]}"
            for domain, result in domain_results.items()
        ]

        try:
            synthesis_prompt = f"""**Question:** {question}

**Domain Results:**
{chr(10).join(domain_summaries)}

Synthesize these domain-specific results into a unified answer. ONLY use the provided information, do not add external knowledge."""

            synthesis = self.llm.invoke(synthesis_prompt).content

            return synthesis

        except Exception as e:
            print(f"[WARN] Synthesis error: {e}")
            fallback = "\n\n".join(
                [
                    f"**{domain.upper()}:** {result['answer']}"
                    for domain, result in domain_results.items()
                ]
            )
            return fallback

    def run_query(
        self,
        question: str,
        top_k: int = None,
        score_threshold: float = None,
    ) -> dict:
        """
        Run a complete query through the pipeline.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve (default from config)
            score_threshold: Similarity threshold (default from config)
            
        Returns:
            Complete result dictionary
        """
        state = {
            "question": question,
            "domains": [],
            "retrieved_docs": {},
            "query": question,
            "context": "",
            "sources": [],
            "confidence": 0.0,
            "answer": "",
            "llm": self.llm,
            "top_k": top_k or Config.DEFAULT_TOP_K,
            "score_threshold": score_threshold or Config.DEFAULT_SCORE_THRESHOLD,
            "return_context": True,
            "stop_workflow": False,
            "domain_results": {},
            "tool_selections": {},
        }

        result = self.app.invoke(state)
        return result
