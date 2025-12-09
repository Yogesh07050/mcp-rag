from mcp.server.fastmcp import FastMCP
from typing import List, Dict
from openai import OpenAI
import os
import logging
import httpx
from dotenv import load_dotenv

load_dotenv()

# Suppress all logging to prevent HTTP request logs
logging.getLogger().setLevel(logging.ERROR)
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("httpcore").setLevel(logging.ERROR)

# Initialize FastMCP server for PHYSICS domain
app = FastMCP("rag-physics-server")

# Initialize OpenAI client with logging disabled
http_client = httpx.Client()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), http_client=http_client)


# =====================================================
# UTILITY FUNCTIONS
# =====================================================


def extract_content_from_chunks(chunks: List[Dict]) -> str:
    if not chunks:
        return ""
    # Handle both simple chunks (with 'content' field) and complex chunks (from retrieval)
    contents = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            content = chunk.get("content", "")
            if content:
                contents.append(content)
        elif isinstance(chunk, str):
            contents.append(chunk)
    return "\n\n".join(contents)


# =====================================================
# TOOL 1: Solve Physics Problem using GPT
# =====================================================


@app.tool()
def solve_physics_problem(problem: str, chunks: List[Dict]) -> Dict:
    context = extract_content_from_chunks(chunks)
    if not context:
        return {
            "answer": "No context documents available to help solve this physics problem."
        }
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are a precise physics assistant. Your ONLY job is to use information from the provided context.

CRITICAL RULES:
1. You must ONLY use formulas, laws, and methods explicitly stated in the provided context
2. Do NOT add any external physics knowledge, formulas, or principles not in the context
3. Do NOT elaborate or add steps beyond what is shown in the context
4. If the context is incomplete or doesn't contain the solution method, state: "The provided context only mentions [brief summary]. The complete solution method is not available in the source material."
5. Do NOT use headings, bold text, or references to sources
6. Write in a natural, professional style using only the methods given

Think of yourself as following a textbook page - you can only use what's written on that page."""
                },
                {
                    "role": "user",
                    "content": f"""CONTEXT PROVIDED (this is ALL the information you have):
---
{context}
---

PROBLEM TO SOLVE: {problem}

INSTRUCTIONS:
- Use ONLY the methods, formulas, and approaches shown in the context
- If the exact solution method isn't in the context, don't fabricate steps
- If you can solve it using information from the context, show the steps
- If the context doesn't contain enough information, acknowledge this limitation

YOUR ANSWER (using ONLY the context above):"""
                },
            ],
            temperature=0.1,
        )
        answer = response.choices[0].message.content
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error solving problem: {str(e)}"}


# =====================================================
# TOOL 2: Explain Physical Concept using GPT
# =====================================================


@app.tool()
def explain_physical_concept(*args, **kwargs) -> Dict:
    # Handle both positional and keyword arguments
    if len(args) >= 2:
        concept = args[0]
        chunks = args[1]
    elif 'concept' in kwargs and 'chunks' in kwargs:
        concept = kwargs['concept']
        chunks = kwargs['chunks']
    else:
        return {"error": "Missing required parameters: concept and chunks"}
    
    context = extract_content_from_chunks(chunks)
    if not context:
        return {
            "answer": f"No context documents available about the concept '{concept}'."
        }
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are a precise physics assistant. Your ONLY job is to extract and present information from the provided context.

CRITICAL RULES:
1. You must ONLY use information explicitly stated in the provided context
2. Do NOT add any external physics knowledge, laws, or examples not in the context
3. Do NOT elaborate, expand, or infer details beyond what is written
4. If the context is incomplete or brief, keep your answer equally brief
5. If the context doesn't fully answer the question, explicitly state: "The provided context only mentions [brief summary]. Additional information is not available in the source material."
6. Do NOT use headings, bold text, or references to sources
7. Write in a natural, professional style using only the facts given

Think of yourself as a librarian who can only read aloud what's on the page - nothing more."""
                },
                {
                    "role": "user",
                    "content": f"""CONTEXT PROVIDED (this is ALL the information you have):
---
{context}
---

CONCEPT: {concept}

INSTRUCTIONS:
- Read the context carefully
- Extract ONLY the relevant information that directly appears in the context
- If specific laws, formulas, or detailed explanations are NOT in the context, do NOT include them
- If the context is incomplete, acknowledge this limitation
- Keep your answer proportional to the amount of information in the context

YOUR ANSWER (using ONLY the context above):"""
                },
            ],
            temperature=0.1,
        )
        answer = response.choices[0].message.content
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error explaining concept: {str(e)}"}


if __name__ == "__main__":
    import os
    import uvicorn
    port = int(os.environ.get("MCP_SERVER_PORT", "8003"))
    print(f"Starting RAG Physics MCP Server on port {port} with GPT...", flush=True)
    app.run(transport="http", port=port)