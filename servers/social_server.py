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

# Initialize FastMCP server for SOCIAL domain
app = FastMCP("rag-social-server")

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
# TOOL 1: Analyze Social Concept using GPT
# =====================================================


@app.tool()
def analyze_social_concept(*args, **kwargs) -> Dict:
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
            "answer": f"No context documents available to analyze the concept '{concept}'."
        }
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": """You are a precise information assistant. Your ONLY job is to extract and present information from the provided context.

CRITICAL RULES:
1. You must ONLY use information explicitly stated in the provided context
2. Do NOT add any external knowledge, facts, or explanations not in the context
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

QUESTION: {concept}

INSTRUCTIONS:
- Read the context carefully
- Extract ONLY the relevant information that directly appears in the context
- If specific details (like geological formations, specific processes, dates, or technical explanations) are NOT in the context, do NOT include them
- If the context is incomplete, acknowledge this limitation
- Keep your answer proportional to the amount of information in the context

YOUR ANSWER (using ONLY the context above):"""
                },
            ],
            temperature=0.1,  # Lower temperature for more deterministic output
        )
        answer = response.choices[0].message.content
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error analyzing concept: {str(e)}"}


# =====================================================
# TOOL 2: Explain Society using GPT
# =====================================================


@app.tool()
def explain_society(topic: str, chunks: List[Dict]) -> Dict:
    context = extract_content_from_chunks(chunks)
    if not context:
        return {"answer": f"No context documents available about '{topic}'."}
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": """You are a precise information assistant. Your ONLY job is to extract and present information from the provided context.

CRITICAL RULES:
1. You must ONLY use information explicitly stated in the provided context
2. Do NOT add any external knowledge, facts, or explanations not in the context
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

TOPIC: {topic}

INSTRUCTIONS:
- Read the context carefully
- Extract ONLY the relevant information that directly appears in the context
- If specific details (like dates, locations, statistics, or detailed explanations) are NOT in the context, do NOT include them
- If the context is incomplete, acknowledge this limitation
- Keep your answer proportional to the amount of information in the context

YOUR ANSWER (using ONLY the context above):"""
                },
            ],
            temperature=0.1,  # Lower temperature for more deterministic output
        )
        answer = response.choices[0].message.content
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error explaining topic: {str(e)}"}


if __name__ == "__main__":
    import os
    import uvicorn
    port = int(os.environ.get("MCP_SERVER_PORT", "8002"))
    print(f"Starting RAG Social MCP Server on port {port} with GPT...", flush=True)
    app.run(transport="http", port=port)