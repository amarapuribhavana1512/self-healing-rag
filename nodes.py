# ============================================
# NODES.PY — Individual agent functions
# ============================================

import os
from typing import List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from state import RAGState

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ============================================
# GLOBAL VARIABLES
# ============================================

# Vector store (loaded once, shared by all nodes)
vectorstore = None

# Embedding model (loaded once)
embeddings = None

# ============================================
# SETUP FUNCTIONS
# ============================================

def load_embeddings():
    """Load HuggingFace embedding model"""
    global embeddings
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return embeddings

def load_vectorstore(vs):
    """Set the global vectorstore"""
    global vectorstore
    vectorstore = vs

def get_llm():
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1,
        max_tokens=1000
    )
# ============================================
# NODE 1 — RETRIEVE NODE
# ============================================

def retrieve_node(state: RAGState) -> RAGState:
    """
    Searches FAISS for relevant document chunks
    
    Real World Analogy:
    Like a LIBRARIAN 📚
    Gets your question
    Searches through all books
    Returns most relevant pages!
    
    Input: state with question
    Output: state with retrieved_chunks added
    """
    print("🔍 RETRIEVE NODE: Searching documents...")
    
    # Use rewritten question if available
    # Otherwise use original question
    query = state.get("rewritten_question") or state["question"]
    
    # Search FAISS for top 3 similar chunks
    if vectorstore is None:
        return {
            **state,
            "retrieved_chunks": [],
            "steps": state["steps"] + ["❌ No documents loaded!"]
        }
    
    # Search vector store
    docs = vectorstore.similarity_search(query, k=3)
    
    # Extract text from documents
    chunks = [doc.page_content for doc in docs]
    
    print(f"✅ Retrieved {len(chunks)} chunks!")
    
    return {
        **state,
        "retrieved_chunks": chunks,
        "steps": state["steps"] + [
            f"🔍 Retrieved {len(chunks)} chunks for: '{query[:50]}...'"
        ]
    }

# ============================================
# NODE 2 — GENERATE NODE
# ============================================

def generate_node(state: RAGState) -> RAGState:
    """
    Generates answer from retrieved chunks
    
    Real World Analogy:
    Like a STUDENT 📝
    Given relevant textbook pages
    Writes an answer to the question!
    
    Input: state with retrieved_chunks
    Output: state with answer added
    """
    print("🧠 GENERATE NODE: Creating answer...")
    
    question = state["question"]
    chunks = state["retrieved_chunks"]
    
    # If no chunks retrieved
    if not chunks:
        return {
            **state,
            "answer": "I could not find relevant information.",
            "steps": state["steps"] + ["⚠️ No chunks to generate from!"]
        }
    
    # Combine chunks into context
    context = "\n\n".join(chunks)
    
    # Build prompt
    prompt = PromptTemplate.from_template(
        """You are a helpful AI assistant.
        
Answer the question based ONLY on the context below.
Do NOT use any outside knowledge.
If the answer is not in the context, say exactly:
"I cannot find this information in the document."

Context:
{context}

Question: {question}

Answer:"""
    )
    
    # Create chain
    llm = get_llm()
    chain = prompt | llm | StrOutputParser()
    
    # Generate answer
    answer = chain.invoke({
        "context": context,
        "question": question
    })
    
    print(f"✅ Generated answer: {answer[:100]}...")
    
    return {
        **state,
        "answer": answer,
        "steps": state["steps"] + [
            f"🧠 Generated answer from {len(chunks)} chunks"
        ]
    }

# ============================================
# NODE 3 — CRITIQUE NODE (The Magic!)
# ============================================

def critique_node(state: RAGState) -> RAGState:
    """
    Evaluates if answer is grounded in chunks
    
    Real World Analogy:
    Like a FACT CHECKER 🔍
    Reads the answer
    Checks if every claim is in the sources
    Approves or rejects!
    
    This is what makes it SELF-HEALING!
    
    Input: state with answer + chunks
    Output: state with is_grounded + critique
    """
    print("🔎 CRITIQUE NODE: Evaluating answer quality...")
    
    answer = state["answer"]
    chunks = state["retrieved_chunks"]
    question = state["question"]
    
    # Build critique prompt
    critique_prompt = PromptTemplate.from_template(
        """You are a strict fact-checking agent.

Your job is to evaluate if the given ANSWER is properly 
grounded in the provided CONTEXT CHUNKS.

CONTEXT CHUNKS:
{context}

QUESTION: {question}

ANSWER: {answer}

Evaluate the answer carefully:
1. Is every claim in the answer supported by the context?
2. Did the AI make up any information not in the context?
3. Is the answer relevant to the question?

Respond in EXACTLY this format:
VERDICT: [GROUNDED or NOT_GROUNDED]
REASON: [One sentence explanation]

Examples:
VERDICT: GROUNDED
REASON: The answer accurately reflects the information in the context chunks.

VERDICT: NOT_GROUNDED
REASON: The answer mentions X which is not found in any of the provided chunks."""
    )
    
    # Create critique chain
    llm = get_llm()
    chain = critique_prompt | llm | StrOutputParser()
    
    context = "\n\n".join(chunks)
    
    # Get critique
    critique_response = chain.invoke({
        "context": context,
        "question": question,
        "answer": answer
    })
    
    print(f"📋 Critique: {critique_response}")
    
    # Parse verdict
    is_grounded = "VERDICT: GROUNDED" in critique_response
    
    if is_grounded:
        print("✅ Answer is GROUNDED! Ready to return!")
        step_message = "✅ Critic approved: Answer is grounded!"
    else:
        print("❌ Answer is NOT GROUNDED! Will retry...")
        step_message = "❌ Critic rejected: Answer not grounded!"
    
    return {
        **state,
        "is_grounded": is_grounded,
        "critique": critique_response,
        "steps": state["steps"] + [step_message]
    }

# ============================================
# NODE 4 — REWRITE NODE
# ============================================

def rewrite_node(state: RAGState) -> RAGState:
    """
    Rewrites query to get better retrieval
    
    Real World Analogy:
    Like rephrasing a Google search 🔄
    First search: "python error fix"
    Better search: "python AttributeError solution"
    
    When critic rejects → rewrite → retry!
    
    Input: state with original question + critique
    Output: state with rewritten_question
    """
    print("✏️ REWRITE NODE: Improving query...")
    
    question = state["question"]
    critique = state.get("critique", "")
    retry_count = state["retry_count"] + 1
    
    # Build rewrite prompt
    rewrite_prompt = PromptTemplate.from_template(
        """You are an expert at reformulating search queries.

The original question failed to retrieve good results.

Original Question: {question}

Critique of previous attempt: {critique}

Please rewrite the question to:
1. Be more specific
2. Use different keywords
3. Focus on the key concepts
4. Help retrieve better document chunks

Respond with ONLY the rewritten question.
No explanation needed."""
    )
    
    llm = get_llm()
    chain = rewrite_prompt | llm | StrOutputParser()
    
    rewritten = chain.invoke({
        "question": question,
        "critique": critique
    })
    
    print(f"✅ Rewritten query: {rewritten}")
    
    return {
        **state,
        "rewritten_question": rewritten,
        "retry_count": retry_count,
        "steps": state["steps"] + [
            f"✏️ Retry #{retry_count}: Rewrote query to: '{rewritten[:50]}...'"
        ]
    }

# ============================================
# NODE 5 — FINALIZE NODE
# ============================================

def finalize_node(state: RAGState) -> RAGState:
    """
    Returns final answer to user
    
    Called when:
    - Critic approved the answer ✅
    - OR max retries reached
    
    Input: state with answer
    Output: state with final_answer
    """
    print("🎉 FINALIZE NODE: Preparing final answer...")
    
    answer = state["answer"]
    retry_count = state["retry_count"]
    
    if state.get("is_grounded"):
        final_message = f"{answer}"
        step = "🎉 Final answer delivered!"
    else:
        final_message = (
            f"{answer}\n\n"
            f"⚠️ Note: After {retry_count} attempts, "
            f"the system could not fully verify this answer. "
            f"Please verify with the source document."
        )
        step = f"⚠️ Max retries reached after {retry_count} attempts"
    
    return {
        **state,
        "final_answer": final_message,
        "steps": state["steps"] + [step]
    }

# ============================================
# ROUTING FUNCTION
# ============================================

def should_retry(state: RAGState) -> str:
    """
    Decides what to do after critique
    
    This is the DECISION MAKER!
    
    Returns:
    "finalize" → answer is good, return it!
    "rewrite"  → answer is bad, try again!
    "finalize" → too many retries, give up!
    
    Real World Analogy:
    Like a MANAGER deciding:
    "Good work → ship it!"
    "Needs improvement → redo it!"
    "Too many revisions → just ship it!"
    """
    is_grounded = state.get("is_grounded", False)
    retry_count = state["retry_count"]
    max_retries = state["max_retries"]
    
    if is_grounded:
        print("✅ Decision: FINALIZE (answer approved!)")
        return "finalize"
    elif retry_count >= max_retries:
        print(f"⚠️ Decision: FINALIZE (max {max_retries} retries reached!)")
        return "finalize"
    else:
        print(f"🔄 Decision: REWRITE (retry {retry_count + 1}/{max_retries})")
        return "rewrite"