# ============================================
# RAG_GRAPH.PY — LangGraph workflow
# ============================================

from langgraph.graph import StateGraph, END
from state import RAGState
from nodes import (
    retrieve_node,
    generate_node,
    critique_node,
    rewrite_node,
    finalize_node,
    should_retry
)

def build_rag_graph():
    """
    Builds the Self-Healing RAG workflow
    
    Real World Analogy:
    Like drawing a FLOWCHART!
    
    The flow:
    
    START
      ↓
    RETRIEVE (search docs)
      ↓
    GENERATE (create answer)
      ↓
    CRITIQUE (check quality)
      ↓
    Should retry?
    ├── YES → REWRITE → RETRIEVE again
    └── NO  → FINALIZE → END
    
    This is a CYCLICAL graph!
    Can loop multiple times!
    """
    
    # ---- CREATE GRAPH ----
    # StateGraph takes our state definition
    workflow = StateGraph(RAGState)
    
    # ---- ADD NODES ----
    # Each node = one step in the workflow
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("critique", critique_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("finalize", finalize_node)
    
    # ---- ADD EDGES ----
    # Edges = connections between nodes
    # "After retrieve → go to generate"
    
    # Linear edges (always go here next):
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "critique")
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("finalize", END)
    
    # ---- ADD CONDITIONAL EDGE ----
    # After critique → DECIDE what to do!
    # should_retry function makes the decision
    workflow.add_conditional_edges(
        "critique",          # After this node
        should_retry,        # Call this function
        {
            "finalize": "finalize",  # If returns "finalize"
            "rewrite": "rewrite"     # If returns "rewrite"
        }
    )
    
    # ---- SET ENTRY POINT ----
    # Where does the workflow START?
    workflow.set_entry_point("retrieve")
    
    # ---- COMPILE ----
    # Like building the actual machine!
    app = workflow.compile()
    
    return app


def run_rag_graph(question: str, max_retries: int = 2):
    """
    Runs the Self-Healing RAG pipeline
    
    Input: User's question
    Output: Final answer + steps taken
    """
    
    # Build the graph
    graph = build_rag_graph()
    
    # Initial state
    initial_state = RAGState(
        question=question,
        rewritten_question=None,
        retrieved_chunks=[],
        answer=None,
        is_grounded=None,
        critique=None,
        retry_count=0,
        max_retries=max_retries,
        final_answer=None,
        steps=["🚀 Starting Self-Healing RAG pipeline..."]
    )
    
    # Run the graph!
    final_state = graph.invoke(initial_state)
    
    return final_state