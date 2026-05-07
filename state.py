from typing import TypedDict, List, Optional

class RAGState(TypedDict):
    question: str
    rewritten_question: Optional[str]
    retrieved_chunks: List[str]
    answer: Optional[str]
    is_grounded: Optional[bool]
    critique: Optional[str]
    retry_count: int
    max_retries: int
    final_answer: Optional[str]
    steps: List[str]