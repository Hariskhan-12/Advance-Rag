from pydantic import BaseModel
from typing import List, Optional

class QueryRequest(BaseModel):
    question: str

class SourceDoc(BaseModel):
    content: str
    score: Optional[float] = None
    source: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDoc]