"""
FastAPI Backend for RAG System
Provides POST /api/query endpoint for question answering
"""

import os
from typing import List
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Configuration
CHROMA_PATH = "./chroma_db"
TOP_K = 5
SIMILARITY_THRESHOLD = 0.3

# Initialize FastAPI app
app = FastAPI(
    title="RAG API",
    description="Retrieval-Augmented Generation API for AI Knowledge Base",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class QueryRequest(BaseModel):
    question: str


class Source(BaseModel):
    content: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]


# Strict grounding prompt
SYSTEM_PROMPT = """You are a helpful assistant. Answer the question using ONLY the following context. 
If the answer is not in the context, say 'Not enough information in the knowledge base.' 
Do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:"""


def get_vectorstore():
    """Load the ChromaDB vector store"""
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    if not os.path.exists(CHROMA_PATH):
        raise HTTPException(
            status_code=500,
            detail="Vector store not found. Please run indexer.py first."
        )
    
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )


def get_llm():
    """Initialize the LLM"""
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "healthy", "message": "RAG API is running"}


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the RAG system with a question.
    Returns an answer grounded in the knowledge base along with sources.
    """
    # Edge case: Empty string validation
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty. Please provide a valid question."
        )
    
    question = request.question.strip()
    
    try:
        # Load vector store
        vectorstore = get_vectorstore()
        
        # Retrieve relevant documents with scores
        results_with_scores = vectorstore.similarity_search_with_relevance_scores(
            question,
            k=TOP_K
        )
        
        # Filter low-confidence results
        filtered_results = [
            (doc, score) for doc, score in results_with_scores
            if score >= SIMILARITY_THRESHOLD
        ]
        
        # Edge case: Low similarity scores
        if not filtered_results:
            return QueryResponse(
                answer="Not enough information in the knowledge base.",
                sources=[]
            )
        
        # Prepare context from filtered results
        context = "\n\n---\n\n".join([doc.page_content for doc, _ in filtered_results])
        
        # Prepare sources for response
        sources = [
            Source(content=doc.page_content, score=round(score, 3))
            for doc, score in filtered_results
        ]
        
        # Generate answer using LLM
        llm = get_llm()
        prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
        chain = prompt | llm
        
        response = chain.invoke({
            "context": context,
            "question": question
        })
        
        return QueryResponse(
            answer=response.content,
            sources=sources
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your query: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
