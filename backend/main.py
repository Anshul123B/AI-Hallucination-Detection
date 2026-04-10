"""
FastAPI Backend for AI Hallucination Detection
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import logging
import sys
import os
from typing import List

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from hallucination_pipeline import HallucinationDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="AI Hallucination Detection API", version="1.0.0")

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global detector instance - lazy loaded on startup
detector = None

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global detector
    logger.info("Initializing Hallucination Detector...")
    try:
        # Models are loaded globally, just create detector instance
        detector = HallucinationDetector(similarity_threshold=0.7)
        logger.info("✓ Detector initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize detector: {str(e)}")
        raise

# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for analysis endpoint"""
    question: str

    class Config:
        schema_extra = {
            "example": {"question": "What is the capital of France?"}
        }


class AnalysisResponse(BaseModel):
    """Response model for analysis endpoint"""
    question: str
    llm_answer: str
    wiki_summary: str
    similarity: float
    result: str


class BatchRequest(BaseModel):
    """Request model for batch analysis"""
    questions: List[str]


# API Endpoints
@app.get("/")
def read_root():
    """Root endpoint - API health check"""
    return {
        "message": "AI Hallucination Detection API",
        "version": "1.0.0",
        "status": "running"
    }


@app.post("/analyze", response_model=AnalysisResponse)
def analyze_question(request: QueryRequest):
    """
    Analyze a question for hallucination detection.
    
    Args:
        request: QueryRequest with question field
        
    Returns:
        AnalysisResponse with analysis results
    """
    try:
        if detector is None:
            raise HTTPException(status_code=503, detail="Detector not initialized. Please wait for startup to complete.")
        
        if not request.question or not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        question = request.question.strip()
        
        logger.info(f"Analyzing question: {question[:50]}...")
        
        # Generate answer using LLM
        llm_answer = detector.generate_answer(question)
        logger.debug(f"Generated answer: {llm_answer[:100]}...")
        
        # Retrieve Wikipedia summary
        wiki_summary = detector.get_wikipedia_summary(question)
        logger.debug(f"Retrieved Wikipedia summary: {wiki_summary[:100] if wiki_summary else 'None'}...")
        
        # Compute similarity
        if wiki_summary:
            similarity = detector.compute_similarity(llm_answer, wiki_summary)
        else:
            similarity = 0.0
        
        logger.debug(f"Similarity score: {similarity:.4f}")
        
        # Determine result
        result = "Correct" if similarity > 0.6 else "Hallucinated"
        logger.info(f"Analysis complete: {result}")
        
        return AnalysisResponse(
            question=question,
            llm_answer=llm_answer,
            wiki_summary=wiki_summary or "",
            similarity=round(similarity, 4),
            result=result
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing question: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/analyze-batch")
def analyze_batch(request: BatchRequest):
    """
    Analyze multiple questions in batch.
    
    Args:
        request: BatchRequest with questions list
        
    Returns:
        List of analysis results
    """
    try:
        if detector is None:
            raise HTTPException(status_code=503, detail="Detector not initialized. Please wait for startup to complete.")
        
        if not request.questions or len(request.questions) == 0:
            raise HTTPException(status_code=400, detail="Questions list cannot be empty")
        
        results = []
        for i, question_text in enumerate(request.questions):
            try:
                req = QueryRequest(question=question_text)
                response = analyze_question(req)
                results.append(response.dict())
            except HTTPException as e:
                results.append({
                    "question": question_text,
                    "error": e.detail
                })
        
        return {"total": len(questions), "results": results}
        
    except Exception as e:
        logger.error(f"Error in batch analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "AI Hallucination Detection API"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
