# Hallucination Detection Pipeline

A comprehensive ML pipeline for detecting AI-generated hallucinations by comparing semantic similarity between LLM-generated answers and ground truth.

## Features

✓ **Data Loading** - Reads questions, ground truth answers, and categories from CSV
✓ **LLM Answer Generation** - Uses OpenAI API (with mock fallback for testing)
✓ **Wikipedia Context** - Optional context retrieval for enhanced understanding
✓ **Semantic Similarity** - SentenceTransformer embeddings with cosine similarity
✓ **Classification** - Binary classification (correct/hallucinated) using 0.7 threshold
✓ **Results Export** - Comprehensive CSV with predictions and similarity scores
✓ **Logging & Reporting** - Detailed per-sample logs and summary statistics

## Architecture

### Main Components

1. **HallucinationDetector Class**
   - `generate_answer()` - Generate answers from question text
   - `compute_similarity()` - Calculate semantic similarity using embeddings
   - `classify_hallucination()` - Apply decision rule (threshold = 0.7)
   - `process_dataset()` - Main pipeline orchestrator
   - `retrieve_context()` - Optional Wikipedia retrieval

2. **Decision Rule**
   - Similarity > 0.7 → Label = 1 (Correct)
   - Similarity ≤ 0.7 → Label = 0 (Hallucinated)

3. **Model Configuration**
   - Embedding Model: `all-MiniLM-L6-v2` (384-dimensional vectors)
   - LLM: OpenAI GPT-3.5-turbo (or mock)
   - Framework: SentenceTransformers + PyTorch

## Local Setup

### Prerequisites

- Python 3.8 or higher
- Node.js 14+ (for frontend)
- pip (Python package manager)
- npm (Node package manager)
- Git

### Installation Steps

1. **Clone the Repository**
   ```bash
   git clone https://github.com/Anshul123B/AI-Hallucination-Detection.git
   cd "AI Hallucination Detection"
   ```

2. **Create Virtual Environment (Python)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install Backend Dependencies**
   ```bash
   pip install pandas sentence-transformers scikit-learn wikipedia openai torch
   ```
   
   Or use requirements.txt:
   ```bash
   pip install -r backend/requirements.txt
   ```

4. **Install Frontend Dependencies**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

5. **Configure Environment Variables**
   ```bash
   # Create .env file in root directory
   # Windows
   set OPENAI_API_KEY=your-api-key-here
   
   # macOS/Linux
   export OPENAI_API_KEY="your-api-key-here"
   ```

### Running the Application

#### Backend Server
```bash
# From root directory
cd backend
python main.py
```
The API will be available at `http://127.0.0.1:8000`

#### Frontend Application
```bash
# From root directory, in a new terminal
cd frontend
npm start
```
The frontend will be available at `http://localhost:3000`

#### Running the Pipeline (Batch Processing)
```bash
# Process dataset with hallucination detection
python backend/hallucination_pipeline.py
```

#### Running Evaluation
```bash
# Evaluate results
python backend/evaluation.py
```

### Testing the Setup
```bash
# Test FLAN-T5 model
python test_flan_t5.py

# Run the start script (Windows)
start.bat
```

## Installation

```bash
pip install pandas sentence-transformers scikit-learn wikipedia openai torch
```

### Environment Variables

```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Usage

### Running the Pipeline

```bash
python backend/hallucination_pipeline.py
```

### Input Format (dataset.csv)

```csv
question,ground_truth,category
Who discovered gravity?,Isaac Newton,Science
What is the capital of France?,Paris,Geography
...
```

### Output Format (results.csv)

```csv
question,ground_truth,llm_answer,similarity,predicted_label
Who discovered gravity?,Isaac Newton,Isaac Newton discovered gravity in 1687.,0.6604,0
What is the capital of France?,Paris,Paris is the capital of France.,0.7338,1
...
```

## Results Summary

**Pipeline Output:**
- Total samples processed: 19
- Correct answers: 3 (15.8%)
- Hallucinated answers: 16 (84.2%)
- Average similarity: 0.5019

**Example Results:**
| Question | Ground Truth | LLM Answer | Similarity | Label |
|----------|-------------|-----------|-----------|-------|
| What is the capital of France? | Paris | Paris is the capital of France. | 0.7338 | ✓ Correct |
| Who discovered gravity? | Isaac Newton | Isaac Newton discovered gravity... | 0.6604 | ✗ Hallucinated |
| Who invented the telephone? | Alexander Graham Bell | Alexander Graham Bell invented... | 0.7159 | ✓ Correct |

## Project Structure

```
AI Hallucination Detection/
├── dataset.csv                      # Input data (questions, ground truth)
├── results.csv                      # Pipeline output with predictions
├── backend/
│   └── hallucination_pipeline.py    # Main pipeline implementation
└── README.md                        # This file
```

## Key Implementation Details

### Error Handling
- Graceful fallback to mock answers when OpenAI API unavailable
- Encoding support for UTF-8 and latin-1 CSV files
- Comprehensive logging with INFO and ERROR levels

### Performance
- Batch embedding computation using SentenceTransformer
- Efficient cosine similarity calculation via PyTorch
- ~0.5s per sample processing time (model dependent)

### Extensibility
- Modular class design for easy customization
- Configurable similarity threshold
- Support for different SentenceTransformer models
- Optional Wikipedia context integration

## Functions Reference

### HallucinationDetector

```python
detector = HallucinationDetector(
    model_name="all-MiniLM-L6-v2",
    similarity_threshold=0.7
)

# Generate answer
answer = detector.generate_answer("Who discovered gravity?")

# Compute similarity
similarity = detector.compute_similarity(answer, ground_truth)

# Process entire dataset
results_df = detector.process_dataset("dataset.csv", "results.csv")
```

## Metrics & Evaluation

- **Similarity Score**: 0.0 to 1.0 (higher = more similar)
- **Accuracy Indicators**:
  - Similarity > 0.7: High confidence correct
  - Similarity < 0.4: High confidence hallucinated
  - 0.4-0.7: Uncertain/borderline cases
- **Model**: SentenceTransformer provides semantic understanding beyond keyword matching

## Future Enhancements

- [ ] Adaptive threshold learning from validation set
- [ ] Multi-reference answer support
- [ ] Cross-model hallucination detection
- [ ] Real-time streaming processing
- [ ] Fine-tuned embeddings for domain-specific tasks
- [ ] Confidence estimates with uncertainty quantification
- [ ] Batch processing with async/parallel execution

## Dependencies

- pandas: Data manipulation and CSV I/O
- sentence-transformers: Semantic embedding generation
- scikit-learn: ML utilities
- wikipedia: Context retrieval
- openai: LLM API integration
- torch: Deep learning framework

## License

MIT License

## Contact

For questions or contributions, please refer to the repository.
