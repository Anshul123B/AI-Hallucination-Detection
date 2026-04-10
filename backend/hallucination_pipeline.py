"""
Hallucination Detection Pipeline (Optimized)
Detects if LLM-generated answers are hallucinations by comparing them to ground truth
using semantic similarity and predefined decision rules.

Optimizations:
- Global model loading (models loaded once, reused across calls)
- Wikipedia caching to avoid redundant API calls
- Efficient similarity computation using sklearn
- Deterministic LLM generation (no repetition issues)
- Clean query preprocessing for better Wikipedia retrieval
"""

import pandas as pd
import os
import logging
from typing import Dict, Optional
import numpy as np
import re

# NLP and ML imports
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.metrics.pairwise import cosine_similarity
import wikipedia
import torch


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Global Model Initialization (Loaded Once)
logger.info("Initializing global models...")

# FLAN-T5 model and tokenizer for seq2seq generation
logger.info("Loading text generation model: google/flan-t5-base")
flan_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

# Embedding model for semantic similarity
logger.info("Loading embedding model: all-MiniLM-L6-v2")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Wikipedia cache dictionary (key: question, value: summary)
wiki_cache: Dict[str, str] = {}

logger.info("[OK] All global models loaded successfully\n")


# Utility Functions
def clean_query(question: str) -> str:
    """
    Clean question by removing common question words and phrases for better Wikipedia search.
    Extracts key terms for more relevant results.
    
    Args:
        question: Input question
        
    Returns:
        Cleaned query string
    """
    question = question.lower()
    # Remove common question patterns to extract key terms
    question = re.sub(r'what is|who is|define|explain|tell me about|how|what are|when|where', '', question)
    # Remove punctuation and extra whitespace
    question = re.sub(r'[?!.,;:\-]', '', question)
    question = re.sub(r'\s+', ' ', question)
    return question.strip()


def generate_answer(question: str) -> str:
    """
    Generate answer using FLAN-T5 model with improved output quality.
    - Adds prefix prompt for concise answers
    - Removes repeated words for clarity
    - Limits output length for better control
    
    Args:
        question: Input question
        
    Returns:
        Generated answer string (concise, deduplicated)
    """
    try:
        # Add prefix prompt for better answer quality
        prompt = f"Answer briefly: {question}"
        
        # Tokenize input
        inputs = flan_tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        
        # Generate answer with constrained length
        with torch.no_grad():
            outputs = flan_model.generate(
                **inputs,
                max_length=60,  # Shorter output length
                min_length=3,
                num_beams=4,
                temperature=0.5,  # Lower temperature for more focused answers
                do_sample=False,
                top_p=0.9
            )
        
        # Decode to text
        answer = flan_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        
        # Remove the prompt prefix if it's included in the output
        if answer.startswith("Answer briefly:"):
            answer = answer[len("Answer briefly:"):].strip()
        
        # Remove repeated words to improve clarity
        words = answer.split()
        unique_words = []
        for word in words:
            # Check if word already exists (case-insensitive for common duplicates)
            if word.lower() not in [w.lower() for w in unique_words[-3:]]:  # Check last 3 words only
                unique_words.append(word)
        
        # Limit to first 10 significant words
        answer = " ".join(unique_words[:10]).strip()
        
        logger.debug(f"Generated answer: {answer}")
        return answer if answer else "Unable to generate answer"
        
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        return "Unable to generate answer"


def compute_similarity(text1: str, text2: str) -> float:
    """
    Compute cosine similarity between two texts using sklearn (optimized).
    
    Args:
        text1: First text (LLM answer)
        text2: Second text (ground truth or Wikipedia summary)
        
    Returns:
        Similarity score (0-1)
    """
    try:
        # Generate embeddings using global embedder
        embedding1 = embedder.encode(text1, convert_to_tensor=False)
        embedding2 = embedder.encode(text2, convert_to_tensor=False)
        
        # Compute cosine similarity using sklearn (faster for single pairs)
        similarity = cosine_similarity([embedding1], [embedding2])[0][0]
        
        return float(similarity)
    except Exception as e:
        logger.error(f"Error computing similarity: {e}")
        return 0.0






def get_wikipedia_summary(question: str, ground_truth: Optional[str] = None) -> str:
    """
    Get clean, concise Wikipedia summary for a question.
    - Single sentence summary (max 200 characters)
    - Removes newlines and extra spaces
    - Filters generic phrases
    - Uses caching to avoid redundant API calls
    
    Args:
        question: Input question
        ground_truth: Optional ground truth text (for fallback in dataset mode)
        
    Returns:
        Clean Wikipedia summary (max 200 chars) or empty string if not found
    """
    # Check cache first (avoids API call)
    if question in wiki_cache:
        logger.debug(f"Wikipedia cache hit for: {question}")
        return wiki_cache[question]
    
    try:
        # Clean question to create better search query
        query = clean_query(question)
        
        if not query:
            wiki_cache[question] = ""
            return ""
        
        # Search for relevant Wikipedia pages
        results = wikipedia.search(query)
        
        if not results:
            logger.debug(f"No Wikipedia results for query: {query}")
            wiki_cache[question] = ""
            return ""
        
        # Try first result, retrieve single sentence
        page_title = results[0]
        summary = wikipedia.summary(page_title, sentences=1)
        
        # Clean text: remove newlines and extra spaces
        summary = summary.replace("\n", " ").strip()
        summary = re.sub(r'\s+', ' ', summary)
        
        # Filter out generic phrases
        generic_phrases = [
            "is the study of",
            "is a type of",
            "refers to",
            "is a common"
        ]
        
        for phrase in generic_phrases:
            if phrase in summary.lower():
                logger.debug(f"Summary filtered: contains generic phrase '{phrase}'")
                wiki_cache[question] = ""
                return ""
        
        # Limit to 300 characters
        summary = summary[:300]
        
        # Cache and return
        wiki_cache[question] = summary
        logger.debug(f"Wikipedia summary retrieved: {summary[:100]}...")
        return summary
                
    except wikipedia.exceptions.DisambiguationError as e:
        # Handle disambiguation by trying first option
        try:
            if e.options:
                summary = wikipedia.summary(e.options[0], sentences=1)
                # Clean text
                summary = summary.replace("\n", " ").strip()
                summary = re.sub(r'\s+', ' ', summary)
                summary = summary[:300]
                wiki_cache[question] = summary
                logger.debug(f"Wikipedia summary (disambiguation): {summary[:100]}...")
                return summary
        except Exception:
            pass
        
        wiki_cache[question] = ""
        return ""
        
    except Exception as e:
        logger.debug(f"Error retrieving Wikipedia summary for '{question}': {e}")
        wiki_cache[question] = ""
        return ""


# Main Hallucination Detector Class
class HallucinationDetector:
    """Main class for hallucination detection pipeline."""
    
    def __init__(self, similarity_threshold: float = 0.7):
        """
        Initialize the detector (models already loaded globally).
        
        Args:
            similarity_threshold: Threshold for classifying as hallucination
        """
        self.similarity_threshold = similarity_threshold
        logger.info(f"HallucinationDetector initialized with threshold: {similarity_threshold}")
    
    def generate_answer(self, question: str) -> str:
        """
        Generate answer using global FLAN-T5 pipeline.
        Uses global generator to avoid reloading models.
        
        Args:
            question: Input question
            
        Returns:
            Generated answer string
        """
        return generate_answer(question)
    
    def clean_query(self, question: str) -> str:
        """
        Clean question by removing common question words and phrases.
        Delegates to global function.
        
        Args:
            question: Input question
            
        Returns:
            Cleaned query string
        """
        return clean_query(question)
    
    def get_wikipedia_summary(self, question: str, ground_truth: Optional[str] = None) -> str:
        """
        Get Wikipedia summary for a question (with caching).
        Delegates to global function with optional fallback to ground_truth.
        
        Args:
            question: Input question
            ground_truth: Optional ground truth text for fallback (dataset mode)
            
        Returns:
            Wikipedia summary or empty string if not found
        """
        return get_wikipedia_summary(question, ground_truth)
    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between two texts using sklearn (optimized).
        
        Args:
            text1: First text (LLM answer)
            text2: Second text (ground truth or Wikipedia summary)
            
        Returns:
            Similarity score (0-1)
        """
        return compute_similarity(text1, text2)
    
    def classify_hallucination(self, similarity: float) -> int:
        """
        Classify answer as hallucination or correct based on predicted threshold.
        
        Args:
            similarity: Similarity score (0-1)
            
        Returns:
            1 if correct, 0 if hallucinated
        """
        return 1 if similarity > self.similarity_threshold else 0
    
    def compute_actual_label(self, similarity: float, actual_threshold: float = 0.8) -> int:
        """
        Compute actual label based on higher threshold for evaluation.
        
        Args:
            similarity: Similarity score (0-1)
            actual_threshold: Higher threshold for actual labels (default: 0.8)
            
        Returns:
            1 if semantically correct, 0 if hallucinated
        """
        return 1 if similarity > actual_threshold else 0
    
    def process_dataset(self, csv_path: str, output_csv_path: str = "results.csv") -> pd.DataFrame:
        """
        Process entire dataset and generate results.
        
        Args:
            csv_path: Path to input CSV
            output_csv_path: Path to save results CSV
            
        Returns:
            DataFrame with results
        """
        logger.info(f"Loading dataset from {csv_path}")
        
        # Read dataset with error handling for encoding
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='latin-1')
        
        # Ensure required columns exist
        if "question" not in df.columns or "ground_truth" not in df.columns:
            raise ValueError("CSV must contain 'question' and 'ground_truth' columns")
        
        results = []
        total = len(df)
        
        logger.info(f"Processing {total} samples...")
        
        for idx, row in df.iterrows():
            try:
                # Progress logging
                print(f"Processing {idx + 1}/{total}")
                
                question = str(row["question"]).strip()
                ground_truth = str(row["ground_truth"]).strip()
                
                # Generate LLM answer (ALWAYS)
                try:
                    llm_answer = self.generate_answer(question)
                except Exception as e:
                    logger.error(f"Error generating answer for sample {idx + 1}: {e}")
                    llm_answer = "[ERROR: Could not generate answer]"
                
                # Retrieve context (optional - always sets to empty string if not found)
                try:
                    context = self.retrieve_context(question)
                except Exception as e:
                    logger.debug(f"Error retrieving context for sample {idx + 1}: {e}")
                    context = None
                
                # Compute similarity (ALWAYS) - 0 if any error
                try:
                    similarity = self.compute_similarity(llm_answer, ground_truth)
                except Exception as e:
                    logger.error(f"Error computing similarity for sample {idx + 1}: {e}")
                    similarity = 0.0
                
                # Classify hallucination with two thresholds
                predicted_label = self.classify_hallucination(similarity)
                actual_label = self.compute_actual_label(similarity, actual_threshold=0.8)
                
                # Log result (safe to fail silently)
                try:
                    self._log_result(idx + 1, question, llm_answer, ground_truth, similarity, predicted_label, actual_label)
                except Exception as e:
                    logger.debug(f"Error logging result for sample {idx + 1}: {e}")
                
                # Store result (ALWAYS)
                results.append({
                    "question": question,
                    "ground_truth": ground_truth,
                    "llm_answer": llm_answer,
                    "similarity": round(similarity, 4),
                    "predicted_label": predicted_label,
                    "actual_label": actual_label
                })
                
            except Exception as e:
                # Catch any unexpected errors and still process the row
                logger.error(f"Unexpected error processing sample {idx + 1}: {e}")
                try:
                    question = str(row["question"]).strip()
                    ground_truth = str(row["ground_truth"]).strip()
                except:
                    question = f"[ERROR: Row {idx + 1}]"
                    ground_truth = "[ERROR]"
                
                # Still append a result with error information
                results.append({
                    "question": question,
                    "ground_truth": ground_truth,
                    "llm_answer": "[PROCESSING ERROR]",
                    "similarity": 0.0,
                    "predicted_label": 0,
                    "actual_label": 0
                })
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Save results
        results_df.to_csv(output_csv_path, index=False)
        logger.info(f"[OK] Results saved to {output_csv_path}")
        logger.info(f"[OK] Processed {len(results_df)} rows successfully")
        
        # Summary statistics
        total_correct = (results_df["predicted_label"] == 1).sum()
        hallucination_rate = 1 - (total_correct / total) if total > 0 else 0
        
        logger.info("\n" + "="*60)
        logger.info("SUMMARY STATISTICS")
        logger.info("="*60)
        logger.info(f"Total samples in dataset: {total}")
        logger.info(f"Rows successfully saved: {len(results_df)}")
        logger.info(f"Correct answers: {total_correct} ({total_correct/total*100:.1f}%)")
        logger.info(f"Hallucinated answers: {total - total_correct} ({hallucination_rate*100:.1f}%)")
        if len(results_df) > 0:
            logger.info(f"Average similarity: {results_df['similarity'].mean():.4f}")
        logger.info("="*60 + "\n")
        
        return results_df
    
    def _log_result(self, idx: int, question: str, llm_answer: str, 
                   ground_truth: str, similarity: float, predicted_label: int, actual_label: int):
        """Log individual result with both prediction labels."""
        predicted_text = "[CORRECT]" if predicted_label == 1 else "[HALLUCINATED]"
        actual_text = "[CORRECT]" if actual_label == 1 else "[HALLUCINATED]"
        
        # Handle Unicode encoding for Windows console
        try:
            q_text = question[:60].encode('utf-8', 'replace').decode('utf-8', 'replace')
            a_text = llm_answer[:60].encode('utf-8', 'replace').decode('utf-8', 'replace')
            gt_text = ground_truth[:60].encode('utf-8', 'replace').decode('utf-8', 'replace')
            
            print(f"\n[Sample {idx}] Predicted: {predicted_text} | Actual: {actual_text}")
            print(f"  Question:        {q_text}...")
            print(f"  LLM Answer:      {a_text}...")
            print(f"  Ground Truth:    {gt_text}...")
            print(f"  Similarity:      {similarity:.4f}")
        except Exception as e:
            logger.debug(f"Unicode printing error: {e}")
            # Fallback to ASCII-safe printing
            print(f"\n[Sample {idx}] Predicted: {predicted_text} | Actual: {actual_text}")
    
    def clean_query(self, question: str) -> str:
        """
        Clean question by removing common question words and phrases.
        
        Args:
            question: Input question
            
        Returns:
            Cleaned query string
        """
        question = question.lower()
        question = re.sub(r'what is|who is|define|explain', '', question)
        return question.strip()
    
    def process_dataset_with_wikipedia(self, csv_path: str, output_csv_path: str = "results_wiki.csv") -> pd.DataFrame:
        """
        Process dataset using Wikipedia-based verification.
        Computes similarity between LLM answers and Wikipedia summaries.
        
        Args:
            csv_path: Path to input CSV
            output_csv_path: Path to save results CSV (default: results_wiki.csv)
            
        Returns:
            DataFrame with Wikipedia verification results
        """
        logger.info(f"Loading dataset from {csv_path}")
        
        # Read dataset with error handling for encoding
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='latin-1')
        
        # Ensure required column exists
        if "question" not in df.columns:
            raise ValueError("CSV must contain 'question' column")
        
        results = []
        total = len(df)
        
        logger.info(f"Processing {total} samples with Wikipedia verification...")
        
        for idx, row in df.iterrows():
            try:
                # Progress logging
                print(f"Processing {idx + 1}/{total}")
                
                question = str(row["question"]).strip()
                
                # Generate LLM answer (ALWAYS)
                try:
                    llm_answer = self.generate_answer(question)
                except Exception as e:
                    logger.error(f"Error generating answer for sample {idx + 1}: {e}")
                    llm_answer = "[ERROR: Could not generate answer]"
                
                # Get Wikipedia summary (optional - empty string if not found)
                wiki_summary = ""
                try:
                    wiki_summary = self.get_wikipedia_summary(question)
                except Exception as e:
                    logger.debug(f"Error retrieving Wikipedia for sample {idx + 1}: {e}")
                    wiki_summary = ""
                
                # Compute similarity between answer and Wikipedia summary
                # If wiki_summary is empty, similarity = 0
                if wiki_summary:
                    try:
                        similarity = self.compute_similarity(llm_answer, wiki_summary)
                    except Exception as e:
                        logger.error(f"Error computing similarity for sample {idx + 1}: {e}")
                        similarity = 0.0
                else:
                    similarity = 0.0
                
                # Apply decision rule: similarity > 0.7 = label 1 (correct), else 0 (hallucinated)
                predicted_label = 1 if similarity > 0.7 else 0
                
                # Log result
                try:
                    self._log_wikipedia_result(idx + 1, question, llm_answer, wiki_summary, similarity, predicted_label)
                except Exception as e:
                    logger.debug(f"Error logging result for sample {idx + 1}: {e}")
                
                # Store result (ALWAYS - even if there were errors)
                results.append({
                    "question": question,
                    "llm_answer": llm_answer,
                    "wiki_summary": wiki_summary,
                    "similarity": round(similarity, 4),
                    "predicted_label": predicted_label
                })
                
            except Exception as e:
                # Catch any unexpected errors and still process the row
                logger.error(f"Unexpected error processing sample {idx + 1}: {e}")
                try:
                    question = str(row["question"]).strip()
                except:
                    question = f"[ERROR: Row {idx + 1}]"
                
                # Still append a result with error information
                results.append({
                    "question": question,
                    "llm_answer": "[PROCESSING ERROR]",
                    "wiki_summary": "",
                    "similarity": 0.0,
                    "predicted_label": 0
                })
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Save results
        results_df.to_csv(output_csv_path, index=False)
        logger.info(f"[OK] Results saved to {output_csv_path}")
        logger.info(f"[OK] Processed {len(results_df)} rows successfully")
        
        # Summary statistics
        total_correct = (results_df["predicted_label"] == 1).sum()
        verification_rate = total_correct / total if total > 0 else 0
        
        logger.info("\n" + "="*70)
        logger.info("WIKIPEDIA VERIFICATION SUMMARY")
        logger.info("="*70)
        logger.info(f"Total samples processed: {total}")
        logger.info(f"Rows successfully saved: {len(results_df)}")
        logger.info(f"Verified as correct (similarity > 0.7): {total_correct} ({verification_rate*100:.1f}%)")
        logger.info(f"Potential hallucinations: {total - total_correct} ({(1-verification_rate)*100:.1f}%)")
        if len(results_df) > 0 and results_df['similarity'].max() >= 0:
            logger.info(f"Average similarity to Wikipedia: {results_df['similarity'].mean():.4f}")
            logger.info(f"Max similarity: {results_df['similarity'].max():.4f}")
            logger.info(f"Min similarity: {results_df['similarity'].min():.4f}")
        logger.info("="*70 + "\n")
        
        return results_df
    
    def _log_wikipedia_result(self, idx: int, question: str, llm_answer: str,
                             wiki_summary: str, similarity: float, predicted_label: int):
        """Log Wikipedia verification result."""
        status = "[VERIFIED]" if predicted_label == 1 else "[UNVERIFIED]"
        
        # Handle Unicode encoding for Windows console
        try:
            q_text = question[:60].encode('utf-8', 'replace').decode('utf-8', 'replace')
            a_text = llm_answer[:60].encode('utf-8', 'replace').decode('utf-8', 'replace')
            w_text = wiki_summary[:60].encode('utf-8', 'replace').decode('utf-8', 'replace') if wiki_summary else "[No Wikipedia summary]"
            
            print(f"\n[Sample {idx}] {status} (Similarity: {similarity:.4f})")
            print(f"  Question:        {q_text}...")
            print(f"  LLM Answer:      {a_text}...")
            print(f"  Wiki Summary:    {w_text}...")
            print(f"  Similarity:      {similarity:.4f} {'✓' if similarity > 0.7 else '✗'}")
        except Exception as e:
            logger.debug(f"Unicode printing error: {e}")
            print(f"\n[Sample {idx}] {status} (Similarity: {similarity:.4f})")


def main():
    """Main entry point."""
    logger.info("="*70)
    logger.info("HALLUCINATION DETECTION PIPELINE (OPTIMIZED)")
    logger.info("="*70 + "\n")
    
    # Initialize detector (models already loaded globally)
    detector = HallucinationDetector(similarity_threshold=0.7)
    
    # Determine paths
    current_dir = os.path.dirname(__file__)
    input_csv = os.path.join(current_dir, "..", "dataset.csv")
    output_csv = os.path.join(current_dir, "..", "results.csv")
    output_wiki_csv = os.path.join(current_dir, "..", "results_wiki.csv")
    
    if not os.path.exists(input_csv):
        logger.error(f"Dataset not found at {input_csv}")
        return
    
    try:
        # Run ground truth-based verification
        logger.info("\n" + "="*70)
        logger.info("MODE 1: GROUND TRUTH VERIFICATION")
        logger.info("="*70 + "\n")
        results_df = detector.process_dataset(input_csv, output_csv)
        
        # Run Wikipedia-based verification with caching
        logger.info("\n" + "="*70)
        logger.info("MODE 2: WIKIPEDIA VERIFICATION (WITH CACHING)")
        logger.info("="*70 + "\n")
        results_wiki_df = detector.process_dataset_with_wikipedia(input_csv, output_wiki_csv)
        
        logger.info("\n" + "="*70)
        logger.info("[OK] PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"Cache hits: {len(wiki_cache)} unique questions cached")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)


if __name__ == "__main__":
    main()
