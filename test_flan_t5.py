"""
Quick test for HuggingFace integration
"""
import logging
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_flan_t5():
    logger.info("Testing FLAN-T5 model loading...")
    
    model_name = "google/flan-t5-base"
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    logger.info(f"Loading model: {model_name}")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Test generation
    question = "Who discovered gravity?"
    input_text = f"Question: {question}\nAnswer:"
    
    logger.info(f"Generating answer for: {question}")
    inputs = tokenizer(input_text, max_length=512, truncation=True, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=150,
        min_length=10,
        num_beams=4,
        temperature=0.7,
        do_sample=True
    )
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    logger.info(f"Generated answer: {answer}")
    logger.info("[OK] FLAN-T5 test successful!")

if __name__ == "__main__":
    test_flan_t5()
