"""
Hallucination Detection Evaluation Metrics
Calculates performance metrics (Accuracy, Precision, Recall, F1 Score) for predictions.
"""

import pandas as pd
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import logging
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HallucinationEvaluator:
    """Class for evaluating hallucination detection performance."""
    
    def __init__(self, results_csv: str):
        """
        Initialize evaluator with results CSV.
        
        Args:
            results_csv: Path to results.csv from pipeline
        """
        self.results_csv = results_csv
        self.results_df = None
        self.metrics = {}
        self.eval_type = "Dataset-based"  # Type of evaluation
    
    def load_results(self) -> pd.DataFrame:
        """
        Load results from CSV file.
        
        Returns:
            DataFrame with results
        """
        try:
            # Try UTF-8 first, then fall back to latin-1
            try:
                self.results_df = pd.read_csv(self.results_csv, encoding='utf-8')
            except UnicodeDecodeError:
                self.results_df = pd.read_csv(self.results_csv, encoding='latin-1')
            
            logger.info(f"[OK] Loaded results from {self.results_csv}")
            logger.info(f"Total samples: {len(self.results_df)}")
            return self.results_df
        except FileNotFoundError:
            logger.error(f"File not found: {self.results_csv}")
            return None
        except Exception as e:
            logger.error(f"Error loading results: {e}")
            return None
    
    def validate_columns(self) -> bool:
        """
        Validate that required columns exist.
        
        Returns:
            True if valid, False otherwise
        """
        required_cols = ["predicted_label", "actual_label"]
        missing_cols = [col for col in required_cols if col not in self.results_df.columns]
        
        if missing_cols:
            logger.error(f"Missing columns: {missing_cols}")
            return False
        
        logger.info("[OK] All required columns present")
        return True
    
    def calculate_metrics(self) -> dict:
        """
        Calculate performance metrics.
        
        Returns:
            Dictionary with metrics
        """
        if self.results_df is None:
            logger.error("Results not loaded")
            return {}
        
        y_true = self.results_df["actual_label"].values
        y_pred = self.results_df["predicted_label"].values
        
        try:
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            # Confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            # Store metrics
            self.metrics = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "true_positives": tp,
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "total_samples": len(y_true)
            }
            
            logger.info("[OK] Metrics calculated successfully")
            return self.metrics
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {}
    
    def print_metrics(self):
        """Print metrics in formatted table."""
        if not self.metrics:
            logger.warning("No metrics to print")
            return
        
        print("\n" + "="*70)
        print(f"HALLUCINATION DETECTION - {self.eval_type.upper()} EVALUATION")
        print("="*70)
        
        # Performance metrics
        print("\nPERFORMANCE METRICS")
        print("-"*70)
        print(f"Accuracy:   {self.metrics['accuracy']:.4f}  ({self.metrics['accuracy']*100:.2f}%)")
        print(f"Precision:  {self.metrics['precision']:.4f}  ({self.metrics['precision']*100:.2f}%)")
        print(f"Recall:     {self.metrics['recall']:.4f}  ({self.metrics['recall']*100:.2f}%)")
        print(f"F1 Score:   {self.metrics['f1_score']:.4f}")
        
        # Confusion matrix stats
        print("\nCONFUSION MATRIX")
        print("-"*70)
        print(f"True Positives (TP):   {self.metrics['true_positives']}")
        print(f"True Negatives (TN):   {self.metrics['true_negatives']}")
        print(f"False Positives (FP):  {self.metrics['false_positives']}")
        print(f"False Negatives (FN):  {self.metrics['false_negatives']}")
        
        # Summary
        total = self.metrics['total_samples']
        correct = self.metrics['true_positives'] + self.metrics['true_negatives']
        incorrect = self.metrics['false_positives'] + self.metrics['false_negatives']
        
        print("\nSUMMARY")
        print("-"*70)
        print(f"Total Samples:   {total}")
        print(f"Correct:         {correct} ({correct/total*100:.2f}%)")
        print(f"Incorrect:       {incorrect} ({incorrect/total*100:.2f}%)")
        
        print("\n" + "="*70 + "\n")
    
    def print_detailed_report(self):
        """Print detailed evaluation report with interpretation."""
        if not self.metrics:
            logger.warning("No metrics to print")
            return
        
        print("\n" + "="*70)
        print("DETAILED EVALUATION REPORT")
        print("="*70)
        
        # Metrics with interpretation
        metrics_data = [
            ("Accuracy", self.metrics['accuracy'], "Overall correctness of predictions"),
            ("Precision", self.metrics['precision'], "% of predicted corrections that are correct"),
            ("Recall", self.metrics['recall'], "% of actual corrections detected"),
            ("F1 Score", self.metrics['f1_score'], "Harmonic mean of precision and recall")
        ]
        
        print("\nMETRIC INTERPRETATIONS")
        print("-"*70)
        for name, value, description in metrics_data:
            print(f"{name:12} : {value:.4f} ({value*100:6.2f}%)")
            print(f"{'':12}   {description}")
            print()
        
        # Recommendations
        print("RECOMMENDATIONS")
        print("-"*70)
        
        if self.metrics['accuracy'] > 0.85:
            print("[+] High accuracy - model performs well overall")
        elif self.metrics['accuracy'] > 0.7:
            print("[~] Moderate accuracy - model could be improved")
        else:
            print("[-] Low accuracy - consider retraining or model changes")
        
        if self.metrics['precision'] > 0.85:
            print("[+] High precision - few false positives")
        elif self.metrics['precision'] > 0.7:
            print("[~] Moderate precision - some false positives occurring")
        else:
            print("[-] Low precision - many false positives")
        
        if self.metrics['recall'] > 0.85:
            print("[+] High recall - detects most hallucinations")
        elif self.metrics['recall'] > 0.7:
            print("[~] Moderate recall - misses some hallucinations")
        else:
            print("[-] Low recall - many hallucinations undetected")
        
        if self.metrics['f1_score'] > 0.85:
            print("[+] High F1 Score - good balance between precision and recall")
        elif self.metrics['f1_score'] > 0.7:
            print("[~] Moderate F1 Score - moderate balance")
        else:
            print("[-] Low F1 Score - imbalanced precision/recall")
        
        print("\n" + "="*70 + "\n")
    
    def test_thresholds(self, thresholds: list):
        """
        Test multiple similarity thresholds and report accuracy for each.
        
        Args:
            thresholds: List of threshold values to test (e.g., [0.5, 0.6, 0.7, 0.8])
        
        Returns:
            Dictionary with threshold results
        """
        if self.results_df is None:
            logger.error("Results not loaded")
            return {}
        
        if "similarity" not in self.results_df.columns:
            logger.error("'similarity' column not found in results")
            return {}
        
        y_true = self.results_df["actual_label"].values
        similarities = self.results_df["similarity"].values
        
        results = []
        
        print("\n" + "="*70)
        print("THRESHOLD ANALYSIS - ACCURACY COMPARISON")
        print("="*70)
        print("\n" + "-"*80)
        print(f"{'Threshold':<12} {'Accuracy':<12} {'Percentage':<15} {'Correct/Total':<12}")
        print("-"*80)
        
        for threshold in sorted(thresholds):
            # Generate predicted labels based on threshold
            y_pred = (similarities >= threshold).astype(int)
            
            # Calculate accuracy
            acc = accuracy_score(y_true, y_pred)
            correct = sum(y_pred == y_true)
            total = len(y_true)
            
            results.append({
                "threshold": threshold,
                "accuracy": acc,
                "correct": correct,
                "total": total
            })
            
            percentage_str = f"{acc*100:.2f}%"
            correct_str = f"{correct}/{total}"
            print(f"{threshold:<12.1f} {acc:<12.4f} {percentage_str:<15} {correct_str:<12}")
        
        print("-"*80)
        print()
        
        logger.info("[OK] Threshold analysis completed")
        
        # Plot threshold vs accuracy
        threshold_vals = [r["threshold"] for r in results]
        accuracy_vals = [r["accuracy"] for r in results]
        
        plt.figure(figsize=(8, 5))
        plt.plot(threshold_vals, accuracy_vals, marker='o', linewidth=2, markersize=8)
        plt.title("Threshold vs Accuracy", fontsize=14, fontweight='bold')
        plt.xlabel("Threshold", fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return results
    
    def evaluate(self):
        """Run complete evaluation pipeline."""
        logger.info("Starting evaluation...")
        
        # Load results
        if self.load_results() is None:
            return
        
        # Validate columns
        if not self.validate_columns():
            return
        
        # Calculate metrics
        self.calculate_metrics()
        
        # Print formatted output
        self.print_metrics()
        self.print_detailed_report()


class WikipediaEvaluator:
    """Class for evaluating Wikipedia-based hallucination detection."""
    
    def __init__(self, results_wiki_csv: str, similarity_threshold: float = 0.7):
        """
        Initialize Wikipedia evaluator with results CSV.
        
        Args:
            results_wiki_csv: Path to results_wiki.csv from pipeline
            similarity_threshold: Threshold for generating actual_label (default: 0.7)
        """
        self.results_wiki_csv = results_wiki_csv
        self.results_df = None
        self.metrics = {}
        self.similarity_threshold = similarity_threshold
        self.eval_type = "Wiki-based"
    
    def load_results(self) -> pd.DataFrame:
        """
        Load Wikipedia results from CSV file.
        
        Returns:
            DataFrame with results
        """
        try:
            # Try UTF-8 first, then fall back to latin-1
            try:
                self.results_df = pd.read_csv(self.results_wiki_csv, encoding='utf-8')
            except UnicodeDecodeError:
                self.results_df = pd.read_csv(self.results_wiki_csv, encoding='latin-1')
            
            logger.info(f"[OK] Loaded Wikipedia results from {self.results_wiki_csv}")
            logger.info(f"Total samples: {len(self.results_df)}")
            return self.results_df
        except FileNotFoundError:
            logger.error(f"File not found: {self.results_wiki_csv}")
            return None
        except Exception as e:
            logger.error(f"Error loading Wikipedia results: {e}")
            return None
    
    def validate_columns(self) -> bool:
        """
        Validate that required columns exist.
        
        Returns:
            True if valid, False otherwise
        """
        required_cols = ["similarity", "predicted_label"]
        missing_cols = [col for col in required_cols if col not in self.results_df.columns]
        
        if missing_cols:
            logger.error(f"Missing columns: {missing_cols}")
            return False
        
        logger.info("[OK] All required columns present")
        return True
    
    def generate_actual_labels(self):
        """
        Generate actual labels from similarity scores using threshold.
        Since no ground truth exists, similarity > threshold = 1 (correct), else 0 (hallucinated).
        """
        if self.results_df is None:
            logger.error("Results not loaded")
            return
        
        # Generate actual_label from similarity threshold
        self.results_df["actual_label"] = (self.results_df["similarity"] > self.similarity_threshold).astype(int)
        
        logger.info(f"[OK] Generated actual labels using threshold: {self.similarity_threshold}")
    
    def calculate_metrics(self) -> dict:
        """
        Calculate performance metrics.
        
        Returns:
            Dictionary with metrics
        """
        if self.results_df is None:
            logger.error("Results not loaded")
            return {}
        
        y_true = self.results_df["actual_label"].values
        y_pred = self.results_df["predicted_label"].values
        
        try:
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            # Confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            # Store metrics
            self.metrics = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "true_positives": tp,
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "total_samples": len(y_true)
            }
            
            logger.info("[OK] Metrics calculated successfully")
            return self.metrics
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {}
    
    def print_metrics(self):
        """Print metrics in formatted table."""
        if not self.metrics:
            logger.warning("No metrics to print")
            return
        
        print("\n" + "="*70)
        print(f"HALLUCINATION DETECTION - {self.eval_type.upper()} EVALUATION")
        print(f"(Threshold: {self.similarity_threshold})")
        print("="*70)
        
        # Performance metrics
        print("\nPERFORMANCE METRICS")
        print("-"*70)
        print(f"Accuracy:   {self.metrics['accuracy']:.4f}  ({self.metrics['accuracy']*100:.2f}%)")
        print(f"Precision:  {self.metrics['precision']:.4f}  ({self.metrics['precision']*100:.2f}%)")
        print(f"Recall:     {self.metrics['recall']:.4f}  ({self.metrics['recall']*100:.2f}%)")
        print(f"F1 Score:   {self.metrics['f1_score']:.4f}")
        
        # Confusion matrix stats
        print("\nCONFUSION MATRIX")
        print("-"*70)
        print(f"True Positives (TP):   {self.metrics['true_positives']}")
        print(f"True Negatives (TN):   {self.metrics['true_negatives']}")
        print(f"False Positives (FP):  {self.metrics['false_positives']}")
        print(f"False Negatives (FN):  {self.metrics['false_negatives']}")
        
        # Summary
        total = self.metrics['total_samples']
        correct = self.metrics['true_positives'] + self.metrics['true_negatives']
        incorrect = self.metrics['false_positives'] + self.metrics['false_negatives']
        
        print("\nSUMMARY")
        print("-"*70)
        print(f"Total Samples:            {total}")
        print(f"Verified (similarity > {self.similarity_threshold}): {self.metrics['true_positives']} + {self.metrics['true_negatives']} = {correct} ({correct/total*100:.2f}%)")
        print(f"Hallucinated (similarity ≤ {self.similarity_threshold}): {incorrect} ({incorrect/total*100:.2f}%)")
        
        print("\n" + "="*70 + "\n")
    
    def evaluate(self):
        """Run complete Wikipedia evaluation pipeline."""
        logger.info("Starting Wikipedia-based evaluation...")
        
        # Load results
        if self.load_results() is None:
            return
        
        # Validate columns
        if not self.validate_columns():
            return
        
        # Generate actual labels from similarity
        self.generate_actual_labels()
        
        # Calculate metrics
        self.calculate_metrics()
        
        # Print formatted output
        self.print_metrics()


def main():
    """Main entry point."""
    logger.info("Hallucination Detection Evaluator")
    
    # Determine results CSV paths
    current_dir = os.path.dirname(__file__)
    results_csv = os.path.join(current_dir, "..", "results.csv")
    results_wiki_csv = os.path.join(current_dir, "..", "results_wiki.csv")
    
    # Evaluate dataset-based results
    if os.path.exists(results_csv):
        logger.info("\n" + "="*70)
        logger.info("DATASET-BASED EVALUATION")
        logger.info("="*70)
        evaluator = HallucinationEvaluator(results_csv)
        evaluator.eval_type = "Dataset-based"
        evaluator.evaluate()
        
        # Test multiple thresholds
        thresholds = [0.5, 0.6, 0.7, 0.8]
        evaluator.test_thresholds(thresholds)
    else:
        logger.error(f"Results CSV not found at {results_csv}")
        logger.info("Please run hallucination_pipeline.py first to generate results.csv")
    
    # Evaluate Wikipedia-based results
    if os.path.exists(results_wiki_csv):
        logger.info("\n" + "="*70)
        logger.info("WIKIPEDIA-BASED EVALUATION")
        logger.info("="*70)
        wiki_evaluator = WikipediaEvaluator(results_wiki_csv, similarity_threshold=0.7)
        wiki_evaluator.evaluate()
    else:
        logger.warning(f"Wikipedia results CSV not found at {results_wiki_csv}")
        logger.info("Results_wiki.csv will be generated when running hallucination_pipeline.py with Wikipedia verification enabled")


if __name__ == "__main__":
    main()
