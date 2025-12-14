"""
Project Pitka: The "Decompression" Overnight Eval Harness
---------------------------------------------------------
A fully automated scientific instrument that:
1. Downloads ARC-Challenge (The "Google-Proof" Dataset)
2. Establishes a baseline (System 1) at various temperatures.
3. Identifies "Compressed Knowledge" failures (where S1 fails).
4. Attempts to "Unzip" them using Chain of Thought + Temperature.
5. Logs everything for your Medium article graphs.

Usage:
    python pitka_overnight_harness.py
"""

import os
import json
import time
import csv
import argparse
from datetime import datetime
from typing import List, Dict, Any
from statistics import mode, StatisticsError

# Third-party imports
try:
    from datasets import load_dataset
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Please install: pip install mlx-lm datasets")
    exit(1)

# --- Configuration ---
MODEL_PATH = "mlx-community/Llama-3.2-3B-Instruct-4bit"
OUTPUT_DIR = "results_decompression"
MAX_QUESTIONS = None  # Set to integer (e.g., 50) for testing, None for full run (1172 qs)

# Experimental Conditions
# "S1" = Zero Shot, "S2" = Chain of Thought
# We run S1 first to filter. Then S2 only on failures.
S1_TRIALS = 5     # Number of attempts for Stochastic S1
S2_TRIALS = 5     # Number of attempts for Stochastic S2

class DecompressionLab:
    def __init__(self, model_path: str):
        print(f"Loading Model: {model_path}...")
        self.model, self.tokenizer = load(model_path)
        self.results = []
        
        # Ensure output directory exists
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)

    def _generate(self, prompt: str, temp: float, max_tokens: int) -> str:
        """Core generation wrapper handling Greedy vs Sampling."""
        if temp == 0.0:
            return generate(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=max_tokens, 
                verbose=False
            ).strip()
        else:
            return generate(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=max_tokens, 
                sampler=make_sampler(temp=temp),
                verbose=False
            ).strip()

    def format_arc_question(self, question: str, options: Dict, strategy: str = "direct") -> str:
        """Formats prompt for ARC-Challenge (Multiple Choice)."""
        choices_text = "\n".join([f"{l}. {t}" for l, t in zip(options['label'], options['text'])])
        
        base_prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Question: {question}

Options:
{choices_text}

"""
        if strategy == "direct":
            # Force just the letter if possible
            return base_prompt + "Answer ONLY with the letter of the correct option (A, B, C, or D).\nAnswer:<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        elif strategy == "cot":
            # Trigger "Unzipping"
            return base_prompt + "Think through this step-by-step to find the correct answer.\nReasoning:<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nStep 1:"

    def extract_answer(self, text: str) -> str:
        """Heuristic to grab the answer letter (A, B, C, D) from output."""
        # Very simple extraction: look for the first valid letter or "Answer: X"
        # 1. Clean up
        clean = text.strip().upper()
        # 2. Check for "Answer: X" pattern
        if "ANSWER:" in clean:
            parts = clean.split("ANSWER:")
            clean = parts[-1].strip()
        
        # 3. Look for first valid letter A-E
        for char in clean:
            if char in ['A', 'B', 'C', 'D', 'E']:
                return char
        return "X" # No answer found

    def run_s1_screen(self, item: Dict) -> Dict:
        """
        Phase 1: Screening
        Runs Zero-Shot (Frozen & Shaken) to see if the model knows this.
        """
        q_text = item['question']
        options = item['choices']
        ground_truth = item['answerKey']
        
        prompt = self.format_arc_question(q_text, options, strategy="direct")
        
        # 1. Frozen Baseline (Temp=0)
        # This is the "Compressed State" - pure weights.
        resp_frozen = self._generate(prompt, temp=0.0, max_tokens=10)
        ans_frozen = self.extract_answer(resp_frozen)
        frozen_correct = (ans_frozen == ground_truth)
        
        # 2. Shaken Baseline (Temp=0.7) x 5
        # Does random walking find the answer?
        shaken_answers = []
        for _ in range(S1_TRIALS):
            r = self._generate(prompt, temp=0.7, max_tokens=10)
            shaken_answers.append(self.extract_answer(r))
        
        # Calculate Shaken Stats
        shaken_correct_count = shaken_answers.count(ground_truth)
        shaken_acc = shaken_correct_count / S1_TRIALS
        
        return {
            "id": item['id'],
            "question": q_text,
            "ground_truth": ground_truth,
            "s1_frozen_ans": ans_frozen,
            "s1_frozen_correct": frozen_correct,
            "s1_shaken_answers": shaken_answers,
            "s1_shaken_acc": shaken_acc,
            "passed_screening": (frozen_correct or shaken_acc > 0.6) # Passed if it knows it well
        }

    def run_s2_rescue(self, item: Dict, prev_result: Dict) -> Dict:
        """
        Phase 2: Rescue Mission
        Runs CoT (Frozen & Shaken) on questions that failed Phase 1.
        """
        q_text = item['question']
        options = item['choices']
        ground_truth = item['answerKey']
        
        # 1. Frozen CoT (Temp=0)
        # Does deterministic reasoning work?
        think_prompt = self.format_arc_question(q_text, options, strategy="cot")
        thinking_frozen = self._generate(think_prompt, temp=0.0, max_tokens=500)
        
        # Synthesize Answer
        ans_prompt = f"{think_prompt}{thinking_frozen}\n\n<|start_header_id|>user<|end_header_id|>\nBased on this, what is the single correct option letter?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nAnswer:"
        final_resp_frozen = self._generate(ans_prompt, temp=0.0, max_tokens=10)
        ans_frozen = self.extract_answer(final_resp_frozen)
        
        # 2. Shaken CoT (Temp=0.7) x 5
        # The "Strawberry" Protocol: Sampling reasoning paths
        shaken_results = []
        for _ in range(S2_TRIALS):
            # Generate thought (High Temp)
            thinking = self._generate(think_prompt, temp=0.7, max_tokens=500)
            # Collapse to answer (Low Temp for precision)
            ans_prompt_iter = f"{think_prompt}{thinking}\n\n<|start_header_id|>user<|end_header_id|>\nBased on this, what is the single correct option letter?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nAnswer:"
            final = self._generate(ans_prompt_iter, temp=0.0, max_tokens=10)
            shaken_results.append({
                "thought_tokens": len(self.tokenizer.encode(thinking)),
                "answer": self.extract_answer(final)
            })
            
        shaken_answers = [r['answer'] for r in shaken_results]
        shaken_correct_count = shaken_answers.count(ground_truth)
        
        # Update Result
        prev_result.update({
            "s2_run": True,
            "s2_frozen_ans": ans_frozen,
            "s2_frozen_correct": (ans_frozen == ground_truth),
            "s2_frozen_reasoning": thinking_frozen, # Save for qualitative analysis
            "s2_shaken_acc": shaken_correct_count / S2_TRIALS,
            "s2_shaken_avg_tokens": sum(r['thought_tokens'] for r in shaken_results) / S2_TRIALS
        })
        return prev_result

def main():
    print("="*60)
    print("   PROJECT PITKA: DECOMPRESSION PROTOCOL")
    print("="*60)
    
    lab = DecompressionLab(MODEL_PATH)
    
    # 1. Load ARC-Challenge
    print("Downloading ARC-Challenge...")
    dataset = load_dataset("ai2_arc", "ARC-Challenge", split="test")
    print(f"Loaded {len(dataset)} questions.")
    
    # Select subset if needed
    questions = dataset
    if MAX_QUESTIONS:
        print(f"DEBUG MODE: Truncating to first {MAX_QUESTIONS} questions.")
        questions = dataset.select(range(MAX_QUESTIONS))
        
    full_log = []
    
    # Statistics
    stats = {
        "total": 0,
        "s1_frozen_correct": 0,
        "s1_shaken_correct": 0, # based on majority vote > 0.5
        "s2_invoked": 0,
        "s2_frozen_rescued": 0,
        "s2_shaken_rescued": 0  # based on majority vote > 0.5
    }
    
    start_time = time.time()
    
    try:
        for i, item in enumerate(questions):
            q_id = item['id']
            print(f"\n[{i+1}/{len(questions)}] ID: {q_id}")
            
            # --- Phase 1: Screening ---
            result = lab.run_s1_screen(item)
            stats["total"] += 1
            if result["s1_frozen_correct"]: stats["s1_frozen_correct"] += 1
            if result["s1_shaken_acc"] > 0.5: stats["s1_shaken_correct"] += 1
            
            # Decide to run Phase 2
            # We run S2 if the model failed the 'Frozen' test (the standard benchmark)
            # This allows us to see if 'Thinking' rescues 'Knowledge Retrieval'
            if not result["s1_frozen_correct"]:
                print(f"   -> S1 Failed (Frozen: {result['s1_frozen_ans']} | Shaken: {result['s1_shaken_acc']*100:.0f}%). Invoking CoT...")
                
                stats["s2_invoked"] += 1
                result = lab.run_s2_rescue(item, result)
                
                if result["s2_frozen_correct"]: 
                    print("   -> RESCUED by Frozen CoT!")
                    stats["s2_frozen_rescued"] += 1
                elif result["s2_shaken_acc"] > 0.5:
                    print(f"   -> RESCUED by Shaken CoT ({result['s2_shaken_acc']*100:.0f}%)!")
                    stats["s2_shaken_rescued"] += 1
                else:
                    print("   -> Failed Rescue.")
            else:
                print("   -> S1 Passed. Skipping CoT.")
                result["s2_run"] = False
            
            full_log.append(result)
            
            # Incremental Save (in case of crash)
            if i % 10 == 0:
                with open(f"{OUTPUT_DIR}/log_partial.json", 'w') as f:
                    json.dump(full_log, f, indent=2)

    except KeyboardInterrupt:
        print("\n\nStopping early...")
    
    # --- Final Report ---
    duration = time.time() - start_time
    
    print("\n" + "="*60)
    print("FINAL RESULTS REPORT")
    print("="*60)
    print(f"Time Elapsed: {duration/3600:.2f} hours")
    print(f"Total Processed: {stats['total']}")
    print("-" * 30)
    print("BASELINE (System 1)")
    print(f"Frozen Accuracy: {stats['s1_frozen_correct']}/{stats['total']} ({stats['s1_frozen_correct']/stats['total']*100:.2f}%)")
    print(f"Shaken Accuracy: {stats['s1_shaken_correct']}/{stats['total']} ({stats['s1_shaken_correct']/stats['total']*100:.2f}%)")
    print("-" * 30)
    print("INTERVENTION (System 2 - Only on S1 Failures)")
    print(f"Invoked on: {stats['s2_invoked']} questions")
    print(f"Rescued (Frozen CoT): {stats['s2_frozen_rescued']} ({stats['s2_frozen_rescued']/stats['s2_invoked']*100:.2f}% of failures)")
    print(f"Rescued (Shaken CoT): {stats['s2_shaken_rescued']} ({stats['s2_shaken_rescued']/stats['s2_invoked']*100:.2f}% of failures)")
    
    # Calculate Net New Accuracy
    # (Original Correct + Rescued) / Total
    final_frozen_acc = (stats['s1_frozen_correct'] + stats['s2_frozen_rescued']) / stats['total']
    final_shaken_acc = (stats['s1_frozen_correct'] + stats['s2_shaken_rescued']) / stats['total'] # Assuming shaken adds to frozen baseline for comparison
    
    print("-" * 30)
    print("IMPACT")
    print(f"Potential Max Accuracy (Frozen CoT): {final_frozen_acc*100:.2f}%")
    print(f"Potential Max Accuracy (Shaken CoT): {final_shaken_acc*100:.2f}%")
    
    # Save Final
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f"{OUTPUT_DIR}/final_results_{timestamp}.json", 'w') as f:
        json.dump(full_log, f, indent=2)
        
    # Save CSV for Charts
    csv_file = f"{OUTPUT_DIR}/summary_{timestamp}.csv"
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "GroundTruth", "S1_Frozen", "S1_Shaken_Acc", "S2_Frozen", "S2_Shaken_Acc", "Rescued"])
        for r in full_log:
            rescued = False
            if r.get("s2_run"):
                rescued = r.get("s2_frozen_correct") or (r.get("s2_shaken_acc", 0) > 0.5)
            writer.writerow([
                r["id"], r["ground_truth"], 
                r["s1_frozen_correct"], r["s1_shaken_acc"],
                r.get("s2_frozen_correct", "N/A"), r.get("s2_shaken_acc", "N/A"),
                rescued
            ])
            
    print(f"Data saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()