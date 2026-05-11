#!/usr/bin/env python3
"""
Evaluate ChemDFM-v1.5-8B on functional group identification questions (OOD).
Quick test script to check model output format before running full evaluation.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CHEMDFM_GPU", "0")

import torch
import csv
import json
import re
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_CSV = BASE_DIR / "benchmark" / "KGRXN_bench" / "functional_group_questions_in_database.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "chemdfm_results"
SCRIPT_NAME = Path(__file__).stem
CSV_NAME = INPUT_CSV.stem
OUTPUT_TXT = OUTPUT_DIR / f"{SCRIPT_NAME}_{CSV_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

MODEL_NAME = "OpenDFM/ChemDFM-v1.5-8B"


def load_model():
    print(f"Loading model: {MODEL_NAME}")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    model.eval()
    print("Model loaded successfully")
    return model, tokenizer


def generate_response(model, tokenizer, question, options):
    options_str = "\n".join([f"{k}: {v}" for k, v in options.items()])
    prompt = (
        f"{question}\n\n"
        f"Options:\n{options_str}\n\n"
        f"Please analyze the molecule and select the correct answer (A, B, C, or D). "
        f"End your response with 'Answer: X' where X is the letter."
    )
    input_text = f"[Round 0]\nHuman: {prompt}\nAssistant:"

    inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=512,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id
        )
    generated_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0][len(input_text):]
    return generated_text.strip()


def extract_answer(response):
    # Try explicit "Answer: X" pattern
    match = re.search(r'[Aa]nswer:\s*([A-D])\b', response)
    if match:
        return match.group(1)
    # Try "the answer is X"
    match = re.search(r'the answer is\s*([A-D])\b', response, re.IGNORECASE)
    if match:
        return match.group(1)
    # Try **X** pattern
    match = re.search(r'\*\*([A-D])\*\*', response)
    if match:
        return match.group(1)
    # Fallback: last standalone A/B/C/D
    matches = re.findall(r'\b([A-D])\b', response)
    if matches:
        return matches[-1]
    return ""


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model()

    questions = []
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            questions.append({
                'question': row['question'],
                'options': json.loads(row['options']),
                'ground_truth': row['ground_truth'],
                'reaction_id': row.get('molecule_id', row.get('molecule_id', ''))
            })
    print(f"Loaded {len(questions)} questions from {INPUT_CSV}")

    correct = 0
    total = len(questions)

    with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
        f.write(f"ChemDFM-v1.5-8B Evaluation Results (Functional Group Identification - ID)\n")
        f.write(f"Dataset: {INPUT_CSV.name}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        for i, q in enumerate(questions):
            print(f"Processing question {i+1}/{total}...")
            response = generate_response(model, tokenizer, q['question'], q['options'])
            predicted = extract_answer(response)
            is_correct = predicted == q['ground_truth']
            if is_correct:
                correct += 1

            f.write(f"Question {i+1}: {q['question']}\n")
            f.write(f"ID: {q['reaction_id']}\n")
            f.write(f"Options: {json.dumps(q['options'])}\n")
            f.write(f"\n--- Model Output ---\n{response}\n")
            f.write(f"\n--- Result ---\nPredicted: {predicted}\nGround Truth: {q['ground_truth']}\nCorrect: {is_correct}\n")
            f.write("-" * 80 + "\n\n")
            f.flush()

            current_accuracy = correct / (i + 1) * 100
            print(f"  Predicted: {predicted}, Ground Truth: {q['ground_truth']}, Correct: {is_correct}, Running Accuracy: {current_accuracy:.2f}%")

        accuracy = correct / total * 100
        f.write("=" * 80 + "\n")
        f.write(f"SUMMARY\nTotal Questions: {total}\nCorrect: {correct}\nAccuracy: {accuracy:.2f}%\n")

    print(f"\nEvaluation Complete! {total} questions, {correct} correct, Accuracy: {accuracy:.2f}%")
    print(f"Results saved to: {OUTPUT_TXT}")
    return accuracy


if __name__ == "__main__":
    main()
