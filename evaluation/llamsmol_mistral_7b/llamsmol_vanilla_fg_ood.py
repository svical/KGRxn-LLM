#!/usr/bin/env python3
"""
Evaluate LlaSMol-Mistral-7B on functional group identification questions (OOD).
LlaSMol is a Mistral-7B + LoRA model for chemistry tasks.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("LLAMSMOL_GPU", "0")

import sys
import csv
import json
import re
from datetime import datetime
from pathlib import Path

# Add LLM4Chem to path for LlaSMolGeneration
LLM4CHEM_DIR = "/ihome/cs2750_2025f/wel220/LLM4Chem"
sys.path.insert(0, LLM4CHEM_DIR)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
INPUT_CSV = BASE_DIR / "benchmark" / "KGRXN_bench" / "functional_group_questions_ood.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SCRIPT_NAME = Path(__file__).stem
CSV_NAME = INPUT_CSV.stem
OUTPUT_TXT = OUTPUT_DIR / f"{SCRIPT_NAME}_{CSV_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

MODEL_NAME = "osunlp/LlaSMol-Mistral-7B"


def load_model():
    print(f"Loading model: {MODEL_NAME}")
    # Must cd to LLM4Chem dir for imports to work
    original_dir = os.getcwd()
    os.chdir(LLM4CHEM_DIR)
    from generation import LlaSMolGeneration
    generator = LlaSMolGeneration(MODEL_NAME)
    os.chdir(original_dir)
    print("Model loaded successfully")
    return generator


def generate_response(generator, question, options):
    options_str = "\n".join([f"{k}: {v}" for k, v in options.items()])
    prompt = f"{question}\n\nOptions:\n{options_str}\n\nPlease select the correct answer (A, B, C, or D)."
    results = generator.generate(prompt, max_new_tokens=512, canonicalize_smiles=True)
    if results and results[0]['output']:
        return results[0]['output'][0]
    return ""


def extract_answer(response):
    match = re.search(r'\*\*Answer:\s*([A-D])\*\*', response)
    if match: return match.group(1)
    match = re.search(r'Answer:\s*([A-D])', response)
    if match: return match.group(1)
    # Fallback: last occurrence of A/B/C/D in the response
    matches = re.findall(r'\b([A-D])\b', response)
    if matches: return matches[-1]
    return ""


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generator = load_model()

    questions = []
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            questions.append({'question': row['question'], 'options': json.loads(row['options']),
                              'ground_truth': row['ground_truth'], 'reaction_id': row.get('reaction_id', row.get('molecule_id', ''))})
    print(f"Loaded {len(questions)} questions from {INPUT_CSV}")

    correct = 0
    total = len(questions)

    with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
        f.write(f"LlaSMol-Mistral-7B Evaluation Results (Functional Group Identification - OOD)\n")
        f.write(f"Dataset: {INPUT_CSV.name}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        for i, q in enumerate(questions):
            print(f"Processing question {i+1}/{total}...")
            response = generate_response(generator, q['question'], q['options'])
            predicted = extract_answer(response)
            is_correct = predicted == q['ground_truth']
            if is_correct: correct += 1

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
