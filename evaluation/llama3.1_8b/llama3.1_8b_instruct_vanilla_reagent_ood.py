#!/usr/bin/env python3
"""
Evaluate Llama-3.1-8B-Instruct (vanilla, no KG) on reagent prediction questions (OOD).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("LLAMA_GPU", "0")

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent.parent
INPUT_CSV = BASE_DIR / "benchmark" / "KGRXN_bench" / "reagent_questions_ood.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SCRIPT_NAME = Path(__file__).stem
CSV_NAME = INPUT_CSV.stem
OUTPUT_TXT = OUTPUT_DIR / f"{SCRIPT_NAME}_{CSV_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.2
TOP_P = 0.9

SYSTEM_PROMPT = """You are an expert organic chemist. Your task is to predict the reagents (catalysts, solvents, or ancillary substances) needed for a given chemical reaction (provided as SMILES notation).

Think step by step:
1. First, analyze the reactant and product SMILES strings and identify the molecular structures
2. Identify the key functional group transformations (which groups are consumed and which are formed)
3. Based on the transformations, reason about what reagents, catalysts, or solvents would be needed
4. Compare with the given options and select the correct answer

You MUST end your response with your final answer in this exact format:
**Answer: X**
where X is A, B, C, or D."""


def load_model():
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, device_map="auto")
    print("Model loaded successfully")
    return model, tokenizer


def generate_response(model, tokenizer, question, options):
    options_str = "\n".join([f"{k}: {v}" for k, v in options.items()])
    user_prompt = f"{question}\n\nOptions:\n{options_str}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P, do_sample=True, pad_token_id=tokenizer.eos_token_id)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]


def extract_answer(response):
    match = re.search(r'\*\*Answer:\s*([A-D])\*\*', response)
    if match: return match.group(1)
    match = re.search(r'Answer:\s*([A-D])', response)
    if match: return match.group(1)
    match = re.search(r'\b([A-D])\b\s*$', response.strip())
    if match: return match.group(1)
    return ""


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model()

    questions = []
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            questions.append({'question': row['question'], 'options': json.loads(row['options']),
                              'ground_truth': row['ground_truth'], 'reaction_id': row['reaction_id']})
    print(f"Loaded {len(questions)} questions from {INPUT_CSV}")

    correct = 0
    total = len(questions)

    with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
        f.write(f"Llama-3.1-8B-Instruct Vanilla Evaluation Results (Reagent Prediction - OOD)\n")
        f.write(f"Dataset: {INPUT_CSV.name}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        for i, q in enumerate(questions):
            print(f"Processing question {i+1}/{total}...")
            response = generate_response(model, tokenizer, q['question'], q['options'])
            predicted = extract_answer(response)
            is_correct = predicted == q['ground_truth']
            if is_correct: correct += 1

            f.write(f"Question {i+1}: {q['question']}\n")
            f.write(f"Reaction ID: {q['reaction_id']}\n")
            f.write(f"Options: {json.dumps(q['options'])}\n")
            f.write(f"\n--- Model Reasoning ---\n{response}\n")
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
