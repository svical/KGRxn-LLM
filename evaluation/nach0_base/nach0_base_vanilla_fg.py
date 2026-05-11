#!/usr/bin/env python3
"""
Evaluate insilicomedicine/nach0_base on functional group identification questions (OOD).
nach0 is a T5-based Seq2Seq model with special SMILES tokenization.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("NACH0_GPU", "0")

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from rdkit.Chem import MolFromSmiles
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

BASE_DIR = Path(__file__).resolve().parent.parent.parent
INPUT_CSV = BASE_DIR / "benchmark" / "KGRXN_bench" / "functional_group_questions_in_database.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SCRIPT_NAME = Path(__file__).stem
CSV_NAME = INPUT_CSV.stem
OUTPUT_TXT = OUTPUT_DIR / f"{SCRIPT_NAME}_{CSV_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

MODEL_NAME = "insilicomedicine/nach0_base"
MAX_LENGTH = 512

# nach0 SMILES tokenization
atoms_tokens = ['Ag','Al','As','Au','B','Ba','Bi','Br','C','Ca',
              'Cd','Cl','Co','Cr','Cs','Cu','F','Fe','Ga','Gd',
              'Ge','H','Hg','I','In','K','Li','M','Mg','Mn',
              'Mo','N','Na','O','P','Pt','Ru','S','Sb','Sc',
              'Se','Si','Sn','V','W','Z','Zn','c','e','n','o','p','s']
atoms_tokens = sorted(atoms_tokens, key=lambda s: len(s), reverse=True)
SMI_REGEX_PATTERN = r"(\[|\]|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9]|" + \
                    '|'.join(atoms_tokens) + ")"
regex = re.compile(SMI_REGEX_PATTERN)


def add_special_symbols(text):
    output = []
    for word in text.split():
        tokens = [token for token in regex.findall(word)]
        if len(tokens) > 4 and (word == ''.join(tokens)) and MolFromSmiles(word):
            output.append(''.join(['<sm_'+t+'>' for t in tokens]))
        else:
            output.append(word)
    return ' '.join(output)


def clean_output_sequence(output_sequence):
    return output_sequence.replace('</s>', '').replace('<sm_', '').replace(' sm_', '').replace('>', '').strip()


def load_model():
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to("cuda" if torch.cuda.is_available() else "cpu")
    print("Model loaded successfully")
    return model, tokenizer


def generate_response(model, tokenizer, question, options):
    options_str = "\n".join([f"{k}: {v}" for k, v in options.items()])
    prompt = f"{question}\n\nOptions:\n{options_str}\n\nAnswer:"
    prompt = add_special_symbols(prompt)
    input_ids = tokenizer(prompt, padding="longest", max_length=MAX_LENGTH, truncation=True, return_tensors="pt").to(model.device)
    generated_ids = model.generate(**input_ids, do_sample=True, top_k=100, top_p=0.95, max_length=MAX_LENGTH)
    generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return clean_output_sequence(generated_text)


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
    model, tokenizer = load_model()

    questions = []
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            questions.append({'question': row['question'], 'options': json.loads(row['options']),
                              'ground_truth': row['ground_truth'], 'reaction_id': row.get('molecule_id', row.get('molecule_id', ''))})
    print(f"Loaded {len(questions)} questions from {INPUT_CSV}")

    correct = 0
    total = len(questions)

    with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
        f.write(f"nach0_base Evaluation Results (Functional Group Identification - ID)\n")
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
