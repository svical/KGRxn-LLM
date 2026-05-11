#!/usr/bin/env python3
"""
Evaluate ChemLLM-7B-Chat-1.5-DPO with Knowledge Graph RAG on functional group identification questions (fg).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CHEMLLM15_GPU", "0")

import sys
import csv
import json
import re
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

INPUT_CSV = BASE_DIR / "benchmark" / "KGRXN_bench" / "functional_group_questions_in_database.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SCRIPT_NAME = Path(__file__).stem
CSV_NAME = INPUT_CSV.stem
OUTPUT_TXT = OUTPUT_DIR / f"{SCRIPT_NAME}_{CSV_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

MODEL_NAME = "AI4Chem/ChemLLM-7B-Chat-1_5-DPO"

SYSTEM_PROMPT = """You are an expert organic chemist. Your task is to identify which functional group is contained in the given molecule.

You will be provided with:
1. The molecule in SMILES notation
2. Information retrieved from a Chemistry Knowledge Graph about the functional groups present in this molecule

Use the Knowledge Graph information to help you determine the correct answer. Think step by step:
1. Review the functional groups identified by the Knowledge Graph
2. Compare these with the given options
3. Select the correct answer based on the evidence

You MUST end your response with your final answer in this exact format:
**Answer: X**
where X is A, B, C, or D."""


from method.functional_group_rag import answer_functional_group_question


def get_rag_context(question: str) -> str:
    """Get RAG context from Knowledge Graph."""
    result = answer_functional_group_question(question, use_neo4j=True)
    if result.get("success"):
        smiles = result.get("smiles", "")
        source = result.get("source", "")
        fg_list = result.get("functional_groups", []) or []
        if fg_list:
            return (
                "[Knowledge Graph Information]\n"
                f"Molecule SMILES: {smiles}\n"
                f"Source: {source}\n"
                f"Functional groups found: {', '.join(fg_list)}"
            )
        return (
            "[Knowledge Graph Information]\n"
            f"Molecule SMILES: {smiles}\n"
            f"Source: {source}\n"
            "No functional groups identified in the Knowledge Graph."
        )
    return (
        "[Knowledge Graph Information]\n"
        f"Query failed: {result.get('error', 'Unknown error')}\n"
        "Falling back to your chemical knowledge."
    )


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model():
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    print("Model loaded successfully")
    return model, tokenizer


def generate_response(model, tokenizer, question, options, rag_context):
    options_str = "\n".join([f"{k}: {v}" for k, v in options.items()])
    user_prompt = f"""{question}

Options:
{options_str}

{rag_context}

Please analyze the molecule and select the correct functional group from the options above."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated_ids = [out[len(inp):] for inp, out in zip(model_inputs.input_ids, generated_ids)]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]


def extract_answer(response):
    match = re.search(r'\*\*Answer:\s*([A-D])\*\*', response)
    if match:
        return match.group(1)
    match = re.search(r'[Aa]nswer:\s*([A-D])\b', response)
    if match:
        return match.group(1)
    match = re.search(r'\b([A-D])\b\s*$', response.strip())
    if match:
        return match.group(1)
    matches = re.findall(r'\b([A-D])\b', response)
    if matches:
        return matches[-1]
    return ""


def load_questions(csv_path):
    questions = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            questions.append({
                "question": row["question"],
                "options": json.loads(row["options"]),
                "ground_truth": row["ground_truth"],
                "molecule_id": row["molecule_id"],
            })
    return questions


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model()

    questions = load_questions(INPUT_CSV)
    print(f"Loaded {len(questions)} questions from {INPUT_CSV}")

    correct = 0
    total = len(questions)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(f"ChemLLM-7B-Chat-1.5-DPO + Knowledge Graph RAG Evaluation Results (Functional Group Identification)\n")
        f.write(f"Dataset: {INPUT_CSV.name}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        for i, q in enumerate(questions):
            print(f"Processing question {i+1}/{total}...")

            rag_context = get_rag_context(q["question"])
            response = generate_response(model, tokenizer, q['question'], q['options'], rag_context)

            predicted = extract_answer(response)
            is_correct = predicted == q["ground_truth"]
            if is_correct:
                correct += 1

            f.write(f"Question {i+1}: {q['question']}\n")
            f.write(f"molecule_id: {q['molecule_id']}\n")
            f.write(f"Options: {json.dumps(q['options'])}\n")
            f.write("\n--- RAG Context from Knowledge Graph ---\n")
            f.write(f"{rag_context}\n")
            f.write("\n--- Model Reasoning ---\n")
            f.write(f"{response}\n")
            f.write("\n--- Result ---\n")
            f.write(f"Predicted: {predicted}\n")
            f.write(f"Ground Truth: {q['ground_truth']}\n")
            f.write(f"Correct: {is_correct}\n")
            f.write("-" * 80 + "\n\n")
            f.flush()

            current_acc = correct / (i + 1) * 100
            print(f"  Predicted: {predicted}, Ground Truth: {q['ground_truth']}, "
                  f"Correct: {is_correct}, Running Accuracy: {current_acc:.2f}%")

        accuracy = correct / total * 100 if total else 0
        f.write("=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write(f"Total Questions: {total}\n")
        f.write(f"Correct: {correct}\n")
        f.write(f"Accuracy: {accuracy:.2f}%\n")

    print("\n" + "=" * 50)
    print(f"Evaluation Complete!")
    print(f"Total Questions: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Results saved to: {OUTPUT_TXT}")
    return accuracy


if __name__ == "__main__":
    main()
