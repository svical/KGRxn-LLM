#!/usr/bin/env python3
"""
Evaluate ChemLLM-7B-Chat-1.5-DPO with Knowledge Graph RAG on reagent prediction questions (reagent_ood).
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

INPUT_CSV = BASE_DIR / "benchmark" / "KGRXN_bench" / "reagent_questions_ood.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SCRIPT_NAME = Path(__file__).stem
CSV_NAME = INPUT_CSV.stem
OUTPUT_TXT = OUTPUT_DIR / f"{SCRIPT_NAME}_{CSV_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

MODEL_NAME = "AI4Chem/ChemLLM-7B-Chat-1_5-DPO"

SYSTEM_PROMPT = """You are an expert organic chemist. Your task is to predict the reagents (catalysts, solvents, or ancillary substances) needed for a given chemical reaction (provided as SMILES notation).

You will be provided with:
1. The reaction (reactants and product) in SMILES notation
2. Information retrieved from a Chemistry Knowledge Graph about exact matches or similar reactions with their reagents

Use the Knowledge Graph information to help you determine the correct reagent. Think step by step:
1. Review the information from the Knowledge Graph (exact match or similar reactions)
2. Analyze the reactant and product structures and the functional group changes
3. Based on the transformation, reason about what reagents would be needed
4. Compare with the given options and select the correct answer

You MUST end your response with your final answer in this exact format:
**Answer: X**
where X is A, B, C, or D."""


from method.reagent_tool import predict_reagent


def parse_question(question: str):
    """Parse '<reactant1> + <reactant2> -> <product>, what are possible reagents...?'"""
    match = re.match(r'^(.+?),\s*what are possible reagents', question)
    if not match:
        return [], ""
    reaction_part = match.group(1).strip()
    if " -> " not in reaction_part:
        return [], ""
    parts = reaction_part.split(" -> ")
    if len(parts) != 2:
        return [], ""
    reactants = [r.strip() for r in parts[0].strip().split(" + ") if r.strip()]
    return reactants, parts[1].strip()


def format_rag_context(result: dict) -> str:
    parts = []
    if result.get("exact_match") is not None:
        parts.append("[Exact Match Found in Knowledge Graph]")
        agents = result["exact_match"]
        if agents:
            parts.append(f"Reagents/solvents used in this exact reaction: {', '.join(agents)}")
        else:
            parts.append("This reaction was found but no specific reagents were recorded.")
        return "\n".join(parts)
    fg = result.get("fg_analysis", {})
    if fg:
        parts.append("[Functional Group Analysis]")
        parts.append(f"Reactant functional groups: {', '.join(fg.get('reactant_groups', [])) or 'none'}")
        parts.append(f"Product functional groups: {', '.join(fg.get('product_groups', [])) or 'none'}")
        parts.append(f"Consumed (lost) groups: {', '.join(fg.get('consumed_groups', [])) or 'none'}")
        parts.append(f"Formed (gained) groups: {', '.join(fg.get('formed_groups', [])) or 'none'}")
    similar = result.get("similar_reactions", [])
    if similar:
        parts.append("\n[Similar Reactions from Knowledge Graph]")
        for i, rxn in enumerate(similar, 1):
            parts.append(f"{i}. Reaction: {rxn['reaction_smiles']}")
            parts.append(f"   Type: {rxn['reaction_type']}")
            parts.append(f"   Reagents/solvents: {', '.join(rxn.get('agent_smiles', [])) or 'none recorded'}")
            parts.append(f"   Similarity: {rxn['similarity_score']:.3f}")
            parts.append(f"   Consumed groups: {', '.join(rxn.get('consumed_groups', [])) or 'none'}")
            parts.append(f"   Formed groups: {', '.join(rxn.get('formed_groups', [])) or 'none'}")
    elif fg:
        parts.append("\n[No confident matches found in knowledge graph (similarity below threshold)]")
        parts.append("Please rely on the functional group analysis above and your own chemical knowledge.")
    return "\n".join(parts) if parts else "[No knowledge graph information available]"


def get_rag_context(question: str) -> str:
    try:
        reactants, product = parse_question(question)
        if not reactants or not product:
            return "[Error: Could not parse reactants/product from question]"
        result = predict_reagent(reactants=reactants, product=product)
        return format_rag_context(result)
    except Exception as e:
        return f"[Knowledge Graph Error: {e}]\nFalling back to your chemical knowledge."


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

Please analyze the reaction and select the correct reagent from the options above."""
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
                "reaction_id": row["reaction_id"],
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
        f.write(f"ChemLLM-7B-Chat-1.5-DPO + Knowledge Graph RAG Evaluation Results (Reagent Prediction)\n")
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
            f.write(f"reaction_id: {q['reaction_id']}\n")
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
