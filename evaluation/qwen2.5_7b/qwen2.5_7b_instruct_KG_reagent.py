#!/usr/bin/env python3
"""
Evaluate Qwen2.5-7B-Instruct with Knowledge Graph RAG on reagent prediction questions.

Uses reagent_tool.py to retrieve KG information (exact match or similar reactions
with unchanged agents), then provides it as context to the LLM for reasoning.
Saves reasoning and results to txt file.
"""

import os
# Set GPU device before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path for importing tool module
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from method.reagent_tool import predict_reagent

# Paths
BENCHMARK_DIR = BASE_DIR / "benchmark"
INPUT_CSV = BENCHMARK_DIR / "reagent_questions_id.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SCRIPT_NAME = Path(__file__).stem
CSV_NAME = INPUT_CSV.stem
OUTPUT_TXT = OUTPUT_DIR / f"{SCRIPT_NAME}_{CSV_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# Model settings
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.2
TOP_P = 0.9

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


def load_model():
    """Load Qwen2.5-7B-Instruct model and tokenizer."""
    print(f"Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    print("Model loaded successfully")
    return model, tokenizer


def parse_question(question: str):
    """Parse reagent question to extract reactants and product.

    Question format:
        "<reactant1> + <reactant2> -> <product>, what are possible reagents ...?"
    or:
        "<reactant1> -> <product>, what are possible reagents ...?"
    """
    match = re.match(r'^(.+?),\s*what are possible reagents', question)
    if not match:
        return [], ""

    reaction_part = match.group(1).strip()

    if " -> " not in reaction_part:
        return [], ""

    parts = reaction_part.split(" -> ")
    if len(parts) != 2:
        return [], ""

    reactants_str = parts[0].strip()
    product_str = parts[1].strip()

    reactants = [r.strip() for r in reactants_str.split(" + ") if r.strip()]

    return reactants, product_str


def format_rag_context(result: dict) -> str:
    """Format the predict_reagent result dict into text for the LLM."""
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
    else:
        if fg:
            parts.append("\n[No confident matches found in knowledge graph (similarity below threshold)]")
            parts.append("Please rely on the functional group analysis above and your own chemical knowledge.")

    return "\n".join(parts) if parts else "[No knowledge graph information available]"


def get_rag_context(question: str) -> str:
    """Get RAG context from Knowledge Graph for a reagent question."""
    try:
        reactants, product = parse_question(question)
        if not reactants or not product:
            return "[Error: Could not parse reactants/product from question]"

        result = predict_reagent(reactants=reactants, product=product)
        return format_rag_context(result)
    except Exception as e:
        return f"[Knowledge Graph Error: {e}]\nFalling back to your chemical knowledge."


def generate_response(model, tokenizer, question: str, options: dict, rag_context: str) -> str:
    """Generate model response with RAG context."""
    options_str = "\n".join([f"{k}: {v}" for k, v in options.items()])
    user_prompt = f"""{question}

Options:
{options_str}

{rag_context}

Please analyze the reaction and select the correct reagent from the options above."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response


def extract_answer(response: str) -> str:
    """Extract the final answer (A, B, C, or D) from the response."""
    match = re.search(r'\*\*Answer:\s*([A-D])\*\*', response)
    if match:
        return match.group(1)

    match = re.search(r'Answer:\s*([A-D])', response)
    if match:
        return match.group(1)

    match = re.search(r'\b([A-D])\b\s*$', response.strip())
    if match:
        return match.group(1)

    return ""


def load_questions(csv_path: Path):
    """Load questions from CSV file."""
    questions = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append({
                'question': row['question'],
                'options': json.loads(row['options']),
                'ground_truth': row['ground_truth'],
                'reaction_id': row['reaction_id']
            })
    return questions


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model()

    questions = load_questions(INPUT_CSV)
    print(f"Loaded {len(questions)} questions from {INPUT_CSV}")

    correct = 0
    total = len(questions)

    with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
        f.write(f"Qwen2.5-7B-Instruct + Knowledge Graph RAG Evaluation Results (Reagent Prediction)\n")
        f.write(f"Dataset: {INPUT_CSV.name}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        for i, q in enumerate(questions):
            print(f"Processing question {i+1}/{total}...")

            rag_context = get_rag_context(q['question'])
            response = generate_response(model, tokenizer, q['question'], q['options'], rag_context)

            predicted = extract_answer(response)
            is_correct = predicted == q['ground_truth']

            if is_correct:
                correct += 1

            f.write(f"Question {i+1}: {q['question']}\n")
            f.write(f"Reaction ID: {q['reaction_id']}\n")
            f.write(f"Options: {json.dumps(q['options'])}\n")
            f.write(f"\n--- RAG Context from Knowledge Graph ---\n")
            f.write(f"{rag_context}\n")
            f.write(f"\n--- Model Reasoning ---\n")
            f.write(f"{response}\n")
            f.write(f"\n--- Result ---\n")
            f.write(f"Predicted: {predicted}\n")
            f.write(f"Ground Truth: {q['ground_truth']}\n")
            f.write(f"Correct: {is_correct}\n")
            f.write("-" * 80 + "\n\n")
            f.flush()

            current_accuracy = correct / (i + 1) * 100
            print(f"  Predicted: {predicted}, Ground Truth: {q['ground_truth']}, "
                  f"Correct: {is_correct}, Running Accuracy: {current_accuracy:.2f}%")

        accuracy = correct / total * 100
        f.write("=" * 80 + "\n")
        f.write(f"SUMMARY\n")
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
