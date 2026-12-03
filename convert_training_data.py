#!/usr/bin/env python3
"""
Convert JSONL training data to plain text format for llama.cpp fine-tuning
"""

import json
import os

# Input and output paths
training_data_dir = '/Users/I036007/files/github_pers/tol2/ollama_training_data'
input_file = os.path.join(training_data_dir, 'nifty_combined.jsonl')
output_file = os.path.join(training_data_dir, 'nifty_train.txt')

print(f"Converting {input_file}...")
print(f"Output: {output_file}")

# Read JSONL and convert to plain text
example_count = 0
total_chars = 0

with open(input_file, 'r') as f_in:
    with open(output_file, 'w') as f_out:
        for line in f_in:
            if line.strip():
                try:
                    ex = json.loads(line)
                    # Combine prompt and completion
                    text = ex['prompt'] + ex['response'] + '\n\n'
                    f_out.write(text)
                    example_count += 1
                    total_chars += len(text)
                except json.JSONDecodeError:
                    print(f"Error parsing line: {line[:100]}...")
                    continue

print(f"\n✓ Conversion complete!")
print(f"  Examples processed: {example_count:,}")
print(f"  Total characters: {total_chars:,}")
print(f"  Output file size: {os.path.getsize(output_file) / 1024 / 1024:.1f} MB")
print(f"\nNext steps:")
print(f"  1. Download model: mistral-7b.Q4_K_M.gguf")
print(f"  2. Build llama.cpp with: cmake -B build -DLLAMA_CUDA=ON && cmake --build build")
print(f"  3. Run fine-tuning: ./build/bin/main --model mistral-7b.Q4_K_M.gguf --train-data nifty_train.txt --epochs 3 --batch-size 8 --save-model nifty-finetuned.gguf")
