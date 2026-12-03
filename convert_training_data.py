import json
import os

# Read JSONL training file
with open('{train_file}', 'r') as f:
    examples = [json.loads(line) for line in f]

# Convert to plain text format for llama.cpp
# Format: One training example per line
with open('ollama_trainging_data/nifty_train.txt', 'w') as f:
    for ex in examples:
        # Combine prompt and completion
        text = ex['prompt'] + ex['response']
        f.write(text + '\\n\\n')  # Add blank line between examples

print(f"Created nifty_train.txt with {{len(examples)}} training examples")
print(f"File size: {{os.path.getsize('nifty_train.txt') / 1024 / 1024:.1f}} MB")