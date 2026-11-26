# Étape 3 — Chaîne de Markov (bigrammes) : on compte, on tire
import os
import random
random.seed(42)

if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")

block_size = 16

# Le "modèle" : counts[a][b] = combien de fois b suit a
counts = [[0] * vocab_size for _ in range(vocab_size)]
for doc in docs:
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    for token_id, target_id in zip(tokens, tokens[1:]):
        counts[token_id][target_id] += 1
print("après BOS:", {uchars[i]: c for i, c in enumerate(counts[BOS][:-1])})

print("--- inference ---")
for sample_idx in range(20):
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        token_id = random.choices(range(vocab_size), weights=counts[token_id])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
