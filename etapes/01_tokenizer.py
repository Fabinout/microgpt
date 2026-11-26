# Étape 1 — Dataset + Tokenizer
import os       # os.path.exists
import random   # random.seed, random.shuffle
random.seed(42)

# Le dataset : ~32k prénoms, un par ligne
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")
print(docs[:5])

# Le tokenizer : chaque caractère unique -> un entier, + un token spécial BOS
uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")
print(uchars)

# Encoder / décoder un prénom
doc = docs[0]
tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
print(doc, '->', tokens)
print(tokens, '->', ''.join(uchars[t] for t in tokens if t != BOS))

# La tâche : prédire le token suivant
for token_id, target_id in zip(tokens, tokens[1:]):
    ctx = '<BOS>' if token_id == BOS else uchars[token_id]
    tgt = '<BOS>' if target_id == BOS else uchars[target_id]
    print(f"{ctx:>5} -> {tgt}")
