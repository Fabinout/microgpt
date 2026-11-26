# MicroGPT en live coding — plan en 11 étapes

Chaque fichier `NN_*.py` est **complet et exécutable** : c'est l'état du code à la fin de l'étape.
Pour réviser ce qu'il faut taper à chaque étape : `diff -u 03_markov.py 04_loss.py` (ou `code --diff a.py b.py`).
`11_temperature.py` est, au code près, le `microgpt.py` de Karpathy (`../microgpt_ref.py`).

Fil rouge : on ne change **jamais** la boucle d'inférence de forme. On remplace seulement ce qui fournit
les poids de `random.choices(...)` : rien → des comptes → des probas → un réseau de neurones.

| # | Fichier | Concept | Ce qu'on tape | Résultat à montrer |
|---|---|---|---|---|
| 1 | `01_tokenizer.py` | Dataset, tokens, BOS | `docs`, `uchars`, `BOS`, `vocab_size`, encode/decode | `yuheng -> [26, 24, 20, 7, 4, 13, 6, 26]` |
| 2 | `02_random.py` | Boucle de génération | `block_size`, boucle `for pos_id` + `random.choices` | `imbrraxwrgvbzeua`, n'importe quoi |
| 3 | `03_markov.py` | Chaîne de Markov | `counts[a][b] += 1`, `weights=counts[token_id]` | `kelosonnn`, `fan`, `muhynzanen` |
| 4 | `04_loss.py` | Loss = −log p(cible) | `probs` normalisées (+1), moyenne des `-math.log` | uniforme **3.2958** → bigramme **2.4546** |
| 5 | `05_autograd.py` | Gradient, chain rule | `class Value`, `backward()` | gradients autograd == gradients numériques |
| 6 | `06_neural_bigram.py` | Apprendre au lieu de compter | `matrix`, `state_dict`, `params`, `softmax`, `gpt()`, boucle d'entraînement, SGD | loss ≈ 2.54 (≈ 3 s) |
| 7 | `07_adam.py` | Adam | `m`, `v`, `m_hat`, `v_hat`, `lr_t` | loss ≈ 2.49, presque l'optimum des comptes (2.45) |
| 8 | `08_mlp.py` | Embeddings, rmsnorm, MLP, résiduel | `n_embd`, `wte/wpe/lm_head`, `linear`, `rmsnorm`, `gpt(token_id, pos_id)` | loss ≈ 2.31, prénoms plausibles |
| 9 | `09_attention.py` | Self-attention + KV cache | `attn_wq/wk/wv/wo`, `keys`, `values` | 4192 params, loss ≈ 2.31 |
| 10 | `10_multihead.py` | Multi-head + couches | `n_head`, `head_dim`, `n_layer`, `layer{i}.`, boucle `for h` | = microgpt sans température |
| 11 | `11_temperature.py` | Température | `temperature = 0.5`, `l / temperature` | prénoms plus « sages » |

Les valeurs de loss sont des moyennes sur les 200 derniers steps. La loss affichée à chaque step est très bruitée,
car elle porte sur un seul prénom.

---

## Déroulé détaillé

### 1. Tokenizer
- Un « document » = un prénom. Un modèle de langage ne voit que des entiers.
- `uchars = sorted(set(''.join(docs)))` : 26 lettres. `BOS = 26` sert à la fois de début **et** de fin.
- Montrer les paires `contexte -> cible` : tout le reste de la présentation consiste à prédire la colonne de droite.

### 2. Génération aléatoire
- Poser la boucle d'inférence **définitive** : partir de `BOS`, tirer un token, s'arrêter sur `BOS` ou à `block_size`.
- `random.choices(range(vocab_size))` sans poids = uniforme.

### 3. Chaîne de Markov
- Le modèle le plus simple : compter qui suit qui. `counts[BOS]` = distribution des premières lettres (beaucoup de `a`, `k`, `j`, `m`).
- On ne change qu'**un seul argument** : `weights=counts[token_id]`.

### 4. Loss
- Comment dire que l'étape 3 est meilleure que l'étape 2 ? Moyenne de `-log p(token correct)`.
- Uniforme : `-log(1/27) = 3.2958`. Bigramme : `2.4546`. Plus bas = moins surpris.
- Lissage `+1` : sinon `log(0)` = −∞.
- Transition : *et si au lieu de compter, on **cherchait** les probas qui minimisent la loss ?* Pour ça, il faut la dérivée de la loss par rapport à chaque nombre du modèle.

### 5. Autograd (le cœur de la présentation)
- `Value` = un nombre + ses enfants + ses **dérivées locales**. `__add__` → `(1, 1)`, `__mul__` → `(other.data, self.data)`.
- `__pow__`, `log`, `exp`, `relu` : une ligne chacun, toujours la même forme `Value(f(x), (self,), (f'(x),))`.
- Le reste (`__neg__`, `__sub__`, `__truediv__`, `__r*__`) se construit à partir des précédentes.
- `backward()` : tri topologique, puis `child.grad += local_grad * v.grad` (chain rule ; le `+=` car un nœud peut servir plusieurs fois).
- Démo : `L = -log(a*b + b²)` avec a=2, b=−3 → `dL/da = 1`, `dL/db = 1.3333`, confirmé numériquement.

### 6. Bigramme neuronal + descente de gradient
- La table de comptes devient une table de **logits** apprenables `wte` (27×27 = 729 `Value`).
- `softmax` : logits → probas. Le `- max_val` sert à la stabilité numérique.
- La boucle d'entraînement **définitive** : doc → tokens → forward → `loss_t = -probs[target_id].log()` → moyenne → `backward()` → mise à jour → `p.grad = 0`.
- SGD : `p.data -= learning_rate * p.grad`. La loss descend vers ≈ 2.5 : le réseau **retrouve** les comptes.
- Dans l'inférence, on remplace `weights=counts[...]` par `softmax(gpt(token_id))`.

### 7. Adam
- On ne remplace que les 3 lignes de mise à jour.
- `m` : moyenne mobile du gradient (momentum). `v` : moyenne mobile du gradient² (adapte le pas à chaque paramètre).
- `m_hat`/`v_hat` : correction du biais (m et v partent de 0). `lr_t` : decay linéaire.
- lr = 0.05 ici, car une table de logits doit bouger beaucoup. On repasse à 0.01 à l'étape 8.

### 8. Embeddings + MLP
- Un token → un vecteur de 16 nombres (`wte`) + un vecteur de position (`wpe`).
- `linear` = produit matrice-vecteur en une ligne. `rmsnorm` garde les activations à une échelle raisonnable.
- Bloc MLP : `rmsnorm → fc1 (×4) → relu → fc2`, plus la **connexion résiduelle** `x + bloc(x)`.
- `lm_head` : retour à 27 logits. Le modèle voit maintenant la position, mais toujours un seul token de contexte.

### 9. Attention
- Problème : le modèle ne voit que le token courant. L'attention lui permet de regarder **tous les tokens précédents**.
- q/k/v : « ce que je cherche », « ce que je contiens », « ce que je transmets ».
- `keys`/`values` grandissent à chaque position : c'est le **KV cache**, et c'est aussi ce qui rend l'attention causale gratuitement.
- Score = `q·k / sqrt(d)` → softmax → somme pondérée des `v` → `attn_wo` → résiduel.
- On passe `keys, values` à `gpt()` et on les réinitialise à chaque document et à chaque échantillon.

### 10. Multi-head + couches
- 4 têtes de 4 dimensions au lieu d'une tête de 16 : on découpe `q`, `k` et `v` en tranches `[hs:hs+head_dim]`.
- Les deux blocs passent dans `for li in range(n_layer)`, et les noms deviennent `layer{i}.…`. `keys`/`values` deviennent une liste par couche.
- C'est le GPT complet : 4192 paramètres.

### 11. Température
- `softmax([l / temperature for l in logits])` : T < 1 accentue les probas les plus fortes, T > 1 aplatit la distribution.
- Démo live : relancer avec 0.1 (prénoms très fréquents, répétitifs), puis 1.0, puis 2.0 (retour au hasard).

---

## Conseils pratiques
- **Temps d'exécution** : sur cette machine, les étapes 8 à 11 prennent environ 3 à 4 minutes pour 1000 steps.
  En live, mets `num_steps = 200` (≈ 45 s, des prénoms déjà corrects), ou lance l'entraînement puis parle pendant qu'il tourne.
  `pypy3` divise ce temps par 5 à 10 environ.
- **Dataset** : le `urllib` de Python sur macOS peut échouer sur une erreur SSL. Télécharge `input.txt` à l'avance
  (`curl -LO …/names.txt`) ou lance `/Applications/Python 3.11/Install Certificates.command`.
- **Pour mémoriser** : les étapes 2 et 6 fixent les deux squelettes définitifs (inférence et entraînement). Ensuite, chaque étape
  ne touche qu'à **un seul endroit** : la mise à jour (7), `gpt()` (8, 9, 10) ou le `softmax` de l'inférence (11).
