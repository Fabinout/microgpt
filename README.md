# MicroGPT en live coding

Reconstruction pas à pas de [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) d'Andrej Karpathy, en Python pur et sans dépendance, pour une présentation en live coding.

- `etapes/` : 11 étapes incrémentales, chacune exécutable (`python3 etapes/01_tokenizer.py`, …)
- `etapes/PLAN.md` : le déroulé de la présentation
- `microgpt_ref.py` : le code original ([gist](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95))

Pour voir ce qui change d'une étape à l'autre : `diff -u etapes/08_mlp.py etapes/09_attention.py`
