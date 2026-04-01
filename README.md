
# MiniLang++ Expert — Partie A

Version améliorée :
- sortie colorée
- table des symboles
- stats du compilateur
- arbre AST textuel
- JSON AST
- récupération d’erreurs
- suivi ligne/colonne
- commentaires imbriqués
- interpolation de chaînes
- vérification simple des identifiants non définis

## Exemples

```bash
python minilangpp.py example.ml --dump-tokens --dump-ast --symbols --stats
python minilangpp.py example.ml --dump-tree --check-undefined --color
python minilangpp.py example.ml --json > ast.json
```

## Options utiles
- `--dump-tokens` : affiche les tokens
- `--dump-ast` : affiche l’AST en JSON
- `--dump-tree` : affiche l’AST en arbre lisible
- `--symbols` : affiche la table des symboles
- `--stats` : affiche un résumé
- `--check-undefined` : vérifie les identifiants non définis
- `--color` / `--no-color` : force ou désactive les couleurs
