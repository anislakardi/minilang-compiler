# MiniLang++ – TP Compilation

## Lancer le projet

```bash
python3 minilangpp.py sample.ml --dump-ast --run
```

## Options utiles

- `--tokens` : affiche la liste des tokens
- `--dump-ast` : affiche l’AST formaté
- `--stats` : affiche les statistiques du programme
- `--run` : exécute `main()`
- `--no-opt` : désactive le pliage de constantes
- `--repl` : ouvre un mode interactif

## Ce que couvre la version fournie

- Analyse lexicale avec positions précises
- Analyse syntaxique par descente récursive
- Gestion des erreurs avec codes
- AST lisible
- Analyse sémantique et vérification des types
- Optimisations simples
- Interpréteur de démonstration
- Sortie colorée dans le terminal
