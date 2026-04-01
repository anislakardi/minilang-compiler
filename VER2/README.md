
# MiniLang++ — Partie A

Ce starter couvre :
- analyse lexicale
- commentaires `//`, `/* ... */` imbriqués
- identifiants Unicode
- chaînes avec interpolation simple
- analyse syntaxique par descente récursive
- AST
- table des symboles de premier niveau
- récupération d'erreur en mode panique

## Lancer

```bash
python3 minilangpp.py example.ml --dump-tokens --dump-ast
```

## Exemple

```ml
import "std/io" as io;

const PI: float = 3.14;

function add(a: int, b: int): int {
  return a + b;
}

function main(): void {
  let1: int = 1;
  if true {
    return add(2, 3);
  } else {
    return 0;
  }
}
```

## Bonus déjà inclus
- diagnostics avec ligne/colonne
- commentaires imbriqués
- interpolation de chaînes
- export JSON de l'AST
- synchronisation sur `;`, `}` et début de déclaration
