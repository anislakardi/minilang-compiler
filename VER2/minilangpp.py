
#!/usr/bin/env python3
# MiniLang++ Part A starter: lexer + recursive descent parser + AST + symbol table + panic recovery
# Python 3.10+

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional, List, Dict, Tuple
import json
import sys
import argparse


# -----------------------------
# Diagnostics
# -----------------------------

@dataclass
class Diagnostic:
    code: str
    message: str
    line: int
    column: int
    file: str
    hint: str = ""

    def format(self, source_line: str = "") -> str:
        out = [
            f"Erreur [{self.code}]: {self.message}",
            f"  --> {self.file}:{self.line}:{self.column}",
        ]
        if source_line:
            out.append("   |")
            out.append(f"{self.line:>4} | {source_line.rstrip()}")
            caret = " " * max(self.column - 1, 0) + "^"
            out.append(f"   | {caret}")
        if self.hint:
            out.append(f"   = aide: {self.hint}")
        return "\n".join(out)


class CompileError(Exception):
    pass


# -----------------------------
# Tokens
# -----------------------------

@dataclass
class Token:
    type: str
    lexeme: str
    literal: Any
    line: int
    column: int
    file: str


KEYWORDS = {
    "if": "IF",
    "else": "ELSE",
    "while": "WHILE",
    "for": "FOR",
    "return": "RETURN",
    "break": "BREAK",
    "continue": "CONTINUE",
    "const": "CONST",
    "function": "FUNCTION",
    "struct": "STRUCT",
    "enum": "ENUM",
    "match": "MATCH",
    "import": "IMPORT",
    "async": "ASYNC",
    "await": "AWAIT",
    "yield": "YIELD",
    "trait": "TRAIT",
    "impl": "IMPL",
    "where": "WHERE",
    "true": "TRUE",
    "false": "FALSE",
    "null": "NULL",
    "undefined": "UNDEFINED",
    "int": "TYPE_INT",
    "float": "TYPE_FLOAT",
    "bool": "TYPE_BOOL",
    "string": "TYPE_STRING",
    "array": "TYPE_ARRAY",
    "void": "TYPE_VOID",
    "any": "TYPE_ANY",
}

MULTI_OPS = [
    "**=", "<<=", ">>=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    "==", "!=", "<=", ">=", "&&", "||", "??", "|>", "=>", "::", "?.", "..", "...", "**",
    "++", "--",
]

SINGLE = {
    "(": "LPAREN", ")": "RPAREN",
    "{": "LBRACE", "}": "RBRACE",
    "[": "LBRACKET", "]": "RBRACKET",
    ",": "COMMA", ";": "SEMICOLON", ":": "COLON",
    "?": "QUESTION", ".": "DOT",
    "+": "PLUS", "-": "MINUS", "*": "STAR", "/": "SLASH", "%": "PERCENT",
    "<": "LT", ">": "GT", "=": "ASSIGN", "!": "BANG",
    "&": "AMP", "|": "PIPE", "^": "CARET", "~": "TILDE",
}


# -----------------------------
# Lexer
# -----------------------------

class Lexer:
    def __init__(self, source: str, file: str = "<stdin>"):
        self.source = source
        self.file = file
        self.start = 0
        self.current = 0
        self.line = 1
        self.column = 1
        self.tokens: List[Token] = []
        self.diagnostics: List[Diagnostic] = []

        # String interpolation support:
        self.mode = "default"   # default | string | interp
        self.interp_depth = 0

    def scan_tokens(self) -> tuple[list[Token], list[Diagnostic]]:
        while not self.at_end():
            self.start = self.current
            if self.mode == "string":
                self.scan_string_mode()
            elif self.mode == "interp":
                self.scan_interpolation_mode()
            else:
                self.scan_default_mode()

        self.tokens.append(Token("EOF", "", None, self.line, self.column, self.file))
        return self.tokens, self.diagnostics

    def at_end(self) -> bool:
        return self.current >= len(self.source)

    def advance(self) -> str:
        ch = self.source[self.current]
        self.current += 1
        self.column += 1
        return ch

    def peek(self) -> str:
        return "\0" if self.at_end() else self.source[self.current]

    def peek_next(self) -> str:
        return "\0" if self.current + 1 >= len(self.source) else self.source[self.current + 1]

    def add(self, type_: str, literal: Any = None, lexeme: Optional[str] = None):
        text = self.source[self.start:self.current] if lexeme is None else lexeme
        self.tokens.append(Token(type_, text, literal, self.line, self.column - len(text), self.file))

    def match(self, expected: str) -> bool:
        if self.at_end() or self.source[self.current] != expected:
            return False
        self.current += 1
        self.column += 1
        return True

    def error(self, code: str, message: str, hint: str = ""):
        self.diagnostics.append(Diagnostic(code, message, self.line, self.column, self.file, hint))

    def scan_default_mode(self):
        c = self.advance()

        if c in " \r\t":
            return
        if c == "\n":
            self.line += 1
            self.column = 1
            return

        # Comments
        if c == "/":
            if self.match("/"):
                if self.match("/"):
                    # doc comment
                    while self.peek() not in ("\n", "\0"):
                        self.advance()
                    self.add("DOC_COMMENT")
                    return
                while self.peek() not in ("\n", "\0"):
                    self.advance()
                self.add("COMMENT")
                return
            if self.match("*"):
                self.lex_block_comment()
                return

        # String start
        if c == '"':
            self.mode = "string"
            self.string_buf = []
            self.string_start_line = self.line
            self.string_start_col = self.column - 1
            return

        # Multi-char operators
        for op in MULTI_OPS:
            if self.source[self.current - 1:self.current - 1 + len(op)] == op:
                # rewind because advance already consumed one char
                if len(op) > 1:
                    self.current = self.current - 1 + len(op)
                    self.column += len(op) - 1
                self.add(op)
                return

        # Identifiers / unicode identifiers
        if c == "_" or c.isalpha() or self.is_unicode_letter(c):
            self.lex_identifier(c)
            return

        # Numbers
        if c.isdigit():
            self.lex_number(c)
            return

        # Single-char tokens
        if c in SINGLE:
            self.add(SINGLE[c])
            return

        self.error("E0000", f"Caractère invalide '{c}'", "Supprimez ce caractère ou ajoutez un token adapté.")

    def scan_string_mode(self):
        # text until { or "
        buf = []
        while not self.at_end():
            c = self.peek()
            if c == '"':
                if buf:
                    self.tokens.append(Token("STRING_TEXT", "".join(buf), "".join(buf), self.line, self.column - len(buf), self.file))
                    buf = []
                self.advance()
                self.tokens.append(Token("STRING_END", '"', None, self.line, self.column - 1, self.file))
                self.mode = "default"
                return
            if c == "{":
                if buf:
                    self.tokens.append(Token("STRING_TEXT", "".join(buf), "".join(buf), self.line, self.column - len(buf), self.file))
                    buf = []
                self.advance()
                self.tokens.append(Token("INTERP_START", "{", None, self.line, self.column - 1, self.file))
                self.mode = "interp"
                self.interp_depth = 0
                return
            if c == "\\":
                self.advance()
                if self.at_end():
                    break
                esc = self.advance()
                escaped = {
                    "n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "{": "{", "}": "}"
                }.get(esc, esc)
                buf.append(escaped)
                continue
            if c == "\n":
                self.line += 1
                self.column = 1
                buf.append(self.advance())
                continue
            buf.append(self.advance())

        self.diagnostics.append(
            Diagnostic("E0001", "Chaîne non terminée", self.string_start_line, self.string_start_col, self.file,
                       'Ajoutez le guillemet fermant `"`')
        )

    def scan_interpolation_mode(self):
        # Normal lexing, but '}' can close interpolation when depth == 0
        self.start = self.current
        c = self.advance()

        if c in " \r\t":
            return
        if c == "\n":
            self.line += 1
            self.column = 1
            return

        if c == "}":
            if self.interp_depth == 0:
                self.tokens.append(Token("INTERP_END", "}", None, self.line, self.column - 1, self.file))
                self.mode = "string"
            else:
                self.interp_depth -= 1
                self.add("RBRACE", lexeme="}")
            return

        if c == "{":
            self.interp_depth += 1
            self.add("LBRACE", lexeme="{")
            return

        # Reuse default rules for everything else
        if c == "/" and self.match("/"):
            while self.peek() not in ("\n", "\0"):
                self.advance()
            self.add("COMMENT")
            return

        if c == "/" and self.match("*"):
            self.lex_block_comment()
            return

        if c == '"' :
            # nested strings inside interpolation
            self.mode = "string"
            self.string_buf = []
            self.string_start_line = self.line
            self.string_start_col = self.column - 1
            return

        for op in MULTI_OPS:
            if self.source[self.current - 1:self.current - 1 + len(op)] == op:
                if len(op) > 1:
                    self.current = self.current - 1 + len(op)
                    self.column += len(op) - 1
                self.add(op)
                return

        if c == "_" or c.isalpha() or self.is_unicode_letter(c):
            self.lex_identifier(c)
            return

        if c.isdigit():
            self.lex_number(c)
            return

        if c in SINGLE:
            self.add(SINGLE[c])
            return

        self.error("E0000", f"Caractère invalide '{c}'", "Supprimez ce caractère ou ajoutez un token adapté.")

    def lex_block_comment(self):
        depth = 1
        while not self.at_end() and depth > 0:
            c = self.advance()
            if c == "\n":
                self.line += 1
                self.column = 1
            elif c == "/" and self.peek() == "*":
                self.advance()
                depth += 1
            elif c == "*" and self.peek() == "/":
                self.advance()
                depth -= 1
        if depth > 0:
            self.error("E0002", "Commentaire bloc non terminé", "Ajoutez la séquence fermante `*/`.")
        else:
            self.add("COMMENT")

    def lex_identifier(self, first_char: str):
        while self.peek() == "_" or self.peek().isalnum() or self.is_unicode_letter(self.peek()):
            self.advance()
        text = self.source[self.start:self.current]
        token_type = KEYWORDS.get(text, "IDENTIFIER")
        self.add(token_type)

    def lex_number(self, first_char: str):
        is_hex = False
        is_bin = False
        is_oct = False

        if first_char == "0" and self.peek() in ("x", "X"):
            is_hex = True
            self.advance()
            while self.peek().isdigit() or self.peek().lower() in "abcdef" or self.peek() == "_":
                self.advance()
            text = self.source[self.start:self.current].replace("_", "")
            try:
                value = int(text, 16)
            except ValueError:
                self.error("E0003", "Nombre hexadécimal malformé", "Vérifiez les chiffres hexadécimaux.")
                return
            self.add("INTEGER", value)
            return

        if first_char == "0" and self.peek() in ("b", "B"):
            is_bin = True
            self.advance()
            while self.peek() in ("0", "1", "_"):
                self.advance()
            text = self.source[self.start:self.current].replace("_", "")
            try:
                value = int(text, 2)
            except ValueError:
                self.error("E0003", "Nombre binaire malformé", "Vérifiez les chiffres binaires.")
                return
            self.add("INTEGER", value)
            return

        if first_char == "0" and self.peek() in ("o", "O"):
            is_oct = True
            self.advance()
            while self.peek() in "01234567_":
                self.advance()
            text = self.source[self.start:self.current].replace("_", "")
            try:
                value = int(text, 8)
            except ValueError:
                self.error("E0003", "Nombre octal malformé", "Vérifiez les chiffres octaux.")
                return
            self.add("INTEGER", value)
            return

        while self.peek().isdigit() or self.peek() == "_":
            self.advance()

        is_float = False
        if self.peek() == "." and self.peek_next().isdigit():
            is_float = True
            self.advance()
            while self.peek().isdigit() or self.peek() == "_":
                self.advance()

        if self.peek() in ("e", "E"):
            is_float = True
            self.advance()
            if self.peek() in ("+", "-"):
                self.advance()
            if not self.peek().isdigit():
                self.error("E0003", "Nombre scientifique malformé", "Ajoutez au moins un chiffre après `e`.")
                return
            while self.peek().isdigit() or self.peek() == "_":
                self.advance()

        text = self.source[self.start:self.current].replace("_", "")
        try:
            value = float(text) if is_float else int(text, 10)
        except ValueError:
            self.error("E0003", "Nombre malformé", "Vérifiez la syntaxe du nombre.")
            return
        self.add("FLOAT" if is_float else "INTEGER", value)

    @staticmethod
    def is_unicode_letter(ch: str) -> bool:
        return bool(ch) and (ch.isalpha() or ch == "π")


# -----------------------------
# AST
# -----------------------------

@dataclass
class Node:
    kind: str
    span: Tuple[int, int, int, int] = (0, 0, 0, 0)

    def to_dict(self):
        return asdict(self)

@dataclass
class Program(Node):
    imports: List[Any] = field(default_factory=list)
    declarations: List[Any] = field(default_factory=list)

@dataclass
class ImportDecl(Node):
    path: str = ""
    alias: Optional[str] = None

@dataclass
class Param(Node):
    name: str = ""
    type: Any = None
    default: Any = None

@dataclass
class FunctionDecl(Node):
    name: str = ""
    params: List[Param] = field(default_factory=list)
    return_type: Any = None
    body: Any = None

@dataclass
class ConstDecl(Node):
    name: str = ""
    type: Any = None
    value: Any = None
    is_const: bool = True

@dataclass
class StructDecl(Node):
    name: str = ""
    fields: List[Param] = field(default_factory=list)

@dataclass
class Block(Node):
    statements: List[Any] = field(default_factory=list)

@dataclass
class VarDecl(Node):
    name: str = ""
    type: Any = None
    value: Any = None
    is_const: bool = False

@dataclass
class Assignment(Node):
    target: Any = None
    op: str = "="
    value: Any = None

@dataclass
class IfStmt(Node):
    condition: Any = None
    then_branch: Any = None
    else_branch: Any = None

@dataclass
class WhileStmt(Node):
    condition: Any = None
    body: Any = None

@dataclass
class ReturnStmt(Node):
    value: Any = None

@dataclass
class BreakStmt(Node):
    pass

@dataclass
class ContinueStmt(Node):
    pass

@dataclass
class ExprStmt(Node):
    expr: Any = None

# Expressions
@dataclass
class Expr(Node):
    pass

@dataclass
class Literal(Expr):
    value: Any = None

@dataclass
class Identifier(Expr):
    name: str = ""

@dataclass
class Unary(Expr):
    op: str = ""
    right: Any = None

@dataclass
class Binary(Expr):
    left: Any = None
    op: str = ""
    right: Any = None

@dataclass
class Ternary(Expr):
    condition: Any = None
    then_expr: Any = None
    else_expr: Any = None

@dataclass
class Call(Expr):
    callee: Any = None
    args: List[Any] = field(default_factory=list)

@dataclass
class Grouping(Expr):
    expr: Any = None

# Types
@dataclass
class TypeNode(Node):
    pass

@dataclass
class PrimitiveType(TypeNode):
    name: str = ""

@dataclass
class NamedType(TypeNode):
    name: str = ""

@dataclass
class ArrayType(TypeNode):
    element_type: Any = None
    size: Any = None

@dataclass
class OptionalType(TypeNode):
    inner: Any = None

@dataclass
class FunctionType(TypeNode):
    params: List[Any] = field(default_factory=list)
    return_type: Any = None


# -----------------------------
# Parser
# -----------------------------

class Parser:
    START_STMTS = {"CONST", "IDENTIFIER", "IF", "WHILE", "RETURN", "BREAK", "CONTINUE", "LBRACE", "FUNCTION"}
    SYNC_TOKENS = {"SEMICOLON", "RBRACE", "FUNCTION", "CONST", "IF", "WHILE", "RETURN", "BREAK", "CONTINUE", "STRUCT", "IMPORT"}

    def __init__(self, tokens: List[Token], diagnostics: Optional[List[Diagnostic]] = None):
        self.tokens = tokens
        self.current = 0
        self.diagnostics: List[Diagnostic] = diagnostics if diagnostics is not None else []
        self.symbols: Dict[str, str] = {}
        self.symbol_errors: List[Diagnostic] = []

    def parse(self) -> Program:
        imports = []
        decls = []

        while not self.is_at_end():
            try:
                if self.match("IMPORT"):
                    imports.append(self.import_decl())
                else:
                    decl = self.top_level_decl()
                    if decl is not None:
                        decls.append(decl)
            except CompileError:
                self.synchronize()

        program = Program(kind="Program", imports=imports, declarations=decls)
        self.collect_top_level_symbols(program)
        return program

    def collect_top_level_symbols(self, program: Program):
        for decl in program.declarations:
            name = getattr(decl, "name", None)
            kind = decl.kind
            if name:
                if name in self.symbols:
                    self.symbol_errors.append(
                        Diagnostic("E0100", f"Déclaration dupliquée: {name}", self.peek().line, self.peek().column, self.peek().file,
                                   "Renommez l'identifiant ou supprimez la redéclaration.")
                    )
                else:
                    self.symbols[name] = kind

    def top_level_decl(self):
        if self.match("FUNCTION"):
            return self.function_decl()
        if self.match("CONST"):
            return self.const_decl(is_const=True, require_semicolon=True)
        if self.match("STRUCT"):
            return self.struct_decl()
        self.error_here("E0200", "Déclaration de haut niveau attendue", "Attendu: function, const ou struct.")
        raise CompileError()

    def import_decl(self):
        path_tok = self.consume("STRING_TEXT", "Chemin import attendu")
        self.match("STRING_END")
        alias = None
        if self.match("IDENTIFIER") and self.previous().lexeme == "as":
            alias = self.consume("IDENTIFIER", "Alias d'import attendu").lexeme
        self.consume("SEMICOLON", "Point-virgule attendu après import")
        return ImportDecl(kind="ImportDecl", path=path_tok.lexeme, alias=alias)

    def function_decl(self):
        name = self.consume("IDENTIFIER", "Nom de fonction attendu").lexeme
        self.consume("LPAREN", "(`(`) attendu après le nom de fonction")
        params = []
        if not self.check("RPAREN"):
            while True:
                params.append(self.param())
                if not self.match("COMMA"):
                    break
        self.consume("RPAREN", "`)` attendu après les paramètres")
        return_type = None
        if self.match("COLON"):
            return_type = self.parse_type()
        body = self.block()
        return FunctionDecl(kind="FunctionDecl", name=name, params=params, return_type=return_type, body=body)

    def struct_decl(self):
        name = self.consume("IDENTIFIER", "Nom de struct attendu").lexeme
        self.consume("LBRACE", "`{` attendu après le nom de struct")
        fields = []
        while not self.check("RBRACE") and not self.is_at_end():
            field_name = self.consume("IDENTIFIER", "Nom de champ attendu").lexeme
            self.consume("COLON", "`:` attendu après le nom du champ")
            ty = self.parse_type()
            self.consume("SEMICOLON", "Point-virgule attendu après un champ")
            fields.append(Param(kind="Param", name=field_name, type=ty))
        self.consume("RBRACE", "`}` attendu pour fermer la struct")
        return StructDecl(kind="StructDecl", name=name, fields=fields)

    def const_decl(self, is_const: bool, require_semicolon: bool):
        name = self.consume("IDENTIFIER", "Nom attendu").lexeme
        self.consume("COLON", "`:` attendu après le nom")
        ty = self.parse_type()
        value = None
        if self.match("ASSIGN"):
            value = self.expression()
        if require_semicolon:
            self.consume("SEMICOLON", "Point-virgule attendu")
        return ConstDecl(kind="ConstDecl", name=name, type=ty, value=value, is_const=is_const)

    def param(self):
        name = self.consume("IDENTIFIER", "Nom de paramètre attendu").lexeme
        self.consume("COLON", "`:` attendu après le paramètre")
        ty = self.parse_type()
        default = None
        if self.match("ASSIGN"):
            default = self.expression()
        return Param(kind="Param", name=name, type=ty, default=default)

    def block(self):
        self.consume("LBRACE", "`{` attendu")
        stmts = []
        while not self.check("RBRACE") and not self.is_at_end():
            try:
                stmts.append(self.statement())
            except CompileError:
                self.synchronize()
        self.consume("RBRACE", "`}` attendu")
        return Block(kind="Block", statements=stmts)

    def statement(self):
        if self.match("CONST"):
            return self.var_decl(is_const=True)
        if self.match("IF"):
            return self.if_stmt()
        if self.match("WHILE"):
            return self.while_stmt()
        if self.match("RETURN"):
            return self.return_stmt()
        if self.match("BREAK"):
            self.consume("SEMICOLON", "Point-virgule attendu après break")
            return BreakStmt(kind="BreakStmt")
        if self.match("CONTINUE"):
            self.consume("SEMICOLON", "Point-virgule attendu après continue")
            return ContinueStmt(kind="ContinueStmt")
        if self.check("LBRACE"):
            return self.block()
        if self.check("IDENTIFIER") and self.check_next("COLON"):
            return self.var_decl(is_const=False)
        expr = self.expression()
        self.consume("SEMICOLON", "Point-virgule attendu après l'expression")
        return ExprStmt(kind="ExprStmt", expr=expr)

    def var_decl(self, is_const: bool):
        name = self.consume("IDENTIFIER", "Nom de variable attendu").lexeme
        self.consume("COLON", "`:` attendu après le nom")
        ty = self.parse_type()
        value = None
        if self.match("ASSIGN"):
            value = self.expression()
        self.consume("SEMICOLON", "Point-virgule attendu")
        return VarDecl(kind="VarDecl", name=name, type=ty, value=value, is_const=is_const)

    def if_stmt(self):
        cond = self.expression()
        then_branch = self.block()
        else_branch = None
        if self.match("ELSE"):
            else_branch = self.if_stmt() if self.match("IF") else self.block()
        return IfStmt(kind="IfStmt", condition=cond, then_branch=then_branch, else_branch=else_branch)

    def while_stmt(self):
        cond = self.expression()
        body = self.block()
        return WhileStmt(kind="WhileStmt", condition=cond, body=body)

    def return_stmt(self):
        value = None
        if not self.check("SEMICOLON"):
            value = self.expression()
        self.consume("SEMICOLON", "Point-virgule attendu après return")
        return ReturnStmt(kind="ReturnStmt", value=value)

    # ---------- Types ----------
    def parse_type(self):
        ty = self.type_atom()
        if self.match("QUESTION"):
            ty = OptionalType(kind="OptionalType", inner=ty)
        while self.match("LBRACKET"):
            size = None
            if not self.check("RBRACKET"):
                size = self.expression()
            self.consume("RBRACKET", "`]` attendu après le type de tableau")
            ty = ArrayType(kind="ArrayType", element_type=ty, size=size)
        if self.match("LPAREN"):
            # function type: (T, U) => R
            params = []
            if not self.check("RPAREN"):
                params.append(self.parse_type())
                while self.match("COMMA"):
                    params.append(self.parse_type())
            self.consume("RPAREN", "`)` attendu")
            self.consume("=>", "`=>` attendu pour un type fonction")
            ret = self.parse_type()
            ty = FunctionType(kind="FunctionType", params=params, return_type=ret)
        return ty

    def type_atom(self):
        if self.match("TYPE_INT"): return PrimitiveType(kind="PrimitiveType", name="int")
        if self.match("TYPE_FLOAT"): return PrimitiveType(kind="PrimitiveType", name="float")
        if self.match("TYPE_BOOL"): return PrimitiveType(kind="PrimitiveType", name="bool")
        if self.match("TYPE_STRING"): return PrimitiveType(kind="PrimitiveType", name="string")
        if self.match("TYPE_VOID"): return PrimitiveType(kind="PrimitiveType", name="void")
        if self.match("TYPE_ANY"): return PrimitiveType(kind="PrimitiveType", name="any")
        if self.match("IDENTIFIER"):
            return NamedType(kind="NamedType", name=self.previous().lexeme)
        if self.match("LBRACKET"):
            inner = self.parse_type()
            self.consume("RBRACKET", "`]` attendu")
            return ArrayType(kind="ArrayType", element_type=inner)
        self.error_here("E0300", "Type attendu", "Exemples: int, float, bool, string, [int]")
        raise CompileError()

    # ---------- Expressions ----------
    def expression(self):
        return self.pipe_expr()

    def pipe_expr(self):
        expr = self.null_coal_expr()
        while self.match("PIPE") and self.match("GT"):  # '|>'
            right = self.pipe_expr()
            expr = Binary(kind="Binary", left=expr, op="|>", right=right)
        return expr

    def null_coal_expr(self):
        expr = self.ternary_expr()
        if self.match("QUESTION") and self.match("QUESTION"):
            right = self.null_coal_expr()
            expr = Binary(kind="Binary", left=expr, op="??", right=right)
        return expr

    def ternary_expr(self):
        expr = self.or_expr()
        if self.match("QUESTION"):
            then_expr = self.expression()
            self.consume("COLON", "`:` attendu dans l'opérateur ternaire")
            else_expr = self.expression()
            expr = Ternary(kind="Ternary", condition=expr, then_expr=then_expr, else_expr=else_expr)
        return expr

    def or_expr(self):
        expr = self.and_expr()
        while self.match("PIPE") and self.check("PIPE"):
            self.advance()  # consume second |
            right = self.and_expr()
            expr = Binary(kind="Binary", left=expr, op="||", right=right)
        return expr

    def and_expr(self):
        expr = self.eq_expr()
        while self.match("AMP") and self.check("AMP"):
            self.advance()
            right = self.eq_expr()
            expr = Binary(kind="Binary", left=expr, op="&&", right=right)
        return expr

    def eq_expr(self):
        expr = self.rel_expr()
        if self.match("==") or self.match("!="):
            op = self.previous().type
            right = self.rel_expr()
            expr = Binary(kind="Binary", left=expr, op=op, right=right)
        return expr

    def rel_expr(self):
        expr = self.add_expr()
        if self.match("LT") or self.match("GT") or self.match("<=") or self.match(">="):
            op = self.previous().type
            right = self.add_expr()
            expr = Binary(kind="Binary", left=expr, op=op, right=right)
        return expr

    def add_expr(self):
        expr = self.mul_expr()
        while self.match("PLUS") or self.match("MINUS"):
            op = self.previous().lexeme
            right = self.mul_expr()
            expr = Binary(kind="Binary", left=expr, op=op, right=right)
        return expr

    def mul_expr(self):
        expr = self.power_expr()
        while self.match("STAR") or self.match("SLASH") or self.match("PERCENT"):
            op = self.previous().lexeme
            right = self.power_expr()
            expr = Binary(kind="Binary", left=expr, op=op, right=right)
        return expr

    def power_expr(self):
        expr = self.unary_expr()
        if self.match("**"):
            right = self.power_expr()
            expr = Binary(kind="Binary", left=expr, op="**", right=right)
        return expr

    def unary_expr(self):
        if self.match("PLUS") or self.match("MINUS") or self.match("BANG") or self.match("++") or self.match("--"):
            op = self.previous().lexeme
            right = self.unary_expr()
            return Unary(kind="Unary", op=op, right=right)
        return self.postfix_expr()

    def postfix_expr(self):
        expr = self.primary()
        while True:
            if self.match("LPAREN"):
                args = []
                if not self.check("RPAREN"):
                    args.append(self.expression())
                    while self.match("COMMA"):
                        args.append(self.expression())
                self.consume("RPAREN", "`)` attendu après les arguments")
                expr = Call(kind="Call", callee=expr, args=args)
                continue
            break
        return expr

    def primary(self):
        if self.match("INTEGER"):
            return Literal(kind="Literal", value=self.previous().literal)
        if self.match("FLOAT"):
            return Literal(kind="Literal", value=self.previous().literal)
        if self.match("TRUE"):
            return Literal(kind="Literal", value=True)
        if self.match("FALSE"):
            return Literal(kind="Literal", value=False)
        if self.match("NULL"):
            return Literal(kind="Literal", value=None)
        if self.match("UNDEFINED"):
            return Literal(kind="Literal", value="undefined")
        if self.match("IDENTIFIER"):
            return Identifier(kind="Identifier", name=self.previous().lexeme)
        if self.match("LPAREN"):
            expr = self.expression()
            self.consume("RPAREN", "`)` attendu")
            return Grouping(kind="Grouping", expr=expr)
        if self.match("STRING_TEXT"):
            parts = [self.previous().lexeme]

            while True:
                if self.match("INTERP_START"):
                    expr = self.expression()
                    self.consume("INTERP_END", "}` attendu")
                    parts.append({"expr": expr})
                elif self.match("STRING_TEXT"):
                    parts.append(self.previous().lexeme)
                elif self.match("STRING_END"):
                    break
                else:
                    break

            return Literal(kind="Literal", value=parts)
        self.error_here("E0400", "Expression attendue", "Vérifiez la syntaxe de l'expression.")
        raise CompileError()

    # ---------- helpers ----------
    def synchronize(self):
        self.advance()
        while not self.is_at_end():
            if self.previous().type == "SEMICOLON":
                return
            if self.peek().type in self.SYNC_TOKENS:
                return
            self.advance()

    def error_here(self, code: str, message: str, hint: str = ""):
        t = self.peek()
        self.diagnostics.append(Diagnostic(code, message, t.line, t.column, t.file, hint))
        raise CompileError()

    def consume(self, type_: str, message: str):
        if self.check(type_):
            return self.advance()
        self.error_here("E0004", message)
        raise CompileError()

    def match(self, type_: str) -> bool:
        if self.check(type_):
            self.advance()
            return True
        return False

    def check(self, type_: str) -> bool:
        if self.is_at_end():
            return False
        return self.peek().type == type_

    def check_next(self, type_: str) -> bool:
        if self.current + 1 >= len(self.tokens):
            return False
        return self.tokens[self.current + 1].type == type_

    def advance(self):
        if not self.is_at_end():
            self.current += 1
        return self.previous()

    def is_at_end(self):
        return self.peek().type == "EOF"

    def peek(self):
        return self.tokens[self.current]

    def previous(self):
        return self.tokens[self.current - 1]


# -----------------------------
# Utilities
# -----------------------------

def ast_to_json(node: Any) -> str:
    def convert(obj):
        if hasattr(obj, "to_dict"):
            d = obj.to_dict()
            # recursively handle dataclasses in nested fields
            for k, v in list(d.items()):
                d[k] = convert(v)
            return d
        if isinstance(obj, list):
            return [convert(x) for x in obj]
        if isinstance(obj, tuple):
            return list(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj
    return json.dumps(convert(node), ensure_ascii=False, indent=2)


def pretty_tokens(tokens: List[Token]) -> str:
    return "\n".join(f"{t.line}:{t.column} {t.type:<16} {t.lexeme!r}" for t in tokens)


def run_source(source: str, file: str = "<stdin>", dump_tokens=False, dump_ast=False):
    lexer = Lexer(source, file)
    tokens, lex_diags = lexer.scan_tokens()
    for d in lex_diags:
        print(d.format())
        print()

    parser = Parser(tokens)
    ast = parser.parse()
    all_diags = lex_diags + parser.diagnostics + parser.symbol_errors

    if dump_tokens:
        print("TOKENS")
        print(pretty_tokens(tokens))
        print()

    if dump_ast:
        print("AST")
        print(ast_to_json(ast))
        print()

    if all_diags:
        print("DIAGNOSTICS")
        for d in all_diags:
            print(d.format())
            print()

    return ast, all_diags, parser.symbols


def main():
    ap = argparse.ArgumentParser(description="MiniLang++ Part A starter")
    ap.add_argument("file", nargs="?", help="source file (.ml)")
    ap.add_argument("--dump-tokens", action="store_true")
    ap.add_argument("--dump-ast", action="store_true")
    args = ap.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            source = f.read()
        run_source(source, args.file, args.dump_tokens, args.dump_ast)
    else:
        source = sys.stdin.read()
        run_source(source, "<stdin>", args.dump_tokens, args.dump_ast)


if __name__ == "__main__":
    main()
