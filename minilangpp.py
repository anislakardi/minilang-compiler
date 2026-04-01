
#!/usr/bin/env python3
# MiniLang++ Expert Part A
# Lexer + Parser + AST + symbol table + panic recovery + colored CLI + useful options
# Python 3.10+

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional, List, Dict, Tuple, Iterable
import argparse
import json
import sys
from collections import Counter, defaultdict


# -----------------------------
# Terminal colors (ANSI)
# -----------------------------

class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    GRAY = "\033[90m"


def supports_color(force: Optional[bool] = None) -> bool:
    if force is True:
        return True
    if force is False:
        return False
    return sys.stdout.isatty() and sys.stderr.isatty()


def color(text: str, code: str, enable: bool) -> str:
    return f"{code}{text}{C.RESET}" if enable else text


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

    def format(self, source_line: str = "", enable_color: bool = False) -> str:
        head = color(f"Erreur [{self.code}]: {self.message}", C.RED + C.BOLD, enable_color)
        loc = color(f"  --> {self.file}:{self.line}:{self.column}", C.CYAN, enable_color)
        out = [head, loc]
        if source_line:
            out.append(color("   |", C.GRAY, enable_color))
            out.append(color(f"{self.line:>4} | {source_line.rstrip()}", C.GRAY, enable_color))
            caret = " " * max(self.column - 1, 0) + "^"
            out.append(color(f"   | {caret}", C.RED, enable_color))
        if self.hint:
            out.append(color(f"   = aide: {self.hint}", C.YELLOW, enable_color))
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
    "as": "AS",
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

MULTI_CHAR_TOKENS = [
    ("**=", "POWER_ASSIGN"),
    ("<<=", "LSHIFT_ASSIGN"),
    (">>=", "RSHIFT_ASSIGN"),
    ("+=", "PLUS_ASSIGN"),
    ("-=", "MINUS_ASSIGN"),
    ("*=", "STAR_ASSIGN"),
    ("/=", "SLASH_ASSIGN"),
    ("%=", "PERCENT_ASSIGN"),
    ("&=", "AMP_ASSIGN"),
    ("|=", "PIPE_ASSIGN"),
    ("^=", "CARET_ASSIGN"),
    ("==", "EQEQ"),
    ("!=", "BANGEQ"),
    ("<=", "LTE"),
    (">=", "GTE"),
    ("&&", "ANDAND"),
    ("||", "OROR"),
    ("??", "QMARKQMARK"),
    ("|>", "PIPE_GT"),
    ("=>", "ARROW"),
    ("::", "COLONCOLON"),
    ("?.", "QDOT"),
    ("..", "DOTDOT"),
    ("...", "DOTDOTDOT"),
    ("**", "POWER"),
    ("++", "PLUSPLUS"),
    ("--", "MINUSMINUS"),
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

        self.mode = "default"  # default | string | interp
        self.interp_depth = 0
        self.string_start_line = 1
        self.string_start_col = 1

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

    def make_token(self, type_: str, literal: Any = None, lexeme: Optional[str] = None):
        text = self.source[self.start:self.current] if lexeme is None else lexeme
        self.tokens.append(Token(type_, text, literal, self.line, self.column - len(text), self.file))

    def error(self, code: str, message: str, hint: str = ""):
        self.diagnostics.append(Diagnostic(code, message, self.line, self.column, self.file, hint))

    def match_char(self, expected: str) -> bool:
        if self.at_end() or self.source[self.current] != expected:
            return False
        self.current += 1
        self.column += 1
        return True

    def scan_default_mode(self):
        c = self.advance()

        if c in " \r\t":
            return
        if c == "\n":
            self.line += 1
            self.column = 1
            return

        # comments
        if c == "/":
            if self.match_char("/"):
                if self.match_char("/"):
                    while self.peek() not in ("\n", "\0"):
                        self.advance()
                    self.make_token("DOC_COMMENT")
                    return
                while self.peek() not in ("\n", "\0"):
                    self.advance()
                self.make_token("COMMENT")
                return
            if self.match_char("*"):
                self.lex_block_comment()
                return

        # string start
        if c == '"':
            self.mode = "string"
            self.string_start_line = self.line
            self.string_start_col = self.column - 1
            return

        # identifier / unicode identifier
        if c == "_" or c.isalpha() or self.is_unicode_letter(c):
            self.lex_identifier()
            return

        # number
        if c.isdigit():
            self.lex_number()
            return

        # multi-char ops
        for op, type_ in MULTI_CHAR_TOKENS:
            if self.source[self.current - 1 : self.current - 1 + len(op)] == op:
                if len(op) > 1:
                    self.current = self.current - 1 + len(op)
                    self.column += len(op) - 1
                self.make_token(type_)
                return

        if c in SINGLE:
            self.make_token(SINGLE[c])
            return

        self.error("E0000", f"Caractère invalide '{c}'", "Supprimez ce caractère ou ajoutez un token adapté.")

    def scan_string_mode(self):
        buf: list[str] = []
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
                mapping = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "{": "{", "}": "}"}
                buf.append(mapping.get(esc, esc))
                continue

            if c == "\n":
                self.line += 1
                self.column = 1
                buf.append(self.advance())
                continue

            buf.append(self.advance())

        self.diagnostics.append(
            Diagnostic(
                "E0001",
                "Chaîne non terminée",
                self.string_start_line,
                self.string_start_col,
                self.file,
                'Ajoutez le guillemet fermant `"`.'
            )
        )

    def scan_interpolation_mode(self):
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
                self.make_token("RBRACE", lexeme="}")
            return

        if c == "{":
            self.interp_depth += 1
            self.make_token("LBRACE", lexeme="{")
            return

        if c == "/":
            if self.match_char("/"):
                while self.peek() not in ("\n", "\0"):
                    self.advance()
                self.make_token("COMMENT")
                return
            if self.match_char("*"):
                self.lex_block_comment()
                return

        if c == '"':
            self.mode = "string"
            self.string_start_line = self.line
            self.string_start_col = self.column - 1
            return

        for op, type_ in MULTI_CHAR_TOKENS:
            if self.source[self.current - 1 : self.current - 1 + len(op)] == op:
                if len(op) > 1:
                    self.current = self.current - 1 + len(op)
                    self.column += len(op) - 1
                self.make_token(type_)
                return

        if c == "_" or c.isalpha() or self.is_unicode_letter(c):
            self.lex_identifier()
            return

        if c.isdigit():
            self.lex_number()
            return

        if c in SINGLE:
            self.make_token(SINGLE[c])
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
            self.make_token("COMMENT")

    def lex_identifier(self):
        while self.peek() == "_" or self.peek().isalnum() or self.is_unicode_letter(self.peek()):
            self.advance()
        text = self.source[self.start:self.current]
        token_type = KEYWORDS.get(text, "IDENTIFIER")
        self.make_token(token_type)

    def lex_number(self):
        # current already advanced on first digit
        if self.source[self.start] == "0" and self.peek() in ("x", "X"):
            self.advance()
            while self.peek().isdigit() or self.peek().lower() in "abcdef" or self.peek() == "_":
                self.advance()
            text = self.source[self.start:self.current].replace("_", "")
            try:
                value = int(text, 16)
            except ValueError:
                self.error("E0003", "Nombre hexadécimal malformé", "Vérifiez les chiffres hexadécimaux.")
                return
            self.make_token("INTEGER", value)
            return

        if self.source[self.start] == "0" and self.peek() in ("b", "B"):
            self.advance()
            while self.peek() in ("0", "1", "_"):
                self.advance()
            text = self.source[self.start:self.current].replace("_", "")
            try:
                value = int(text, 2)
            except ValueError:
                self.error("E0003", "Nombre binaire malformé", "Vérifiez les chiffres binaires.")
                return
            self.make_token("INTEGER", value)
            return

        if self.source[self.start] == "0" and self.peek() in ("o", "O"):
            self.advance()
            while self.peek() in "01234567_":
                self.advance()
            text = self.source[self.start:self.current].replace("_", "")
            try:
                value = int(text, 8)
            except ValueError:
                self.error("E0003", "Nombre octal malformé", "Vérifiez les chiffres octaux.")
                return
            self.make_token("INTEGER", value)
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
        self.make_token("FLOAT" if is_float else "INTEGER", value)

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
class ForStmt(Node):
    init: Any = None
    condition: Any = None
    update: Any = None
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

@dataclass
class MatchCase(Node):
    pattern: Any = None
    body: Any = None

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
    START_STMTS = {"CONST", "IDENTIFIER", "IF", "WHILE", "FOR", "RETURN", "BREAK", "CONTINUE", "LBRACE", "FUNCTION"}
    SYNC_TOKENS = {"SEMICOLON", "RBRACE", "FUNCTION", "CONST", "IF", "WHILE", "FOR", "RETURN", "BREAK", "CONTINUE", "STRUCT", "IMPORT"}

    def __init__(self, tokens: List[Token], diagnostics: Optional[List[Diagnostic]] = None):
        self.tokens = tokens
        self.current = 0
        self.diagnostics: List[Diagnostic] = diagnostics if diagnostics is not None else []
        self.symbols: Dict[str, str] = {}
        self.symbol_errors: List[Diagnostic] = []

    def parse(self) -> Program:
        imports: list[ImportDecl] = []
        decls: list[Any] = []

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
            if not name:
                continue
            if name in self.symbols:
                t = self.peek()
                self.symbol_errors.append(
                    Diagnostic("E0100", f"Déclaration dupliquée: {name}", t.line, t.column, t.file, "Renommez l'identifiant ou supprimez la redéclaration.")
                )
            else:
                self.symbols[name] = decl.kind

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
        path_tok = self.consume("STRING_TEXT", "Chaîne d'import attendue")
        self.consume("STRING_END", "Guillemet fermant attendu après le chemin d'import")
        alias = None
        if self.match("AS"):
            alias = self.consume("IDENTIFIER", "Alias attendu après as").lexeme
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
        if self.match("FOR"):
            return self.for_stmt()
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

    def for_stmt(self):
        # Minimal "for" support:
        # for init; condition; update { body }
        init = None
        cond = None
        update = None
        if not self.check("SEMICOLON"):
            init = self.expression()
        self.consume("SEMICOLON", "Point-virgule attendu après l'initialisation du for")
        if not self.check("SEMICOLON"):
            cond = self.expression()
        self.consume("SEMICOLON", "Point-virgule attendu après la condition du for")
        if not self.check("LBRACE"):
            update = self.expression()
        body = self.block()
        return ForStmt(kind="ForStmt", init=init, condition=cond, update=update, body=body)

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

    # ---------- types ----------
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
            self.consume("ARROW", "`=>` attendu pour un type fonction")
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

    # ---------- expressions ----------
    def expression(self):
        return self.pipe_expr()

    def pipe_expr(self):
        expr = self.null_coal_expr()
        while self.match("PIPE_GT"):
            right = self.pipe_expr()
            expr = Binary(kind="Binary", left=expr, op="|>", right=right)
        return expr

    def null_coal_expr(self):
        expr = self.ternary_expr()
        if self.match("QMARKQMARK"):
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
        while self.match("OROR"):
            right = self.and_expr()
            expr = Binary(kind="Binary", left=expr, op="||", right=right)
        return expr

    def and_expr(self):
        expr = self.eq_expr()
        while self.match("ANDAND"):
            right = self.eq_expr()
            expr = Binary(kind="Binary", left=expr, op="&&", right=right)
        return expr

    def eq_expr(self):
        expr = self.rel_expr()
        while self.match("EQEQ") or self.match("BANGEQ"):
            op = self.previous().lexeme
            right = self.rel_expr()
            expr = Binary(kind="Binary", left=expr, op=op, right=right)
        return expr

    def rel_expr(self):
        expr = self.add_expr()
        while self.match("LT") or self.match("GT") or self.match("LTE") or self.match("GTE"):
            op = self.previous().lexeme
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
        if self.match("POWER"):
            right = self.power_expr()
            expr = Binary(kind="Binary", left=expr, op="**", right=right)
        return expr

    def unary_expr(self):
        if self.match("PLUS") or self.match("MINUS") or self.match("BANG") or self.match("PLUSPLUS") or self.match("MINUSMINUS"):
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
                    inner = self.expression()
                    self.consume("INTERP_END", "}` attendu pour fermer l'interpolation")
                    parts.append({"expr": inner})
                    if self.match("STRING_TEXT"):
                        parts.append(self.previous().lexeme)
                        continue
                    if self.check("STRING_END"):
                        break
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
# Semantic checks
# -----------------------------

class ScopeChecker:
    def __init__(self):
        self.errors: list[Diagnostic] = []
        self.scope_stack: list[set[str]] = [set()]

    def push(self):
        self.scope_stack.append(set())

    def pop(self):
        if len(self.scope_stack) > 1:
            self.scope_stack.pop()

    def define(self, name: str):
        self.scope_stack[-1].add(name)

    def is_defined(self, name: str) -> bool:
        return any(name in scope for scope in reversed(self.scope_stack))

    def visit(self, node: Any, file: str = "<stdin>"):
        if node is None:
            return
        method = getattr(self, f"visit_{type(node).__name__}", self.generic_visit)
        method(node, file)

    def generic_visit(self, node: Any, file: str):
        if isinstance(node, list):
            for item in node:
                self.visit(item, file)
            return
        if hasattr(node, "__dict__"):
            for value in node.__dict__.values():
                if isinstance(value, (list, tuple)):
                    for item in value:
                        self.visit(item, file)
                else:
                    self.visit(value, file)

    def visit_Program(self, node: Program, file: str):
        for imp in node.imports:
            if imp.alias:
                self.define(imp.alias)
        for d in node.declarations:
            if getattr(d, "name", None):
                self.define(d.name)
        for d in node.declarations:
            self.visit(d, file)

    def visit_FunctionDecl(self, node: FunctionDecl, file: str):
        self.push()
        for p in node.params:
            self.define(p.name)
        self.visit(node.body, file)
        self.pop()

    def visit_Block(self, node: Block, file: str):
        self.push()
        for s in node.statements:
            self.visit(s, file)
        self.pop()

    def visit_VarDecl(self, node: VarDecl, file: str):
        if self.is_defined(node.name):
            # if it's in current scope only, it's a duplicate; otherwise shadowing is allowed but can be warned
            if node.name in self.scope_stack[-1]:
                self.errors.append(Diagnostic("E0100", f"Déclaration dupliquée: {node.name}", 1, 1, file, "Renommez la variable."))
        self.define(node.name)
        self.visit(node.value, file)

    def visit_ConstDecl(self, node: ConstDecl, file: str):
        self.visit(node.value, file)

    def visit_Assignment(self, node: Assignment, file: str):
        self.visit(node.target, file)
        self.visit(node.value, file)

    def visit_IfStmt(self, node: IfStmt, file: str):
        self.visit(node.condition, file)
        self.visit(node.then_branch, file)
        self.visit(node.else_branch, file)

    def visit_WhileStmt(self, node: WhileStmt, file: str):
        self.visit(node.condition, file)
        self.visit(node.body, file)

    def visit_ForStmt(self, node: ForStmt, file: str):
        self.visit(node.init, file)
        self.visit(node.condition, file)
        self.visit(node.update, file)
        self.visit(node.body, file)

    def visit_ReturnStmt(self, node: ReturnStmt, file: str):
        self.visit(node.value, file)

    def visit_ExprStmt(self, node: ExprStmt, file: str):
        self.visit(node.expr, file)

    def visit_Binary(self, node: Binary, file: str):
        self.visit(node.left, file)
        self.visit(node.right, file)

    def visit_Unary(self, node: Unary, file: str):
        self.visit(node.right, file)

    def visit_Call(self, node: Call, file: str):
        self.visit(node.callee, file)
        for a in node.args:
            self.visit(a, file)

    def visit_Grouping(self, node: Grouping, file: str):
        self.visit(node.expr, file)

    def visit_Ternary(self, node: Ternary, file: str):
        self.visit(node.condition, file)
        self.visit(node.then_expr, file)
        self.visit(node.else_expr, file)

    def visit_Identifier(self, node: Identifier, file: str):
        if not self.is_defined(node.name):
            self.errors.append(Diagnostic("E0101", f"Identifiant non défini: {node.name}", 1, 1, file, "Déclarez-le avant usage."))

    def visit_Literal(self, node: Literal, file: str):
        # string interpolation containers may include dicts
        if isinstance(node.value, list):
            for part in node.value:
                if isinstance(part, dict) and "expr" in part:
                    self.visit(part["expr"], file)


# -----------------------------
# Formatting / serialization
# -----------------------------

def ast_to_json(node: Any) -> str:
    def convert(obj):
        if hasattr(obj, "to_dict"):
            d = obj.to_dict()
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


def token_table(tokens: List[Token], enable_color: bool = False) -> str:
    lines = []
    title = color("TOKENS", C.BOLD + C.BLUE, enable_color)
    lines.append(title)
    width = max(len(t.type) for t in tokens) if tokens else 5
    for t in tokens:
        typ = color(f"{t.type:<{width}}", C.MAGENTA, enable_color)
        lex = color(repr(t.lexeme), C.GREEN if t.type not in {"EOF"} else C.GRAY, enable_color)
        pos = color(f"{t.line}:{t.column}", C.CYAN, enable_color)
        lines.append(f"{pos} {typ} {lex}")
    return "\n".join(lines)


def summarize_tokens(tokens: List[Token]) -> str:
    c = Counter(t.type for t in tokens)
    items = ", ".join(f"{k}={v}" for k, v in c.most_common(12))
    return f"{len(tokens)} tokens | {items}"


def pretty_symbols(symbols: Dict[str, str], enable_color: bool = False) -> str:
    if not symbols:
        return color("(vide)", C.GRAY, enable_color)
    lines = [color("SYMBOLS", C.BOLD + C.BLUE, enable_color)]
    for name, kind in sorted(symbols.items()):
        lines.append(f"  {color(name, C.GREEN, enable_color)} : {color(kind, C.MAGENTA, enable_color)}")
    return "\n".join(lines)


def source_excerpt(source: str, line: int, context: int = 0) -> str:
    lines = source.splitlines()
    if 1 <= line <= len(lines):
        return lines[line - 1]
    return ""


def print_diagnostics(diags: List[Diagnostic], source: str, enable_color: bool = False):
    for d in diags:
        print(d.format(source_excerpt(source, d.line), enable_color))
        print()


def tree_repr(node: Any, indent: str = "", last: bool = True) -> str:
    if node is None:
        return indent + ("└── " if last else "├── ") + "None\n"
    label = type(node).__name__
    if isinstance(node, (str, int, float, bool)) or node is None:
        return indent + ("└── " if last else "├── ") + repr(node) + "\n"
    if isinstance(node, list):
        s = indent + ("└── " if last else "├── ") + "[\n"
        for i, item in enumerate(node):
            s += tree_repr(item, indent + ("    " if last else "│   "), i == len(node) - 1)
        s += indent + ("    " if last else "│   ") + "]\n"
        return s
    if hasattr(node, "__dict__"):
        s = indent + ("└── " if last else "├── ") + f"{label}\n"
        items = list(node.__dict__.items())
        for i, (k, v) in enumerate(items):
            branch = "    " if last else "│   "
            s += indent + branch + f"{'└── ' if i == len(items)-1 else '├── '}{k}: "
            if isinstance(v, (str, int, float, bool)) or v is None:
                s += repr(v) + "\n"
            else:
                s = s.rstrip("\n") + "\n" + tree_repr(v, indent + branch + ("    " if i == len(items)-1 else "│   "), True)
        return s
    return indent + ("└── " if last else "├── ") + repr(node) + "\n"


# -----------------------------
# Main pipeline
# -----------------------------

def run_source(
    source: str,
    file: str = "<stdin>",
    dump_tokens: bool = False,
    dump_ast: bool = False,
    dump_tree: bool = False,
    show_symbols: bool = False,
    show_stats: bool = False,
    json_only: bool = False,
    check_undefined: bool = False,
    force_color: Optional[bool] = None,
):
    use_color = supports_color(force_color)

    lexer = Lexer(source, file)
    tokens, lex_diags = lexer.scan_tokens()

    parser = Parser(tokens)
    ast = parser.parse()

    all_diags = []
    all_diags.extend(lex_diags)
    all_diags.extend(parser.diagnostics)
    all_diags.extend(parser.symbol_errors)

    if check_undefined:
        checker = ScopeChecker()
        checker.visit(ast, file)
        all_diags.extend(checker.errors)

    if json_only:
        print(ast_to_json(ast))
        return ast, all_diags, parser.symbols, tokens

    if dump_tokens:
        print(token_table(tokens, use_color))
        print()

    if dump_ast:
        title = color("AST", C.BOLD + C.BLUE, use_color)
        print(title)
        print(ast_to_json(ast))
        print()

    if dump_tree:
        title = color("AST TREE", C.BOLD + C.BLUE, use_color)
        print(title)
        print(tree_repr(ast))
        print()

    if show_symbols:
        print(pretty_symbols(parser.symbols, use_color))
        print()

    if show_stats:
        stats = [
            color("STATS", C.BOLD + C.BLUE, use_color),
            f"  tokens: {len(tokens)}",
            f"  declarations: {len(getattr(ast, 'declarations', []))}",
            f"  imports: {len(getattr(ast, 'imports', []))}",
            f"  diagnostics: {len(all_diags)}",
        ]
        print("\n".join(stats))
        print()

    if all_diags:
        title = color("DIAGNOSTICS", C.BOLD + C.RED, use_color)
        print(title)
        print_diagnostics(all_diags, source, use_color)

    return ast, all_diags, parser.symbols, tokens


def main():
    ap = argparse.ArgumentParser(
        prog="minilangpp.py",
        description="MiniLang++ Part A — lexer, parser, AST, diagnostics",
    )
    ap.add_argument("file", nargs="?", help="source file (.ml)")
    ap.add_argument("--dump-tokens", action="store_true", help="show token stream")
    ap.add_argument("--dump-ast", action="store_true", help="show AST as JSON")
    ap.add_argument("--dump-tree", action="store_true", help="show AST tree")
    ap.add_argument("--symbols", action="store_true", help="show symbol table")
    ap.add_argument("--stats", action="store_true", help="show compilation stats")
    ap.add_argument("--json", action="store_true", help="print only AST JSON")
    ap.add_argument("--check-undefined", action="store_true", help="run a simple undefined identifier pass")
    ap.add_argument("--color", action="store_true", help="force ANSI colors")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    args = ap.parse_args()

    force_color = None
    if args.color:
        force_color = True
    if args.no_color:
        force_color = False

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            source = f.read()
        run_source(
            source,
            args.file,
            dump_tokens=args.dump_tokens,
            dump_ast=args.dump_ast,
            dump_tree=args.dump_tree,
            show_symbols=args.symbols,
            show_stats=args.stats,
            json_only=args.json,
            check_undefined=args.check_undefined,
            force_color=force_color,
        )
    else:
        source = sys.stdin.read()
        run_source(
            source,
            "<stdin>",
            dump_tokens=args.dump_tokens,
            dump_ast=args.dump_ast,
            dump_tree=args.dump_tree,
            show_symbols=args.symbols,
            show_stats=args.stats,
            json_only=args.json,
            check_undefined=args.check_undefined,
            force_color=force_color,
        )


if __name__ == "__main__":
    main()
