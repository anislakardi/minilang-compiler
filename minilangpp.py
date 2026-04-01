
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MiniLang++ - TP Compilation (Partie A + B)
- Lexer with Unicode identifiers, nested block comments, positions
- Recursive-descent parser with precedence
- AST
- Symbol tables + semantic checks
- Hindley-Milner-style local inference (practical subset)
- Constant folding + dead-branch simplification
- Interpreter with colored diagnostics
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import Enum, auto
import sys
import re
from typing import Any, Dict, List, Optional, Tuple, Union, Iterable, Callable

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

class Color:
    RED = "\033[31m"
    YELLOW = "\033[33m"
    GREEN = "\033[32m"
    CYAN = "\033[36m"
    MAGENTA = "\033[35m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


@dataclass(frozen=True)
class Span:
    file: str
    line: int
    col: int
    end_line: int
    end_col: int

    def format(self) -> str:
        return f"{self.file}:{self.line}:{self.col}"


class MiniLangError(Exception):
    def __init__(self, code: str, message: str, span: Optional[Span] = None, hint: Optional[str] = None):
        self.code = code
        self.message = message
        self.span = span
        self.hint = hint
        super().__init__(self.__str__())

    def __str__(self) -> str:
        loc = f"\n  --> {self.span.format()}" if self.span else ""
        hint = f"\n  = aide: {self.hint}" if self.hint else ""
        return f"Erreur [{self.code}]: {self.message}{loc}{hint}"


def error(msg: str, span: Optional[Span] = None, code: str = "E0000", hint: Optional[str] = None) -> MiniLangError:
    return MiniLangError(code, msg, span, hint)


# ---------------------------------------------------------------------------
# Tokens / Lexer
# ---------------------------------------------------------------------------

class TokKind(Enum):
    EOF = auto()
    IDENT = auto()
    INT = auto()
    FLOAT = auto()
    STRING = auto()

    KW = auto()
    OP = auto()
    PUNCT = auto()


KEYWORDS = {
    "if", "else", "while", "for", "return", "break", "continue",
    "const", "function", "struct", "enum", "match", "import",
    "async", "await", "yield", "trait", "impl", "where", "true", "false",
    "null", "undefined", "any", "int", "float", "bool", "string", "void",
}

MULTI_OPS = [
    "==", "!=", "<=", ">=", "&&", "||", "++", "--", "**",
    "+=", "-=", "*=", "/=", "%=", "**=", "&=", "|=", "^=", "<<=", ">>=",
    "<<", ">>", "??", "|>", "=>", "::", "?.", "..", "...",
]
SINGLE_OPS = set("+-*/%<>=!~&|^?:.=,;(){}[]")

@dataclass
class Token:
    kind: TokKind
    value: str
    span: Span

    def is_kw(self, kw: str) -> bool:
        return self.kind == TokKind.KW and self.value == kw

    def is_op(self, op: str) -> bool:
        return self.kind == TokKind.OP and self.value == op

    def is_punct(self, p: str) -> bool:
        return self.kind == TokKind.PUNCT and self.value == p


class Lexer:
    def __init__(self, src: str, file: str = "<stdin>"):
        self.src = src
        self.file = file
        self.i = 0
        self.line = 1
        self.col = 1

    def peek(self, n: int = 0) -> str:
        j = self.i + n
        return self.src[j] if j < len(self.src) else "\0"

    def advance(self) -> str:
        ch = self.peek()
        if ch == "\0":
            return ch
        self.i += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def span_from(self, line: int, col: int) -> Span:
        return Span(self.file, line, col, self.line, self.col)

    def skip_ws_and_comments(self):
        while True:
            ch = self.peek()
            if ch in " \t\r\n":
                self.advance()
                continue
            if ch == "/" and self.peek(1) == "/":
                # line comment or doc comment
                while self.peek() not in ("\n", "\0"):
                    self.advance()
                continue
            if ch == "/" and self.peek(1) == "*":
                self.advance(); self.advance()
                depth = 1
                while depth > 0:
                    if self.peek() == "\0":
                        raise error("Commentaire de bloc non terminé", Span(self.file, self.line, self.col, self.line, self.col), "E0002")
                    if self.peek() == "/" and self.peek(1) == "*":
                        self.advance(); self.advance()
                        depth += 1
                    elif self.peek() == "*" and self.peek(1) == "/":
                        self.advance(); self.advance()
                        depth -= 1
                    else:
                        self.advance()
                continue
            break

    def ident_start(self, ch: str) -> bool:
        return ch == "_" or ch.isalpha() or ord(ch) > 127

    def ident_part(self, ch: str) -> bool:
        return ch == "_" or ch.isalnum() or ord(ch) > 127

    def next_token(self) -> Token:
        self.skip_ws_and_comments()
        start_line, start_col = self.line, self.col
        ch = self.peek()

        if ch == "\0":
            return Token(TokKind.EOF, "", Span(self.file, self.line, self.col, self.line, self.col))

        # strings
        if ch == '"':
            self.advance()
            pieces: List[str] = []
            while True:
                c = self.peek()
                if c == "\0" or c == "\n":
                    raise error("Chaîne non terminée", Span(self.file, start_line, start_col, self.line, self.col), "E0001",
                                "Ajoutez le guillemet fermant `\"`")
                if c == '"':
                    self.advance()
                    break
                if c == "\\":
                    self.advance()
                    esc = self.peek()
                    if esc == "n":
                        pieces.append("\n")
                    elif esc == "t":
                        pieces.append("\t")
                    elif esc == "r":
                        pieces.append("\r")
                    elif esc == '"':
                        pieces.append('"')
                    elif esc == "\\":
                        pieces.append("\\")
                    else:
                        pieces.append(esc)
                    self.advance()
                    continue
                pieces.append(self.advance())
            return Token(TokKind.STRING, "".join(pieces), self.span_from(start_line, start_col))

        # numbers
        if ch.isdigit():
            txt = []
            if ch == "0" and self.peek(1) in "xX":
                txt.append(self.advance()); txt.append(self.advance())
                while re.match(r"[0-9a-fA-F_]", self.peek()):
                    txt.append(self.advance())
                val = "".join(txt)
                return Token(TokKind.INT, val, self.span_from(start_line, start_col))
            if ch == "0" and self.peek(1) in "bB":
                txt.append(self.advance()); txt.append(self.advance())
                while self.peek() in "01_":
                    txt.append(self.advance())
                val = "".join(txt)
                return Token(TokKind.INT, val, self.span_from(start_line, start_col))
            if ch == "0" and self.peek(1) in "oO":
                txt.append(self.advance()); txt.append(self.advance())
                while self.peek() in "01234567_":
                    txt.append(self.advance())
                val = "".join(txt)
                return Token(TokKind.INT, val, self.span_from(start_line, start_col))

            seen_dot = False
            seen_exp = False
            while True:
                c = self.peek()
                if c.isdigit() or c == "_":
                    txt.append(self.advance())
                elif c == "." and not seen_dot and self.peek(1).isdigit():
                    seen_dot = True
                    txt.append(self.advance())
                elif c in "eE" and not seen_exp:
                    seen_exp = True
                    txt.append(self.advance())
                    if self.peek() in "+-":
                        txt.append(self.advance())
                else:
                    break
            val = "".join(txt)
            if seen_dot or seen_exp:
                return Token(TokKind.FLOAT, val, self.span_from(start_line, start_col))
            return Token(TokKind.INT, val, self.span_from(start_line, start_col))

        # identifiers / keywords
        if self.ident_start(ch):
            txt = [self.advance()]
            while self.ident_part(self.peek()):
                txt.append(self.advance())
            val = "".join(txt)
            if val in KEYWORDS:
                return Token(TokKind.KW, val, self.span_from(start_line, start_col))
            return Token(TokKind.IDENT, val, self.span_from(start_line, start_col))

        # operators / punctuation
        for op in sorted(MULTI_OPS, key=len, reverse=True):
            if self.src.startswith(op, self.i):
                for _ in op:
                    self.advance()
                kind = TokKind.OP if op not in {"(",")","{","}","[","]",",",";"} else TokKind.PUNCT
                return Token(kind, op, self.span_from(start_line, start_col))
        if ch in SINGLE_OPS:
            self.advance()
            kind = TokKind.OP if ch not in "(){}[];,," else TokKind.PUNCT
            if ch in "(){}[];,":

                kind = TokKind.PUNCT
            return Token(kind, ch, self.span_from(start_line, start_col))

        raise error(f"Caractère invalide: {ch!r}", Span(self.file, start_line, start_col, self.line, self.col), "E0003")

    def tokenize(self) -> List[Token]:
        tokens = []
        while True:
            tok = self.next_token()
            tokens.append(tok)
            if tok.kind == TokKind.EOF:
                break
        return tokens


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------

@dataclass
class Node:
    span: Span

@dataclass
class Program(Node):
    decls: List["Decl"]

class Decl(Node):
    pass

@dataclass
class Param(Node):
    name: str
    typ: "TypeNode"
    default: Optional["Expr"] = None

@dataclass
class FunctionDecl(Decl):
    name: str
    type_params: List[str]
    params: List[Param]
    return_type: Optional["TypeNode"]
    body: "Block"

@dataclass
class ConstDecl(Decl):
    name: str
    typ: Optional["TypeNode"]
    value: "Expr"
    is_const: bool = True

@dataclass
class StructDecl(Decl):
    name: str
    fields: List[Param]

class Stmt(Node):
    pass

@dataclass
class Block(Stmt):
    stmts: List[Stmt]

@dataclass
class VarDecl(Stmt):
    name: str
    typ: Optional["TypeNode"]
    value: Optional["Expr"]
    is_const: bool = False

@dataclass
class Assign(Stmt):
    target: "Expr"
    op: str
    value: "Expr"

@dataclass
class IfStmt(Stmt):
    cond: "Expr"
    then_branch: Block
    else_branch: Optional[Stmt]

@dataclass
class WhileStmt(Stmt):
    cond: "Expr"
    body: Block

@dataclass
class ReturnStmt(Stmt):
    value: Optional["Expr"]

@dataclass
class BreakStmt(Stmt):
    pass

@dataclass
class ContinueStmt(Stmt):
    pass

@dataclass
class ExprStmt(Stmt):
    expr: "Expr"

class Expr(Node):
    pass

@dataclass
class Literal(Expr):
    value: Any
    lit_kind: str  # int, float, bool, string, null, undefined

@dataclass
class Var(Expr):
    name: str

@dataclass
class Unary(Expr):
    op: str
    expr: Expr

@dataclass
class Binary(Expr):
    left: Expr
    op: str
    right: Expr

@dataclass
class Ternary(Expr):
    cond: Expr
    then_expr: Expr
    else_expr: Expr

@dataclass
class Call(Expr):
    callee: Expr
    args: List[Expr]

@dataclass
class Index(Expr):
    target: Expr
    index: Expr

@dataclass
class Member(Expr):
    target: Expr
    name: str

@dataclass
class Lambda(Expr):
    params: List[Tuple[str, Optional["TypeNode"]]]
    body: Expr

@dataclass
class ArrayLit(Expr):
    items: List[Expr]

@dataclass
class TypeNode(Node):
    pass

@dataclass
class TypeName(TypeNode):
    name: str
    args: List[TypeNode] = dataclasses.field(default_factory=list)
    optional: bool = False

@dataclass
class FunctionTypeNode(TypeNode):
    params: List[TypeNode]
    ret: TypeNode

@dataclass
class ArrayTypeNode(TypeNode):
    elem: TypeNode
    size: Optional[Expr] = None

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class Parser:
    def __init__(self, tokens: List[Token], file: str = "<stdin>"):
        self.tokens = tokens
        self.i = 0
        self.file = file
        self.errors: List[MiniLangError] = []

    def cur(self) -> Token:
        return self.tokens[self.i]

    def peek(self, n: int = 1) -> Token:
        return self.tokens[min(self.i + n, len(self.tokens) - 1)]

    def match(self, *vals: str) -> Optional[Token]:
        tok = self.cur()
        if tok.value in vals:
            self.i += 1
            return tok
        return None

    def match_kind(self, kind: TokKind, value: Optional[str] = None) -> Optional[Token]:
        tok = self.cur()
        if tok.kind == kind and (value is None or tok.value == value):
            self.i += 1
            return tok
        return None

    def expect(self, kind: TokKind, value: Optional[str] = None, msg: str = "Jeton inattendu") -> Token:
        tok = self.cur()
        if tok.kind == kind and (value is None or tok.value == value):
            self.i += 1
            return tok
        raise error(msg, tok.span, "E0100")

    def expect_op(self, op: str) -> Token:
        tok = self.cur()
        if tok.kind in (TokKind.OP, TokKind.PUNCT) and tok.value == op:
            self.i += 1
            return tok
        raise error(f"Opérateur '{op}' attendu", tok.span, "E0101")

    def synchronize(self):
        while self.cur().kind != TokKind.EOF:
            if self.cur().value == ";" or self.cur().value == "}":
                self.i += 1
                return
            if self.cur().kind == TokKind.KW and self.cur().value in {"function", "const", "struct", "if", "while", "return"}:
                return
            self.i += 1

    def parse(self) -> Program:
        decls: List[Decl] = []
        while self.cur().kind != TokKind.EOF:
            try:
                decls.append(self.parse_decl())
            except MiniLangError as e:
                self.errors.append(e)
                self.synchronize()
        start = decls[0].span if decls else self.cur().span
        return Program(start, decls)

    def parse_decl(self) -> Decl:
        tok = self.cur()
        if tok.is_kw("function"):
            return self.parse_function_decl()
        if tok.is_kw("const"):
            return self.parse_const_decl(top_level=True)
        if tok.is_kw("struct"):
            return self.parse_struct_decl()
        raise error("Déclaration attendue", tok.span, "E0102")

    def parse_ident(self) -> Token:
        tok = self.cur()
        if tok.kind == TokKind.IDENT:
            self.i += 1
            return tok
        raise error("Identifiant attendu", tok.span, "E0103")

    def parse_function_decl(self) -> FunctionDecl:
        kw = self.expect(TokKind.KW, "function")
        name = self.parse_ident()
        type_params: List[str] = []
        if self.match_op("<"):
            while True:
                tp = self.parse_ident()
                type_params.append(tp.value)
                if self.match_op(">"):
                    break
                self.expect_op(",")
        self.expect_op("(")
        params = []
        if not self.match_op(")"):
            while True:
                params.append(self.parse_param())
                if self.match_op(")"):
                    break
                self.expect_op(",")
        return_type = None
        if self.match_op(":"):
            return_type = self.parse_type()
        body = self.parse_block()
        return FunctionDecl(kw.span, name.value, type_params, params, return_type, body)

    def parse_param(self) -> Param:
        name = self.parse_ident()
        self.expect_op(":")
        typ = self.parse_type()
        default = None
        if self.match_op("="):
            default = self.parse_expr()
        return Param(name.span, name.value, typ, default)

    def parse_const_decl(self, top_level: bool = False) -> ConstDecl:
        kw = self.expect(TokKind.KW, "const")
        name = self.parse_ident()
        typ = None
        if self.match_op(":"):
            typ = self.parse_type()
        self.expect_op("=")
        value = self.parse_expr()
        self.expect_op(";")
        return ConstDecl(kw.span, name.value, typ, value, True)

    def parse_struct_decl(self) -> StructDecl:
        kw = self.expect(TokKind.KW, "struct")
        name = self.parse_ident()
        self.expect_op("{")
        fields: List[Param] = []
        while not self.match_op("}"):
            field_name = self.parse_ident()
            self.expect_op(":")
            field_type = self.parse_type()
            self.expect_op(";")
            fields.append(Param(field_name.span, field_name.value, field_type))
        return StructDecl(kw.span, name.value, fields)

    def parse_block(self) -> Block:
        lbrace = self.expect_op("{")
        stmts: List[Stmt] = []
        while not self.match_op("}"):
            if self.cur().kind == TokKind.EOF:
                raise error("Bloc non terminé", lbrace.span, "E0104", "Ajoutez l'accolade fermante `}`")
            try:
                stmts.append(self.parse_stmt())
            except MiniLangError as e:
                self.errors.append(e)
                self.synchronize()
        return Block(lbrace.span, stmts)

    def parse_stmt(self) -> Stmt:
        tok = self.cur()
        if tok.is_kw("const"):
            return self.parse_local_decl(True)
        if tok.kind == TokKind.IDENT and self.peek().value == ":":
            return self.parse_local_decl(False)
        if tok.is_kw("if"):
            return self.parse_if()
        if tok.is_kw("while"):
            return self.parse_while()
        if tok.is_kw("return"):
            return self.parse_return()
        if tok.is_kw("break"):
            self.i += 1
            self.expect_op(";")
            return BreakStmt(tok.span)
        if tok.is_kw("continue"):
            self.i += 1
            self.expect_op(";")
            return ContinueStmt(tok.span)
        if tok.value == "{":
            return self.parse_block()
        # assignment or expression stmt
        expr = self.parse_expr()
        if self.match_op("=") or self.match_op("+=") or self.match_op("-=") or self.match_op("*=") or self.match_op("/="):
            op_tok = self.tokens[self.i - 1]
            value = self.parse_expr()
            self.expect_op(";")
            return Assign(expr.span, expr, op_tok.value, value)
        self.expect_op(";")
        return ExprStmt(expr.span, expr)

    def parse_local_decl(self, is_const: bool) -> VarDecl:
        start = self.cur()
        if is_const:
            start = self.expect(TokKind.KW, "const")
        if self.cur().kind != TokKind.IDENT:
            raise error("Identifiant attendu dans la déclaration locale", self.cur().span, "E0105")
        name = self.parse_ident()
        typ = None
        if self.match_op(":"):
            typ = self.parse_type()
        value = None
        if self.match_op("="):
            value = self.parse_expr()
        self.expect_op(";")
        return VarDecl(start.span, name.value, typ, value, is_const)

    def parse_if(self) -> IfStmt:
        kw = self.expect(TokKind.KW, "if")
        cond = self.parse_expr()
        then_branch = self.parse_block()
        else_branch = None
        if self.cur().is_kw("else"):
            self.i += 1
            if self.cur().is_kw("if"):
                else_branch = self.parse_if()
            else:
                else_branch = self.parse_block()
        return IfStmt(kw.span, cond, then_branch, else_branch)

    def parse_while(self) -> WhileStmt:
        kw = self.expect(TokKind.KW, "while")
        cond = self.parse_expr()
        body = self.parse_block()
        return WhileStmt(kw.span, cond, body)

    def parse_return(self) -> ReturnStmt:
        kw = self.expect(TokKind.KW, "return")
        if self.cur().value == ";":
            self.i += 1
            return ReturnStmt(kw.span, None)
        value = self.parse_expr()
        self.expect_op(";")
        return ReturnStmt(kw.span, value)

    # ---- types ----
    def parse_type(self) -> TypeNode:
        t = self.parse_primary_type()
        if self.match_op("?"):
            if isinstance(t, TypeName):
                t.optional = True
                return t
            return TypeName(t.span, "any", [], True)
        return t

    def parse_primary_type(self) -> TypeNode:
        tok = self.cur()
        if tok.value == "(":
            self.i += 1
            params = []
            if not self.match_op(")"):
                while True:
                    params.append(self.parse_type())
                    if self.match_op(")"):
                        break
                    self.expect_op(",")
            if self.match_op("=>"):
                ret = self.parse_type()
                return FunctionTypeNode(tok.span, params, ret)
            if len(params) != 1:
                raise error("Type tuple non supporté ici", tok.span, "E0110")
            return params[0]
        if tok.value == "[":
            self.i += 1
            elem = self.parse_type()
            self.expect_op("]")
            return ArrayTypeNode(tok.span, elem, None)
        if tok.kind in {TokKind.IDENT, TokKind.KW}:
            self.i += 1
            name = tok.value
            args = []
            if self.match_op("<"):
                while True:
                    args.append(self.parse_type())
                    if self.match_op(">"):
                        break
                    self.expect_op(",")
            return TypeName(tok.span, name, args, False)
        raise error("Type attendu", tok.span, "E0111")

    # ---- expressions ----
    def parse_expr(self) -> Expr:
        return self.parse_pipe()

    def parse_pipe(self) -> Expr:
        expr = self.parse_null_coal()
        while self.match_op("|>"):
            rhs = self.parse_pipe()
            expr = Binary(expr.span, expr, "|>", rhs)
        return expr

    def parse_null_coal(self) -> Expr:
        expr = self.parse_ternary()
        if self.match_op("??"):
            rhs = self.parse_null_coal()
            expr = Binary(expr.span, expr, "??", rhs)
        return expr

    def parse_ternary(self) -> Expr:
        expr = self.parse_or()
        if self.match_op("?"):
            then_e = self.parse_expr()
            self.expect_op(":")
            else_e = self.parse_expr()
            return Ternary(expr.span, expr, then_e, else_e)
        return expr

    def parse_or(self) -> Expr:
        expr = self.parse_and()
        while self.match_op("||"):
            op = self.tokens[self.i - 1]
            rhs = self.parse_and()
            expr = Binary(op.span, expr, "||", rhs)
        return expr

    def parse_and(self) -> Expr:
        expr = self.parse_eq()
        while self.match_op("&&"):
            op = self.tokens[self.i - 1]
            rhs = self.parse_eq()
            expr = Binary(op.span, expr, "&&", rhs)
        return expr

    def parse_eq(self) -> Expr:
        expr = self.parse_rel()
        while self.cur().value in {"==", "!="}:
            op = self.cur(); self.i += 1
            rhs = self.parse_rel()
            expr = Binary(op.span, expr, op.value, rhs)
        return expr

    def parse_rel(self) -> Expr:
        expr = self.parse_add()
        while self.cur().value in {"<", ">", "<=", ">="}:
            op = self.cur(); self.i += 1
            rhs = self.parse_add()
            expr = Binary(op.span, expr, op.value, rhs)
        return expr

    def parse_add(self) -> Expr:
        expr = self.parse_mul()
        while self.cur().value in {"+", "-"}:
            op = self.cur(); self.i += 1
            rhs = self.parse_mul()
            expr = Binary(op.span, expr, op.value, rhs)
        return expr

    def parse_mul(self) -> Expr:
        expr = self.parse_pow()
        while self.cur().value in {"*", "/", "%"}:
            op = self.cur(); self.i += 1
            rhs = self.parse_pow()
            expr = Binary(op.span, expr, op.value, rhs)
        return expr

    def parse_pow(self) -> Expr:
        expr = self.parse_unary()
        if self.match_op("**"):
            op = self.tokens[self.i - 1]
            rhs = self.parse_pow()
            expr = Binary(op.span, expr, "**", rhs)
        return expr

    def parse_unary(self) -> Expr:
        if self.cur().value in {"+", "-", "!", "++", "--"}:
            op = self.cur(); self.i += 1
            rhs = self.parse_unary()
            return Unary(op.span, op.value, rhs)
        return self.parse_postfix()

    def parse_postfix(self) -> Expr:
        expr = self.parse_primary()
        while True:
            if self.match_op("("):
                args = []
                if not self.match_op(")"):
                    while True:
                        args.append(self.parse_expr())
                        if self.match_op(")"):
                            break
                        self.expect_op(",")
                expr = Call(expr.span, expr, args)
            elif self.match_op("["):
                idx = self.parse_expr()
                self.expect_op("]")
                expr = Index(expr.span, expr, idx)
            elif self.match_op("."):
                name = self.parse_ident()
                expr = Member(expr.span, expr, name.value)
            else:
                break
        return expr

    def parse_primary(self) -> Expr:
        tok = self.cur()
        if tok.kind == TokKind.INT:
            self.i += 1
            val = int(tok.value.replace("_", ""), 0)
            return Literal(tok.span, val, "int")
        if tok.kind == TokKind.FLOAT:
            self.i += 1
            val = float(tok.value.replace("_", ""))
            return Literal(tok.span, val, "float")
        if tok.kind == TokKind.STRING:
            self.i += 1
            return Literal(tok.span, tok.value, "string")
        if tok.is_kw("true") or tok.is_kw("false"):
            self.i += 1
            return Literal(tok.span, tok.value == "true", "bool")
        if tok.is_kw("null"):
            self.i += 1
            return Literal(tok.span, None, "null")
        if tok.is_kw("undefined"):
            self.i += 1
            return Literal(tok.span, None, "undefined")
        if tok.kind == TokKind.IDENT:
            # lambda lookahead: x => expr or (x: T, y: U) => expr
            if self.peek().value == "=>":
                name = self.parse_ident()
                self.expect_op("=>")
                body = self.parse_expr()
                return Lambda(name.span, [(name.value, None)], body)
            self.i += 1
            return Var(tok.span, tok.value)
        if tok.value == "(":
            # lambda with params or grouped expr
            start = tok.span
            self.i += 1
            if self.match_op(")"):
                if self.match_op("=>"):
                    body = self.parse_expr()
                    return Lambda(start, [], body)
                raise error("Expression vide", start, "E0112")
            # try lambda form: (a: int, b: int) => expr
            save = self.i
            params: List[Tuple[str, Optional[TypeNode]]] = []
            ok_lambda = True
            try:
                while True:
                    if self.cur().kind != TokKind.IDENT:
                        ok_lambda = False
                        break
                    name = self.parse_ident().value
                    typ = None
                    if self.match_op(":"):
                        typ = self.parse_type()
                    params.append((name, typ))
                    if self.match_op(")"):
                        break
                    self.expect_op(",")
                if ok_lambda and self.match_op("=>"):
                    body = self.parse_expr()
                    return Lambda(start, params, body)
            except MiniLangError:
                ok_lambda = False
            # revert grouped expr
            self.i = save
            expr = self.parse_expr()
            self.expect_op(")")
            return expr
        if tok.value == "[":
            start = tok.span
            self.i += 1
            items = []
            if not self.match_op("]"):
                while True:
                    items.append(self.parse_expr())
                    if self.match_op("]"):
                        break
                    self.expect_op(",")
            return ArrayLit(start, items)
        raise error("Expression attendue", tok.span, "E0113")

    def match_op(self, op: str) -> bool:
        tok = self.cur()
        if tok.value == op:
            self.i += 1
            return True
        return False


# ---------------------------------------------------------------------------
# Types and unification
# ---------------------------------------------------------------------------

class Type:
    pass

@dataclass
class TPrim(Type):
    name: str  # int float bool string void any null undefined

@dataclass
class TArray(Type):
    elem: Type

@dataclass
class TFunc(Type):
    params: List[Type]
    ret: Type

@dataclass
class TStruct(Type):
    name: str
    fields: Dict[str, Type]

@dataclass
class TOpt(Type):
    inner: Type

@dataclass
class TVar(Type):
    id: int
    instance: Optional[Type] = None

    def __repr__(self):
        return f"t{self.id}"

def prune(t: Type) -> Type:
    if isinstance(t, TVar) and t.instance is not None:
        t.instance = prune(t.instance)
        return t.instance
    return t

def occurs_in(v: TVar, t: Type) -> bool:
    t = prune(t)
    if t is v:
        return True
    if isinstance(t, TArray):
        return occurs_in(v, t.elem)
    if isinstance(t, TFunc):
        return any(occurs_in(v, p) for p in t.params) or occurs_in(v, t.ret)
    if isinstance(t, TOpt):
        return occurs_in(v, t.inner)
    if isinstance(t, TStruct):
        return any(occurs_in(v, x) for x in t.fields.values())
    return False

class Infer:
    def __init__(self):
        self.counter = 0
        self.env: List[Dict[str, Type]] = []
        self.structs: Dict[str, Dict[str, Type]] = {}
        self.funcs: Dict[str, Type] = {}
        self.errors: List[MiniLangError] = []
        self.current_return: Optional[Type] = None

    def fresh(self) -> TVar:
        self.counter += 1
        return TVar(self.counter)

    def push(self):
        self.env.append({})

    def pop(self):
        self.env.pop()

    def define(self, name: str, typ: Type, span: Span):
        if not self.env:
            self.env.append({})
        if name in self.env[-1]:
            raise error(f"Déclaration dupliquée: {name}", span, "E0201")
        self.env[-1][name] = typ

    def lookup(self, name: str, span: Span) -> Type:
        for scope in reversed(self.env):
            if name in scope:
                return scope[name]
        if name in self.funcs:
            return self.funcs[name]
        raise error(f"Identifiant non défini: {name}", span, "E0202")

    def unify(self, a: Type, b: Type, span: Optional[Span] = None):
        a = prune(a)
        b = prune(b)
        if isinstance(a, TVar):
            if a is b:
                return
            if occurs_in(a, b):
                raise error("Type récursif infini", span, "E0203")
            a.instance = b
            return
        if isinstance(b, TVar):
            return self.unify(b, a, span)
        if isinstance(a, TPrim) and isinstance(b, TPrim):
            if a.name == "any" or b.name == "any":
                return
            if a.name != b.name:
                raise error(f"Incompatibilité de types: {a.name} vs {b.name}", span, "E0204")
            return
        if isinstance(a, TArray) and isinstance(b, TArray):
            return self.unify(a.elem, b.elem, span)
        if isinstance(a, TOpt) and isinstance(b, TOpt):
            return self.unify(a.inner, b.inner, span)
        if isinstance(a, TFunc) and isinstance(b, TFunc):
            if len(a.params) != len(b.params):
                raise error("Arity de fonction incompatible", span, "E0205")
            for x, y in zip(a.params, b.params):
                self.unify(x, y, span)
            self.unify(a.ret, b.ret, span)
            return
        if isinstance(a, TStruct) and isinstance(b, TStruct):
            # structural compatibility
            for k, ta in a.fields.items():
                if k not in b.fields:
                    raise error(f"Champ manquant: {k}", span, "E0206")
                self.unify(ta, b.fields[k], span)
            for k, tb in b.fields.items():
                if k not in a.fields:
                    raise error(f"Champ manquant: {k}", span, "E0206")
                self.unify(a.fields[k], tb, span)
            return
        if isinstance(a, TPrim) and a.name == "null" and isinstance(b, TOpt):
            return
        if isinstance(b, TPrim) and b.name == "null" and isinstance(a, TOpt):
            return
        raise error(f"Types incompatibles: {show_type(a)} et {show_type(b)}", span, "E0204")

    def from_type_node(self, n: TypeNode) -> Type:
        if isinstance(n, TypeName):
            name = n.name
            if n.optional:
                return TOpt(self.from_type_node(TypeName(n.span, n.name, n.args, False)))
            if name == "any":
                return TPrim("any")
            if name in {"int", "float", "bool", "string", "void", "null", "undefined"}:
                return TPrim(name)
            if name in self.structs:
                return TStruct(name, self.structs[name])
            # generic param / unknown type => fresh var
            return self.fresh()
        if isinstance(n, ArrayTypeNode):
            return TArray(self.from_type_node(n.elem))
        if isinstance(n, FunctionTypeNode):
            return TFunc([self.from_type_node(p) for p in n.params], self.from_type_node(n.ret))
        raise error("Type invalide", n.span, "E0207")

    def infer_expr(self, e: Expr) -> Type:
        if isinstance(e, Literal):
            if e.lit_kind == "int":
                return TPrim("int")
            if e.lit_kind == "float":
                return TPrim("float")
            if e.lit_kind == "bool":
                return TPrim("bool")
            if e.lit_kind == "string":
                return TPrim("string")
            if e.lit_kind == "null":
                return TOpt(self.fresh())
            if e.lit_kind == "undefined":
                return TPrim("undefined")
        if isinstance(e, Var):
            return self.lookup(e.name, e.span)
        if isinstance(e, ArrayLit):
            tv = self.fresh()
            for item in e.items:
                self.unify(tv, self.infer_expr(item), item.span)
            return TArray(tv)
        if isinstance(e, Unary):
            t = self.infer_expr(e.expr)
            if e.op in {"+", "-"}:
                self.unify(t, TPrim("int"), e.span) if False else None
                # accept int or float
                if isinstance(prune(t), TPrim) and prune(t).name in {"int", "float"}:
                    return prune(t)
                # force numeric
                tv = TPrim("float") if e.op == "-" and self.is_floatish(t) else TPrim("int")
                self.unify(t, tv, e.span)
                return tv
            if e.op == "!":
                self.unify(t, TPrim("bool"), e.span)
                return TPrim("bool")
            if e.op in {"++", "--"}:
                self.unify(t, TPrim("int"), e.span)
                return TPrim("int")
        if isinstance(e, Binary):
            if e.op == "|>":
                lhs = self.infer_expr(e.left)
                rhs = self.infer_expr(e.right)
                # rhs can be function taking lhs
                if isinstance(prune(rhs), TFunc) and len(prune(rhs).params) >= 1:
                    self.unify(prune(rhs).params[0], lhs, e.span)
                    return prune(rhs).ret
                return rhs
            if e.op == "??":
                l = self.infer_expr(e.left)
                r = self.infer_expr(e.right)
                if isinstance(prune(l), TOpt):
                    self.unify(prune(l).inner, r, e.span)
                    return r
                return l
            if e.op in {"+", "-", "*", "/", "%", "**"}:
                lt = self.infer_expr(e.left)
                rt = self.infer_expr(e.right)
                if e.op == "+" and (isinstance(prune(lt), TPrim) and prune(lt).name == "string" or isinstance(prune(rt), TPrim) and prune(rt).name == "string"):
                    self.unify(lt, TPrim("string"), e.span) if isinstance(prune(lt), TPrim) and prune(lt).name == "string" else None
                    self.unify(rt, TPrim("string"), e.span) if isinstance(prune(rt), TPrim) and prune(rt).name == "string" else None
                    return TPrim("string")
                self.unify(lt, rt, e.span)
                if e.op == "/":
                    return TPrim("float") if self.is_floatish(lt) or self.is_floatish(rt) else TPrim("int")
                if e.op == "**":
                    return TPrim("float") if self.is_floatish(lt) or self.is_floatish(rt) else TPrim("int")
                return prune(lt)
            if e.op in {"<", ">", "<=", ">=", "==", "!=", "&&", "||"}:
                lt = self.infer_expr(e.left)
                rt = self.infer_expr(e.right)
                if e.op in {"&&", "||"}:
                    self.unify(lt, TPrim("bool"), e.span)
                    self.unify(rt, TPrim("bool"), e.span)
                else:
                    self.unify(lt, rt, e.span)
                return TPrim("bool")
        if isinstance(e, Ternary):
            ct = self.infer_expr(e.cond)
            self.unify(ct, TPrim("bool"), e.span)
            tt = self.infer_expr(e.then_expr)
            et = self.infer_expr(e.else_expr)
            self.unify(tt, et, e.span)
            return tt
        if isinstance(e, Call):
            callee = self.infer_expr(e.callee)
            arg_types = [self.infer_expr(a) for a in e.args]
            if isinstance(prune(callee), TFunc):
                f = prune(callee)
                if len(f.params) != len(arg_types):
                    raise error("Nombre d'arguments incorrect", e.span, "E0208")
                for p, a in zip(f.params, arg_types):
                    self.unify(p, a, e.span)
                return f.ret
            # implicit call of lambda typed as variable
            ret = self.fresh()
            self.unify(callee, TFunc(arg_types, ret), e.span)
            return ret
        if isinstance(e, Index):
            tgt = self.infer_expr(e.target)
            idx = self.infer_expr(e.index)
            self.unify(idx, TPrim("int"), e.span)
            tv = self.fresh()
            self.unify(tgt, TArray(tv), e.span)
            return tv
        if isinstance(e, Member):
            tgt = self.infer_expr(e.target)
            tgt = prune(tgt)
            if isinstance(tgt, TStruct):
                if e.name not in tgt.fields:
                    raise error(f"Champ inconnu: {e.name}", e.span, "E0209")
                return tgt.fields[e.name]
            raise error("Accès membre invalide", e.span, "E0209")
        if isinstance(e, Lambda):
            self.push()
            params_t = []
            for n, tn in e.params:
                t = self.from_type_node(tn) if tn else self.fresh()
                params_t.append(t)
                self.define(n, t, e.span)
            body_t = self.infer_expr(e.body)
            self.pop()
            return TFunc(params_t, body_t)
        raise error(f"Expression non supportée: {type(e).__name__}", e.span, "E0210")

    def is_floatish(self, t: Type) -> bool:
        t = prune(t)
        return isinstance(t, TPrim) and t.name == "float"

    def infer_stmt(self, s: Stmt):
        if isinstance(s, Block):
            self.push()
            for st in s.stmts:
                self.infer_stmt(st)
            self.pop()
        elif isinstance(s, VarDecl):
            if s.value is not None:
                t = self.infer_expr(s.value)
            else:
                t = self.from_type_node(s.typ) if s.typ else self.fresh()
            if s.typ is not None:
                self.unify(t, self.from_type_node(s.typ), s.span)
            self.define(s.name, t, s.span)
        elif isinstance(s, Assign):
            if isinstance(s.target, Var):
                target_t = self.lookup(s.target.name, s.span)
                val_t = self.infer_expr(s.value)
                self.unify(target_t, val_t, s.span)
            else:
                # keep minimal but useful
                target_t = self.infer_expr(s.target)
                val_t = self.infer_expr(s.value)
                self.unify(target_t, val_t, s.span)
        elif isinstance(s, IfStmt):
            ct = self.infer_expr(s.cond)
            self.unify(ct, TPrim("bool"), s.span)
            self.infer_stmt(s.then_branch)
            if s.else_branch:
                self.infer_stmt(s.else_branch)
        elif isinstance(s, WhileStmt):
            ct = self.infer_expr(s.cond)
            self.unify(ct, TPrim("bool"), s.span)
            self.infer_stmt(s.body)
        elif isinstance(s, ReturnStmt):
            if self.current_return is None:
                return
            if s.value is None:
                self.unify(self.current_return, TPrim("void"), s.span)
            else:
                self.unify(self.current_return, self.infer_expr(s.value), s.span)
        elif isinstance(s, ExprStmt):
            self.infer_expr(s.expr)
        elif isinstance(s, BreakStmt) or isinstance(s, ContinueStmt):
            pass
        else:
            raise error(f"Instruction non supportée: {type(s).__name__}", s.span, "E0211")

    def infer_decl(self, d: Decl):
        if isinstance(d, ConstDecl):
            t = self.infer_expr(d.value)
            if d.typ is not None:
                self.unify(t, self.from_type_node(d.typ), d.span)
            self.define(d.name, t, d.span)
        elif isinstance(d, StructDecl):
            fields = {}
            for f in d.fields:
                fields[f.name] = self.from_type_node(f.typ)
            self.structs[d.name] = fields
            self.define(d.name, TStruct(d.name, fields), d.span)
        elif isinstance(d, FunctionDecl):
            param_types = [self.from_type_node(p.typ) for p in d.params]
            ret_t = self.from_type_node(d.return_type) if d.return_type else self.fresh()
            ftype = TFunc(param_types, ret_t)
            self.funcs[d.name] = ftype
            self.define(d.name, ftype, d.span)
        else:
            raise error("Déclaration inconnue", d.span, "E0212")

    def analyze(self, prog: Program):
        self.push()
        # first pass: collect top-level decls
        for d in prog.decls:
            self.infer_decl(d)
        # second pass: bodies
        for d in prog.decls:
            if isinstance(d, FunctionDecl):
                self.push()
                self.current_return = self.funcs[d.name].ret
                for p, pt in zip(d.params, self.funcs[d.name].params):
                    self.define(p.name, pt, p.span)
                    if p.default is not None:
                        self.unify(pt, self.infer_expr(p.default), p.span)
                self.infer_stmt(d.body)
                self.current_return = None
                self.pop()
        self.pop()


def show_type(t: Type) -> str:
    t = prune(t)
    if isinstance(t, TPrim):
        return t.name
    if isinstance(t, TArray):
        return f"[{show_type(t.elem)}]"
    if isinstance(t, TOpt):
        return f"{show_type(t.inner)}?"
    if isinstance(t, TFunc):
        return f"({', '.join(show_type(p) for p in t.params)}) => {show_type(t.ret)}"
    if isinstance(t, TStruct):
        return t.name
    if isinstance(t, TVar):
        return repr(t)
    return "<?>"

# ---------------------------------------------------------------------------
# Optimizer: constant folding & simplifications
# ---------------------------------------------------------------------------

class Optimizer:
    def fold_expr(self, e: Expr) -> Expr:
        if isinstance(e, Unary):
            e = dataclasses.replace(e, expr=self.fold_expr(e.expr))
            if isinstance(e.expr, Literal):
                v = e.expr.value
                if e.op == "-" and isinstance(v, (int, float)):
                    return Literal(e.span, -v, e.expr.lit_kind)
                if e.op == "+" and isinstance(v, (int, float)):
                    return e.expr
                if e.op == "!" and isinstance(v, bool):
                    return Literal(e.span, not v, "bool")
        elif isinstance(e, Binary):
            left = self.fold_expr(e.left)
            right = self.fold_expr(e.right)
            e = dataclasses.replace(e, left=left, right=right)
            if isinstance(left, Literal) and isinstance(right, Literal):
                try:
                    return self.eval_binary(left, e.op, right, e.span)
                except Exception:
                    pass
            # algebraic simplifications
            if e.op == "+":
                if is_lit_int(left, 0): return right
                if is_lit_int(right, 0): return left
            if e.op == "*":
                if is_lit_int(left, 1): return right
                if is_lit_int(right, 1): return left
                if is_lit_int(left, 0) or is_lit_int(right, 0): return Literal(e.span, 0, "int")
            if e.op == "&&":
                if is_lit_bool(left, False): return left
                if is_lit_bool(right, False): return right
                if is_lit_bool(left, True): return right
                if is_lit_bool(right, True): return left
            if e.op == "||":
                if is_lit_bool(left, True): return left
                if is_lit_bool(right, True): return right
                if is_lit_bool(left, False): return right
                if is_lit_bool(right, False): return left
            if e.op == "??":
                if isinstance(left, Literal) and left.value is not None:
                    return left
        elif isinstance(e, Ternary):
            cond = self.fold_expr(e.cond)
            then_e = self.fold_expr(e.then_expr)
            else_e = self.fold_expr(e.else_expr)
            if is_lit_bool(cond, True):
                return then_e
            if is_lit_bool(cond, False):
                return else_e
            e = dataclasses.replace(e, cond=cond, then_expr=then_e, else_expr=else_e)
        elif isinstance(e, Call):
            return dataclasses.replace(e, callee=self.fold_expr(e.callee), args=[self.fold_expr(a) for a in e.args])
        elif isinstance(e, Index):
            return dataclasses.replace(e, target=self.fold_expr(e.target), index=self.fold_expr(e.index))
        elif isinstance(e, Member):
            return dataclasses.replace(e, target=self.fold_expr(e.target))
        elif isinstance(e, Lambda):
            return dataclasses.replace(e, body=self.fold_expr(e.body))
        elif isinstance(e, ArrayLit):
            return dataclasses.replace(e, items=[self.fold_expr(i) for i in e.items])
        return e

    def eval_binary(self, left: Literal, op: str, right: Literal, span: Span) -> Literal:
        a, b = left.value, right.value
        if op == "+":
            return Literal(span, a + b, infer_lit_kind(a + b))
        if op == "-":
            return Literal(span, a - b, infer_lit_kind(a - b))
        if op == "*":
            return Literal(span, a * b, infer_lit_kind(a * b))
        if op == "/":
            return Literal(span, a / b, infer_lit_kind(a / b))
        if op == "%":
            return Literal(span, a % b, infer_lit_kind(a % b))
        if op == "**":
            return Literal(span, a ** b, infer_lit_kind(a ** b))
        if op == "==":
            return Literal(span, a == b, "bool")
        if op == "!=":
            return Literal(span, a != b, "bool")
        if op == "<":
            return Literal(span, a < b, "bool")
        if op == "<=":
            return Literal(span, a <= b, "bool")
        if op == ">":
            return Literal(span, a > b, "bool")
        if op == ">=":
            return Literal(span, a >= b, "bool")
        if op == "&&":
            return Literal(span, bool(a and b), "bool")
        if op == "||":
            return Literal(span, bool(a or b), "bool")
        if op == "??":
            return left if a is not None else right
        raise ValueError(op)

    def fold_stmt(self, s: Stmt) -> Stmt:
        if isinstance(s, Block):
            return Block(s.span, [self.fold_stmt(x) for x in s.stmts])
        if isinstance(s, VarDecl):
            return dataclasses.replace(s, value=self.fold_expr(s.value) if s.value else None)
        if isinstance(s, Assign):
            return dataclasses.replace(s, target=self.fold_expr(s.target), value=self.fold_expr(s.value))
        if isinstance(s, IfStmt):
            cond = self.fold_expr(s.cond)
            then_b = self.fold_stmt(s.then_branch)
            else_b = self.fold_stmt(s.else_branch) if s.else_branch else None
            if is_lit_bool(cond, True):
                return then_b
            if is_lit_bool(cond, False):
                return else_b or Block(s.span, [])
            return IfStmt(s.span, cond, then_b, else_b)
        if isinstance(s, WhileStmt):
            cond = self.fold_expr(s.cond)
            body = self.fold_stmt(s.body)
            if is_lit_bool(cond, False):
                return Block(s.span, [])
            return WhileStmt(s.span, cond, body)
        if isinstance(s, ReturnStmt):
            return dataclasses.replace(s, value=self.fold_expr(s.value) if s.value else None)
        if isinstance(s, ExprStmt):
            return dataclasses.replace(s, expr=self.fold_expr(s.expr))
        return s

    def fold_decl(self, d: Decl) -> Decl:
        if isinstance(d, ConstDecl):
            return dataclasses.replace(d, value=self.fold_expr(d.value))
        if isinstance(d, FunctionDecl):
            return dataclasses.replace(d, body=self.fold_stmt(d.body))
        return d

    def optimize(self, prog: Program) -> Program:
        return Program(prog.span, [self.fold_decl(d) for d in prog.decls])


def is_lit_int(e: Expr, v: int) -> bool:
    return isinstance(e, Literal) and e.lit_kind == "int" and e.value == v

def is_lit_bool(e: Expr, v: bool) -> bool:
    return isinstance(e, Literal) and e.lit_kind == "bool" and e.value == v

def infer_lit_kind(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "string"
    if v is None:
        return "null"
    return "undefined"

# ---------------------------------------------------------------------------
# Interpreter
# ---------------------------------------------------------------------------

class ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value

class BreakSignal(Exception):
    pass

class ContinueSignal(Exception):
    pass

class Env:
    def __init__(self, parent: Optional["Env"] = None):
        self.parent = parent
        self.values: Dict[str, Any] = {}
        self.consts: set[str] = set()

    def set(self, name: str, value: Any, const: bool = False):
        self.values[name] = value
        if const:
            self.consts.add(name)

    def get(self, name: str) -> Any:
        if name in self.values:
            return self.values[name]
        if self.parent:
            return self.parent.get(name)
        raise error(f"Identifiant non défini: {name}", None, "E0301")

    def assign(self, name: str, value: Any):
        if name in self.values:
            if name in self.consts:
                raise error(f"Affectation à une constante: {name}", None, "E0302")
            self.values[name] = value
            return
        if self.parent:
            self.parent.assign(name, value)
            return
        raise error(f"Identifiant non défini: {name}", None, "E0301")


class Interpreter:
    def __init__(self, prog: Program):
        self.prog = prog
        self.global_env = Env()
        self.functions: Dict[str, FunctionDecl] = {}
        self.structs: Dict[str, StructDecl] = {}

    def load(self):
        for d in self.prog.decls:
            if isinstance(d, ConstDecl):
                self.global_env.set(d.name, self.eval_expr(d.value, self.global_env), True)
            elif isinstance(d, FunctionDecl):
                self.functions[d.name] = d
                self.global_env.set(d.name, d, True)
            elif isinstance(d, StructDecl):
                self.structs[d.name] = d
                self.global_env.set(d.name, d, True)

    def call_function(self, fn: FunctionDecl, args: List[Any]) -> Any:
        env = Env(self.global_env)
        for p, a in zip(fn.params, args):
            env.set(p.name, a, False)
        try:
            self.exec_block(fn.body, env)
        except ReturnSignal as r:
            return r.value
        return None

    def exec_block(self, block: Block, env: Env):
        local = Env(env)
        for s in block.stmts:
            self.exec_stmt(s, local)

    def exec_stmt(self, s: Stmt, env: Env):
        if isinstance(s, Block):
            self.exec_block(s, env)
        elif isinstance(s, VarDecl):
            val = self.eval_expr(s.value, env) if s.value else None
            env.set(s.name, val, s.is_const)
        elif isinstance(s, Assign):
            if isinstance(s.target, Var):
                env.assign(s.target.name, self.eval_expr(s.value, env))
            else:
                # minimal support
                raise error("Affectation complexe non supportée à l'exécution", s.span, "E0303")
        elif isinstance(s, IfStmt):
            if truthy(self.eval_expr(s.cond, env)):
                self.exec_stmt(s.then_branch, env)
            elif s.else_branch:
                self.exec_stmt(s.else_branch, env)
        elif isinstance(s, WhileStmt):
            while truthy(self.eval_expr(s.cond, env)):
                try:
                    self.exec_stmt(s.body, env)
                except ContinueSignal:
                    continue
                except BreakSignal:
                    break
        elif isinstance(s, ReturnStmt):
            raise ReturnSignal(self.eval_expr(s.value, env) if s.value else None)
        elif isinstance(s, BreakStmt):
            raise BreakSignal()
        elif isinstance(s, ContinueStmt):
            raise ContinueSignal()
        elif isinstance(s, ExprStmt):
            self.eval_expr(s.expr, env)
        else:
            raise error(f"Instruction non supportée: {type(s).__name__}", s.span, "E0304")

    def eval_expr(self, e: Optional[Expr], env: Env) -> Any:
        if e is None:
            return None
        if isinstance(e, Literal):
            return e.value
        if isinstance(e, Var):
            v = env.get(e.name)
            if isinstance(v, FunctionDecl):
                def _fn(*args):
                    return self.call_function(v, list(args))
                return _fn
            return v
        if isinstance(e, ArrayLit):
            return [self.eval_expr(x, env) for x in e.items]
        if isinstance(e, Unary):
            x = self.eval_expr(e.expr, env)
            if e.op == "-":
                return -x
            if e.op == "+":
                return +x
            if e.op == "!":
                return not truthy(x)
            if e.op == "++":
                return x + 1
            if e.op == "--":
                return x - 1
        if isinstance(e, Binary):
            if e.op == "??":
                left = self.eval_expr(e.left, env)
                return left if left is not None else self.eval_expr(e.right, env)
            if e.op == "|>":
                left = self.eval_expr(e.left, env)
                right = self.eval_expr(e.right, env)
                return right(left) if callable(right) else right
            a = self.eval_expr(e.left, env)
            # short-circuit
            if e.op == "&&":
                return truthy(a) and truthy(self.eval_expr(e.right, env))
            if e.op == "||":
                return truthy(a) or truthy(self.eval_expr(e.right, env))
            b = self.eval_expr(e.right, env)
            return eval_binary_runtime(a, e.op, b)
        if isinstance(e, Ternary):
            return self.eval_expr(e.then_expr, env) if truthy(self.eval_expr(e.cond, env)) else self.eval_expr(e.else_expr, env)
        if isinstance(e, Call):
            callee = self.eval_expr(e.callee, env)
            args = [self.eval_expr(a, env) for a in e.args]
            if isinstance(callee, FunctionDecl):
                return self.call_function(callee, args)
            if callable(callee):
                return callee(*args)
            raise error("Appel invalide", e.span, "E0305")
        if isinstance(e, Lambda):
            def fn(*args):
                local = Env(env)
                for (n, _), a in zip(e.params, args):
                    local.set(n, a, False)
                return self.eval_expr(e.body, local)
            return fn
        if isinstance(e, Index):
            return self.eval_expr(e.target, env)[self.eval_expr(e.index, env)]
        if isinstance(e, Member):
            obj = self.eval_expr(e.target, env)
            if isinstance(obj, dict):
                return obj[e.name]
            if isinstance(obj, StructDecl):
                return obj
            raise error("Accès membre invalide à l'exécution", e.span, "E0306")
        raise error(f"Expression non supportée: {type(e).__name__}", e.span, "E0307")

    def run(self):
        self.load()
        # execute top-level statements through a synthetic main if present
        if "main" in self.functions:
            return self.call_function(self.functions["main"], [])
        # otherwise execute top-level consts only
        return None


def truthy(v: Any) -> bool:
    return bool(v)

def eval_binary_runtime(a: Any, op: str, b: Any) -> Any:
    if op == "+": return a + b
    if op == "-": return a - b
    if op == "*": return a * b
    if op == "/": return a / b
    if op == "%": return a % b
    if op == "**": return a ** b
    if op == "==": return a == b
    if op == "!=": return a != b
    if op == "<": return a < b
    if op == "<=": return a <= b
    if op == ">": return a > b
    if op == ">=": return a >= b
    raise error(f"Opérateur non supporté: {op}", None, "E0308")

# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------

def indent(n: int) -> str:
    return "  " * n

def pp_type(t: Optional[TypeNode]) -> str:
    if t is None:
        return "<?>"
    if isinstance(t, TypeName):
        base = t.name + ("?" if t.optional else "")
        if t.args:
            base += "<" + ", ".join(pp_type(x) for x in t.args) + ">"
        return base
    if isinstance(t, ArrayTypeNode):
        return f"[{pp_type(t.elem)}]"
    if isinstance(t, FunctionTypeNode):
        return "(" + ", ".join(pp_type(x) for x in t.params) + ") => " + pp_type(t.ret)
    return "<?>"

def pp_expr(e: Expr) -> str:
    if isinstance(e, Literal):
        return repr(e.value) if e.lit_kind != "string" else f'"{e.value}"'
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Unary):
        return f"({e.op}{pp_expr(e.expr)})"
    if isinstance(e, Binary):
        return f"({pp_expr(e.left)} {e.op} {pp_expr(e.right)})"
    if isinstance(e, Ternary):
        return f"({pp_expr(e.cond)} ? {pp_expr(e.then_expr)} : {pp_expr(e.else_expr)})"
    if isinstance(e, Call):
        return f"{pp_expr(e.callee)}({', '.join(pp_expr(a) for a in e.args)})"
    if isinstance(e, Index):
        return f"{pp_expr(e.target)}[{pp_expr(e.index)}]"
    if isinstance(e, Member):
        return f"{pp_expr(e.target)}.{e.name}"
    if isinstance(e, Lambda):
        ps = ", ".join(f"{n}: {pp_type(t)}" if t else n for n, t in e.params)
        return f"({ps}) => {pp_expr(e.body)}"
    if isinstance(e, ArrayLit):
        return f"[{', '.join(pp_expr(x) for x in e.items)}]"
    return type(e).__name__

def pp_stmt(s: Stmt, lvl: int = 0) -> str:
    p = indent(lvl)
    if isinstance(s, Block):
        return p + "{\n" + "\n".join(pp_stmt(x, lvl + 1) for x in s.stmts) + ("\n" if s.stmts else "") + p + "}"
    if isinstance(s, VarDecl):
        c = "const " if s.is_const else ""
        t = f": {pp_type(s.typ)}" if s.typ else ""
        v = f" = {pp_expr(s.value)}" if s.value else ""
        return f"{p}{c}{s.name}{t}{v};"
    if isinstance(s, Assign):
        return f"{p}{pp_expr(s.target)} {s.op} {pp_expr(s.value)};"
    if isinstance(s, IfStmt):
        out = f"{p}if {pp_expr(s.cond)} {pp_stmt(s.then_branch, lvl)}"
        if s.else_branch:
            out += " else " + pp_stmt(s.else_branch, lvl)
        return out
    if isinstance(s, WhileStmt):
        return f"{p}while {pp_expr(s.cond)} {pp_stmt(s.body, lvl)}"
    if isinstance(s, ReturnStmt):
        return f"{p}return {pp_expr(s.value) if s.value else ''};"
    if isinstance(s, BreakStmt):
        return f"{p}break;"
    if isinstance(s, ContinueStmt):
        return f"{p}continue;"
    if isinstance(s, ExprStmt):
        return f"{p}{pp_expr(s.expr)};"
    return p + type(s).__name__

def pp_decl(d: Decl) -> str:
    if isinstance(d, ConstDecl):
        t = f": {pp_type(d.typ)}" if d.typ else ""
        return f"const {d.name}{t} = {pp_expr(d.value)};"
    if isinstance(d, StructDecl):
        body = "\n".join(f"  {f.name}: {pp_type(f.typ)};" for f in d.fields)
        return f"struct {d.name} {{\n{body}\n}}"
    if isinstance(d, FunctionDecl):
        gen = f"<{', '.join(d.type_params)}>" if d.type_params else ""
        ps = ", ".join(f"{p.name}: {pp_type(p.typ)}" for p in d.params)
        rt = f": {pp_type(d.return_type)}" if d.return_type else ""
        return f"function {d.name}{gen}({ps}){rt} {pp_stmt(d.body)}"
    return type(d).__name__

def pp_program(p: Program) -> str:
    return "\n\n".join(pp_decl(d) for d in p.decls)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def format_token(tok: Token) -> str:
    kind = tok.kind.name.lower()
    return f"{kind:<6} {tok.value!r} @ {tok.span.line}:{tok.span.col}"

def count_stmt(s: Stmt) -> int:
    if isinstance(s, Block):
        return 1 + sum(count_stmt(x) for x in s.stmts)
    if isinstance(s, IfStmt):
        return 1 + count_stmt(s.then_branch) + (count_stmt(s.else_branch) if s.else_branch else 0)
    if isinstance(s, WhileStmt):
        return 1 + count_stmt(s.body)
    return 1

def count_expr(e: Optional[Expr]) -> int:
    if e is None:
        return 0
    if isinstance(e, (Literal, Var)):
        return 1
    if isinstance(e, Unary):
        return 1 + count_expr(e.expr)
    if isinstance(e, Binary):
        return 1 + count_expr(e.left) + count_expr(e.right)
    if isinstance(e, Ternary):
        return 1 + count_expr(e.cond) + count_expr(e.then_expr) + count_expr(e.else_expr)
    if isinstance(e, Call):
        return 1 + count_expr(e.callee) + sum(count_expr(a) for a in e.args)
    if isinstance(e, Index):
        return 1 + count_expr(e.target) + count_expr(e.index)
    if isinstance(e, Member):
        return 1 + count_expr(e.target)
    if isinstance(e, Lambda):
        return 1 + count_expr(e.body)
    if isinstance(e, ArrayLit):
        return 1 + sum(count_expr(i) for i in e.items)
    return 1

def program_stats(prog: Program) -> Dict[str, int]:
    decls = len(prog.decls)
    funcs = sum(isinstance(d, FunctionDecl) for d in prog.decls)
    consts = sum(isinstance(d, ConstDecl) for d in prog.decls)
    structs = sum(isinstance(d, StructDecl) for d in prog.decls)
    stmts = 0
    exprs = 0
    for d in prog.decls:
        if isinstance(d, FunctionDecl):
            stmts += count_stmt(d.body)
            for p in d.params:
                exprs += count_expr(p.default)
        elif isinstance(d, ConstDecl):
            exprs += count_expr(d.value)
    return {
        "decls": decls,
        "functions": funcs,
        "consts": consts,
        "structs": structs,
        "statements": stmts,
        "expressions": exprs,
    }


def compile_source(src: str, file: str = "<stdin>", run: bool = False, dump_ast: bool = False, optimize: bool = True,
                   dump_tokens: bool = False, show_stats: bool = False):
    lex = Lexer(src, file)
    tokens = lex.tokenize()
    if dump_tokens:
        print(Color.CYAN + "=== TOKENS ===" + Color.RESET)
        for t in tokens:
            print(format_token(t))
        print()
    parser = Parser(tokens, file)
    prog = parser.parse()
    if parser.errors:
        for e in parser.errors:
            print(Color.RED + str(e) + Color.RESET, file=sys.stderr)
        raise SystemExit(1)

    if optimize:
        prog = Optimizer().optimize(prog)

    infer = Infer()
    infer.analyze(prog)

    if dump_ast:
        print(Color.CYAN + "=== AST ===" + Color.RESET)
        print(pp_program(prog))
        print()

    if show_stats:
        st = program_stats(prog)
        print(Color.MAGENTA + "=== STATISTIQUES ===" + Color.RESET)
        for k, v in st.items():
            print(f"{k:>12}: {v}")
        print()

    if run:
        interp = Interpreter(prog)
        result = interp.run()
        if result is not None:
            print(Color.GREEN + f"Résultat: {result}" + Color.RESET)

    print(Color.GREEN + "Compilation réussie: analyse lexicale, syntaxique et sémantique OK." + Color.RESET)


def main(argv: List[str]):
    import argparse
    ap = argparse.ArgumentParser(description="MiniLang++ TP compiler/interpreter")
    ap.add_argument("file", nargs="?", help="source file (.ml)")
    ap.add_argument("--dump-ast", action="store_true", help="Afficher l'AST formaté")
    ap.add_argument("--tokens", action="store_true", help="Afficher la liste des tokens")
    ap.add_argument("--stats", action="store_true", help="Afficher les statistiques du programme")
    ap.add_argument("--no-opt", action="store_true", help="Désactiver les optimisations")
    ap.add_argument("--run", action="store_true", help="Exécuter main() si elle existe")
    ap.add_argument("--repl", action="store_true", help="Ouvrir un REPL interactif")
    args = ap.parse_args(argv)

    if args.repl:
        print(Color.MAGENTA + "MiniLang++ REPL. Tape `:quit` pour sortir." + Color.RESET)
        buf = []
        while True:
            try:
                line = input("ml++> ")
            except EOFError:
                break
            if line.strip() in {":quit", ":q"}:
                break
            buf.append(line)
            if line.strip().endswith(";") or line.strip().endswith("}"):
                src = "\n".join(buf)
                try:
                    compile_source(src, "<repl>", run=True, dump_ast=args.dump_ast, optimize=not args.no_opt,
                                  dump_tokens=args.tokens, show_stats=args.stats)
                except SystemExit:
                    pass
                except MiniLangError as e:
                    print(Color.RED + str(e) + Color.RESET)
                buf = []
        return 0

    if not args.file:
        print("Usage: python minilangpp.py <fichier.ml> [--dump-ast] [--run]")
        return 1

    with open(args.file, "r", encoding="utf-8") as f:
        src = f.read()
    compile_source(src, args.file, run=args.run, dump_ast=args.dump_ast, optimize=not args.no_opt,
                   dump_tokens=args.tokens, show_stats=args.stats)
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
