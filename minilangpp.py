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
# PARTIE C — TAC / SSA / DATAFLOW / LLVM IR
# ---------------------------------------------------------------------------

@dataclass
class TACInstr:
    op: str
    dest: str = ""
    arg1: str = ""
    arg2: str = ""
    result_type: str = ""
    target: str = ""
    args: List[str] = dataclasses.field(default_factory=list)

    def __str__(self) -> str:
        if self.op == "label":
            return f"{self.dest}:"
        if self.op in {"jmp", "jz", "jnz"}:
            if self.op == "jmp":
                return f"  jmp {self.target}"
            return f"  {self.op} {self.arg1}, {self.target}"
        if self.op == "param":
            return f"  param {self.arg1}"
        if self.op == "call":
            args = ", ".join(self.args)
            return f"  {self.dest} = call {self.target}({args})"
        if self.op == "ret":
            return f"  ret {self.arg1}" if self.arg1 else "  ret"
        if self.op == "phi":
            return f"  {self.dest} = phi({self.arg1})"
        if self.dest:
            if self.arg2:
                return f"  {self.dest} = {self.op} {self.arg1}, {self.arg2}"
            if self.arg1:
                return f"  {self.dest} = {self.op} {self.arg1}"
            return f"  {self.dest} = {self.op}"
        return f"  {self.op} {self.arg1} {self.arg2}".rstrip()


class TACGenerator:
    def __init__(self):
        self.code: List[TACInstr] = []
        self.temp_id = 0
        self.label_id = 0

    def new_temp(self) -> str:
        self.temp_id += 1
        return f"t{self.temp_id}"

    def new_label(self, base: str = "L") -> str:
        self.label_id += 1
        return f"{base}{self.label_id}"

    def emit(self, instr: TACInstr) -> None:
        self.code.append(instr)

    def gen_program(self, prog: Program) -> Dict[str, List[TACInstr]]:
        out: Dict[str, List[TACInstr]] = {}
        for d in prog.decls:
            if isinstance(d, FunctionDecl):
                self.code = []
                self.temp_id = 0
                self.label_id = 0
                self.emit(TACInstr("label", dest=f"func_{d.name}"))
                self.gen_block(d.body)
                if not self.code or self.code[-1].op != "ret":
                    self.emit(TACInstr("ret"))
                out[d.name] = list(self.code)
            elif isinstance(d, ConstDecl):
                self.code = []
                v = self.gen_expr(d.value)
                self.emit(TACInstr("assign", dest=d.name, arg1=v))
                out[f"const_{d.name}"] = list(self.code)
        return out

    def gen_block(self, block: Block) -> None:
        for s in block.stmts:
            self.gen_stmt(s)

    def gen_stmt(self, s: Stmt) -> None:
        if isinstance(s, Block):
            self.gen_block(s)
        elif isinstance(s, VarDecl):
            if s.value is not None:
                v = self.gen_expr(s.value)
                self.emit(TACInstr("assign", dest=s.name, arg1=v))
        elif isinstance(s, Assign):
            if isinstance(s.target, Var):
                v = self.gen_expr(s.value)
                if s.op == "=":
                    self.emit(TACInstr("assign", dest=s.target.name, arg1=v))
                else:
                    current = s.target.name
                    t = self.new_temp()
                    op = s.op[:-1] if s.op.endswith("=") else s.op
                    self.emit(TACInstr(op, dest=t, arg1=current, arg2=v))
                    self.emit(TACInstr("assign", dest=s.target.name, arg1=t))
        elif isinstance(s, ExprStmt):
            self.gen_expr(s.expr)
        elif isinstance(s, ReturnStmt):
            self.emit(TACInstr("ret", arg1=self.gen_expr(s.value)) if s.value else TACInstr("ret"))
        elif isinstance(s, IfStmt):
            self.gen_if(s)
        elif isinstance(s, WhileStmt):
            self.gen_while(s)

    def gen_if(self, s: IfStmt) -> None:
        l_then = self.new_label("then")
        l_else = self.new_label("else")
        l_end = self.new_label("end")
        cond = self.gen_expr(s.cond)
        self.emit(TACInstr("jz", arg1=cond, target=l_else))
        self.emit(TACInstr("label", dest=l_then))
        self.gen_stmt(s.then_branch)
        self.emit(TACInstr("jmp", target=l_end))
        self.emit(TACInstr("label", dest=l_else))
        if s.else_branch:
            self.gen_stmt(s.else_branch)
        self.emit(TACInstr("label", dest=l_end))

    def gen_while(self, s: WhileStmt) -> None:
        l_cond = self.new_label("cond")
        l_body = self.new_label("body")
        l_end = self.new_label("wend")
        self.emit(TACInstr("label", dest=l_cond))
        cond = self.gen_expr(s.cond)
        self.emit(TACInstr("jz", arg1=cond, target=l_end))
        self.emit(TACInstr("label", dest=l_body))
        self.gen_stmt(s.body)
        self.emit(TACInstr("jmp", target=l_cond))
        self.emit(TACInstr("label", dest=l_end))

    def gen_expr(self, e: Expr) -> str:
        if isinstance(e, Literal):
            if e.lit_kind == "string":
                return repr(e.value)
            return str(e.value)
        if isinstance(e, Var):
            return e.name
        if isinstance(e, Unary):
            x = self.gen_expr(e.expr)
            t = self.new_temp()
            op = {"-": "neg", "+": "pos", "!": "not", "++": "inc", "--": "dec"}.get(e.op, e.op)
            self.emit(TACInstr(op, dest=t, arg1=x))
            return t
        if isinstance(e, Binary):
            left = self.gen_expr(e.left)
            right = self.gen_expr(e.right)
            t = self.new_temp()
            self.emit(TACInstr(e.op, dest=t, arg1=left, arg2=right))
            return t
        if isinstance(e, Ternary):
            c = self.gen_expr(e.cond)
            t = self.new_temp()
            l_then = self.new_label("tern_then")
            l_else = self.new_label("tern_else")
            l_end = self.new_label("tern_end")
            self.emit(TACInstr("jz", arg1=c, target=l_else))
            self.emit(TACInstr("label", dest=l_then))
            v_then = self.gen_expr(e.then_expr)
            self.emit(TACInstr("assign", dest=t, arg1=v_then))
            self.emit(TACInstr("jmp", target=l_end))
            self.emit(TACInstr("label", dest=l_else))
            v_else = self.gen_expr(e.else_expr)
            self.emit(TACInstr("assign", dest=t, arg1=v_else))
            self.emit(TACInstr("label", dest=l_end))
            return t
        if isinstance(e, Call):
            args = [self.gen_expr(a) for a in e.args]
            t = self.new_temp()
            target = pp_expr(e.callee) if not isinstance(e.callee, Var) else e.callee.name
            self.emit(TACInstr("call", dest=t, target=target, args=args))
            return t
        if isinstance(e, Index):
            base = self.gen_expr(e.target)
            idx = self.gen_expr(e.index)
            t = self.new_temp()
            self.emit(TACInstr("index", dest=t, arg1=base, arg2=idx))
            return t
        if isinstance(e, Member):
            base = self.gen_expr(e.target)
            t = self.new_temp()
            self.emit(TACInstr("field", dest=t, arg1=base, arg2=e.name))
            return t
        if isinstance(e, Lambda):
            t = self.new_temp()
            self.emit(TACInstr("lambda", dest=t, target=f"lambda_{t}"))
            return t
        if isinstance(e, ArrayLit):
            items = [self.gen_expr(i) for i in e.items]
            t = self.new_temp()
            self.emit(TACInstr("array", dest=t, args=items))
            return t
        return "0"


class SSABuilder:
    def __init__(self):
        self.versions: Dict[str, int] = {}

    def rename(self, name: str) -> str:
        self.versions[name] = self.versions.get(name, 0) + 1
        return f"{name}{self.versions[name]}"

    def build(self, instrs: List[TACInstr]) -> List[TACInstr]:
        out: List[TACInstr] = []
        env: Dict[str, str] = {}

        def use(x: str) -> str:
            if not x:
                return x
            if x.startswith("t") or x.isdigit() or x.startswith('"') or x.startswith("'"):
                return x
            return env.get(x, x)

        for ins in instrs:
            ins = dataclasses.replace(ins)
            if ins.op == "label":
                out.append(ins)
                continue
            if ins.arg1:
                ins.arg1 = use(ins.arg1)
            if ins.arg2:
                ins.arg2 = use(ins.arg2)
            if ins.args:
                ins.args = [use(a) for a in ins.args]
            if ins.dest and not ins.dest.startswith("t"):
                renamed = self.rename(ins.dest)
                env[ins.dest] = renamed
                ins.dest = renamed
            out.append(ins)
        return out


class DataflowAnalysis:
    direction: str = "forward"

    def analyze(self, instrs: List[TACInstr]) -> Dict[str, Any]:
        raise NotImplementedError


class LiveVariables(DataflowAnalysis):
    direction = "backward"

    def analyze(self, instrs: List[TACInstr]) -> Dict[str, Any]:
        live: set[str] = set()
        per_line: List[set[str]] = []
        for ins in reversed(instrs):
            if ins.dest and ins.dest in live:
                live.discard(ins.dest)
            for a in [ins.arg1, ins.arg2, *ins.args]:
                if a and not a.isdigit() and not (a.startswith('"') or a.startswith("'")):
                    live.add(a)
            per_line.append(set(live))
        per_line.reverse()
        return {"in": per_line, "out": live}


class ReachingDefinitions(DataflowAnalysis):
    direction = "forward"

    def analyze(self, instrs: List[TACInstr]) -> Dict[str, Any]:
        defs: Dict[str, int] = {}
        per_line: List[Dict[str, int]] = []
        for idx, ins in enumerate(instrs):
            if ins.dest:
                defs[ins.dest] = idx
            per_line.append(dict(defs))
        return {"out": per_line, "all": defs}


class LLVMGenerator:
    def __init__(self):
        self.lines: List[str] = []

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def generate_from_tac(self, fn_name: str, instrs: List[TACInstr]) -> str:
        self.lines = []
        self.emit(f"define i32 @{fn_name}() {{")
        self.emit("entry:")
        reg_map: Dict[str, str] = {}

        def reg(x: str) -> str:
            if x in reg_map:
                return reg_map[x]
            if x.isdigit():
                return x
            if x.startswith('"') or x.startswith("'"):
                return x
            return f"%{x}"

        for ins in instrs:
            if ins.op == "label":
                self.emit(f"{ins.dest}:")
            elif ins.op == "assign":
                self.emit(f"  %{ins.dest} = add i32 0, {reg(ins.arg1)}")
                reg_map[ins.dest] = f"%{ins.dest}"
            elif ins.op in {"+", "-", "*", "/", "%", "**"}:
                llvm_op = {
                    "+": "add i32",
                    "-": "sub i32",
                    "*": "mul i32",
                    "/": "sdiv i32",
                    "%": "srem i32",
                    "**": "mul i32",
                }[ins.op]
                self.emit(f"  %{ins.dest} = {llvm_op} {reg(ins.arg1)}, {reg(ins.arg2)}")
                reg_map[ins.dest] = f"%{ins.dest}"
            elif ins.op == "ret":
                if ins.arg1:
                    self.emit(f"  ret i32 {reg(ins.arg1)}")
                else:
                    self.emit("  ret i32 0")
            elif ins.op == "jmp":
                self.emit(f"  br label %{ins.target}")
            elif ins.op == "jz":
                self.emit(f"  br i1 {reg(ins.arg1)}, label %{ins.target}, label %cont")
            elif ins.op == "call":
                args = ", ".join(f"i32 {reg(a)}" for a in ins.args)
                self.emit(f"  %{ins.dest} = call i32 @{ins.target}({args})")
                reg_map[ins.dest] = f"%{ins.dest}"
            elif ins.dest:
                if ins.arg2:
                    self.emit(f"  %{ins.dest} = add i32 {reg(ins.arg1)}, {reg(ins.arg2)} ; {ins.op}")
                elif ins.arg1:
                    self.emit(f"  %{ins.dest} = add i32 0, {reg(ins.arg1)} ; {ins.op}")
        self.emit("  ret i32 0")
        self.emit("}")
        return "\n".join(self.lines)


# ---------------------------------------------------------------------------
# Bytecode
# ---------------------------------------------------------------------------

@dataclass
class BCInstr:
    op: str
    arg: Any = None
    arg2: Any = None
    args: List[Any] = dataclasses.field(default_factory=list)

    def __str__(self) -> str:
        if self.op == "LABEL":
            return f"{self.arg}:"
        if self.op == "PUSH":
            return f"  PUSH {self.arg!r}"
        if self.op in {"LOAD", "STORE", "ASSIGN", "DECLARE", "CALL", "JUMP", "JUMP_IF_FALSE", "JUMP_IF_NOT_NONE", "MAKE_CLOSURE", "MEMBER"}:
            if self.op == "CALL":
                return f"  CALL {self.arg}"
            if self.op == "MAKE_CLOSURE":
                return f"  MAKE_CLOSURE {self.arg}"
            if self.op == "MEMBER":
                return f"  MEMBER {self.arg}"
            return f"  {self.op} {self.arg}"
        if self.op == "BUILD_ARRAY":
            return f"  BUILD_ARRAY {self.arg}"
        if self.op == "POP":
            return "  POP"
        if self.op == "DUP":
            return "  DUP"
        if self.op == "RETURN":
            return "  RETURN"
        if self.op in {"NEG", "POS", "NOT", "ADD", "SUB", "MUL", "DIV", "MOD", "POW",
                       "EQ", "NE", "LT", "LE", "GT", "GE", "AND", "OR", "INDEX"}:
            return f"  {self.op}"
        return f"  {self.op} {self.arg} {self.arg2}".rstrip()


@dataclass
class BCFunction:
    name: str
    params: List[str]
    code: List[BCInstr]

    def __str__(self) -> str:
        header = f"function {self.name}({', '.join(self.params)})"
        body = "\n".join(str(i) for i in self.code)
        return header + "\n" + body


class BCClosure:
    def __init__(self, fn: BCFunction, env: "BCEnv", module: Optional["BCModule"] = None):
        self.fn = fn
        self.env = env
        self.module = module

    def __call__(self, *args):
        if self.module is None:
            raise RuntimeError("BCClosure is missing its module reference")
        vm = BytecodeVM(self.module)
        return vm.call_closure(self, list(args))


class BCEnv:
    def __init__(self, parent: Optional["BCEnv"] = None):
        self.parent = parent
        self.values: Dict[str, Any] = {}
        self.consts: set[str] = set()

    def snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.parent is not None:
            out.update(self.parent.snapshot())
        out.update(self.values)
        return out

    def set(self, name: str, value: Any, const: bool = False):
        self.values[name] = value
        if const:
            self.consts.add(name)

    def get(self, name: str) -> Any:
        if name in self.values:
            return self.values[name]
        if self.parent is not None:
            return self.parent.get(name)
        raise error(f"Identifiant non défini: {name}", None, "E0401")

    def assign(self, name: str, value: Any):
        if name in self.values:
            if name in self.consts:
                raise error(f"Affectation à une constante: {name}", None, "E0402")
            self.values[name] = value
            return
        if self.parent is not None:
            self.parent.assign(name, value)
            return
        raise error(f"Identifiant non défini: {name}", None, "E0401")


@dataclass
class BCModule:
    functions: Dict[str, BCFunction] = dataclasses.field(default_factory=dict)
    init_code: List[BCInstr] = dataclasses.field(default_factory=list)

    def format(self) -> str:
        chunks = []
        if self.init_code:
            chunks.append("init:")
            chunks.extend(str(i) for i in self.init_code)
            chunks.append("")
        for fn in self.functions.values():
            chunks.append(str(fn))
            chunks.append("")
        return "\n".join(chunks).rstrip() + "\n"


class BytecodeCompiler:
    def __init__(self):
        self.module = BCModule()
        self.lambda_id = 0
        self.label_id = 0

    def new_label(self, base: str = "L") -> str:
        self.label_id += 1
        return f"{base}{self.label_id}"

    def new_lambda_name(self) -> str:
        self.lambda_id += 1
        return f"<lambda_{self.lambda_id}>"

    def compile_program(self, prog: Program) -> BCModule:
        # Compile function bodies first so they are available to lambdas/closures.
        for d in prog.decls:
            if isinstance(d, FunctionDecl):
                self.module.functions[d.name] = self.compile_function_decl(d)
        # Top-level consts become init code.
        self.module.init_code = []
        for d in prog.decls:
            if isinstance(d, ConstDecl):
                self.compile_const_decl(d, self.module.init_code)
            elif isinstance(d, StructDecl):
                # Keep struct declarations visible at runtime for reflection/debugging.
                self.module.init_code.append(BCInstr("PUSH", d))
                self.module.init_code.append(BCInstr("DECLARE", d.name, d.isinstance if False else None))
        return self.module

    def compile_function_decl(self, d: FunctionDecl) -> BCFunction:
        code: List[BCInstr] = []
        self.compile_block(d.body, code, break_stack=[], continue_stack=[])
        if not code or code[-1].op != "RETURN":
            code.append(BCInstr("PUSH", None))
            code.append(BCInstr("RETURN"))
        return BCFunction(d.name, [p.name for p in d.params], code)

    def compile_lambda(self, params: List[Tuple[str, Optional[TypeNode]]], body: Expr) -> str:
        name = self.new_lambda_name()
        code: List[BCInstr] = []
        self.compile_expr(body, code)
        code.append(BCInstr("RETURN"))
        self.module.functions[name] = BCFunction(name, [n for n, _ in params], code)
        return name

    def compile_const_decl(self, d: ConstDecl, out: List[BCInstr]) -> None:
        self.compile_expr(d.value, out)
        out.append(BCInstr("DECLARE", d.name, d.is_const))

    def compile_block(self, block: Block, out: List[BCInstr], break_stack: List[str], continue_stack: List[str]) -> None:
        for s in block.stmts:
            self.compile_stmt(s, out, break_stack, continue_stack)

    def compile_stmt(self, s: Stmt, out: List[BCInstr], break_stack: List[str], continue_stack: List[str]) -> None:
        if isinstance(s, Block):
            self.compile_block(s, out, break_stack, continue_stack)
        elif isinstance(s, VarDecl):
            if s.value is not None:
                self.compile_expr(s.value, out)
            else:
                out.append(BCInstr("PUSH", None))
            out.append(BCInstr("DECLARE", s.name, s.is_const))
        elif isinstance(s, Assign):
            self.compile_expr(s.value, out)
            if isinstance(s.target, Var):
                out.append(BCInstr("ASSIGN", s.target.name, s.op))
            else:
                # minimal support for non-variable lvalues
                self.compile_expr(s.target, out)
                out.append(BCInstr("ASSIGN_TARGET", s.op))
        elif isinstance(s, IfStmt):
            l_else = self.new_label("else")
            l_end = self.new_label("endif")
            self.compile_expr(s.cond, out)
            out.append(BCInstr("JUMP_IF_FALSE", l_else))
            self.compile_stmt(s.then_branch, out, break_stack, continue_stack)
            out.append(BCInstr("JUMP", l_end))
            out.append(BCInstr("LABEL", l_else))
            if s.else_branch:
                self.compile_stmt(s.else_branch, out, break_stack, continue_stack)
            out.append(BCInstr("LABEL", l_end))
        elif isinstance(s, WhileStmt):
            l_start = self.new_label("while")
            l_end = self.new_label("wend")
            out.append(BCInstr("LABEL", l_start))
            self.compile_expr(s.cond, out)
            out.append(BCInstr("JUMP_IF_FALSE", l_end))
            self.compile_stmt(s.body, out, break_stack + [l_end], continue_stack + [l_start])
            out.append(BCInstr("JUMP", l_start))
            out.append(BCInstr("LABEL", l_end))
        elif isinstance(s, ReturnStmt):
            if s.value is not None:
                self.compile_expr(s.value, out)
            else:
                out.append(BCInstr("PUSH", None))
            out.append(BCInstr("RETURN"))
        elif isinstance(s, BreakStmt):
            if not break_stack:
                raise error("break hors boucle", s.span, "E0410")
            out.append(BCInstr("JUMP", break_stack[-1]))
        elif isinstance(s, ContinueStmt):
            if not continue_stack:
                raise error("continue hors boucle", s.span, "E0411")
            out.append(BCInstr("JUMP", continue_stack[-1]))
        elif isinstance(s, ExprStmt):
            self.compile_expr(s.expr, out)
            out.append(BCInstr("POP"))
        else:
            raise error(f"Instruction non supportée en bytecode: {type(s).__name__}", s.span, "E0412")

    def compile_expr(self, e: Expr, out: List[BCInstr]) -> None:
        if isinstance(e, Literal):
            out.append(BCInstr("PUSH", e.value))
            return
        if isinstance(e, Var):
            out.append(BCInstr("LOAD", e.name))
            return
        if isinstance(e, ArrayLit):
            for item in e.items:
                self.compile_expr(item, out)
            out.append(BCInstr("BUILD_ARRAY", len(e.items)))
            return
        if isinstance(e, Unary):
            self.compile_expr(e.expr, out)
            out.append(BCInstr({"-": "NEG", "+": "POS", "!": "NOT", "++": "ADD_ONE", "--": "SUB_ONE"}.get(e.op, e.op)))
            return
        if isinstance(e, Binary):
            if e.op == "??":
                self.compile_expr(e.left, out)
                out.append(BCInstr("DUP"))
                l_end = self.new_label("coal")
                out.append(BCInstr("JUMP_IF_NOT_NONE", l_end))
                out.append(BCInstr("POP"))
                self.compile_expr(e.right, out)
                out.append(BCInstr("LABEL", l_end))
                return
            if e.op == "&&":
                l_false = self.new_label("and_false")
                l_end = self.new_label("and_end")
                self.compile_expr(e.left, out)
                out.append(BCInstr("DUP"))
                out.append(BCInstr("JUMP_IF_FALSE", l_false))
                out.append(BCInstr("POP"))
                self.compile_expr(e.right, out)
                out.append(BCInstr("LABEL", l_false))
                out.append(BCInstr("LABEL", l_end))
                return
            if e.op == "||":
                l_right = self.new_label("or_right")
                l_end = self.new_label("or_end")
                self.compile_expr(e.left, out)
                out.append(BCInstr("DUP"))
                out.append(BCInstr("JUMP_IF_FALSE", l_right))
                out.append(BCInstr("POP"))
                out.append(BCInstr("JUMP", l_end))
                out.append(BCInstr("LABEL", l_right))
                out.append(BCInstr("POP"))
                self.compile_expr(e.right, out)
                out.append(BCInstr("LABEL", l_end))
                return
            self.compile_expr(e.left, out)
            self.compile_expr(e.right, out)
            opmap = {
                "+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV", "%": "MOD", "**": "POW",
                "==": "EQ", "!=": "NE", "<": "LT", "<=": "LE", ">": "GT", ">=": "GE",
                "|>": "PIPE",
            }
            out.append(BCInstr(opmap.get(e.op, e.op)))
            return
        if isinstance(e, Ternary):
            l_else = self.new_label("tern_else")
            l_end = self.new_label("tern_end")
            self.compile_expr(e.cond, out)
            out.append(BCInstr("JUMP_IF_FALSE", l_else))
            self.compile_expr(e.then_expr, out)
            out.append(BCInstr("JUMP", l_end))
            out.append(BCInstr("LABEL", l_else))
            self.compile_expr(e.else_expr, out)
            out.append(BCInstr("LABEL", l_end))
            return
        if isinstance(e, Call):
            self.compile_expr(e.callee, out)
            for a in e.args:
                self.compile_expr(a, out)
            out.append(BCInstr("CALL", len(e.args)))
            return
        if isinstance(e, Index):
            self.compile_expr(e.target, out)
            self.compile_expr(e.index, out)
            out.append(BCInstr("INDEX"))
            return
        if isinstance(e, Member):
            self.compile_expr(e.target, out)
            out.append(BCInstr("MEMBER", e.name))
            return
        if isinstance(e, Lambda):
            fn_name = self.compile_lambda(e.params, e.body)
            out.append(BCInstr("MAKE_CLOSURE", fn_name))
            return
        raise error(f"Expression non supportée en bytecode: {type(e).__name__}", e.span, "E0413")


class BytecodeVM:
    def __init__(self, module: BCModule):
        self.module = module
        self.global_env = BCEnv(None)

    def load(self):
        # Make function closures available first for mutual recursion.
        for name, fn in self.module.functions.items():
            self.global_env.set(name, BCClosure(fn, self.global_env, self.module), True)
        # Run module initializers (top-level consts / structs).
        self.exec_code(self.module.init_code, self.global_env)

    def call_closure(self, closure: BCClosure, args: List[Any]) -> Any:
        env = BCEnv(closure.env)
        for pname, arg in zip(closure.fn.params, args):
            env.set(pname, arg, False)
        return self.exec_code(closure.fn.code, env)

    def run(self) -> Any:
        self.load()
        if "main" in self.global_env.values:
            main = self.global_env.get("main")
            if isinstance(main, BCClosure):
                return self.call_closure(main, [])
            if callable(main):
                return main()
        return None

    def exec_code(self, code: List[BCInstr], env: BCEnv) -> Any:
        labels = {ins.arg: idx for idx, ins in enumerate(code) if ins.op == "LABEL"}
        stack: List[Any] = []
        ip = 0

        def jump(label: str):
            nonlocal ip
            if label not in labels:
                raise error(f"Label bytecode inconnue: {label}", None, "E0420")
            ip = labels[label]

        while ip < len(code):
            ins = code[ip]
            ip += 1

            if ins.op == "LABEL":
                continue
            if ins.op == "PUSH":
                stack.append(ins.arg)
            elif ins.op == "LOAD":
                stack.append(env.get(ins.arg))
            elif ins.op == "DECLARE":
                value = stack.pop() if stack else None
                env.set(ins.arg, value, bool(ins.arg2))
            elif ins.op == "ASSIGN":
                value = stack.pop() if stack else None
                op = ins.arg2 or "="
                if op == "=":
                    env.assign(ins.arg, value)
                else:
                    cur = env.get(ins.arg)
                    env.assign(ins.arg, eval_binary_runtime(cur, op[:-1] if op.endswith("=") else op, value))
            elif ins.op == "ASSIGN_TARGET":
                raise error("Affectation complexe non supportée en bytecode", None, "E0421")
            elif ins.op == "POP":
                if stack:
                    stack.pop()
            elif ins.op == "DUP":
                stack.append(stack[-1])
            elif ins.op == "NEG":
                stack.append(-stack.pop())
            elif ins.op == "POS":
                stack.append(+stack.pop())
            elif ins.op == "NOT":
                stack.append(not truthy(stack.pop()))
            elif ins.op == "ADD_ONE":
                stack.append(stack.pop() + 1)
            elif ins.op == "SUB_ONE":
                stack.append(stack.pop() - 1)
            elif ins.op in {"ADD", "SUB", "MUL", "DIV", "MOD", "POW", "EQ", "NE", "LT", "LE", "GT", "GE"}:
                b = stack.pop()
                a = stack.pop()
                opmap = {
                    "ADD": "+", "SUB": "-", "MUL": "*", "DIV": "/", "MOD": "%", "POW": "**",
                    "EQ": "==", "NE": "!=", "LT": "<", "LE": "<=", "GT": ">", "GE": ">=",
                }
                stack.append(eval_binary_runtime(a, opmap[ins.op], b))
            elif ins.op == "PIPE":
                b = stack.pop()
                a = stack.pop()
                stack.append(b(a) if callable(b) else b)
            elif ins.op == "INDEX":
                idx = stack.pop()
                tgt = stack.pop()
                stack.append(tgt[idx])
            elif ins.op == "MEMBER":
                tgt = stack.pop()
                if isinstance(tgt, dict) and ins.arg in tgt:
                    stack.append(tgt[ins.arg])
                elif hasattr(tgt, ins.arg):
                    stack.append(getattr(tgt, ins.arg))
                elif isinstance(tgt, StructDecl):
                    stack.append(getattr(tgt, ins.arg, None))
                else:
                    raise error("Accès membre invalide en bytecode", None, "E0422")
            elif ins.op == "BUILD_ARRAY":
                n = int(ins.arg)
                items = stack[-n:] if n else []
                del stack[-n:]
                stack.append(items)
            elif ins.op == "JUMP":
                jump(ins.arg)
            elif ins.op == "JUMP_IF_FALSE":
                cond = stack.pop()
                if not truthy(cond):
                    jump(ins.arg)
            elif ins.op == "JUMP_IF_NOT_NONE":
                if stack and stack[-1] is not None:
                    stack.pop()
                    jump(ins.arg)
            elif ins.op == "MAKE_CLOSURE":
                fn = self.module.functions.get(ins.arg)
                if fn is None:
                    raise error(f"Fonction bytecode inconnue: {ins.arg}", None, "E0423")
                stack.append(BCClosure(fn, env, self.module))
            elif ins.op == "CALL":
                argc = int(ins.arg)
                args = [stack.pop() for _ in range(argc)][::-1]
                callee = stack.pop()
                if isinstance(callee, BCClosure):
                    stack.append(self.call_closure(callee, args))
                elif callable(callee):
                    stack.append(callee(*args))
                else:
                    raise error("Appel invalide en bytecode", None, "E0424")
            elif ins.op == "RETURN":
                return stack.pop() if stack else None
            else:
                raise error(f"Opcode bytecode non supporté: {ins.op}", None, "E0425")
        return stack[-1] if stack else None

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
# AST Tree Printer (affichage arbre console)
# ---------------------------------------------------------------------------

def _tree_lines(node: Any, prefix: str = "", is_last: bool = True) -> List[str]:
    """Retourne une liste de lignes représentant le nœud AST sous forme d'arbre."""
    connector = "└── " if is_last else "├── "
    child_prefix = prefix + ("    " if is_last else "│   ")
    lines: List[str] = []

    def leaf(label: str) -> List[str]:
        return [prefix + connector + label]

    def children_of(items: List[Any], names: List[str]) -> List[str]:
        out: List[str] = []
        pairs = [(n, v) for n, v in zip(names, items) if v is not None]
        for idx, (name, val) in enumerate(pairs):
            last = idx == len(pairs) - 1
            sub_connector = "└── " if last else "├── "
            sub_prefix = child_prefix + ("    " if last else "│   ")
            out.append(child_prefix + sub_connector + name)
            if isinstance(val, (Node, list)):
                out += _tree_lines(val, sub_prefix, True)
            else:
                out.append(sub_prefix + "└── " + Color.DIM + repr(val) + Color.RESET)
        return out

    # ---- Program ----
    if isinstance(node, Program):
        lines = [prefix + connector + Color.BOLD + Color.CYAN + "Program" + Color.RESET
                 + Color.DIM + f"  [{len(node.decls)} déclaration(s)]" + Color.RESET]
        for idx, d in enumerate(node.decls):
            lines += _tree_lines(d, child_prefix, idx == len(node.decls) - 1)
        return lines

    # ---- Declarations ----
    if isinstance(node, FunctionDecl):
        gen = f"<{', '.join(node.type_params)}>" if node.type_params else ""
        rt = f" : {pp_type(node.return_type)}" if node.return_type else ""
        lines = [prefix + connector + Color.BOLD + Color.GREEN
                 + f"FunctionDecl" + Color.RESET
                 + Color.YELLOW + f"  {node.name}{gen}(...){rt}" + Color.RESET]
        # params
        if node.params:
            lines.append(child_prefix + "├── " + Color.DIM + "params:" + Color.RESET)
            pp = child_prefix + "│   "
            for idx, p in enumerate(node.params):
                last_p = idx == len(node.params) - 1
                def_str = f" = {pp_expr(p.default)}" if p.default else ""
                lines.append(pp + ("└── " if last_p else "├── ")
                             + Color.MAGENTA + f"Param {p.name}: {pp_type(p.typ)}{def_str}" + Color.RESET)
        # body
        lines += _tree_lines(node.body, child_prefix, True)
        return lines

    if isinstance(node, ConstDecl):
        t = f": {pp_type(node.typ)}" if node.typ else ""
        lines = [prefix + connector + Color.BOLD + Color.GREEN
                 + "ConstDecl" + Color.RESET
                 + Color.YELLOW + f"  {node.name}{t}" + Color.RESET]
        lines += _tree_lines(node.value, child_prefix, True)
        return lines

    if isinstance(node, StructDecl):
        lines = [prefix + connector + Color.BOLD + Color.GREEN
                 + "StructDecl" + Color.RESET
                 + Color.YELLOW + f"  {node.name}" + Color.RESET]
        for idx, f in enumerate(node.fields):
            last_f = idx == len(node.fields) - 1
            lines.append(child_prefix + ("└── " if last_f else "├── ")
                         + Color.MAGENTA + f"Field {f.name}: {pp_type(f.typ)}" + Color.RESET)
        return lines

    # ---- Statements ----
    if isinstance(node, Block):
        lines = [prefix + connector + Color.BOLD + "Block" + Color.RESET
                 + Color.DIM + f"  [{len(node.stmts)} stmt(s)]" + Color.RESET]
        for idx, s in enumerate(node.stmts):
            lines += _tree_lines(s, child_prefix, idx == len(node.stmts) - 1)
        return lines

    if isinstance(node, VarDecl):
        c = "const " if node.is_const else ""
        t = f": {pp_type(node.typ)}" if node.typ else ""
        lines = [prefix + connector + Color.CYAN + f"VarDecl  {c}{node.name}{t}" + Color.RESET]
        if node.value:
            lines += _tree_lines(node.value, child_prefix, True)
        return lines

    if isinstance(node, Assign):
        lines = [prefix + connector + Color.CYAN + f"Assign  [{node.op}]" + Color.RESET]
        lines += _tree_lines(node.target, child_prefix, False)
        lines += _tree_lines(node.value, child_prefix, True)
        return lines

    if isinstance(node, IfStmt):
        lines = [prefix + connector + Color.CYAN + "IfStmt" + Color.RESET]
        lines.append(child_prefix + "├── " + Color.DIM + "cond:" + Color.RESET)
        lines += _tree_lines(node.cond, child_prefix + "│   ", True)
        if node.else_branch:
            lines.append(child_prefix + "├── " + Color.DIM + "then:" + Color.RESET)
            lines += _tree_lines(node.then_branch, child_prefix + "│   ", True)
            lines.append(child_prefix + "└── " + Color.DIM + "else:" + Color.RESET)
            lines += _tree_lines(node.else_branch, child_prefix + "    ", True)
        else:
            lines.append(child_prefix + "└── " + Color.DIM + "then:" + Color.RESET)
            lines += _tree_lines(node.then_branch, child_prefix + "    ", True)
        return lines

    if isinstance(node, WhileStmt):
        lines = [prefix + connector + Color.CYAN + "WhileStmt" + Color.RESET]
        lines.append(child_prefix + "├── " + Color.DIM + "cond:" + Color.RESET)
        lines += _tree_lines(node.cond, child_prefix + "│   ", True)
        lines.append(child_prefix + "└── " + Color.DIM + "body:" + Color.RESET)
        lines += _tree_lines(node.body, child_prefix + "    ", True)
        return lines

    if isinstance(node, ReturnStmt):
        lines = [prefix + connector + Color.CYAN + "ReturnStmt" + Color.RESET]
        if node.value:
            lines += _tree_lines(node.value, child_prefix, True)
        return lines

    if isinstance(node, BreakStmt):
        return leaf(Color.CYAN + "BreakStmt" + Color.RESET)

    if isinstance(node, ContinueStmt):
        return leaf(Color.CYAN + "ContinueStmt" + Color.RESET)

    if isinstance(node, ExprStmt):
        lines = [prefix + connector + Color.CYAN + "ExprStmt" + Color.RESET]
        lines += _tree_lines(node.expr, child_prefix, True)
        return lines

    # ---- Expressions ----
    if isinstance(node, Literal):
        return leaf(Color.YELLOW + f"Literal({node.lit_kind})  " + Color.RESET
                    + Color.DIM + repr(node.value) + Color.RESET)

    if isinstance(node, Var):
        return leaf(Color.YELLOW + f"Var  {node.name}" + Color.RESET)

    if isinstance(node, Unary):
        lines = [prefix + connector + Color.YELLOW + f"Unary  [{node.op}]" + Color.RESET]
        lines += _tree_lines(node.expr, child_prefix, True)
        return lines

    if isinstance(node, Binary):
        lines = [prefix + connector + Color.YELLOW + f"Binary  [{node.op}]" + Color.RESET]
        lines += _tree_lines(node.left, child_prefix, False)
        lines += _tree_lines(node.right, child_prefix, True)
        return lines

    if isinstance(node, Ternary):
        lines = [prefix + connector + Color.YELLOW + "Ternary  [?:]" + Color.RESET]
        lines += _tree_lines(node.cond, child_prefix, False)
        lines += _tree_lines(node.then_expr, child_prefix, False)
        lines += _tree_lines(node.else_expr, child_prefix, True)
        return lines

    if isinstance(node, Call):
        lines = [prefix + connector + Color.YELLOW + "Call" + Color.RESET]
        lines += _tree_lines(node.callee, child_prefix, len(node.args) == 0)
        for idx, arg in enumerate(node.args):
            lines += _tree_lines(arg, child_prefix, idx == len(node.args) - 1)
        return lines

    if isinstance(node, Index):
        lines = [prefix + connector + Color.YELLOW + "Index" + Color.RESET]
        lines += _tree_lines(node.target, child_prefix, False)
        lines += _tree_lines(node.index, child_prefix, True)
        return lines

    if isinstance(node, Member):
        lines = [prefix + connector + Color.YELLOW + f"Member  .{node.name}" + Color.RESET]
        lines += _tree_lines(node.target, child_prefix, True)
        return lines

    if isinstance(node, Lambda):
        ps = ", ".join(f"{n}: {pp_type(t)}" if t else n for n, t in node.params)
        lines = [prefix + connector + Color.YELLOW + f"Lambda  ({ps}) =>" + Color.RESET]
        lines += _tree_lines(node.body, child_prefix, True)
        return lines

    if isinstance(node, ArrayLit):
        lines = [prefix + connector + Color.YELLOW + f"ArrayLit  [{len(node.items)} élément(s)]" + Color.RESET]
        for idx, item in enumerate(node.items):
            lines += _tree_lines(item, child_prefix, idx == len(node.items) - 1)
        return lines

    return leaf(Color.DIM + type(node).__name__ + Color.RESET)


def print_ast_tree(prog: Program):
    """Affiche l'AST complet sous forme d'arbre dans la console."""
    print(Color.CYAN + Color.BOLD + "=== ARBRE AST ===" + Color.RESET)
    lines = _tree_lines(prog, "", True)
    for line in lines:
        print(line)
    print()


def ast_depth(node: Any) -> int:
    """Calcule la profondeur maximale de l'AST."""
    if isinstance(node, Program):
        return 1 + max((ast_depth(d) for d in node.decls), default=0)
    if isinstance(node, FunctionDecl):
        return 1 + ast_depth(node.body)
    if isinstance(node, ConstDecl):
        return 1 + ast_depth(node.value)
    if isinstance(node, StructDecl):
        return 1
    if isinstance(node, Block):
        return 1 + max((ast_depth(s) for s in node.stmts), default=0)
    if isinstance(node, (VarDecl, ExprStmt)):
        child = node.value if isinstance(node, VarDecl) else node.expr
        return 1 + (ast_depth(child) if child else 0)
    if isinstance(node, Assign):
        return 1 + max(ast_depth(node.target), ast_depth(node.value))
    if isinstance(node, IfStmt):
        eb = ast_depth(node.else_branch) if node.else_branch else 0
        return 1 + max(ast_depth(node.cond), ast_depth(node.then_branch), eb)
    if isinstance(node, WhileStmt):
        return 1 + max(ast_depth(node.cond), ast_depth(node.body))
    if isinstance(node, ReturnStmt):
        return 1 + (ast_depth(node.value) if node.value else 0)
    if isinstance(node, Binary):
        return 1 + max(ast_depth(node.left), ast_depth(node.right))
    if isinstance(node, Unary):
        return 1 + ast_depth(node.expr)
    if isinstance(node, Ternary):
        return 1 + max(ast_depth(node.cond), ast_depth(node.then_expr), ast_depth(node.else_expr))
    if isinstance(node, Call):
        return 1 + max((ast_depth(a) for a in [node.callee] + node.args), default=1)
    if isinstance(node, (Index, Member)):
        return 1 + ast_depth(node.target)
    if isinstance(node, Lambda):
        return 1 + ast_depth(node.body)
    if isinstance(node, ArrayLit):
        return 1 + max((ast_depth(i) for i in node.items), default=0)
    return 1


def collect_symbols(prog: Program) -> Dict[str, List[str]]:
    """Collecte les symboles déclarés dans le programme."""
    symbols: Dict[str, List[str]] = {"fonctions": [], "constantes": [], "structures": []}
    for d in prog.decls:
        if isinstance(d, FunctionDecl):
            gen = f"<{', '.join(d.type_params)}>" if d.type_params else ""
            ps = ", ".join(f"{p.name}: {pp_type(p.typ)}" for p in d.params)
            rt = f" : {pp_type(d.return_type)}" if d.return_type else ""
            symbols["fonctions"].append(f"{d.name}{gen}({ps}){rt}")
        elif isinstance(d, ConstDecl):
            t = f": {pp_type(d.typ)}" if d.typ else ""
            symbols["constantes"].append(f"{d.name}{t} = {pp_expr(d.value)}")
        elif isinstance(d, StructDecl):
            fields = ", ".join(f"{f.name}: {pp_type(f.typ)}" for f in d.fields)
            symbols["structures"].append(f"{d.name} {{ {fields} }}")
    return symbols


def print_symbol_table(prog: Program):
    """Affiche la table des symboles du programme."""
    symbols = collect_symbols(prog)
    print(Color.MAGENTA + Color.BOLD + "=== TABLE DES SYMBOLES ===" + Color.RESET)
    for category, items in symbols.items():
        if items:
            print(Color.BOLD + f"  {category.upper()}:" + Color.RESET)
            for item in items:
                print(f"    ├── {item}")
    print()


def print_ast_info(prog: Program):
    """Affiche des informations supplémentaires sur l'AST."""
    depth = ast_depth(prog)
    st = program_stats(prog)
    print(Color.MAGENTA + Color.BOLD + "=== INFORMATIONS AST ===" + Color.RESET)
    print(f"  Profondeur max de l'arbre : {Color.YELLOW}{depth}{Color.RESET}")
    print(f"  Nœuds total (approx.)     : {Color.YELLOW}{st['statements'] + st['expressions'] + st['decls']}{Color.RESET}")
    print(f"  Fonctions déclarées       : {Color.YELLOW}{st['functions']}{Color.RESET}")
    print(f"  Constantes déclarées      : {Color.YELLOW}{st['consts']}{Color.RESET}")
    print(f"  Structures déclarées      : {Color.YELLOW}{st['structs']}{Color.RESET}")
    print(f"  Instructions totales      : {Color.YELLOW}{st['statements']}{Color.RESET}")
    print(f"  Expressions totales       : {Color.YELLOW}{st['expressions']}{Color.RESET}")
    print()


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
                   dump_tokens: bool = False, show_stats: bool = False,
                   emit_tac: bool = False, emit_ssa: bool = False, emit_llvm: bool = False, emit_dataflow: bool = False,
                   emit_bytecode: bool = False, run_bytecode: bool = False,
                   tree: bool = False, symbols: bool = False, ast_info: bool = False):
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
        print(Color.CYAN + "=== AST (source reformaté) ===" + Color.RESET)
        print(pp_program(prog))
        print()

    if tree:
        print_ast_tree(prog)

    if symbols:
        print_symbol_table(prog)

    if ast_info:
        print_ast_info(prog)

    if show_stats:
        st = program_stats(prog)
        print(Color.MAGENTA + "=== STATISTIQUES ===" + Color.RESET)
        for k, v in st.items():
            print(f"{k:>12}: {v}")
        print()

    tac_gen = TACGenerator()
    tac_map = tac_gen.gen_program(prog)
    if emit_tac or emit_ssa or emit_llvm or emit_dataflow:
        for fname, instrs in tac_map.items():
            print(Color.CYAN + f"=== TAC : {fname} ===" + Color.RESET)
            for ins in instrs:
                print(ins)
            print()
            if emit_ssa:
                ssa_instrs = SSABuilder().build(instrs)
                print(Color.CYAN + f"=== SSA : {fname} ===" + Color.RESET)
                for ins in ssa_instrs:
                    print(ins)
                print()
            if emit_dataflow:
                lv = LiveVariables().analyze(instrs)
                rd = ReachingDefinitions().analyze(instrs)
                print(Color.CYAN + f"=== DATAFLOW : {fname} ===" + Color.RESET)
                print("Live Variables:", lv)
                print("Reaching Definitions:", rd)
                print()
            if emit_llvm:
                llvm = LLVMGenerator().generate_from_tac(fname, instrs)
                print(Color.CYAN + f"=== LLVM IR : {fname} ===" + Color.RESET)
                print(llvm)
                print()

    bc_module = None
    if emit_bytecode or run_bytecode:
        bc_module = BytecodeCompiler().compile_program(prog)
        if emit_bytecode:
            print(Color.CYAN + "=== BYTECODE ===" + Color.RESET)
            print(bc_module.format())

    if run_bytecode:
        if bc_module is None:
            bc_module = BytecodeCompiler().compile_program(prog)
        vm = BytecodeVM(bc_module)
        result = vm.run()
        if result is not None:
            print(Color.GREEN + f"Résultat (bytecode): {result}" + Color.RESET)
    elif run:
        interp = Interpreter(prog)
        result = interp.run()
        if result is not None:
            print(Color.GREEN + f"Résultat: {result}" + Color.RESET)

    print(Color.GREEN + "Compilation réussie: analyse lexicale, syntaxique et sémantique OK." + Color.RESET)


def main(argv: List[str]):
    import argparse
    ap = argparse.ArgumentParser(description="MiniLang++ TP compiler/interpreter")
    ap.add_argument("file", nargs="?", help="source file (.ml)")
    ap.add_argument("--dump-ast", action="store_true", help="Afficher l'AST formaté (source)")
    ap.add_argument("--tree", action="store_true", help="Afficher l'AST sous forme d'arbre dans la console")
    ap.add_argument("--symbols", action="store_true", help="Afficher la table des symboles")
    ap.add_argument("--ast-info", action="store_true", help="Afficher les informations de l'AST (profondeur, nœuds...)")
    ap.add_argument("--tokens", action="store_true", help="Afficher la liste des tokens")
    ap.add_argument("--stats", action="store_true", help="Afficher les statistiques du programme")
    ap.add_argument("--tac", action="store_true", help="Afficher le code TAC")
    ap.add_argument("--ssa", action="store_true", help="Afficher le TAC en SSA")
    ap.add_argument("--dataflow", action="store_true", help="Afficher les analyses de flux")
    ap.add_argument("--llvm", action="store_true", help="Afficher le pseudo-LLVM IR")
    ap.add_argument("--bytecode", action="store_true", help="Afficher le bytecode")
    ap.add_argument("--run-bc", action="store_true", help="Exécuter le programme compilé en bytecode")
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
                                  dump_tokens=args.tokens, show_stats=args.stats,
                                  emit_tac=args.tac, emit_ssa=args.ssa, emit_llvm=args.llvm, emit_dataflow=args.dataflow,
                                  emit_bytecode=args.bytecode, run_bytecode=args.run_bc,
                                  tree=args.tree, symbols=args.symbols, ast_info=args.ast_info)
                except SystemExit:
                    pass
                except MiniLangError as e:
                    print(Color.RED + str(e) + Color.RESET)
                buf = []
        return 0

    if not args.file:
        print("Usage: python minilangpp.py <fichier.ml> [--tree] [--symbols] [--ast-info] [--dump-ast] [--run]")
        return 1

    with open(args.file, "r", encoding="utf-8") as f:
        src = f.read()
    compile_source(src, args.file, run=args.run, dump_ast=args.dump_ast, optimize=not args.no_opt,
                   dump_tokens=args.tokens, show_stats=args.stats,
                   emit_tac=args.tac, emit_ssa=args.ssa, emit_llvm=args.llvm, emit_dataflow=args.dataflow,
                   emit_bytecode=args.bytecode, run_bytecode=args.run_bc,
                   tree=args.tree, symbols=args.symbols, ast_info=args.ast_info)
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))