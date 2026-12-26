from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
import re
import subprocess
import sys
from typing import Final, final

from common.paths import ROOT
from common.say import say

PACKAGES: Final[tuple[str, ...]] = ("common", "blender", "char", "fx", "comp", "tools", "tests")
SILENCED: Final[re.Pattern[str]] = re.compile(r"#\s*(type:\s*ignore|pyright:|noqa)")
UPPER: Final[re.Pattern[str]] = re.compile(r"[A-Z]")
type Function = ast.FunctionDef | ast.AsyncFunctionDef

@dataclass(frozen=True, slots=True)
class Signature:
    names: tuple[str, ...]
    positional_only: int

@dataclass(slots=True)
class Module:
    path: str
    tree: ast.Module
    lines: list[str]
    functions: dict[str, Signature] = field(default_factory=dict)

def signature(function: Function, *, bound: bool) -> Signature:
    names = [argument.arg for argument in (*function.args.posonlyargs, *function.args.args)]
    return Signature(tuple(names[1:] if bound else names), len(function.args.posonlyargs))

def declares(node: ast.AST) -> bool:
    """A function whose body is `...` describes one that lives in another library, under the name it has there."""
    if not isinstance(node, ast.FunctionDef) or len(node.body) != 1:
        return False
    only = node.body[0]
    return isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is ...

def load(path: Path) -> Module:
    text = path.read_text(encoding="utf-8")
    module = Module(path.relative_to(ROOT).as_posix(), ast.parse(text), text.split("\n"))
    for node in module.tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module.functions[node.name] = signature(node, bound=False)
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and member.name == "__init__":
                    module.functions[node.name] = signature(member, bound=True)
    return module

@final
class Checker:
    """Finds what CODE_STYLE.md asks for and ruff has no rule for."""

    def __init__(self, module: Module, project: dict[str, Module]) -> None:
        self.module = module
        self.project = project
        self.found: list[tuple[int, str]] = []
        self.aliases: dict[str, Module] = {}
        self.imported: dict[str, Signature] = dict(module.functions)

    def note(self, line: int, text: str) -> None:
        self.found.append((line, text))

    def run(self) -> list[tuple[int, str]]:
        self.head()
        self.spacing()
        self.names_of_imports()
        for number, line in enumerate(self.module.lines, 1):
            if SILENCED.search(line) and self.module.path != "tools/style.py":
                self.note(number, "a comment that silences a checker")
        for node in self.module.tree.body:
            self.constant(node)
        given = {part for node in ast.walk(self.module.tree) if declares(node) for part in ast.walk(node)}
        for node in ast.walk(self.module.tree):
            self.statement(node)
            if node not in given:
                self.name(node)
            if isinstance(node, ast.Call):
                self.call(node)
        return sorted(self.found)

    def head(self) -> None:
        body = self.module.tree.body
        if not body:
            return
        first = body[0]
        if not (isinstance(first, ast.ImportFrom) and first.module == "__future__"):
            self.note(first.lineno, "the first line is `from __future__ import annotations`")

    def spacing(self) -> None:
        body = self.module.tree.body
        for before, after in pairwise(body):
            if not isinstance(after, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            start = min([after.lineno, *(decorator.lineno for decorator in after.decorator_list)])
            while start - 2 >= 0 and self.module.lines[start - 2].startswith("#"):
                start -= 1
            blank = 0
            while start - 2 - blank >= 0 and not self.module.lines[start - 2 - blank].strip():
                blank += 1
            if blank == 0 and any(ast.unparse(decorator) == "overload" for decorator in after.decorator_list):
                continue  # the variants of one function stand close together
            if blank == 0 and declares(before) and declares(after):
                continue
            if blank == 0 and isinstance(before, ast.FunctionDef) and before.name == after.name:
                continue
            wanted = 2 if isinstance(before, (ast.Import, ast.ImportFrom)) else 1
            if blank != wanted and not (wanted == 1 and self.module.lines[start - 2 - blank].startswith("#")):
                self.note(start, f"{blank} blank lines before `{after.name}`, {wanted} expected")

    def names_of_imports(self) -> None:
        for node in ast.walk(self.module.tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            for name in node.names:
                if module := self.project.get(f"{node.module}.{name.name}"):
                    self.aliases[name.asname or name.name] = module
                elif (source := self.project.get(node.module)) and (known := source.functions.get(name.name)):
                    self.imported[name.asname or name.name] = known

    def constant(self, node: ast.stmt) -> None:
        if isinstance(node, ast.AnnAssign) and isinstance(node.annotation, ast.Name) and node.annotation.id == "Final":
            self.note(node.lineno, "`Final` needs the full type: Final[...]")
        if not isinstance(node, ast.Assign):
            return
        for target in node.targets:
            for part in target.elts if isinstance(target, ast.Tuple) else (target,):
                if isinstance(part, ast.Name) and part.id.isupper():
                    self.note(node.lineno, f"the constant {part.id} needs a line of its own with Final[...]")

    def statement(self, node: ast.AST) -> None:
        if isinstance(node, ast.Expr) and isinstance(node.value, (ast.ListComp, ast.BoolOp, ast.IfExp, ast.Tuple)):
            self.note(node.lineno, "an expression used as a statement: write a loop or an if")
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "path"
            and isinstance(node.value, ast.Name)
            and node.value.id == "sys"
            and self.module.path != "blender/run.py"
        ):
            self.note(node.lineno, "sys.path is only set in blender/run.py")

    def name(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if UPPER.search(node.name):
                self.note(node.lineno, f"the function {node.name} is not in snake_case")
            inside = [part for part in ast.walk(node) if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)]
            for part in {part.id: part for part in inside if UPPER.search(part.id)}.values():
                self.note(part.lineno, f"the variable {part.id} is not in snake_case")
        elif isinstance(node, ast.arg) and UPPER.search(node.arg):
            self.note(node.lineno, f"the parameter {node.arg} is not in snake_case")
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and UPPER.search(node.attr):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                self.note(node.lineno, f"the attribute {node.attr} is not in snake_case")

    def target(self, call: ast.Call) -> Signature | None:
        if isinstance(call.func, ast.Name):
            return self.imported.get(call.func.id)
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            if module := self.aliases.get(call.func.value.id):
                return module.functions.get(call.func.attr)
        return None

    def call(self, call: ast.Call) -> None:
        """A call over several lines names its arguments, unless there is only one."""
        if call.lineno == call.end_lineno or len(call.args) + len(call.keywords) < 2 or not call.args:
            return
        if any(isinstance(argument, ast.Starred) for argument in call.args):
            return
        known = self.target(call)
        if known is None or known.positional_only or len(known.names) < len(call.args):
            return
        starts = {argument.lineno for argument in (*call.args, *(keyword.value for keyword in call.keywords))}
        if starts != {call.func.end_lineno}:
            self.note(call.lineno, f"a call over several lines names its arguments: {ast.unparse(call.func)}")

def sources() -> Iterator[Path]:
    """Yield the Python files of the repository."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", *(f"{package}/*.py" for package in PACKAGES)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in sorted(listed.stdout.split("\n")):
        if name and "blender_modules" not in name and (path := Path(ROOT, name)).exists():
            yield path

def main() -> int:
    modules = [load(path) for path in sources()]
    project = {module.path.removesuffix(".py").replace("/", "."): module for module in modules}
    count = 0
    for module in modules:
        for line, text in Checker(module, project).run():
            count += 1
            say(f"{module.path}:{line}: {text}")
    say(f"{count} places do not follow CODE_STYLE.md" if count else "CODE_STYLE.md: all checks passed")
    return 1 if count else 0

if __name__ == "__main__":
    sys.exit(main())
