"""Emperor production operations belong to classes, including callbacks."""

import ast
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPEROR_ROOT = PROJECT_ROOT / "src" / "emperor"


class OperationOwners(ast.NodeVisitor):
    def __init__(self, path: str) -> None:
        self.path = path
        self.field_declaration: ast.FunctionDef | None = None
        self.scopes: list[ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.violations: list[str] = []

    @classmethod
    def check(cls, path: str, source: str) -> list[str]:
        checker = cls(path)
        module = ast.parse(source, filename=path)
        if path == "src/emperor/config/_base.py":
            # Only the single direct declaration qualifies. Still visit its body.
            checker.field_declaration = next(
                (
                    node
                    for node in module.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "optional_field"
                ),
                None,
            )
        checker.visit(module)
        return checker.violations

    def _report(self, line: int, name: str, violation: str) -> None:
        qualified = ".".join([scope.name for scope in self.scopes] + [name])
        self.violations.append(f"{self.path}:{line} {qualified} ({violation})")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scopes.append(node)
        self.generic_visit(node)
        self.scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self.scopes:
            if node is not self.field_declaration:
                self._report(node.lineno, node.name, "module function")
        elif not isinstance(self.scopes[-1], ast.ClassDef):
            self._report(node.lineno, node.name, "nested function")
        self.scopes.append(node)
        self.generic_visit(node)
        self.scopes.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._report(node.lineno, "<lambda>", "lambda")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        target = node.func
        if isinstance(target, ast.Name):
            name = target.id
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            name = f"{target.value.id}.{target.attr}"
        else:
            name = ""
        if name.removeprefix("builtins.") in {"eval", "exec", "compile"} or name in {
            "types.FunctionType",
            "types.LambdaType",
        }:
            self._report(node.lineno, name, "dynamic code")
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        namespace = node.value
        if (
            isinstance(node.ctx, ast.Store)
            and isinstance(namespace, ast.Call)
            and isinstance(namespace.func, ast.Name)
            and namespace.func.id in {"globals", "locals", "vars"}
            and not namespace.args
        ):
            key = node.slice
            name = str(key.value) if isinstance(key, ast.Constant) else ast.unparse(key)
            self._report(node.lineno, name, "dynamic binding")
        self.generic_visit(node)


class EmperorClassOwnershipTests(unittest.TestCase):
    def test_all_production_operations_have_class_owners(self) -> None:
        sources = sorted(EMPEROR_ROOT.rglob("*.py"))
        self.assertTrue(sources, f"No Python sources under {EMPEROR_ROOT}")
        violations = [
            violation
            for path in sources
            for violation in OperationOwners.check(
                path.relative_to(PROJECT_ROOT).as_posix(), path.read_text("utf-8")
            )
        ]
        if violations:
            self.fail("\n".join(violations))

    def test_methods_belong_to_the_nearest_class(self) -> None:
        source = """
class Schedule:
    @property
    def progress(self): ...

    if enabled:
        @staticmethod
        async def sample(): ...

    @classmethod
    def create(cls):
        class Callback:
            def __call__(self): ...
        return Callback()
"""
        self.assertEqual(OperationOwners.check("sample.py", source), [])

    def test_only_the_original_standalone_field_declaration_is_permitted(self) -> None:
        path = "src/emperor/config/_base.py"
        source = """\
def optional_field(help):
    def nested(): ...
    return lambda: help
def optional_field(help): ...
def other(): ...
"""
        self.assertEqual(
            OperationOwners.check(path, source),
            [
                f"{path}:2 optional_field.nested (nested function)",
                f"{path}:3 optional_field.<lambda> (lambda)",
                f"{path}:4 optional_field (module function)",
                f"{path}:5 other (module function)",
            ],
        )
        for filename, code in (
            ("other.py", "def optional_field(help): ..."),
            (path, "async def optional_field(help): ..."),
            (path, "if enabled:\n    def optional_field(help): ..."),
        ):
            with self.subTest(filename=filename, code=code):
                self.assertEqual(len(OperationOwners.check(filename, code)), 1)

    def test_control_flow_and_decorators_do_not_create_owners(self) -> None:
        source = """\
def independent(): ...
if enabled:
    @register()
    async def conditional(): ...
try:
    class Capture:
        @record(key=lambda item: item)
        def attach(self):
            if enabled:
                async def observer(): ...
            return lambda value: value
except Exception:
    def fallback(): ...
"""
        self.assertEqual(
            OperationOwners.check("sample.py", source),
            [
                "sample.py:1 independent (module function)",
                "sample.py:4 conditional (module function)",
                "sample.py:10 Capture.attach.observer (nested function)",
                "sample.py:11 Capture.attach.<lambda> (lambda)",
                "sample.py:7 Capture.attach.<lambda> (lambda)",
                "sample.py:13 fallback (module function)",
            ],
        )

    def test_anonymous_and_nested_operations_are_all_reported(self) -> None:
        source = """\
callback = lambda: None
def outer():
    def inner(): ...
"""
        self.assertEqual(
            OperationOwners.check("sample.py", source),
            [
                "sample.py:1 <lambda> (lambda)",
                "sample.py:2 outer (module function)",
                "sample.py:3 outer.inner (nested function)",
            ],
        )

    def test_invalid_source_fails_with_the_source_path(self) -> None:
        with self.assertRaises(SyntaxError) as failure:
            OperationOwners.check("invalid.py", "class MissingBody:")
        self.assertEqual(failure.exception.filename, "invalid.py")

    def test_dynamic_definitions_and_bindings_cannot_hide_an_operation(self) -> None:
        source = """\
import builtins
import types
exec("def generated(): pass")
builtins.eval("lambda: None")
factory = compile(source, "hidden", "exec")
callback = types.FunctionType(code, namespace)
globals()["grouped_forward_calls"] = ForwardSchedule.grouped_calls
"""
        self.assertEqual(
            OperationOwners.check("schedule.py", source),
            [
                "schedule.py:3 exec (dynamic code)",
                "schedule.py:4 builtins.eval (dynamic code)",
                "schedule.py:5 compile (dynamic code)",
                "schedule.py:6 types.FunctionType (dynamic code)",
                "schedule.py:7 grouped_forward_calls (dynamic binding)",
            ],
        )
        self.assertEqual(
            OperationOwners.check(
                "example.py", "pattern = re.compile('sequence')\nmodel.eval()"
            ),
            [],
        )
