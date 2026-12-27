from __future__ import annotations

import ast
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPEROR_ROOT = PROJECT_ROOT / "src" / "emperor"
VALIDATOR_MODULE_FILENAMES = {
    "_validation.py",
    "_validator.py",
    "validation.py",
    "validator.py",
}
VALIDATOR_PACKAGE_DIRECTORY_NAMES = {"_validation", "validation"}


# This is a migration ledger, not a permanent exception list. Remove exactly one
# entry when the corresponding validator is migrated. The final state is empty.
LEGACY_HARDCODED_DISPATCH: set[str] = set()

LEGACY_STATIC_VALIDATE_ENTRYPOINTS: set[str] = set()

LEGACY_DIRECT_VALIDATOR_CALLS: set[str] = set()


def _is_validator_source_file(path: Path) -> bool:
    return (
        path.name in VALIDATOR_MODULE_FILENAMES
        or path.stem.endswith(("_validation", "_validator"))
        or any(
            parent.name in VALIDATOR_PACKAGE_DIRECTORY_NAMES for parent in path.parents
        )
    )


def _validator_source_files() -> list[Path]:
    return sorted(
        path for path in EMPEROR_ROOT.rglob("*.py") if _is_validator_source_file(path)
    )


def _production_source_files() -> list[Path]:
    return sorted(
        path
        for path in EMPEROR_ROOT.rglob("*.py")
        if not _is_validator_source_file(path)
    )


def _qualified_class_name(path: Path, class_name: str) -> str:
    return f"{path.relative_to(PROJECT_ROOT).as_posix()}:{class_name}"


def _is_validator_class(node: ast.ClassDef) -> bool:
    return "Validator" in node.name or node.name.endswith("ValidationMixin")


def _decorator_names(method: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    return {
        decorator.id
        for decorator in method.decorator_list
        if isinstance(decorator, ast.Name)
    }


class TestValidatorConventions(unittest.TestCase):
    def test_hardcoded_validator_dispatch_matches_migration_ledger(self):
        actual = set()
        for path in _validator_source_files():
            tree = ast.parse(path.read_text())
            for validator_class in (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and _is_validator_class(node)
            ):
                for call in (
                    node
                    for node in ast.walk(validator_class)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                ):
                    owner = call.func.value
                    if isinstance(owner, ast.Name) and (
                        "Validator" in owner.id or owner.id.endswith("ValidationMixin")
                    ):
                        actual.add(_qualified_class_name(path, validator_class.name))

        self.assertEqual(actual, LEGACY_HARDCODED_DISPATCH)

    def test_static_validate_entrypoints_match_migration_ledger(self):
        actual = set()
        for path in _validator_source_files():
            tree = ast.parse(path.read_text())
            for validator_class in (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and _is_validator_class(node)
            ):
                for method in validator_class.body:
                    if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if method.name != "validate":
                        continue
                    if "classmethod" not in _decorator_names(method):
                        actual.add(_qualified_class_name(path, validator_class.name))

        self.assertEqual(actual, LEGACY_STATIC_VALIDATE_ENTRYPOINTS)

    def test_direct_production_calls_match_migration_ledger(self):
        actual = set()
        for path in _production_source_files():
            tree = ast.parse(path.read_text())
            for call in (
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            ):
                owner = call.func.value
                if isinstance(owner, ast.Name) and "Validator" in owner.id:
                    actual.add(owner.id)

        self.assertEqual(actual, LEGACY_DIRECT_VALIDATOR_CALLS)

    def test_validators_remain_stateless(self):
        violations = []
        for path in _validator_source_files():
            tree = ast.parse(path.read_text())
            for validator_class in (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and _is_validator_class(node)
            ):
                for method in validator_class.body:
                    if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    decorators = _decorator_names(method)
                    if method.name == "__init__" or not decorators.intersection(
                        {"classmethod", "staticmethod"}
                    ):
                        violations.append(
                            f"{_qualified_class_name(path, validator_class.name)}."
                            f"{method.name}"
                        )

        self.assertEqual(violations, [])

    def test_validators_are_never_instantiated(self):
        violations = []
        for path in EMPEROR_ROOT.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
                if isinstance(call.func, ast.Name) and "Validator" in call.func.id:
                    violations.append(
                        f"{path.relative_to(PROJECT_ROOT).as_posix()}:{call.lineno}:"
                        f"{call.func.id}"
                    )

        self.assertEqual(violations, [])


def _leaf(node: ast.AST) -> str:
    if isinstance(node, ast.Subscript):
        return _leaf(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _check_name(name: str) -> bool:
    return name.lstrip("_").partition("_")[0] in {
        "validate",
        "check",
        "verify",
        "require",
        "ensure",
    }


def _none(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _delegates(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if "abstractmethod" in _decorator_names(method):
        return _none(method.returns) and all(
            isinstance(body, (ast.Pass, ast.Raise))
            or isinstance(body, ast.Expr)
            and isinstance(body.value, ast.Constant)
            for body in method.body
        )
    for statement in method.body:
        if not isinstance(statement, ast.Expr):
            return False
        call = statement.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and _check_name(call.func.attr)
            and _leaf(call.func.value).endswith("VALIDATOR")
        ):
            return False
    return _none(method.returns)


def _narrowing(test: ast.expr) -> bool:
    if isinstance(test, ast.BoolOp):
        return all(_narrowing(value) for value in test.values)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _narrowing(test.operand)
    if isinstance(test, ast.Call):
        return _leaf(test.func) == "isinstance"
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], (ast.Is, ast.IsNot))
        and _none(test.comparators[0])
    )


def _declares_validator(owner: ast.ClassDef) -> bool:
    return any(
        isinstance(field, ast.Assign)
        and any(_leaf(target) == "VALIDATOR" for target in field.targets)
        or isinstance(field, ast.AnnAssign)
        and _leaf(field.target) == "VALIDATOR"
        for field in owner.body
    )


def _validator_owners(trees: list[ast.Module]) -> set[str]:
    classes = [
        node
        for tree in trees
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
    ]
    owners = {node.name for node in classes if _declares_validator(node)}
    while True:
        inherited = {
            node.name
            for node in classes
            if any(_leaf(base) in owners for base in node.bases)
        }
        if inherited <= owners:
            return owners
        owners.update(inherited)


def _checks_only(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if method.name.lstrip("_").partition("_")[0] == "validate":
        return True
    if not _check_name(method.name):
        return False
    if any(
        isinstance(node, ast.Return) and node.value is not None
        for node in ast.walk(method)
    ):
        return False
    return any(
        isinstance(node, ast.Assert)
        or (isinstance(node, ast.Raise) and node.exc is not None)
        for node in ast.walk(method)
    )


class ValidationOwnership(ast.NodeVisitor):
    def __init__(self, path: Path, tree: ast.Module, owners: set[str]) -> None:
        self.owners = owners
        self.path = path
        self.owner: ast.ClassDef | None = None
        self.validator = False
        self.violations: list[str] = []
        self.aliases = {
            alias.asname: alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if alias.asname
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, (ast.Name, ast.Attribute))
                and self._validator_reference(node.value)
            ):
                for target in node.targets:
                    if isinstance(target, ast.Name) and not target.id.endswith(
                        "VALIDATOR"
                    ):
                        self.aliases[target.id] = self.aliases.get(
                            _leaf(node.value), _leaf(node.value)
                        )
        self.parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }

    @classmethod
    def check(cls, path: Path, source: str) -> list[str]:
        tree = ast.parse(source, filename=str(path))
        return cls.inspect(path, tree, _validator_owners([tree]))

    @classmethod
    def inspect(cls, path: Path, tree: ast.Module, owners: set[str]) -> list[str]:
        audit = cls(path, tree, owners)
        audit.visit(tree)
        return audit.violations

    def _report(self, node: ast.AST, reason: str) -> None:
        self.violations.append(f"{self.path}:{node.lineno} {reason}")

    def _validator_reference(self, node: ast.AST) -> bool:
        name = self.aliases.get(_leaf(node), _leaf(node))
        return "Validator" in name or name.endswith("ValidationMixin")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if any(_leaf(base) == "Protocol" for base in node.bases):
            return
        if not _is_validator_class(node) and any(
            self._validator_reference(base) for base in node.bases
        ):
            self._report(node, "validator subclass must have a validator name")
        previous = self.owner, self.validator
        self.owner, self.validator = node, _is_validator_class(node)
        if self.validator and not _is_validator_source_file(self.path):
            self._report(node, "validator outside a validation module")
        if self.validator and any(_leaf(base) == "Module" for base in node.bases):
            self._report(node, "validator inherits module state")
        self.generic_visit(node)
        self.owner, self.validator = previous

    def _binding(self, target: ast.expr, value: ast.expr | None) -> None:
        if (
            self.validator
            and isinstance(target, ast.Name)
            and self.parents.get(self.parents[target]) is self.owner
            and not target.id.isupper()
        ):
            self._report(target, "validator keeps mutable state")
        if isinstance(target, ast.Name) and target.id == "VALIDATOR":
            if (
                self.parents.get(self.parents[target]) is not self.owner
                or self.owner is None
            ):
                self._report(target, "declare VALIDATOR on the owner class")
            if value is None:
                return
            if (
                isinstance(value, ast.Call)
                and _leaf(value.func) == "nonmember"
                and len(value.args) == 1
            ):
                value = value.args[0]
            if not self._validator_reference(value) and _leaf(value) != "VALIDATOR":
                self._report(target, "VALIDATOR must refer to a validator class")
        if isinstance(target, ast.Attribute) and target.attr == "VALIDATOR":
            self._report(target, "declare VALIDATOR on the owner class")

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._binding(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._binding(node.target, node.value)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            node.attr == "VALIDATOR"
            and self.owner is not None
            and isinstance(node.ctx, ast.Load)
        ):
            name = _leaf(node.value)
            if name == self.owner.name or any(
                name and name == _leaf(base) for base in self.owner.bases
            ):
                self._report(node, "hardcoded owner dispatch")
            if (
                name in {"self", "cls"}
                and not _declares_validator(self.owner)
                and not any(
                    self.aliases.get(_leaf(base), _leaf(base)) in self.owners
                    for base in self.owner.bases
                )
            ):
                self._report(node, "missing owner validator binding")
        self.generic_visit(node)

    def _check_writes(self, method: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        arguments = {
            arg.arg
            for arg in (
                *method.args.posonlyargs,
                *method.args.args,
                *method.args.kwonlyargs,
            )
        }
        for node in ast.walk(method):
            if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                target = node.value
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and (
                    node.func.attr
                    in {
                        "append",
                        "add",
                        "update",
                        "setdefault",
                        "extend",
                        "clear",
                        "remove",
                        "pop",
                        "insert",
                        "discard",
                    }
                    or node.func.attr.endswith("_")
                    and not node.func.attr.startswith("_")
                )
            ):
                target = node.func.value
            else:
                continue
            while isinstance(target, (ast.Attribute, ast.Subscript)):
                target = target.value
            if _leaf(target) in {"self", "cls"}:
                self._report(node, "validator keeps mutable state")
            elif _leaf(target) in arguments:
                self._report(node, "validator modifies caller input")

    def visit_Call(self, node: ast.Call) -> None:
        target = node.func
        if self._validator_reference(target) or _leaf(target).endswith("VALIDATOR"):
            self._report(node, "validator instantiation")
        if (
            self.validator
            and _leaf(target) in {"setattr", "delattr"}
            and node.args
            and _leaf(node.args[0]) in {"self", "cls"}
        ):
            self._report(node, "validator keeps mutable state")
        if isinstance(target, ast.Attribute):
            if self._validator_reference(target.value):
                self._report(node, "hardcoded validator dispatch")
            if self.validator and target.attr in {
                "register_parameter",
                "register_buffer",
                "add_module",
            }:
                self._report(node, "validator registers state")
            if (
                not self.validator
                and _leaf(target.value) == "torch"
                and target.attr in {"_assert", "_assert_async", "_check"}
            ):
                self._report(node, "inline tensor contract")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self.validator:
            self._check_writes(node)
            decorators = _decorator_names(node)
            if (
                node.name in {"__init__", "__new__"}
                or len(decorators & {"classmethod", "staticmethod"}) != 1
            ):
                self._report(node, "validator method must be static or class-bound")
            if node.name == "validate" and "classmethod" not in decorators:
                self._report(node, "validate must be a class method")
            if "classmethod" in decorators and (
                not node.args.args or node.args.args[0].arg != "cls"
            ):
                self._report(node, "validator class method must dispatch through cls")
            if _check_name(node.name) or any(
                isinstance(child, (ast.Raise, ast.Assert))
                or isinstance(child, ast.Call)
                and _check_name(_leaf(child.func))
                for child in ast.walk(node)
            ):
                if not _none(node.returns):
                    self._report(node, "validation must be annotated -> None")
                for statement in ast.walk(node):
                    if isinstance(statement, (ast.Yield, ast.YieldFrom)) or (
                        isinstance(statement, ast.Return)
                        and statement.value is not None
                        and not _none(statement.value)
                    ):
                        self._report(
                            statement, "validation returns an operational result"
                        )
        elif _checks_only(node) and not _delegates(node):
            self._report(node, "validation method outside a validator")
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Raise(self, node: ast.Raise) -> None:
        if self.validator or node.exc is None:
            return
        scope = self.parents[node]
        guarded = False
        while not isinstance(
            scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)
        ):
            if isinstance(scope, ast.ExceptHandler):
                return
            guarded |= isinstance(scope, (ast.If, ast.match_case))
            scope = self.parents[scope]
        if (
            guarded
            or isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(
                isinstance(child, ast.Return)
                and child.lineno < node.lineno
                and isinstance(self.parents[child], (ast.If, ast.match_case))
                for child in ast.walk(scope)
            )
        ):
            self._report(node, "inline contract outside a validator")

    def visit_Assert(self, node: ast.Assert) -> None:
        if not self.validator and (node.msg is not None or not _narrowing(node.test)):
            self._report(node, "inline assertion contract")
        self.generic_visit(node)


class TestValidationOwnership(unittest.TestCase):
    def test_all_emperor_contracts(self) -> None:
        sources = {
            path.relative_to(PROJECT_ROOT): ast.parse(
                path.read_text(), filename=str(path)
            )
            for path in sorted(EMPEROR_ROOT.rglob("*.py"))
        }
        owners = _validator_owners(list(sources.values()))
        violations = [
            issue
            for path, tree in sources.items()
            for issue in ValidationOwnership.inspect(path, tree, owners)
        ]
        self.assertEqual(violations, [])

    def test_class_checks_and_inherited_dispatch_are_allowed(self) -> None:
        validator = (
            "class SizeValidator:\n"
            "    @classmethod\n"
            "    def validate(cls, value) -> None:\n"
            "        cls.validate_width(value)\n"
            "    @staticmethod\n"
            "    def validate_width(value) -> None:\n"
            "        if value is None:\n"
            "            return\n"
            "        if value < 1:\n"
            "            raise ValueError('width')\n"
            "    @staticmethod\n"
            "    def is_active(value) -> bool:\n"
            "        return bool(value)\n"
        )
        for path in (
            "validation.py",
            "_config_validation.py",
            "_validation/topic.py",
            "validation/common.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(ValidationOwnership.check(Path(path), validator), [])
        component = (
            "class Owner:\n"
            "    VALIDATOR = SizeValidator\n"
            "    def validate(self) -> None:\n"
            "        self.VALIDATOR.validate(self.value)\n"
            "class Specialized(Owner[Config]):\n"
            "    def ensure_tracking(self):\n"
            "        try:\n"
            "            self.attach()\n"
            "        except Exception:\n"
            "            self.clear()\n"
            "            raise\n"
            "    def check_progress(self):\n"
            "        self.VALIDATOR.validate_width(self.width)\n"
            "        self.steps += 1\n"
            "    def read(self, file):\n"
            "        try:\n"
            "            return file.read()\n"
            "        except OSError as error:\n"
            "            raise RuntimeError('read failed') from error\n"
            "    def rows(self, archive):\n"
            "        for entry in archive:\n"
            "            yield entry\n"
            "            return\n"
            "        raise FileNotFoundError('missing rows')\n"
            "    def select(self, value):\n"
            "        assert value is not None and isinstance(value, int)\n"
            "        return value\n"
            "    def compute(self):\n"
            "        raise NotImplementedError\n"
        )
        self.assertEqual(ValidationOwnership.check(Path("model.py"), component), [])

    def test_check_rejects_misplaced_or_stateful_validators(self) -> None:
        cases = {
            "validator outside": ("component.py", "class SizeValidator: pass"),
            "method must be static": (
                "validation.py",
                "class SizeValidator:\n    def __init__(self): pass",
            ),
            "validator keeps mutable state": (
                "validation.py",
                "class SizeValidator:\n    @classmethod\n    def validate(cls) -> None: cls.last = 0",
            ),
            "validate must be a class": (
                "validation.py",
                "class SizeValidator:\n    @staticmethod\n    def validate() -> None: pass",
            ),
            "validation must be annotated": (
                "validation.py",
                "class SizeValidator:\n    @staticmethod\n    def validate_width(x): pass",
            ),
            "validation returns": (
                "validation.py",
                "class SizeValidator:\n    @staticmethod\n    def validate_width(x) -> None: return x",
            ),
            "validator instantiation": (
                "component.py",
                "class Owner: VALIDATOR = SizeValidator()",
            ),
            "hardcoded validator dispatch": (
                "component.py",
                "from checks import SizeValidator as Size\nclass Owner:\n    def forward(self): Size.validate(1)",
            ),
            "hardcoded owner dispatch": (
                "component.py",
                "class Owner:\n    VALIDATOR = SizeValidator\n    def forward(self): Owner.VALIDATOR.validate(1)",
            ),
            "missing owner validator": (
                "component.py",
                "class Owner:\n    def forward(self): self.VALIDATOR.validate(1)",
            ),
            "must refer to a validator class": (
                "component.py",
                "class Owner: VALIDATOR = None",
            ),
            "validation method outside": (
                "component.py",
                "class Owner:\n    def __validate_shape(self): self.target.validate(1)",
            ),
            "inline contract": (
                "component.py",
                "class Owner:\n    def run(self,x):\n        if x < 1: raise RuntimeError('width')",
            ),
            "modifies caller input": (
                "validation.py",
                "class SizeValidator:\n    @staticmethod\n    def validate_width(cfg) -> None: cfg.width = 3",
            ),
            "inline tensor contract": (
                "component.py",
                "class Owner:\n    def forward(self, x): torch._assert(x.ndim == 2, 'bad rank')",
            ),
            "registers state": (
                "validation.py",
                "class SizeValidator:\n    @classmethod\n    def validate(cls) -> None: cls.register_buffer('cache', None)",
            ),
            "validator subclass": (
                "validation.py",
                "class UnnamedChecks(ValidatorBase): pass",
            ),
            "must dispatch through cls": (
                "validation.py",
                "class SizeValidator:\n    @classmethod\n    def validate(self) -> None: pass",
            ),
            "inline assertion": (
                "component.py",
                "class Owner:\n    def run(self,x): assert x.ndim == 2",
            ),
        }
        for reason, (path, source) in cases.items():
            with self.subTest(reason=reason):
                violations = ValidationOwnership.check(Path(path), source)
                self.assertTrue(
                    any(reason in issue for issue in violations), violations
                )

    def test_unbound_dispatch_aliases_and_mutable_state_are_rejected(self) -> None:
        for declaration in (
            "class SizeValidator:\n    cache = []",
            "class SizeValidator:\n    @staticmethod\n    def validate_width(tensor) -> None: tensor.zero_()",
            "class SizeValidator:\n    @staticmethod\n    def validate_width(mapping) -> None: mapping['width'] = 1",
            "class SizeValidator:\n    @classmethod\n    def validate(cls) -> None: cls.CACHE.append(0)",
            "class SizeValidator:\n    @classmethod\n    def validate(cls) -> None: cls.CACHE[0] = 1",
            "class SizeValidator:\n    @classmethod\n    def validate(cls) -> None: setattr(cls, 'last', 1)",
            "class SizeValidator:\n    @classmethod\n    def validate(cls) -> None: yield 1",
            "class SizeValidator:\n    @staticmethod\n    def enforce(x):\n        if x: raise ValueError\n        return x",
            "class Model(nn.Module):\n    def forward(self): self.VALIDATOR.validate(self)",
            "class Model:\n    def forward(self): self.VALIDATOR = SizeValidator",
            "class Model:\n    def check_shape(self, x): assert x is not None",
            "class Model:\n    def forward(self, x): assert x.valid",
            "class Model:\n    def forward(self, x):\n        if x: return x\n        raise ValueError",
            "class Parent: VALIDATOR = SizeValidator\nclass Model(Parent):\n    def forward(self): Parent.VALIDATOR.validate(self)",
            "Alias = tools.SizeValidator\nvalidator = Alias()",
            "from tools import SizeValidator as Size\nAlias = Size\nAlias.validate(0)",
        ):
            with self.subTest(declaration=declaration):
                self.assertTrue(
                    ValidationOwnership.check(Path("validation.py"), declaration)
                )
