#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VENV_ROOT = REPOSITORY_ROOT / "torchenv"
SETUP_MARKER = VENV_ROOT / ".emperor-setup.json"
PINNED_PIP_VERSION = "26.1.2"
SUPPORTED_PYTHON = (3, 13)
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYTORCH_CUDA_130_INDEX = "https://download.pytorch.org/whl/cu130"
PYTORCH_CUDA_126_INDEX = "https://download.pytorch.org/whl/cu126"
SETUP_INPUTS = (
    REPOSITORY_ROOT / "pyproject.toml",
    REPOSITORY_ROOT / "package.json",
    REPOSITORY_ROOT / "package-lock.json",
)
NODE_PROJECTS = (
    (
        REPOSITORY_ROOT,
        REPOSITORY_ROOT / "node_modules" / "pyright" / "package.json",
        "development-tool",
    ),
)


@dataclass(frozen=True, slots=True)
class PlatformSpec:
    os_name: str
    architecture: str
    is_wsl: bool = False

    @property
    def key(self) -> str:
        return f"{self.os_name}-{self.architecture}"


@dataclass(frozen=True, slots=True)
class TorchWheelSource:
    index: str
    build_suffix: str


@dataclass(frozen=True, slots=True)
class ProfilePolicy:
    name: str
    supported_platforms: tuple[str, ...]
    lockfiles: tuple[tuple[str, str], ...]
    torch_sources: tuple[tuple[str, TorchWheelSource], ...]
    expected_torch_version: str
    expected_torchvision_version: str
    expected_cuda_version: str | None
    required_architectures: tuple[str, ...] = ()

    def lockfile(self, platform_key: str) -> str | None:
        return dict(self.lockfiles).get(platform_key)

    def torch_source(self, platform_key: str) -> TorchWheelSource | None:
        return dict(self.torch_sources).get(platform_key)


@dataclass(frozen=True, slots=True)
class TorchBuild:
    version: str
    cuda_version: str | None
    architectures: tuple[str, ...]


PROFILE_POLICIES = {
    "cpu": ProfilePolicy(
        name="cpu",
        supported_platforms=(
            "linux-x86_64",
            "windows-x86_64",
            "macos-arm64",
        ),
        lockfiles=(
            ("linux-x86_64", "python-3.13-linux-x86_64-cpu.txt"),
            ("windows-x86_64", "python-3.13-windows-x86_64-cpu.txt"),
            ("macos-arm64", "python-3.13-macos-arm64-cpu.txt"),
        ),
        torch_sources=(
            (
                "linux-x86_64",
                TorchWheelSource(PYTORCH_CPU_INDEX, "cpu"),
            ),
            (
                "windows-x86_64",
                TorchWheelSource(PYTORCH_CPU_INDEX, "cpu"),
            ),
        ),
        expected_torch_version="2.12.0",
        expected_torchvision_version="0.27.0",
        expected_cuda_version=None,
    ),
    "cuda": ProfilePolicy(
        name="cuda",
        supported_platforms=("linux-x86_64",),
        lockfiles=(("linux-x86_64", "python-3.13-linux-x86_64-cuda.txt"),),
        torch_sources=(
            (
                "linux-x86_64",
                TorchWheelSource(PYTORCH_CUDA_130_INDEX, "cu130"),
            ),
        ),
        expected_torch_version="2.12.0",
        expected_torchvision_version="0.27.0",
        expected_cuda_version="13.0",
    ),
    "cuda-legacy": ProfilePolicy(
        name="cuda-legacy",
        supported_platforms=("linux-x86_64",),
        lockfiles=(
            (
                "linux-x86_64",
                "python-3.13-linux-x86_64-cuda-legacy.txt",
            ),
        ),
        torch_sources=(
            (
                "linux-x86_64",
                TorchWheelSource(PYTORCH_CUDA_126_INDEX, "cu126"),
            ),
        ),
        expected_torch_version="2.12.0",
        expected_torchvision_version="0.27.0",
        expected_cuda_version="12.6",
        required_architectures=("sm_61",),
    ),
}
PROFILE_CHOICES = tuple(PROFILE_POLICIES)


def _normalize_architecture(machine: str) -> str:
    value = machine.lower().replace("-", "_")
    if value in {"x86_64", "amd64"}:
        return "x86_64"
    if value in {"arm64", "aarch64"}:
        return "arm64"
    return value


def detect_platform() -> PlatformSpec:
    system = platform.system().lower()
    os_name = {"darwin": "macos"}.get(system, system)
    architecture = _normalize_architecture(platform.machine())
    is_wsl = False
    if os_name == "linux":
        try:
            release = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8")
        except OSError:
            release = platform.release()
        is_wsl = "microsoft" in release.lower()
    supported = {
        ("linux", "x86_64"),
        ("windows", "x86_64"),
        ("macos", "arm64"),
    }
    if (os_name, architecture) not in supported:
        raise SystemExit(
            "Unsupported platform: "
            f"{platform.system()} {platform.machine()}. Supported targets are "
            "Linux/WSL x86_64, Windows x86_64, and macOS arm64. Intel macOS "
            "has no PyTorch 2.12 wheel for the required Python 3.13 runtime."
        )
    return PlatformSpec(os_name, architecture, is_wsl)


def _profile_policy(profile: str) -> ProfilePolicy:
    try:
        return PROFILE_POLICIES[profile]
    except KeyError as exc:
        choices = ", ".join(repr(choice) for choice in PROFILE_CHOICES)
        raise SystemExit(f"Setup profile must be one of: {choices}.") from exc


def constraint_path(profile: str, spec: PlatformSpec | None = None) -> Path:
    target = spec or detect_platform()
    policy = _profile_policy(profile)
    lockfile = policy.lockfile(target.key)
    if lockfile is None:
        supported_labels = {
            "linux-x86_64": "Linux x86_64",
            "windows-x86_64": "Windows x86_64",
            "macos-arm64": "macOS arm64",
        }
        supported = ", ".join(
            supported_labels.get(platform_key, platform_key)
            for platform_key in policy.supported_platforms
        )
        raise SystemExit(
            f"The {profile} profile is only supported on {supported}; {target.key} "
            "uses the guaranteed CPU profile. Run: mise run setup --profile cpu"
        )
    path = REPOSITORY_ROOT / "constraints" / lockfile
    if not path.is_file():
        raise SystemExit(f"Missing verified constraint file: {path}")
    return path


def venv_python(root: Path = VENV_ROOT, *, os_name: str | None = None) -> Path:
    windows = (os_name == "windows") if os_name else os.name == "nt"
    return root / ("Scripts/python.exe" if windows else "bin/python")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(stream.name, path)


def _constraint_inputs(lock: Path) -> tuple[Path, ...]:
    """Return one constraint file and all recursively included constraints."""

    pending = [lock]
    ordered: list[Path] = []
    seen: set[Path] = set()
    constraints_root = (REPOSITORY_ROOT / "constraints").resolve()
    while pending:
        path = pending.pop(0).resolve()
        if path in seen:
            continue
        try:
            path.relative_to(constraints_root)
        except ValueError as exc:
            raise SystemExit(
                f"Constraint includes must stay under {constraints_root}: {path}"
            ) from exc
        if not path.is_file():
            raise SystemExit(f"Missing included constraint file: {path}")
        seen.add(path)
        ordered.append(path)
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            included = None
            if line.startswith("-c "):
                included = line[3:].strip()
            elif line.startswith("--constraint "):
                included = line.removeprefix("--constraint ").strip()
            elif line.startswith("--constraint="):
                included = line.removeprefix("--constraint=").strip()
            if included:
                pending.append(path.parent / included)
    return tuple(ordered)


def _setup_signature(
    policy: ProfilePolicy | str,
    spec: PlatformSpec,
    lock: Path,
) -> str:
    resolved_policy = _profile_policy(policy) if isinstance(policy, str) else policy
    digest = hashlib.sha256()
    digest.update(
        (f"python=3.13\nplatform={spec.key}\nprofile={resolved_policy.name}\n").encode()
    )
    digest.update(
        json.dumps(
            asdict(resolved_policy),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    digest.update(b"\0")
    for path in (*SETUP_INPUTS, *_constraint_inputs(lock)):
        digest.update(str(path.relative_to(REPOSITORY_ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _venv_version(python: Path) -> tuple[int, int] | None:
    if not python.is_file():
        return None
    completed = subprocess.run(
        [
            str(python),
            "-c",
            "import sys; print(sys.version_info.major, sys.version_info.minor)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    try:
        major, minor = completed.stdout.split()
        return int(major), int(minor)
    except ValueError:
        return None


def _venv_recreation_reason(
    *,
    marker: dict[str, Any] | None,
    profile: str,
    platform_key: str,
    version: tuple[int, int] | None,
) -> str | None:
    if version is not None and version != SUPPORTED_PYTHON:
        return f"Python {version[0]}.{version[1]} is not 3.13"
    if marker is None:
        return None
    if marker.get("profile") != profile or marker.get("platform") != platform_key:
        return "the selected platform/profile changed"
    # Refresh changed dependencies in place. Only Python/platform/profile changes
    # require a different interpreter or binary environment.
    return None


def _remove_owned_venv(reason: str) -> None:
    if not VENV_ROOT.exists():
        return
    if VENV_ROOT.is_symlink():
        raise SystemExit(
            f"Refusing to replace symlink virtual environment: {VENV_ROOT}"
        )
    if not (VENV_ROOT / "pyvenv.cfg").is_file():
        raise SystemExit(
            f"Refusing to replace {VENV_ROOT}: it is not a Python virtual environment."
        )
    print(f"Recreating {VENV_ROOT} ({reason})...")
    shutil.rmtree(VENV_ROOT)


def _run_checked(command: list[str], *, cwd: Path = REPOSITORY_ROOT) -> None:
    completed = subprocess.run(command, cwd=cwd, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def _constraint_version(lock: Path, package: str) -> str | None:
    prefix = f"{package.lower()}=="
    for constraint in _constraint_inputs(lock):
        for line in constraint.read_text(encoding="utf-8").splitlines():
            normalized = line.strip().lower()
            if normalized.startswith(prefix):
                return line.strip().split("==", 1)[1].split(";", 1)[0].strip()
    return None


def _pytorch_install_command(
    python: Path,
    profile: str,
    spec: PlatformSpec,
) -> list[str] | None:
    policy = _profile_policy(profile)
    source = policy.torch_source(spec.key)
    if source is None:
        return None
    return [
        str(python),
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        "--force-reinstall",
        "--no-deps",
        "--index-url",
        source.index,
        f"torch=={policy.expected_torch_version}+{source.build_suffix}",
        (f"torchvision=={policy.expected_torchvision_version}+{source.build_suffix}"),
    ]


def _torch_build_matches_profile(
    profile: str,
    spec: PlatformSpec,
    *,
    torch_version: str,
    cuda_version: str | None,
    architectures: tuple[str, ...] = (),
) -> bool:
    policy = _profile_policy(profile)
    if spec.key not in policy.supported_platforms:
        return False
    if torch_version.split("+", 1)[0] != policy.expected_torch_version:
        return False
    if policy.expected_cuda_version is None:
        if cuda_version is not None:
            return False
        source = policy.torch_source(spec.key)
        if source is None:
            return True
        local_version = torch_version.partition("+")[2].casefold()
        return local_version == source.build_suffix.casefold()
    if cuda_version != policy.expected_cuda_version:
        return False
    return _compiled_architectures_support(
        policy.required_architectures,
        architectures,
    )


def _compute_capability(architecture: str) -> tuple[int, int] | None:
    prefix, separator, digits = architecture.casefold().partition("_")
    if prefix != "sm" or separator != "_" or not digits.isdecimal():
        return None
    if len(digits) < 2:
        return None
    return int(digits[:-1]), int(digits[-1])


def _compiled_architectures_support(
    required: tuple[str, ...],
    compiled: tuple[str, ...],
) -> bool:
    compiled_capabilities = tuple(
        capability
        for architecture in compiled
        if (capability := _compute_capability(architecture)) is not None
    )
    for architecture in required:
        required_capability = _compute_capability(architecture)
        if required_capability is None:
            return False
        required_major, required_minor = required_capability
        if not any(
            compiled_major == required_major and compiled_minor <= required_minor
            for compiled_major, compiled_minor in compiled_capabilities
        ):
            return False
    return True


def _installed_torch_build(python: Path) -> TorchBuild | None:
    source = (
        "import json,torch; "
        "architectures=torch.cuda.get_arch_list(); "
        "architectures=architectures or "
        "((torch._C._cuda_getArchFlags() or '').split() "
        "if torch.version.cuda else []); "
        "print(json.dumps({'version':str(torch.__version__),"
        "'cuda':torch.version.cuda,"
        "'architectures':architectures}))"
    )
    completed = subprocess.run(
        [str(python), "-c", source],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    try:
        payload = json.loads(completed.stdout)
        version = payload["version"]
        cuda_version = payload["cuda"]
        architectures = payload["architectures"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not isinstance(version, str) or not (
        cuda_version is None or isinstance(cuda_version, str)
    ):
        return None
    if not isinstance(architectures, list) or not all(
        isinstance(architecture, str) for architecture in architectures
    ):
        return None
    return TorchBuild(version, cuda_version, tuple(architectures))


def _torch_install_matches_profile(
    python: Path,
    profile: str,
    spec: PlatformSpec,
    lock: Path,
) -> bool:
    policy = _profile_policy(profile)
    build = _installed_torch_build(python)
    expected_torch = _constraint_version(lock, "torch")
    expected_torchvision = _constraint_version(lock, "torchvision")
    if build is None or expected_torch is None or expected_torchvision is None:
        return False
    if expected_torch.split("+", 1)[0] != policy.expected_torch_version:
        return False
    if expected_torchvision.split("+", 1)[0] != policy.expected_torchvision_version:
        return False
    return _torch_build_matches_profile(
        profile,
        spec,
        torch_version=build.version,
        cuda_version=build.cuda_version,
        architectures=build.architectures,
    )


def _dependencies_available(python: Path) -> bool:
    modules = (
        "emperor",
        "filelock",
        "lightning.pytorch",
        "model_runtime",
        "models",
        "pytest",
        "ruff",
        "scipy",
        "torch",
        "torchvision",
    )
    source = (
        "import importlib.util,sys; from pathlib import Path; "
        "local={'emperor','model_runtime','models'}; "
        "missing=[name for name in sys.argv[1:] "
        "if (spec:=importlib.util.find_spec(name)) is None or "
        "(name in local and Path(spec.origin).resolve() != Path.cwd()/'src'/name/'__init__.py')]; "
        "print(','.join(missing)); raise SystemExit(bool(missing))"
    )
    return (
        subprocess.run(
            [str(python), "-I", "-c", source, *modules],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )


def setup(profile: str = "cpu") -> int:
    spec = detect_platform()
    policy = _profile_policy(profile)
    lock = constraint_path(profile, spec)
    if sys.version_info[:2] != SUPPORTED_PYTHON:
        raise SystemExit(
            "Setup requires mise Python 3.13. Run it through "
            "'mise run setup --profile cpu'."
        )
    signature = _setup_signature(policy, spec, lock)
    python = venv_python(os_name=spec.os_name)
    marker = _read_json(SETUP_MARKER)
    version = _venv_version(python)
    recreation_reason = _venv_recreation_reason(
        marker=marker,
        profile=profile,
        platform_key=spec.key,
        version=version,
    )
    if recreation_reason is not None:
        _remove_owned_venv(recreation_reason)
        marker = None
    if not python.is_file():
        print(f"Creating Python 3.13 virtual environment at {VENV_ROOT}...")
        _run_checked([sys.executable, "-m", "venv", str(VENV_ROOT)])

    dependencies_current = (
        marker is not None
        and marker.get("signature") == signature
        and _dependencies_available(python)
        and _torch_install_matches_profile(python, profile, spec, lock)
    )
    if not dependencies_current:
        print("Installing verified binary Python dependencies...")
        _run_checked(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--upgrade",
                f"pip=={PINNED_PIP_VERSION}",
            ]
        )
        pytorch_command = _pytorch_install_command(python, profile, spec)
        if pytorch_command is not None and not _torch_install_matches_profile(
            python, profile, spec, lock
        ):
            _run_checked(pytorch_command)
        _run_checked(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                "--constraint",
                str(lock),
                "--build-constraint",
                str(lock),
                "--editable",
                ".[dev]",
            ]
        )

    npm: str | None = None
    for project_root, installation_proof, label in NODE_PROJECTS:
        dependencies_current = (
            marker is not None
            and marker.get("signature") == signature
            and installation_proof.exists()
        )
        if dependencies_current:
            continue
        if npm is None:
            npm = resolve_executable("npm", windows_name="npm.cmd")
        print(f"Installing locked {label} dependencies...")
        _run_checked([npm, "ci"], cwd=project_root)
    _run_checked([str(python), "-m", "pip", "check"])
    if not _torch_install_matches_profile(python, profile, spec, lock):
        build = _installed_torch_build(python)
        observed = (
            "unavailable"
            if build is None
            else (
                f"{build.version} (CUDA {build.cuda_version}; "
                f"architectures {', '.join(build.architectures) or 'none'})"
            )
        )
        raise SystemExit(
            f"Installed PyTorch build {observed} does not match the {profile} "
            f"profile for {spec.key}."
        )
    _write_json_atomic(
        SETUP_MARKER,
        {
            "architecture": spec.architecture,
            "constraint": str(lock.relative_to(REPOSITORY_ROOT)),
            "platform": spec.key,
            "profile": profile,
            "python": "3.13",
            "signature": signature,
        },
    )
    label = "WSL2/Linux" if spec.is_wsl else spec.key
    print(f"Setup ready: {label}, {profile}, {python}", flush=True)
    return 0


def resolve_executable(name: str, *, windows_name: str | None = None) -> str:
    candidates = [windows_name, name] if os.name == "nt" else [name]
    for candidate in candidates:
        if candidate and (resolved := shutil.which(candidate)):
            return resolved
    expected = windows_name if os.name == "nt" and windows_name else name
    raise SystemExit(f"Required executable not found on PATH: {expected}")


def _require_venv_python() -> Path:
    python = venv_python()
    if not python.is_file():
        raise SystemExit("Emperor is not set up. Run: mise run setup --profile cpu")
    return python


def _run_venv(arguments: list[str]) -> int:
    environment = {
        **os.environ,
        "MPLCONFIGDIR": os.environ.get(
            "MPLCONFIGDIR",
            str(Path(tempfile.gettempdir()) / "emperor-matplotlib"),
        ),
    }
    return subprocess.run(
        [str(_require_venv_python()), *arguments],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
    ).returncode


def _run_runtime_subcommand(arguments: list[str]) -> int:
    command = arguments[0]
    if command == "experiment":
        return _run_venv(["-m", "models.project_cli", *arguments[1:]])
    if command == "test":
        return _run_venv(["-m", "models.project_cli", "test", *arguments[1:]])
    if command == "logs:archive":
        return _run_venv(["-m", "models.project_cli", "logs:archive", *arguments[1:]])
    if command == "python":
        forwarded = arguments[1:]
        if forwarded[:1] == ["--"]:
            forwarded = forwarded[1:]
        return _run_venv(forwarded)
    raise SystemExit(f"Unknown runtime subcommand: {command}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    delegated_commands = {"experiment", "test", "logs:archive", "python"}
    if argv and argv[0] in delegated_commands:
        return argparse.Namespace(command=argv[0], arguments=argv[1:])

    parser = argparse.ArgumentParser(
        description="Set up Emperor or run a command in the project environment."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    setup_parser = subparsers.add_parser("setup")
    setup_parser.add_argument("--profile", choices=PROFILE_CHOICES, default="cpu")
    for name in sorted(delegated_commands):
        # Every token after these command names belongs to the delegated CLI.
        # In particular, argparse must not consume ``--help`` before Emperor,
        # pytest, or the archive command sees it.
        runtime = subparsers.add_parser(name, add_help=False)
        runtime.add_argument("arguments", nargs=argparse.REMAINDER)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command == "setup":
        return setup(args.profile)
    return _run_runtime_subcommand([args.command, *args.arguments])


if __name__ == "__main__":
    raise SystemExit(main())
