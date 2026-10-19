"""Audit publishable paths and secret signatures without printing matched content."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess


ROOT_FILES = {".gitignore", "README.md", "METHODOLOGY_ALIGNMENT.md", "pyproject.toml",
              "RELEASE.json", "MANIFEST.sha256"}
SIGNATURES = {
    "credential-token": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16})\b"),
    "private-key": re.compile(r"^-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----$", re.M),
    "personal-local-path": re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)[A-Za-z0-9_.-]+[/\\][^\s\"']*"),
    "credential-value": re.compile(r"(?i)[\"']?(?:api[_-]?key|access[_-]?token|password|client[_-]?secret)[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_+/=-]{16,}[\"']"),
}


def allowed_path(name: str) -> bool:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return False
    if name in ROOT_FILES or name in {"configs/default.yaml", "data/README.md", "data/input/.gitkeep"}:
        return True
    if path.parts[0] == "src":
        return len(path.parts) == 3 and path.parts[1] == "hdrag" and path.suffix == ".py"
    if path.parts[0] == "tests":
        return len(path.parts) == 2 and path.suffix == ".py"
    if path.parts[0] == "scripts":
        return len(path.parts) == 2 and (path.suffix == ".py" or path.name == "README.md")
    return False


def audit_content(name: str, content: bytes) -> list[str]:
    errors = []
    if not allowed_path(name):
        errors.append("unapproved-public-path")
    try:
        value = content.decode("utf-8")
    except UnicodeDecodeError:
        return errors + ["non-text-content"]
    if "\x00" in value:
        errors.append("binary-content")
    for label, expression in SIGNATURES.items():
        if expression.search(value):
            errors.append(label)
    return errors


def public_paths(root: Path, staged: bool) -> list[str]:
    command = ["git", "ls-files", "-z", "--cached"]
    if not staged:
        command.extend(["--others", "--exclude-standard"])
    output = subprocess.check_output(command, cwd=root)
    return sorted(set(item.decode("utf-8") for item in output.split(b"\0") if item))


def audit_tree(root: Path, staged: bool = False) -> tuple[int, list[tuple[str, list[str]]]]:
    paths = public_paths(root, staged)
    failures = []
    for name in paths:
        path = root / name
        if path.is_symlink():
            errors = ["symbolic-link"]
        elif staged:
            mode = subprocess.check_output(["git", "ls-files", "-s", "--", name], cwd=root).decode().split()[0]
            errors = ["symbolic-link"] if mode == "120000" else audit_content(name, subprocess.check_output(["git", "show", ":" + name], cwd=root))
        else:
            errors = audit_content(name, path.read_bytes()) if path.is_file() else ["missing-file"]
        if errors:
            failures.append((name, errors))
    return len(paths), failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    arguments = parser.parse_args()
    count, failures = audit_tree(Path(__file__).resolve().parents[1], arguments.staged)
    for name, labels in failures:
        print(f"{name}: {', '.join(labels)}")
    if failures:
        raise SystemExit("Public-tree audit failed")
    print(f"Public-tree audit passed for {count} files")
