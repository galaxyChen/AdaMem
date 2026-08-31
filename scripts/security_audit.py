#!/usr/bin/env python3
"""Fail if the public artifact contains likely secrets or internal endpoints."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".git"}
SKIP_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".pyc", ".sqlite"}
FORBIDDEN_NAMES = {".env", "id_rsa", "id_ed25519", "credentials.json"}
PATTERNS = {
    "private filesystem path": re.compile(r"/(?:apdcephfs|root|home/[^/]+|Users/[^/]+)/"),
    "internal domain or gateway": re.compile(
        "".join(["(?:git\\.", "woa\\.com|infer", "proxy|taiji[_-]?proxy)"]),
        re.I,
    ),
    "common API secret": re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|AKID[A-Za-z0-9]{12,}|AIza[A-Za-z0-9_-]{20,})"),
    "literal bearer token": re.compile(r"Bearer\s+(?!\{|<|replace)[A-Za-z0-9._~-]{16,}"),
    "assigned credential": re.compile(
        r"(?:API_KEY|ACCESS_TOKEN|SECRET_KEY)\s*=\s*[\"'](?!<|replace|your-)[^\"']{8,}[\"']"
    ),
}
URL_PATTERN = re.compile(r"https?://[^\s\"'<>)}]+")
ALLOWED_PUBLIC_HOSTS = {
    "github.com",
    "creativecommons.org",
    "your-chat-provider.example",
    "your-embedding-provider.example",
}


def main() -> int:
    findings = []
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        if path.name in FORBIDDEN_NAMES:
            findings.append((path, "credential filename", path.name))
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append((path, label, f"line {line}: {match.group(0)[:80]}"))
        for match in URL_PATTERN.finditer(text):
            value = match.group(0).rstrip(".,;")
            host = value.split("://", 1)[1].split("/", 1)[0].split(":", 1)[0]
            if host not in ALLOWED_PUBLIC_HOSTS:
                line = text.count("\n", 0, match.start()) + 1
                findings.append(
                    (path, "unapproved URL host", f"line {line}: {host}")
                )
    if findings:
        print("Security audit FAILED:")
        for path, label, detail in findings:
            print(f"- {path.relative_to(ROOT)}: {label}: {detail}")
        return 1
    print("Security audit passed: no likely secrets or internal endpoints found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
