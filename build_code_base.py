#!/usr/bin/env python3
"""
Build a single 'code_base.txt' file that includes:
1) A filtered directory tree for the given root.
2) The path, filename, and FULL contents of each included text-like file.

Skips:
- JSON files
- Common database/binary/data formats (configurable below)
- Hidden directories and heavy vendor dirs (.git, node_modules, venv, etc.)
- Files above a size cap (default 1 MB) unless you override it

Usage:
  python build_code_base.py
  python build_code_base.py /path/to/project
  python build_code_base.py -o my_codebase.txt /path/to/project
  python build_code_base.py --max-bytes 0 /path/to/project   # no size cap (dangerous)
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

# Extensions to exclude explicitly (lowercase)
EXCLUDED_EXTS = {
    # primary ask
    ".json",

    # common DB / data-store formats
    ".db", ".sqlite", ".sqlite3", ".mdb", ".accdb",
    ".parquet", ".feather", ".orc",

    # other bulky/binary formats you likely don't want in a text dump
    ".lock", ".bin", ".dat",

    # archives/media/office (we also detect non-text later)
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".ico", ".tif", ".tiff",
    ".mp3", ".wav", ".flac", ".mp4", ".mov", ".avi", ".mkv",
    ".pdf", ".ppt", ".pptx", ".doc", ".docx", ".xls", ".xlsx",
}

# Directories to skip entirely
EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", ".idea", ".vscode",
    "node_modules", "venv", ".venv", ".mypy_cache",
    "__pycache__", "dist", "build", ".next", ".parcel-cache",
}

DEFAULT_MAX_BYTES = 1_000_000  # 1 MB per file cap


def seems_text(bytes_sample: bytes) -> bool:
    """Heuristic: consider a file text if it has no NUL bytes and most bytes are printable/whitespace."""
    if b"\x00" in bytes_sample:
        return False
    printable = set(range(32, 127)) | {9, 10, 13, 10}  # tab, CR, LF
    non_printable = sum(b not in printable for b in bytes_sample)
    return non_printable / max(1, len(bytes_sample)) < 0.30


def read_text_safely(path: Path, max_bytes: int) -> Optional[str]:
    """
    Try to read a file as text. Returns None if it looks binary/too large/unreadable.
    max_bytes==0 means no cap (be careful).
    """
    try:
        size = path.stat().st_size
        if max_bytes and size > max_bytes:
            return None
    except OSError:
        return None

    try:
        with path.open("rb") as f:
            head = f.read(8192)
            if not seems_text(head):
                return None
            remainder = b""
            if not max_bytes:
                remainder = f.read()
            else:
                to_read = max(0, max_bytes - len(head))
                remainder = f.read(to_read)
        data = head + remainder
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return data.decode("latin-1", errors="replace")
    except Exception:
        return None


def should_skip_file(path: Path) -> bool:
    return path.suffix.lower() in EXCLUDED_EXTS


def write_tree(out, root: Path) -> None:
    out.write("# DIRECTORY TREE (filtered)\n")
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune excluded dirs & hidden dirs
        dirnames[:] = [
            d for d in dirnames
            if d not in EXCLUDED_DIRS and not d.startswith(".")
        ]
        rel_dir = Path(dirpath).relative_to(root) if Path(dirpath) != root else Path(".")
        out.write(f"{rel_dir}/\n")
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            p = Path(dirpath) / name
            if should_skip_file(p):
                continue
            out.write(f"  └─ {name}\n")
    out.write("\n\n")


def walk_project(root: Path, out_path: Path, max_bytes: int) -> None:
    files_written = 0
    skipped_nontext = 0
    skipped_ext = 0
    skipped_size = 0
    skipped_perm = 0

    with out_path.open("w", encoding="utf-8") as out:
        out.write("# CODE BASE SNAPSHOT\n")
        out.write(f"# Root: {root.resolve()}\n\n")

        write_tree(out, root)

        out.write("# FILE CONTENTS (filtered)\n\n")
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in EXCLUDED_DIRS and not d.startswith(".")
            ]

            for name in sorted(filenames):
                if name.startswith("."):
                    continue
                p = Path(dirpath) / name

                try:
                    if p.is_symlink():
                        continue
                except OSError:
                    continue

                if should_skip_file(p):
                    skipped_ext += 1
                    continue

                try:
                    text = read_text_safely(p, max_bytes=max_bytes)
                except PermissionError:
                    skipped_perm += 1
                    continue

                if text is None:
                    # differentiate probable reasons:
                    try:
                        if max_bytes and p.stat().st_size > max_bytes:
                            skipped_size += 1
                        else:
                            skipped_nontext += 1
                    except Exception:
                        skipped_nontext += 1
                    continue

                rel_path = p.relative_to(root)
                out.write(
                    "============================================================\n"
                    f"FILE: {rel_path}\n"
                    f"NAME: {p.name}\n"
                    f"PATH: {p.resolve()}\n"
                    "------------------------------------------------------------\n"
                )
                out.write(text)
                out.write("\n\n")
                files_written += 1

        out.write(
            "\n# SUMMARY\n"
            f"Included files: {files_written}\n"
            f"Skipped by extension: {skipped_ext}\n"
            f"Skipped as non-text: {skipped_nontext}\n"
            f"Skipped by size cap: {skipped_size}\n"
            f"Skipped for permission: {skipped_perm}\n"
        )

    print(f"Wrote {files_written} files into: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a combined 'code_base.txt' from a project directory."
    )
    parser.add_argument(
        "root", nargs="?", default=".", help="Root directory to scan (default: current directory)."
    )
    parser.add_argument(
        "-o", "--output", default="code_base.txt", help="Output filename (default: code_base.txt)."
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help=f"Per-file size cap in bytes (default: {DEFAULT_MAX_BYTES}; 0 = no cap).",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists() or not root.is_dir():
        print(f"Error: '{root}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output).resolve()
    try:
        walk_project(root, out_path, max_bytes=args.max_bytes)
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()