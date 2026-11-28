#!/usr/bin/env python3
"""Fail if a tree that is about to be published could contain AI-READI data.

Part of the SSM-CGM-Stream demo. The architecture is SSM-CGM-Stream by Shakson
Isaac (Isaac, Collin and Patel, arXiv:2510.04386).

Runs in the pre-commit hook and in CI of the public repository, and once on the
VM before the first push. Checks every file under --root (``.git`` excluded):

1. Every file is on the allowlist (PUBLIC_FILES.txt). Data-like extensions
   (.parquet .csv .tsv .npz .npy .pkl .pickle .json .feather .pt .ckpt .h5 .ipynb)
   must be listed by exact path, never by glob.
2. No file above 10 MB, except the model bundle.
3. No absolute path (home, Users, mnt or root directories, gs URLs, Windows drives) in any file,
   including inside binary files, zip members (torch bundles) and npz arrays.
4. No participant-id-shaped token in a file name, in a whole string value of a
   data file, or in text near a participant word (participant, pid, subject,
   patient, person). With --real-ids (VM only), any exact real id in a
   participant context fails too, and context-free exact matches are counted
   for review (their values are never printed).
5. No column name that exists only in the raw AI-READI panel or static table, and
   no data-layout file name (denylist below).

Exit code 0 means clean. Findings print the file path and the rule, never the
matched value when the rule is about ids.
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import re
import sys
import zipfile
from pathlib import Path

DATA_EXT = {".parquet", ".csv", ".tsv", ".npz", ".npy", ".pkl", ".pickle", ".json", ".feather",
            ".pt", ".ckpt", ".h5", ".ipynb"}
TEXT_EXT = {".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".json", ".csv", ".tsv",
            ".html", ".js", ".css", ".sh", ".tex", ".rst", ".ipynb", ""}
MAX_BYTES = 10 * 1024 * 1024
SIZE_EXEMPT = {"model/bundle.pt", "artifacts/bundle.pt"}
# Pattern literals are split so this file does not match its own rules.
ABS_PATH_RE = re.compile(rb"(/" rb"home/|/" rb"Users/|/" rb"mnt/|/" rb"root/|gs:" rb"//"
                         rb"|(?<![A-Za-z0-9])[A-Z]:" rb"\\{1,2}(?:Users|Documents|Data|data)\b)")
# AI-READI participant ids are 4 digits starting with 1, 4 or 7 (derived from the
# schema on the VM without printing ids). Bounded so longer numbers do not match.
PID_RE = re.compile(r"(?<![0-9A-Za-z])[147][0-9]{3}(?![0-9])")
PID_CONTEXT_RE = re.compile(r"(participant|\bpid\b|subject|patient|person)", re.I)
CONTEXT_WINDOW = 40
# Columns that exist only in the raw panel or static table (never in the model's
# feature spec), plus names that reveal the private data layout.
DENYLIST = [
    r"\bparticipants_study_visit" r"_date\b", r"_baseline" r"_date\b", r"_days_to" r"_cgm_start\b",
    r"\b[a-z0-9_]+_n" r"_records\b", r"\b[a-z0-9_]+_value" r"_range\b", r"\bdemo" r"_ancestry\b",
    r"\bdemo_tribal" r"_affiliation\b", r"\bdemo_race_best" r"_represents\b", r"\bdemo_race" r"_other\b",
    r"\bdemo_ethnicity" r"_other\b", r"final_multimodal" r"_dataset_20", r"enriched" r"_multimodal",
    r"experiment_c" r"_split", r"participant_level" r"_metrics", r"__index_level" r"_0__",
]
DENY_RE = re.compile("|".join(DENYLIST))


def load_allowlist(path: Path):
    exact, globs = set(), []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        dest = line.split("<-", 1)[0].strip()
        if any(c in dest for c in "*?["):
            globs.append(dest)
        else:
            exact.add(dest)
    return exact, globs


def blobs(path: Path, data: bytes):
    """Yield (label, bytes) for the file and for members of zip/npz containers."""
    yield "", data
    if path.suffix in {".pt", ".npz", ".zip"} and zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                yield f"::{name}", name.encode() + b"\n" + z.read(name)


def string_values(path: Path, data: bytes):
    """Whole string values in data files (json strings, csv cells, npz/pickle strings)."""
    out = []
    if path.suffix == ".json":
        out += re.findall(r'"((?:[^"\\]|\\.)*)"', data.decode("utf-8", "ignore"))
    elif path.suffix in {".csv", ".tsv"}:
        sep = "," if path.suffix == ".csv" else "\t"
        for row in data.decode("utf-8", "ignore").splitlines():
            out += [c.strip().strip('"') for c in row.split(sep)]
    else:
        # Printable runs inside binaries approximate pickled / npz strings.
        out += [m.decode() for m in re.findall(rb"[ -~]{4,64}", data)]
    return out


def list_files(root: Path):
    """Inside a git work tree, the files git could commit (tracked plus untracked
    and not ignored), so a local .venv or __pycache__ does not count. Elsewhere,
    such as an unzipped archive, every file."""
    import subprocess
    if (root / ".git").exists():
        out = subprocess.run(["git", "ls-files", "-z", "-co", "--exclude-standard"], cwd=root,
                             capture_output=True, check=True).stdout.decode()
        return sorted(root / rel for rel in out.split("\0") if rel and (root / rel).is_file())
    return sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.relative_to(root).parts)


def check(root: Path, allowlist: Path, real_ids=None):
    exact, globs = load_allowlist(allowlist)
    findings, review = [], {}
    files = list_files(root)
    for p in files:
        rel = p.relative_to(root).as_posix()
        ext = p.suffix.lower()
        on_list = rel in exact or (ext not in DATA_EXT and any(fnmatch.fnmatch(rel, g) for g in globs))
        if not on_list:
            findings.append((rel, "not on allowlist" + (" (data-like files need an exact entry)" if ext in DATA_EXT else "")))
        size = p.stat().st_size
        if size > MAX_BYTES and rel not in SIZE_EXEMPT:
            findings.append((rel, f"file is {size / 1e6:.1f} MB (> 10 MB)"))
        if PID_RE.search(p.name):
            findings.append((rel, "file name contains a participant-id-shaped token"))
        data = p.read_bytes()
        for label, blob in blobs(p, data):
            if ABS_PATH_RE.search(blob):
                findings.append((rel + label, "absolute path"))
            text = blob.decode("utf-8", "ignore")
            m = DENY_RE.search(text)
            if m:
                findings.append((rel + label, f"denylisted raw-panel or data-layout name '{m.group(0)}'"))
            if ext in TEXT_EXT or label:
                for hit in PID_RE.finditer(text):
                    lo, hi = max(0, hit.start() - CONTEXT_WINDOW), hit.end() + CONTEXT_WINDOW
                    if PID_CONTEXT_RE.search(text[lo:hi]):
                        findings.append((rel + label, "participant-id-shaped token near a participant word"))
                        break
            if real_ids:
                toks = set(PID_RE.findall(text)) & real_ids
                ctx = [t for t in toks if any(PID_CONTEXT_RE.search(text[max(0, m.start() - CONTEXT_WINDOW):m.end() + CONTEXT_WINDOW])
                                              for m in re.finditer(rf"(?<![0-9A-Za-z]){t}(?![0-9])", text))]
                if ctx:
                    findings.append((rel + label, f"{len(ctx)} real participant id(s) in a participant context"))
                elif toks:
                    review[rel + label] = len(toks)
        if ext in DATA_EXT and ext not in {".ipynb"}:
            if any(PID_RE.fullmatch(v) for v in string_values(p, data)):
                findings.append((rel, "a whole string value in a data file is participant-id-shaped"))
    return files, findings, review


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--allowlist", default=None, help="default: <root>/PUBLIC_FILES.txt")
    ap.add_argument("--real-ids", default=None,
                    help="VM only: a file with one real participant id per line (never commit it)")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    allow = Path(args.allowlist) if args.allowlist else root / "PUBLIC_FILES.txt"
    real = set(Path(args.real_ids).read_text().split()) if args.real_ids else None
    files, findings, review = check(root, allow, real)
    for rel, why in findings:
        print(f"FAIL {rel}: {why}")
    for rel, n in sorted(review.items()):
        print(f"REVIEW {rel}: {n} distinct token(s) equal to real ids with no participant context")
    print(f"checked {len(files)} files: {len(findings)} failure(s), {len(review)} file(s) to review")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
