"""Freezing the test split.

The test split is only an honest measurement if (a) its scenarios are exactly the ones named
in docs/results/PREREGISTRATION.md, and (b) the code that runs on it is a tagged, committed
version, so anyone can check out the tag and get the same numbers. This module computes the
scenario hash and checks both conditions. `investigator.bench` refuses `--split test` (and
`--split all`) unless they hold.

    uv run python -m benchmark.freeze            # print the hash of the test split
"""
import argparse
import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from target_app import runtime  # noqa: F401  (must come before anything that imports faiss)

PREREG_PATH = Path("docs/results/PREREGISTRATION.md")
HASH_LINE = re.compile(r"^test_scenarios_sha256:\s*([0-9a-f]{64})\s*$", re.MULTILINE)


def scenario_set_hash(directory: str | Path, split: str = "test") -> tuple[str, int]:
    """sha256 over the name and exact bytes of every scenario file in one split, in name order.
    Any change to any test scenario (a number, a label, a file added or removed) changes it."""
    from investigator.runner import (
        load_scenarios,  # local import: keeps this module light
    )

    ids = {s.scenario_id for s in load_scenarios(directory, split=split)}
    h = hashlib.sha256()
    for path in sorted(Path(directory).glob("inc-*.json")):
        if path.stem in ids:
            h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest(), len(ids)


def preregistered_hash(path: str | Path = PREREG_PATH) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    m = HASH_LINE.search(p.read_text(encoding="utf-8"))
    return m.group(1) if m else None


@dataclass(frozen=True)
class GitState:
    commit: str | None
    tag: str | None     # a tag pointing exactly at HEAD, if any
    dirty: list[str]    # `git status --porcelain` lines (tracked changes and untracked files)


def git_state(cwd: str | Path = ".") -> GitState:
    def run(*args: str) -> str | None:
        r = subprocess.run(["git", *args], check=False, cwd=cwd, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    status = run("status", "--porcelain")
    return GitState(
        commit=run("rev-parse", "HEAD"),
        tag=run("describe", "--tags", "--exact-match", "HEAD"),
        dirty=[line for line in (status or "").splitlines() if line.strip()]
        if status is not None else ["(not a git repository)"],
    )


def frozen_run_problems(scenarios_dir: str | Path, prereg: str | Path = PREREG_PATH,
                        state: GitState | None = None) -> tuple[list[str], dict]:
    """Everything that stops an honest test run. Empty list = allowed. Also returns the
    provenance to record in the report."""
    state = state or git_state()
    problems: list[str] = []
    if state.dirty:
        shown = "; ".join(state.dirty[:5]) + (" ..." if len(state.dirty) > 5 else "")
        problems.append(f"the working tree is not clean ({shown}). Commit or stash first.")
    if not state.tag:
        problems.append("HEAD is not at a tag. Tag the commit you are about to measure, "
                        "for example: git tag test-run-1")
    expected = preregistered_hash(prereg)
    actual, n = scenario_set_hash(scenarios_dir, "test")
    if expected is None:
        problems.append(f"no 'test_scenarios_sha256:' line found in {prereg}")
    elif expected != actual:
        problems.append(f"the {n} test scenarios hash to {actual[:12]}..., but {prereg} "
                        f"pre-registered {expected[:12]}.... The test split changed after it "
                        "was frozen.")
    provenance = {"git_commit": state.commit, "git_tag": state.tag, "test_scenarios_sha256": actual}
    return problems, provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hash the test split for pre-registration")
    parser.add_argument("--scenarios", default="benchmark/scenarios")
    parser.add_argument("--prereg", default=str(PREREG_PATH))
    args = parser.parse_args(argv)
    digest, n = scenario_set_hash(args.scenarios, "test")
    print(f"test_scenarios_sha256: {digest}  ({n} scenarios)")
    expected = preregistered_hash(args.prereg)
    if expected is None:
        print(f"{args.prereg} has no hash line yet; paste the line above into it.")
    else:
        print("matches the pre-registration" if expected == digest
              else f"DOES NOT MATCH the pre-registration ({expected})")
    return 0 if expected in (None, digest) else 1


if __name__ == "__main__":
    raise SystemExit(main())
