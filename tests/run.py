from __future__ import annotations

import ast
import contextlib
from dataclasses import asdict
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Final, final

from common.say import say
from tests.records import Judged, Pane, Verdict

if TYPE_CHECKING:
    import pytest

TESTS: Final[Path] = Path(__file__).resolve().parent
ROOT: Final[Path] = Path(os.environ.get("OPUS_ROOT") or TESTS.parent)
NEEDS: Final[tuple[str, ...]] = ("cv2", "numpy", "pytest", "scipy")
sys.dont_write_bytecode = True

def panes() -> list[Pane]:
    """the tests in the order of test_film.py"""
    src = (TESTS / "test_film.py").read_text(encoding="utf-8")
    titles = {
        src[: m.start()].count("\n") + 1: (int(m[1]), m[2], m[3])
        for m in re.finditer(r"^# =+ group (\d+) · (\S+) · (.+)$", src, re.M)
    }
    out: list[Pane] = []
    for f in ast.parse(src).body:
        if not isinstance(f, ast.FunctionDef) or not f.name.startswith("test_"):
            continue
        zh, en = (" ".join(x.split()) for x in (ast.get_docstring(f) or "").split("\n", 1))
        n, title_zh, title_en = titles[max(k for k in titles if k < f.lineno)]
        i = len(out)
        if n != i // 8 + 1:
            raise SystemExit(f"{f.name} is test {i + 1}, but stands under the title of group {n}")
        petal, ring = (i // 5 + 1, i % 5 + 1) if i < 120 else (0, i - 119)
        out.append(
            Pane(
                index=i + 1,
                pane=i,
                petal=petal,
                ring=ring,
                name=f.name,
                zh=zh,
                en=en,
                group=n,
                group_zh=title_zh,
                group_en=title_en,
            )
        )
    if len(out) != 128 or len({q.name for q in out}) != 128:
        raise SystemExit(f"{len(out)} tests, but the window has 128 panes")
    return out

def write_names() -> None:
    ps = panes()
    lines = ",\n".join(json.dumps(asdict(p), ensure_ascii=False) for p in ps)
    _ = (TESTS / "names.txt").write_text("".join(p.name + "\n" for p in ps), encoding="utf-8", newline="\n")
    _ = (TESTS / "names.json").write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")
    say(f"{len(ps)} names written to tests/names.txt and tests/names.json")

@final
class Notary:
    """pytest plugin: writes down what happened to every pane"""

    def __init__(self) -> None:
        self.seen: dict[str, Verdict] = {}
        self.live: bool = sys.stderr.isatty()

    def tell(self, line: str) -> None:
        """to somebody who is watching: one line that is written over again and again"""
        if self.live:
            _ = sys.stderr.write("\r" + line)
            _ = sys.stderr.flush()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when != "call" and not report.failed:
            return
        name = report.nodeid.split("::")[-1]
        measured = next((str(v) for k, v in report.user_properties if k == "measured"), "")
        self.seen[name] = Verdict(
            outcome="passed" if report.passed else "failed",
            seconds=round(report.duration, 3),
            measured=measured,
            why=self.complaint(report) if report.failed else "",
        )
        self.tell(f"{len(self.seen):3d} {'●' if report.passed else '✗'} {name:<48}")

    @staticmethod
    def complaint(report: pytest.TestReport) -> str:
        from _pytest._code.code import ExceptionRepr

        r = report.longrepr
        said = r.reprcrash.message if isinstance(r, ExceptionRepr) and r.reprcrash else str(r)
        return re.sub(r"^([\w.]+\.)?(AssertionError|Missing): ", "", said).strip()

def summary(judged: list[Judged], film: Path, seconds: float) -> str:
    """the report, to be read"""
    lit = sum(q.verdict.outcome == "passed" for q in judged)
    ls = [f"作品第 5.6 号 · Op. 5.6      {film}", f"{lit} / {len(judged)} tests passed in {seconds:.1f} s", ""]
    for n in sorted({q.pane.group for q in judged}):
        group = [q for q in judged if q.pane.group == n]
        row = {q.pane.pane % 8: "●" if q.verdict.outcome == "passed" else "✗" for q in group}
        title = f"{group[0].pane.group_zh} {group[0].pane.group_en}"
        ls.append(f"  {n:2d}  {' '.join(row.get(r, '·') for r in range(8))}   {title}")
    for q in judged:
        p, v = q.pane, q.verdict
        if v.outcome == "passed":
            continue
        why = " ".join(v.why.split("\n")[0].split())
        where = f"petal {p.petal}, ring {p.ring}" if p.petal else f"heart, pane {p.ring}"
        ls += ["", f"✗ {p.name}   ({where})", f"    {p.en}", f"    {why[:300]}"]
        if v.measured:
            ls.append(f"    measured: {v.measured[:400]}")
    return "\n".join(ls) + "\n"

def main(argv: list[str]) -> int:
    for s in (sys.stdout, sys.stderr):
        if isinstance(s, io.TextIOWrapper):
            s.reconfigure(encoding="utf-8", errors="replace")
    if "--names" in argv:
        write_names()
        return 0
    if gone := [n for n in NEEDS if not find_spec(n)]:
        own = ROOT / ".venv" / "Scripts" / "python.exe"
        own = own if own.exists() else TESTS.parent / ".venv" / "Scripts" / "python.exe"
        if not own.exists() or Path(sys.executable).resolve() == own.resolve():
            raise SystemExit(f"not installed: {', '.join(gone)}")
        return subprocess.run([str(own), "-m", "tests.run", *argv]).returncode
    if argv and not argv[0].startswith("-"):
        os.environ["FILM"] = str(Path(argv.pop(0)).resolve())

    import pytest

    book, t, talk = Notary(), time.time(), io.StringIO()
    with contextlib.redirect_stdout(talk):
        status = pytest.main(
            ["-q", "--tb=line", "-p", "no:cacheprovider", "-W", "ignore", str(TESTS / "test_film.py"), *argv],
            plugins=[book],
        )
    seconds = time.time() - t
    if status not in (0, 1) or not book.seen:
        say(talk.getvalue()[-3000:])
        return int(status) or 2

    from tests import evidence  # it looks for the film named above

    judged = [Judged(p, book.seen[p.name]) for p in panes() if p.name in book.seen]
    lit = sum(q.verdict.outcome == "passed" for q in judged)
    try:
        key = evidence.film_file().key
    except AssertionError:
        key = None
    report = {
        "film": str(evidence.FILM),
        "film_key": key,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passed": lit,
        "failed": len(judged) - lit,
        "seconds": round(seconds, 1),
        "measuring": evidence.TIMES,
        "panes": [asdict(q.pane) | asdict(q.verdict) for q in judged],
    }
    out = Path(os.environ.get("REPORT") or TESTS / "report.json")
    _ = out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    text = summary(judged, evidence.FILM, seconds)
    _ = out.with_suffix(".txt").write_text(text, encoding="utf-8")
    book.tell(" " * 60 + "\r")
    say(text)
    return 0 if lit == len(judged) else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
