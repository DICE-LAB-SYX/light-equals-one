from __future__ import annotations

from collections.abc import Generator
import sys

import pytest

sys.dont_write_bytecode = True
from tests import evidence


def pytest_collection_finish(session: pytest.Session) -> None:
    if not session.config.option.collectonly:
        evidence.prefetch()  # everything is measured at the same time while the first pane waits

def pytest_runtest_setup() -> None:
    evidence.NOTES.clear()

@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport() -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.when == "call" and evidence.NOTES:
        report.user_properties.append(("measured", "; ".join(evidence.NOTES)))
    return report
