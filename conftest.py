import os
import shutil
import uuid
from pathlib import Path

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("RUN_BROWSER_TESTS") == "1":
        return

    skip_browser = pytest.mark.skip(
        reason="Set RUN_BROWSER_TESTS=1 to run Selenium UI tests in a browser-capable environment."
    )
    for item in items:
        if "test_ui" in item.nodeid:
            item.add_marker(skip_browser)


@pytest.fixture
def tmp_path():
    root = Path(__file__).resolve().parent / ".pytest_tmp_local"
    root.mkdir(exist_ok=True)
    path = root / uuid.uuid4().hex
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
