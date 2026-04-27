import os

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
