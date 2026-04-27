import sys
import os
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread

# Absolute path to workspace root
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from browser_rotator import get_driver
import time
from selenium.webdriver.common.by import By

PORT = 8082


class QuietHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).resolve().parent.parent), **kwargs)

    def log_message(self, format, *args):
        pass


@pytest.fixture(scope="module")
def base_url():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), QuietHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{PORT}/index.html'
    finally:
        server.shutdown()
        server.server_close()

def test_nma_shock_ui_integrity(base_url):
    driver = get_driver()
    
    try:
        driver.get(base_url)
        time.sleep(5)
        
        # Check Browser Logs
        logs = driver.get_log('browser')
        if logs:
            print("--- Browser Logs ---")
            for entry in logs:
                print(f"{entry['level']}: {entry['message']}")
        
        cards = driver.find_elements(By.CLASS_NAME, 'card')
        print(f"DEBUG: Found {len(cards)} cards")
        
        assert len(cards) == 186, f"Expected 186 treatments, got {len(cards)}"
        print("  PASS: NMA Quantum Shock UI Integrity Audit")
        
    finally:
        driver.quit()

if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
