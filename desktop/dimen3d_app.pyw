"""DIMEN3D native Windows desktop application launcher.

Starts the single-process FastAPI backend (serving both /api and the built React + Three.js UI)
and opens DIMEN3D in a dedicated native app window (no address bar, no browser tabs).
"""
from __future__ import annotations

import ctypes
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
LOG_DIR = BACKEND_DIR / "data"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "desktop.log"
SERVER_LOG_FILE = LOG_DIR / "desktop_server.log"

# CRITICAL: under pythonw.exe (no console window), sys.stdout and sys.stderr are None!
# Redirect them immediately so uvicorn/logging/libraries never crash calling .isatty() or .write().
if sys.stdout is None:
    sys.stdout = open(SERVER_LOG_FILE, "a", encoding="utf-8", buffering=1)
if sys.stderr is None:
    sys.stderr = open(SERVER_LOG_FILE, "a", encoding="utf-8", buffering=1)

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("dimen3d_desktop")

# Ensure backend package is importable
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _show_error(title: str, msg: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, msg, title, 0x10)  # MB_ICONERROR
    except Exception:
        pass


def _is_dimen3d_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/system/health", timeout=0.8) as resp:
            if resp.status == 200:
                body = resp.read().decode("utf-8", errors="ignore")
                return '"DIMEN3D"' in body
    except Exception:
        return False
    return False


def _find_free_port(preferred: int = 8001) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def _find_app_browser() -> str | None:
    """Locate Edge or Chrome for isolated native --app= window mode with full WebGL2 GPU support."""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return str(c)
    return None


def _wait_for_server(port: int, timeout: float = 25.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if _is_dimen3d_running(port):
            return True
        time.sleep(0.25)
    return False


def main() -> None:
    logger.info("Launching DIMEN3D desktop app...")
    os.chdir(str(BACKEND_DIR))

    server = None
    server_thread = None
    server_error: list[str] = []
    port = 8001

    if not _is_dimen3d_running(port):
        port = _find_free_port(8001)
        try:
            import uvicorn
            from app.main import app

            config = uvicorn.Config(
                app=app,
                host="127.0.0.1",
                port=port,
                log_config=None,  # NEVER use uvicorn's TTY formatter under pythonw.exe!
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)

            def _run_server() -> None:
                try:
                    server.run()
                except Exception:
                    err = traceback.format_exc()
                    server_error.append(err)
                    logger.error("Server thread crashed:\n%s", err)

            server_thread = threading.Thread(target=_run_server, daemon=True)
            server_thread.start()
        except Exception:
            err = traceback.format_exc()
            logger.error("Failed to initialize backend:\n%s", err)
            _show_error("DIMEN3D Startup Error", f"Failed to start DIMEN3D backend.\n\nSee log:\n{LOG_FILE}")
            return

        if not _wait_for_server(port, timeout=25.0):
            detail = server_error[0][:400] if server_error else f"Timed out waiting for port {port}."
            logger.error("Backend failed to start on port %d: %s", port, detail)
            _show_error("DIMEN3D Startup Error", f"DIMEN3D backend did not respond on port {port}.\n\nSee log:\n{LOG_FILE}")
            return

    url = f"http://127.0.0.1:{port}"
    logger.info("DIMEN3D ready at %s", url)

    try:
        import webview  # type: ignore

        icon_path = ROOT_DIR / "assets" / "dimen3d.ico"
        webview.create_window(
            "DIMEN3D — AI 2D to 3D CAD Platform",
            url,
            width=1440,
            height=900,
            min_size=(1024, 680),
            background_color="#0b0f17",
        )
        webview.start(icon=str(icon_path) if icon_path.is_file() else None)
    except ImportError:
        browser = _find_app_browser()
        if browser:
            profile_dir = LOG_DIR / "app_window_profile"
            profile_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                browser,
                f"--app={url}",
                "--window-size=1440,900",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-features=TranslateUI",
            ]
            logger.info("Opening native app window via %s", browser)
            launch_t = time.monotonic()
            proc = subprocess.Popen(cmd)
            proc.wait()
            elapsed = time.monotonic() - launch_t
            if elapsed < 5.0 and server_thread is not None:
                # Edge/Chrome handed the --app window off to an already-open browser process and exited immediately.
                # NEVER kill the backend server out from under the open window!
                logger.info(
                    "Browser launcher returned in %.2fs (window delegated to existing browser); keeping server alive.",
                    elapsed,
                )
                server_thread.join()
        else:
            import webbrowser
            webbrowser.open(url)
            if server_thread:
                server_thread.join()

    if server is not None:
        logger.info("Window closed — shutting down DIMEN3D server.")
        server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=3.0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        logger.error("Unhandled launcher exception:\n%s", tb)
        _show_error("DIMEN3D Launcher Error", f"Unexpected error.\n\nSee log:\n{LOG_FILE}")
