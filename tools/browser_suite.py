"""Run selected local Chromium checks against a private, ephemeral workbench."""

import argparse
import multiprocessing as mp
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import closing, contextmanager, suppress
from http.client import HTTPConnection, HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
CHECKS = {
    "multi-image": ("multi_image_check.py", 120),
    "pair": ("pair_check.py", 120),
    "intermediate-cache": ("intermediate_cache_check.py", 120),
    "tiff": ("tiff_check.py", 120),
    "restore": ("packet_restore_check.py", 120),
    "sweep": ("sweep_reports_check.py", 180),
    "workbench": ("browser_check.py", 900),
    "inspection": ("inspection_check.py", 120),
    "step-inspection": ("step_inspection_check.py", 120),
    "profiles": ("line_profile_check.py", 120),
    "segment": ("segment_profile_check.py", 120),
    "region": ("region_inspector_check.py", 120),
    "slider-history": ("slider_history_check.py", 120),
    "step-export": ("step_export_check.py", 120),
    "lines": ("line_report_check.py", 120),
    "circles": ("circle_report_check.py", 120),
    "ellipse": ("ellipse_report_check.py", 120),
    "polar": ("polar_line_check.py", 120),
    "contour-line": ("contour_line_check.py", 120),
    "zero-crossing": ("zero_crossing_check.py", 120),
    "dct-restore": ("dct_restore_check.py", 120),
    "local-normalize": ("local_normalize_check.py", 120),
    "recent-cache": ("recent_cache_check.py", 120),
    "morph-reconstruct": ("morph_reconstruct_check.py", 120),
    "morph-prominence": ("morph_prominence_check.py", 120),
    "detail-enhance": ("detail_enhance_check.py", 120),
    "conversion-metadata": ("conversion_metadata_check.py", 120),
    "flood": ("flood_check.py", 120),
    "rotate": ("rotate_check.py", 120),
    "perspective": ("perspective_check.py", 120),
    "pixel-probe": ("pixel_probe_check.py", 120),
    "nearest-seed": ("nearest_seed_check.py", 120),
    "lens-correct": ("lens_correct_check.py", 120),
    "calibrated-lens": ("calibrated_lens_check.py", 120),
    "operator-search": ("operator_search_check.py", 120),
    "touch-workflow": ("touch_workflow_check.py", 120),
    "recipe-errors": ("recipe_error_check.py", 120),
    "hog": ("hog_check.py", 120),
    "hog-compare": ("hog_compare_check.py", 120),
    "lbp-compare": ("lbp_compare_check.py", 120),
    "contour-fourier": ("contour_fourier_check.py", 120),
    "chessboard": ("chessboard_check.py", 120),
}
DEFAULT = ("restore", "sweep")


def browser_path():
    from playwright.sync_api import sync_playwright

    path = os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
    if not path:
        with sync_playwright() as pw:
            path = pw.chromium.executable_path
    if not Path(path).is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(
            "Chromium not found/executable. Set CHROMIUM_PATH to an installed "
            "browser executable, or explicitly run: python -m playwright install chromium"
        )
    return str(Path(path).resolve())


def serve(sock):
    import uvicorn

    cfg = uvicorn.Config("app:app", host=HOST, proxy_headers=False, log_level="warning")
    with sock:
        uvicorn.Server(cfg).run(sockets=[sock])


def wait_ready(server, port, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not server.is_alive():
            raise RuntimeError(
                f"Local server exited before startup ({server.exitcode})"
            )
        try:
            with closing(HTTPConnection(HOST, port, timeout=0.5)) as client:
                client.request("GET", "/")
                if client.getresponse().status == 200:
                    return
        except (OSError, HTTPException):
            pass
        time.sleep(0.1)
    raise RuntimeError("Local server startup timed out")


@contextmanager
def local_server():
    # Pass the actual bound socket, not a probed 'available port' that might be taken.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
        server = mp.get_context("spawn").Process(
            target=serve, args=(sock,), daemon=True
        )
        server.start()
        try:
            wait_ready(server, port)
            yield f"http://{HOST}:{port}"
        finally:
            if server.is_alive():
                server.terminate()
            server.join(4)
            if server.is_alive():
                server.kill()
                server.join(4)
            server.close()


def run_check(script, timeout, env):
    import psutil

    # Let the controller handle Ctrl+C, rather than interrupting Playwright mid-cleanup.
    group = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    proc = psutil.Popen(
        [sys.executable, str(ROOT / "tools" / script)], cwd=ROOT, env=env, **group
    )
    try:
        return proc.wait(timeout=timeout)
    finally:
        # On interruption/timeout include only this check's driver/browser descendants.
        if proc.is_running():
            with suppress(psutil.NoSuchProcess):
                owned = [*proc.children(recursive=True), proc]
                for child in owned:
                    with suppress(psutil.NoSuchProcess):
                        child.terminate()
                _, alive = psutil.wait_procs(owned, timeout=3)
                for child in alive:
                    with suppress(psutil.NoSuchProcess):
                        child.kill()
                psutil.wait_procs(alive, timeout=3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="*", metavar="CHECK", help=", ".join(CHECKS))
    selected = parser.parse_args(argv).checks or DEFAULT
    for name in selected:
        if name not in CHECKS:
            parser.error(f"unknown check {name!r}; choose: {', '.join(CHECKS)}")
    try:
        import psutil

        executable = browser_path()
        with local_server() as url:
            env = {**os.environ, "LAB_URL": url, "CHROMIUM_PATH": executable}
            for name in dict.fromkeys(selected):
                script, timeout = CHECKS[name]
                print(f"> {name} ({url}, timeout {timeout}s)", flush=True)
                try:
                    code = run_check(script, timeout, env)
                except psutil.TimeoutExpired:
                    print(f"FAIL {name}: timed out", file=sys.stderr)
                    return 1
                if code:
                    print(f"FAIL {name}: exit {code}", file=sys.stderr)
                    return 1
                print(f"PASS {name}", flush=True)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except ImportError as exc:
        print(
            f"{exc}. Install requirements-test.txt in this Python environment.",
            file=sys.stderr,
        )
        return 2
    except (OSError, RuntimeError) as exc:
        print(f"Browser suite: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
