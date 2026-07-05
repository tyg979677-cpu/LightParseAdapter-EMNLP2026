#!/usr/bin/env python3
"""One-command local launcher for the LightParseAdapter reviewer demo."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv_demo"
REQUIREMENTS = ROOT / "requirements_demo.txt"
APP = ROOT / "demo_app" / "app.py"
REPORT_SCRIPT = ROOT / "scripts" / "generate_demo_report.py"
DEMO_OUTPUTS = ROOT / "demo_outputs"


def venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    printable = " ".join(str(part) for part in cmd)
    print(f"[local-demo] {printable}", flush=True)
    subprocess.check_call(cmd, cwd=str(cwd))


def ensure_venv() -> Path:
    python = venv_python()
    if not python.exists():
        run([sys.executable, "-m", "venv", str(VENV)])
    return python


def install_requirements(python: Path, skip_install: bool) -> None:
    if skip_install:
        return
    run([str(python), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)])


def check_imports(python: Path) -> None:
    code = "import gradio, pandas, matplotlib, jieba; print('imports ok')"
    try:
        run([str(python), "-c", code])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Required demo packages are missing. Re-run without --skip-install, "
            "or install requirements_demo.txt inside .venv_demo."
        ) from exc


def ensure_outputs(python: Path, skip_report: bool) -> None:
    required = [
        DEMO_OUTPUTS / "main_stanza_span_las.csv",
        DEMO_OUTPUTS / "routing_decisions_loto.csv",
        DEMO_OUTPUTS / "parser_interface_diagnostics.csv",
        DEMO_OUTPUTS / "jieba_probe_examples.csv",
        DEMO_OUTPUTS / "figures" / "main_stanza_span_las.png",
        DEMO_OUTPUTS / "figures" / "jieba_probe_examples.png",
    ]
    missing = [path for path in required if not path.exists()]
    if skip_report or not missing:
        return
    run([str(python), str(REPORT_SCRIPT), "--root", str(ROOT), "--output-dir", str(DEMO_OUTPUTS)])


def ensure_logreg_model(python: Path) -> None:
    """Best-effort: train/serialize the LogReg boundary adapter so the live
    probe exposes it. The demo degrades gracefully if this fails."""
    model_path = DEMO_OUTPUTS / "logreg_boundary_model.joblib"
    script = ROOT / "scripts" / "export_logreg_model.py"
    if model_path.exists() or not script.exists():
        return
    print("[local-demo] Training the LogReg boundary adapter (first run only, ~1-2 min)...", flush=True)
    try:
        run([str(python), str(script)])
    except subprocess.CalledProcessError:
        print(
            "[local-demo] LogReg export failed; the demo will run without the "
            "LogReg probe source. Re-run scripts/export_logreg_model.py manually to enable it.",
            flush=True,
        )


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def choose_port(host: str, requested: int, auto_port: bool) -> int:
    if port_is_free(host, requested):
        return requested
    if not auto_port:
        raise RuntimeError(
            f"Port {requested} is already in use. Re-run with --port PORT or --auto-port."
        )
    for port in range(requested + 1, requested + 100):
        if port_is_free(host, port):
            print(f"[local-demo] Port {requested} is busy; using {port}.", flush=True)
            return port
    raise RuntimeError("No free local port found in the next 100 ports.")


def open_browser_later(url: str, enabled: bool) -> None:
    if not enabled:
        return
    time.sleep(1.5)
    try:
        webbrowser.open(url)
    except Exception:
        print(f"[local-demo] Open this URL manually: {url}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the local LightParseAdapter demo.")
    parser.add_argument("--host", default="127.0.0.1", help="Local host to bind.")
    parser.add_argument("--port", type=int, default=7862, help="Preferred local port.")
    parser.add_argument("--auto-port", action="store_true", help="Use the next free port if --port is busy.")
    parser.add_argument("--skip-install", action="store_true", help="Reuse the existing .venv_demo packages.")
    parser.add_argument("--use-current-python", action="store_true", help="Run with the current Python instead of creating .venv_demo.")
    parser.add_argument("--skip-report", action="store_true", help="Do not regenerate demo_outputs when files are missing.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    parser.add_argument("--check-only", action="store_true", help="Validate setup steps and exit without starting Gradio.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

    python = Path(sys.executable) if args.use_current_python else ensure_venv()
    install_requirements(python, args.skip_install or args.use_current_python)
    check_imports(python)
    ensure_outputs(python, args.skip_report)
    ensure_logreg_model(python)
    port = choose_port(args.host, args.port, args.auto_port)
    url = f"http://{args.host}:{port}"

    if args.check_only:
        print(f"[local-demo] Check passed. Demo can run at {url}", flush=True)
        return 0

    print(f"[local-demo] Starting LightParseAdapter at {url}", flush=True)
    open_browser_later(url, not args.no_browser)
    run([str(python), str(APP), "--server_name", args.host, "--server_port", str(port)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
