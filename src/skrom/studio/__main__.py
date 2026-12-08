from . import default_workspace
from .server import serve

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog="skrom studio")
    ap.add_argument("--workspace", default=default_workspace())
    ap.add_argument("--port", type=int, default=8765,
                    help="first port to try; when it is taken the next free one is used (0: any free port)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    serve(a.workspace, a.port, open_browser=not a.no_browser)
