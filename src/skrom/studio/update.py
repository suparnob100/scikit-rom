"""Update a scikit-rom source folder to the latest version on GitHub.

TL;DR
-----
``python -m skrom.studio.update`` (or ``run_studio.bat update``) checks for a newer scikit-rom and installs
it; the studio offers the same from its page. A git clone is fast-forwarded with ``git pull --ff-only``,
so local commits and edits are never overwritten. A folder downloaded as a ZIP fetches only the files
that changed since the version it has (GitHub's comparison and the raw files). The first update of a
ZIP folder, whose version is not known, downloads the latest ZIP of the main branch once. Changed files
are replaced, files removed upstream are removed, and nothing else in the folder is touched. Studies
live in the studio workspace, outside this folder, so they are kept.

Standard library only. The newest commit is read from the branch's public Atom feed rather than the
GitHub API, whose limit of 60 requests an hour is shared by everyone behind one campus address.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = "suparnob100/scikit-rom"
BRANCH = "main"
FEED = f"https://github.com/{REPO}/commits/{BRANCH}.atom"
ZIP_URL = "https://codeload.github.com/{repo}/zip/{ref}"
VERSION_FILE = ".scikit_rom_version"     # ZIP installs: the commit installed
MANIFEST_FILE = ".scikit_rom_files"      # ZIP installs: the files the last update wrote
TIMEOUT = 30


def root():
    """The scikit-rom source folder this code runs from (src/skrom/studio/update.py), or None when scikit-rom
    is installed as a package (then pip updates it)."""
    r = Path(__file__).resolve().parents[3]
    return r if (r / "pyproject.toml").exists() and (r / "src" / "skrom").is_dir() else None


def _get(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": "scikit-rom-updater"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URLs
        return r.read()


def latest_commits():
    """The newest commits of the branch, newest first: [{sha, date, title}] (up to 20, from the Atom feed)."""
    text = _get(FEED, timeout=15).decode("utf-8", "replace")
    out = []
    for entry in re.findall(r"<entry>(.*?)</entry>", text, flags=re.S):
        sha = re.search(r"Commit/([0-9a-f]{40})", entry)
        if not sha:
            continue
        date = re.search(r"<updated>([^<]+)</updated>", entry)
        title = re.search(r"<title[^>]*>(.*?)</title>", entry, flags=re.S)
        t = (title.group(1) if title else "").strip()
        for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'"), ("…", "...")):
            t = t.replace(a, b)
        out.append({"sha": sha.group(1), "date": date.group(1)[:10] if date else "", "title": t})
    if not out:
        raise RuntimeError("the GitHub commit feed had no commits")
    return out


def _git(r, *args, timeout=60):
    p = subprocess.run(["git", "-C", str(r), *args], capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout).strip().splitlines()[-1] if (p.stderr or p.stdout).strip() else "git failed")
    return p.stdout.strip()


def _has_git():
    return shutil.which("git") is not None


def check():
    """Is a newer scikit-rom available? A dict: method ("git", "zip" or "package"), available, current and
    latest commit, the newer commits' titles, and a note when updating is not possible or not advised."""
    r = root()
    if r is None:
        return {"method": "package", "available": False,
                "note": "scikit-rom is installed as a package: update it with pip install -U scikit-rom."}
    if (r / ".git").exists():
        if not _has_git():                             # never the ZIP way: it would overwrite local edits
            raise RuntimeError("this folder is a Git copy, but Git was not found. Install Git or restart the studio, then try again.")
        _git(r, "fetch", "--quiet", "origin", BRANCH)
        head, branch = _git(r, "rev-parse", "HEAD"), _git(r, "rev-parse", "--abbrev-ref", "HEAD")
        behind = int(_git(r, "rev-list", "--count", f"HEAD..origin/{BRANCH}"))
        ahead = int(_git(r, "rev-list", "--count", f"origin/{BRANCH}..HEAD"))
        titles = _git(r, "log", "--format=%s", "-n", "20", f"HEAD..origin/{BRANCH}").splitlines() if behind else []
        note = ""
        if behind and branch != BRANCH:
            note = f"This folder is on branch {branch}, not {BRANCH}: update it with git yourself."
        elif behind and ahead:
            note = f"This folder has {ahead} commit(s) of its own: update it with git yourself (git pull)."
        return {"method": "git", "available": behind > 0, "current": head, "latest": _git(r, "rev-parse", f"origin/{BRANCH}"),
                "behind": behind, "changes": titles, "note": note, "can_apply": behind > 0 and not note}
    commits = latest_commits()
    mine = _read_version(r)
    if mine and mine == commits[0]["sha"]:
        return {"method": "zip", "available": False, "current": mine, "latest": mine, "changes": [], "note": "", "can_apply": False}
    newer = []
    for c in commits:
        if c["sha"] == mine:
            break
        newer.append(c["title"])
    return {"method": "zip", "available": True, "current": mine, "latest": commits[0]["sha"], "latest_date": commits[0]["date"],
            "changes": newer, "can_apply": True,
            "note": "" if mine else "This folder was downloaded as a ZIP, so its version is not known: updating installs the latest."}


def _read_version(r):
    try:
        return json.loads((r / VERSION_FILE).read_text(encoding="utf-8")).get("sha")
    except (OSError, ValueError):
        return None


def _inside(base, path):
    base, path = os.path.realpath(base), os.path.realpath(path)
    return os.path.commonpath([base, path]) == base


def apply(log=print):
    """Install the latest scikit-rom into this folder; returns {"updated": bool, "message": str, "changed": [...]}."""
    r = root()
    if r is None:
        raise RuntimeError("scikit-rom is installed as a package: update it with pip install -U scikit-rom.")
    st = check()
    if not st["available"]:
        return {"updated": False, "message": "scikit-rom is up to date.", "changed": []}
    if not st.get("can_apply"):
        raise RuntimeError(st.get("note") or "this folder cannot be updated automatically")
    if st["method"] == "git":
        out = _git(r, "pull", "--ff-only", "origin", BRANCH, timeout=300)
        log(out)
        return {"updated": True, "message": f"Updated with git pull ({st['behind']} new commit(s)).", "changed": st["changes"]}
    if st.get("current"):
        try:
            return _apply_changes(r, st["current"], st["latest"], log)
        except _TooMany:
            log("Many files changed: downloading the whole folder instead.")
        except Exception as exc:                       # API limit, a file missing: the whole ZIP still works
            log(f"Could not fetch only the changed files ({exc}); downloading the whole folder instead.")
    return _apply_zip(r, st["latest"], log)


class _TooMany(Exception):
    """GitHub lists at most 300 changed files in a comparison."""


def _apply_changes(r, old, new, log):
    """Fetch only the files that changed between ``old`` and ``new`` (GitHub compare + raw files): a few kB
    instead of the whole ZIP, which carries wheels, images and videos."""
    import urllib.parse
    j = json.loads(_get(f"https://api.github.com/repos/{REPO}/compare/{old}...{new}"))
    files = j.get("files") or []
    if len(files) >= 300:
        raise _TooMany()
    fetch, drop = [], []
    for f in files:
        if f.get("status") == "removed":
            drop.append(f["filename"])
            continue
        if f.get("status") == "renamed" and f.get("previous_filename"):
            drop.append(f["previous_filename"])
        fetch.append(f["filename"])
    log(f"Fetching {len(fetch)} changed file(s)...")
    blobs = {}
    for rel in fetch:                                  # download everything first: a failure leaves the folder as it was
        if not _inside(r, r / rel):
            raise RuntimeError(f"unsafe path in the comparison: {rel}")
        blobs[rel] = _get(f"https://raw.githubusercontent.com/{REPO}/{new}/{urllib.parse.quote(rel)}", timeout=120)
    written = _write_files(r, blobs)
    removed = []
    for rel in drop:
        p = r / rel
        if _inside(r, p) and p.is_file():
            p.unlink()
            removed.append(rel)
    try:
        manifest = set(json.loads((r / MANIFEST_FILE).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        manifest = None
    if manifest is not None:
        (r / MANIFEST_FILE).write_text(json.dumps(sorted((manifest - set(drop)) | set(fetch)), indent=0), encoding="utf-8")
    _write_version(r, new)
    log(f"{len(written)} file(s) updated, {len(removed)} removed.")
    return {"updated": True, "message": f"Updated to {new[:7]}: {len(written)} file(s) changed, {len(removed)} removed.",
            "changed": written[:50], "removed": removed}


def _write_files(r, blobs):
    """Write {relative path: bytes} into ``r``, skipping identical files; each file is moved into place in one step."""
    written = []
    with tempfile.TemporaryDirectory(dir=r) as tmp:      # same drive as the folder
        for rel, new in blobs.items():
            dst = r / rel
            if dst.is_file() and dst.read_bytes() == new:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = Path(tmp) / f"{len(written)}.part"
            part.write_bytes(new)
            os.replace(part, dst)
            written.append(rel)
    return written


def _write_version(r, sha):
    (r / VERSION_FILE).write_text(json.dumps({"sha": sha, "installed": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")


def _apply_zip(r, sha, log):
    log(f"Downloading scikit-rom {sha[:7]} from GitHub...")
    data = _get(ZIP_URL.format(repo=REPO, ref=sha), timeout=300)
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = [n for n in zf.namelist() if not n.endswith("/")]
    top = names[0].split("/", 1)[0] + "/"
    files = {}
    for n in names:
        if not n.startswith(top) or not n[len(top):]:
            continue
        rel = n[len(top):]
        if not _inside(r, r / rel):
            raise RuntimeError(f"unsafe path in the download: {rel}")
        files[rel] = n
    old = set()
    try:
        old = set(json.loads((r / MANIFEST_FILE).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    written = _write_files(r, {rel: zf.read(n) for rel, n in files.items()})
    removed = []
    for rel in sorted(old - set(files)):                  # files an earlier update installed that are gone upstream
        p = r / rel
        if _inside(r, p) and p.is_file():
            p.unlink()
            removed.append(rel)
    (r / MANIFEST_FILE).write_text(json.dumps(sorted(files), indent=0), encoding="utf-8")
    _write_version(r, sha)
    log(f"{len(written)} file(s) updated, {len(removed)} removed.")
    return {"updated": True, "message": f"Updated to {sha[:7]}: {len(written)} file(s) changed, {len(removed)} removed.",
            "changed": written[:50], "removed": removed}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m skrom.studio.update", description="Update scikit-rom from GitHub.")
    ap.add_argument("--check", action="store_true", help="only say whether a newer version exists")
    a = ap.parse_args(argv)
    try:
        st = check()
    except Exception as exc:                               # no network, no git, GitHub down
        print(f"Could not check for updates: {exc}")
        return 1
    if st.get("note"):
        print(st["note"])
    if not st["available"]:
        print("scikit-rom is up to date.")
        return 0
    print(f"A newer scikit-rom is available ({st.get('latest', '')[:7]}). Changes:")
    for t in st.get("changes", [])[:20]:
        print("  - " + t)
    if a.check:
        return 0
    try:
        res = apply()
    except Exception as exc:
        print(f"Update failed: {exc}")
        return 1
    print(res["message"])
    print("Start the studio again (run_studio.bat) to use it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
