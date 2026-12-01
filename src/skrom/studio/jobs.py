"""Background jobs: each studio stage runs ``skrom.studio.worker`` in its problem folder.

TL;DR
-----
A job is one subprocess whose working directory is the generated ``problem_<name>``
folder, so scikit-rom's masterclass sees the same context a notebook in that folder
would. Output lines are kept for the Messages window.

A job's result (and error) is read once, when its process ends, and kept on the job: a later
run of the same stage overwrites ``studio/<stage>.json`` but never changes an earlier job's
answer. A worker that cannot be launched makes a failed job, never one stuck in "queued".
"""

import itertools
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

from . import pyenv

_ids = itertools.count(1)


class Job:
    def __init__(self, folder: Path, stage: str, opts: dict, cmd=None):
        self.id = next(_ids)
        self.cmd = cmd                  # a command of its own (pip install) instead of the worker
        self.folder = Path(folder)
        self.stage = stage
        self.opts = opts
        self.lines = []
        self.times = []                 # when each line arrived (epoch seconds): the page shows these, not its own clock
        self.state = "queued"
        self.started = None
        self.ended = None
        self.returncode = None
        self.proc = None
        self.result = None              # this job's own result and error, fixed when it ends
        self.error = None
        self._state_lock = threading.Lock()

    def start(self):
        self.started = time.time()
        try:
            out = self.folder / "studio"
            out.mkdir(parents=True, exist_ok=True)
            stale = out / f"{self.stage}.error.json"
            if stale.exists():
                stale.unlink()
            optfile = out / f"_opts_{self.stage}.json"
            optfile.write_text(json.dumps(self.opts), encoding="utf-8")
            env = pyenv.env({"PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
            self.proc = subprocess.Popen(
                self.cmd or [pyenv.python(), "-u", "-m", "skrom.studio.worker", self.stage, str(optfile)],
                cwd=str(self.folder), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env,
                start_new_session=os.name != "nt",
            )
        except Exception as exc:        # could not launch: a failed job, so the study is not blocked
            msg = f"could not start the worker: {type(exc).__name__}: {exc}"
            self._add(f"[studio] {msg}")
            self.error = {"error": msg}
            self.returncode, self.ended, self.state = -1, time.time(), "failed"
            return
        self.state = "running"
        threading.Thread(target=self._pump, daemon=True).start()

    def _add(self, line):
        self.times.append(time.time())  # first, so a reader never sees a line without its time
        self.lines.append(line)

    def _read(self, name):
        f = self.folder / "studio" / name
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        except (OSError, ValueError):
            return None

    def _pump(self):
        try:
            for line in self.proc.stdout:
                self._add(line.rstrip("\n"))
            self.returncode = self.proc.wait()
        except Exception as exc:
            self._add(f"[studio] lost the worker: {type(exc).__name__}: {exc}")
            self.returncode = -1
        with self._state_lock:
            state = "done" if self.returncode == 0 else ("stopped" if self.state == "stopping" else "failed")
            if state == "done":         # this job's own answer, read now and kept
                result_name = self.stage
                if self.stage in ("hyper", "evaluate_hyper"):
                    method = self.opts.get("method", "ecsw")
                    result_name = f"hyper_{method}" + ("_training" if self.stage == "hyper" else "")
                elif self.stage == "benchmark_sampling":
                    result_name = f"hyper_{self.opts.get('method', 'ecsw')}_benchmark"
                self.result = self._read(f"{result_name}.json")
            elif state == "failed":
                self.error = self.error or self._read(f"{self.stage}.error.json")
            self.ended = time.time()
            self.state = state          # set last: whoever sees "done" also sees the result

    def stop(self):
        with self._state_lock:
            if self.state != "running" or self.proc is None:
                return
            if os.name == "nt" and self.proc.poll() is not None:
                return
            self.state = "stopping"
            try:
                # Stop the interpreter launcher and any pool workers that hold its output pipe open.
                if os.name == "nt":
                    taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
                    subprocess.run(
                        [str(taskkill), "/PID", str(self.proc.pid), "/T", "/F"],
                        check=True, capture_output=True, text=True, errors="replace",
                        creationflags=subprocess.CREATE_NO_WINDOW, timeout=10,
                    )
                else:
                    os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass                    # the process group already exited
            except (OSError, subprocess.SubprocessError) as exc:
                self.state = "running"  # allow another stop attempt if cancellation failed
                raise RuntimeError(f"could not stop the worker processes: {exc}") from exc

    def status(self, since=0):
        # A terminal state is published after the last line. Read it before slicing
        # so a worker that finishes during this poll gets one more poll.
        state = self.state
        lines = self.lines[since:]
        return {
            "id": self.id, "stage": self.stage, "state": state,
            "lines": lines, "times": self.times[since:since + len(lines)],
            "n_lines": since + len(lines),
            "elapsed": (self.ended or time.time()) - (self.started or time.time()),
            "result": self.result if state == "done" else None,
            "error": self.error if state == "failed" else None,
        }


class JobManager:
    """One running job per study folder; earlier jobs stay queryable."""

    def __init__(self):
        self.jobs = {}
        self.lock = threading.RLock()

    def active(self, folder=None):
        """Find a job that still owns its study folder. Call while holding the manager lock."""
        folder = Path(folder) if folder is not None else None
        return next((j for j in self.jobs.values() if (folder is None or j.folder == folder)
                     and j.state in ("running", "queued", "stopping")), None)

    def submit(self, folder, stage, opts, cmd=None):
        if not re.fullmatch(r"[a-z][a-z_]*", str(stage)):     # the stage name becomes file names in studio/
            raise ValueError(f"not a stage name: {stage!r}")
        with self.lock:
            active = self.active(folder)
            if active:
                raise RuntimeError(f"stage '{active.stage}' is still running for this study")
            job = Job(folder, stage, opts, cmd)
            self.jobs[job.id] = job
            job.start()                 # inside the lock: two clicks cannot start two jobs on one study
        return job

    def get(self, jid):
        return self.jobs.get(int(jid))
