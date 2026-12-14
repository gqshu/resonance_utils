"""Background jobs: `ss` commands the portal starts, run one at a time (they share the GPU and the
same files), each with its own log.

    build/jobs/jobs.json        every job: id, argv, label, status, started, ended, rc
    build/jobs/<id>.log         its output

Only commands in ALLOWED run, as `python -m resonance_utils.cli <argv>` (no shell), so the page can
start a stage but not run anything else. `ss jobs` lists them.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time

DIR = os.path.join("build", "jobs")
# (command, subcommand position, allowed subcommands): `ss seed <type> render`, `ss gen <type> ...`
ALLOWED = {
    "seed": (2, {"scout", "render", "list"}),
    "gen": (None, None),
    "deploy": (None, None),
    "pack": (1, {"validate", "show"}),
    "lineage": (2, {"prune"}),
}


def check(argv):
    if not argv or argv[0] not in ALLOWED:
        raise SystemExit(f"jobs run only: {', '.join('ss ' + c for c in ALLOWED)}")
    pos, subs = ALLOWED[argv[0]]
    if subs is not None and (len(argv) <= pos or argv[pos] not in subs):
        raise SystemExit(f"ss {argv[0]}: jobs run only {sorted(subs)}")
    if any(not isinstance(a, str) for a in argv):
        raise SystemExit("job arguments are strings")
    if argv[0] == "gen":         # only Stable Audio 3 takes of seeds: never a generator that spends credits
        from ..seed.store import seeded_types
        if len(argv) < 3 or argv[1] not in seeded_types() or not (argv[2] == "--accepted" or "." in argv[2]):
            raise SystemExit("jobs run ss gen <seeded type> (--accepted | SEED_ID...) only")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Jobs:
    def __init__(self, root=DIR):
        self.root = root
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        self.jobs = self._load()
        for j in self.jobs:                       # a job that was running when the portal stopped
            if j["status"] in ("queued", "running"):
                j.update(status="lost", ended=j.get("ended") or _now())
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def _path(self, name):
        return os.path.join(self.root, name)

    def _load(self):
        try:
            with open(self._path("jobs.json")) as fh:
                return json.load(fh)["jobs"]
        except (OSError, ValueError, KeyError):
            return []

    def _save(self):
        os.makedirs(self.root, exist_ok=True)
        tmp = self._path("jobs.json.tmp")
        with open(tmp, "w") as fh:
            json.dump({"jobs": self.jobs[-200:]}, fh, indent=1)
        os.replace(tmp, self._path("jobs.json"))

    def submit(self, argv, label=None, type_id=None):
        check(argv)
        with self.lock:
            j = dict(id=time.strftime("%Y%m%d-%H%M%S") + f"-{len(self.jobs) % 1000:03d}", argv=list(argv),
                     label=label or "ss " + " ".join(argv), type=type_id, status="queued", queued=_now(),
                     started=None, ended=None, rc=None)
            self.jobs.append(j)
            self._save()
        self.queue.put(j["id"])
        return j

    def get(self, job_id):
        return next((j for j in self.jobs if j["id"] == job_id), None)

    def log(self, job_id, tail=60):
        try:
            with open(self._path(f"{job_id}.log"), errors="replace") as fh:
                return "".join(fh.readlines()[-tail:])
        except OSError:
            return ""

    def list(self, n=30):
        with self.lock:
            return [dict(j) for j in self.jobs[-n:]][::-1]

    def _work(self):
        while True:
            jid = self.queue.get()
            j = self.get(jid)
            if j is None:
                continue
            with self.lock:
                j.update(status="running", started=_now())
                self._save()
            os.makedirs(self.root, exist_ok=True)
            with open(self._path(f"{jid}.log"), "w") as log:
                log.write(f"$ ss {' '.join(j['argv'])}\n")
                log.flush()
                try:
                    p = subprocess.run([sys.executable, "-u", "-m", "resonance_utils.cli", *j["argv"]],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=False)
                    rc = p.returncode
                except OSError as e:
                    log.write(f"could not start: {e}\n")
                    rc = -1
            with self.lock:
                j.update(status="done" if rc == 0 else "failed", rc=rc, ended=_now())
                self._save()

    def wait(self, timeout=60):
        """For tests: until nothing is queued or running."""
        end = time.time() + timeout
        while time.time() < end:
            if all(j["status"] not in ("queued", "running") for j in self.jobs):
                return True
            time.sleep(0.05)
        return False


def main(argv):
    """ss jobs [ID]: the portal's jobs, newest first, or one job's log."""
    jobs = Jobs.__new__(Jobs)
    jobs.root = DIR
    jobs.jobs = jobs._load()
    if argv:
        j = jobs.get(argv[0])
        if j is None:
            raise SystemExit(f"no job {argv[0]!r}")
        print(json.dumps(j, indent=1))
        print(jobs.log(j["id"], tail=10 ** 6))
        return 0
    for j in jobs.jobs[::-1][:30]:
        print(f"{j['id']}  {j['status']:7s} {j.get('ended') or j.get('started') or j['queued']}  {j['label']}")
    return 0
