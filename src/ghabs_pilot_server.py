"""Start one approved Ghabs task on the separate pilot Orca server. Off by default."""
import hashlib
import json
import os
import subprocess

from .ghabs_pilot import ANTIGRAVITY, SERVER, digest
from .ghabs_pilot_usage import PILOT_HOME, PILOT_USER, SECONDS, Program
from .orca_worker import AGENTS, require, unique

# The shared server listens on 6768. The pilot server has one fixed loopback address.
ENDPOINT = "ws://127.0.0.1:6790"
SUDO = "/usr/bin/sudo"
# The usage reader runs as the pilot user, with nothing but these three variables.
USAGE_READER = ("-n", "-u", PILOT_USER, "--", "/usr/bin/env", "-i", "HOME=" + PILOT_HOME, "PATH=/usr/bin:/bin",
                "LANG=C.UTF-8", "/usr/bin/python3", "-I", "/opt/ghabs-pilot/ghabs_pilot_usage.py")


def clean_env():
    # No API key, pairing code or ORCA_ENVIRONMENT may reach a command.
    return {key: os.environ[key] for key in ("HOME", "PATH", "LANG") if key in os.environ}


def run_reader(argv, seconds, limit):
    """Run one read-only command. Return its JSON object, or None without any detail on failure."""
    try:
        with Program(argv, clean_env(), "/", seconds, limit) as program:
            value = json.loads(program.output(), object_pairs_hook=unique)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


def read_task(run, task):
    """Read one task on the shared server. The text is hashed here and never returned or logged."""
    listed = run_reader(["orca", "orchestration", "task-list", "--run", run, "--json", "--full"], 30, 8388608)
    shown = run_reader(["orca", "orchestration", "dispatch-show", "--task", task, "--json", "--full"], 30, 1048576)
    try:
        require(listed["ok"] is True and shown["ok"] is True)
        result, dispatch = listed["result"], shown["result"]["dispatch"]
        require(result["runId"] == run and result["count"] == len(result["tasks"]))
        row, = [row for row in result["tasks"] if row["id"] == task]
        require(row["run_id"] == run and isinstance(row["status"], str))
        require(isinstance(row["spec"], str) and row["spec"].strip())
        require(dispatch is None or dispatch["task_id"] == task)
        return {"task": task, "run": run, "state": row["status"], "dispatched": dispatch is not None,
                "spec_sha256": hashlib.sha256(row["spec"].encode()).hexdigest()}
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    # Raised here, so that no error text from above, which may quote the reply, is attached.
    raise ValueError("task_unreadable")


class PilotServer:
    """Host for ghabs_pilot.supervise. Nothing in this repository passes dispatch=True."""

    def __init__(self, job, dispatch=False, run=subprocess.run, admission=None):
        self.job, self.dispatch, self.run = json.loads(json.dumps(job)), dispatch, run
        self.admission = admission
        self.pending = None

    def orca(self, *args):
        reply = self.run(["orca", *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, timeout=90, check=False, env=clean_env())
        require(reply.returncode == 0 and 0 < len(reply.stdout) <= 1048576)
        return reply.stdout

    def result(self, *args):
        envelope = json.loads(self.orca(*args), object_pairs_hook=unique)
        require(envelope["ok"] is True)
        return envelope["result"]

    def snapshot(self):
        """Cross-check the authenticated admission snapshot against the shared task reader."""
        require(self.dispatch is True and self.admission is not None)
        task = read_task(self.job["run"], self.job["task"])
        current = self.admission.snapshot()
        require(current["state"] == task["state"] and current["dispatched"] is task["dispatched"])
        require(all(current["snapshot"][key] == task[key] for key in ("task", "run", "spec_sha256")))
        return current

    def usage(self, route):
        """One short process per read. The supervisor checks the reply before it uses or logs it."""
        require(self.dispatch is True and route in self.job["routes"])
        require(self.admission is not None)
        if route["provider"] == ANTIGRAVITY or self.job["server"]["id"] == "local":
            return self.admission.usage(route)
        return run_reader([SUDO, *USAGE_READER, route["provider"], route["account_alias"], route["model"]],
                          SECONDS + 10, 4096)

    def subscription(self, route):
        require(self.dispatch is True and self.admission is not None)
        return self.admission.subscription(route)

    def check_server(self):
        """The saved entry must have the approved id, name and address, and not the shared server's id.

        The runtime id is the one Orca saved at pairing. It does not prove which program answers
        on that address now.
        """
        server = self.job["server"]
        require(server["name"] == SERVER)
        saved = self.result("environment", "show", "--environment", server["id"], "--json")["environment"]
        require(saved["id"] == server["id"] and saved["name"] == SERVER)
        require([entry["endpoint"] for entry in saved["endpoints"]] == [ENDPOINT])
        shared = self.result("status", "--json")["runtime"]["runtimeId"]
        require(isinstance(shared, str) and shared)
        require(isinstance(saved["runtimeId"], str) and saved["runtimeId"] not in ("", shared))

    def authorize_included_only(self, request):
        require(self.dispatch is True and self.admission is not None)
        require(digest(request["job"]) == digest(self.job))
        if self.job["server"]["id"] != "local":
            self.check_server()
        require(self.pending is None)
        seal = digest(request)
        token = self.admission.authorize_included_only(request)
        require(isinstance(token, bytes) and token and digest(request) == seal)
        self.pending = (token, seal)
        return token

    def compare_and_start(self, grant, request):
        """Only the trusted issuer may consume the grant and start under its transaction."""
        require(self.dispatch is True and self.admission is not None)
        pending, self.pending = self.pending, None
        require(digest(request["job"]) == digest(self.job))
        require(pending == (grant, digest(request)))
        route = request["route"]
        server = self.job["server"]["id"]
        if server == "local":
            placement = ["--environment", "local"]
            if self.job["item"] is not None:
                placement.extend(["--item", str(self.job["item"])])
        else:
            require(self.job["item"] is None)
            self.check_server()
            placement = ["--on", server]
        argv = ["orchestration", "worker-start", *placement, "--from", self.job["from"],
                "--task", self.job["task"], "--worktree", self.job["worktree"],
                "--agent", AGENTS[route["provider"]], "--model", route["model"], "--json", "--full"]
        return self.admission.compare_and_start(grant, request, argv)
