"""Start one approved Ghabs task on the separate pilot Orca server. Off by default."""
import json
import os
import secrets
import subprocess

from .ghabs_pilot import SERVER, digest
from .orca_worker import AGENTS, require, unique

# The shared server listens on 6768. The pilot server has one fixed loopback address.
ENDPOINT = "ws://127.0.0.1:6790"


class PilotServer:
    """Host for ghabs_pilot.supervise. Task and usage reads come from a trusted source.

    Nothing in this repository passes dispatch=True or supplies a real source.
    """

    def __init__(self, source, job, dispatch=False, run=subprocess.run):
        self.snapshot, self.reader = source.snapshot, source.reader
        self.job, self.dispatch, self.run = json.loads(json.dumps(job)), dispatch, run
        self.grant = None

    def orca(self, *args):
        # No API key, pairing code or ORCA_ENVIRONMENT may reach the command.
        env = {key: os.environ[key] for key in ("HOME", "PATH", "LANG") if key in os.environ}
        reply = self.run(["orca", *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, timeout=90, check=False, env=env)
        require(reply.returncode == 0 and 0 < len(reply.stdout) <= 1048576)
        return reply.stdout

    def result(self, *args):
        envelope = json.loads(self.orca(*args), object_pairs_hook=unique)
        require(envelope["ok"] is True)
        return envelope["result"]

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

    def authorize_included_only(self, binding, route, usage):
        require(self.dispatch is True)
        require(binding == digest(self.job) and route in self.job["routes"] and usage.status == "included")
        self.check_server()
        token = secrets.token_bytes(32)
        self.grant = (token, binding, digest(route))
        return token

    def compare_and_start(self, grant, binding, route):
        """Not atomic: Orca cannot tie the account or task text to the start."""
        issued, self.grant = self.grant, None
        require(self.dispatch is True and issued == (grant, binding, digest(route)))
        self.check_server()
        # One start. No --retry-of, --retry-request or --item, and no second attempt on failure.
        return self.orca("orchestration", "worker-start", "--on", self.job["server"]["id"],
                         "--from", self.job["from"], "--task", self.job["task"],
                         "--worktree", self.job["worktree"], "--agent", AGENTS[route["provider"]],
                         "--model", route["model"], "--json", "--full")
