"""The way to Grafana on the machine: an ssh tunnel that `labagent audit --metrics` opens and closes by itself."""
from __future__ import annotations

import http.client
import socket
import subprocess
import threading
import time
from typing import List, Optional

PORTS = 20                                                              # tries this many, for several tests at once and for a Grafana of your own
WAIT_S = 20


def free_port(first: int) -> Optional[int]:
    for port in range(first, first + PORTS):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return None


def answers(port: int, path: str = "/") -> bool:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)        # not urllib: that may ask a proxy
    try:
        c.request("GET", path)
        return c.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


class Tunnel:
    """Runs `cat` on the machine, whose input is a pipe from this process. When this process ends, however it ends, so does the tunnel."""

    def __init__(self, argv: List[str], first: int, remote: int, health: str = "/api/health", wait: float = WAIT_S, again: float = 5):
        self.url, self.process, self.over, self.again = None, None, threading.Event(), again        # type: ignore[assignment]
        port = free_port(first)
        if port is None:
            return
        self.argv = [argv[0], "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port}:127.0.0.1:{remote}", *argv[1:]]
        threading.Thread(target=self._keep, daemon=True).start()
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if answers(port, health):
                self.url = f"http://localhost:{port}"
                return
            time.sleep(0.5)
        self.close()

    def _keep(self) -> None:
        """A dropped connection is opened again."""
        while not self.over.is_set():
            try:
                self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                return
            if self.over.is_set():                                      # closed while it started
                self.process.terminate()
            self.process.wait()
            self.over.wait(self.again)

    def close(self) -> None:
        self.over.set()
        if self.process and self.process.poll() is None:
            self.process.terminate()
