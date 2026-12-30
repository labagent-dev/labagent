"""The tunnel to Grafana, with a small program in the place of ssh."""
import socket
import subprocess
import sys
import time

from labagent.host import cli, tunnel

# Listens where -L says and, like ssh with `cat`, ends when its input does
FAKE = """
import http.server, sys, threading
port = int(next(a for a in sys.argv if a.startswith("127.0.0.1:")).split(":")[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
threading.Thread(target=http.server.HTTPServer(("127.0.0.1", port), H).serve_forever, daemon=True).start()
sys.stdin.read()
"""


def wait(what, seconds=10):
    end = time.monotonic() + seconds
    while not what() and time.monotonic() < end:
        time.sleep(0.05)
    return what()


def port(url):
    return int(url.rsplit(":", 1)[1])


def fake(tmp_path, body=FAKE):
    f = tmp_path / "ssh"
    f.write_text(f"#!{sys.executable}\n{body}")
    f.chmod(0o755)
    return [str(f), "user@192.0.2.1", "cat"]


def test_it_takes_a_free_port_comes_back_and_closes(tmp_path):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        first = busy.getsockname()[1]
        t = tunnel.Tunnel(fake(tmp_path), first, 13000, again=0.05)
    assert t.url and port(t.url) > first
    assert t.argv[1:5] == ["-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port(t.url)}:127.0.0.1:13000"]
    old = t.process
    old.kill()
    assert wait(lambda: t.process is not old and tunnel.answers(port(t.url)))
    t.close()
    assert wait(lambda: t.process.poll() is not None) and not tunnel.answers(port(t.url))


def test_it_ends_when_labagent_is_killed(tmp_path):
    code = ("import sys, time\nfrom labagent.host import tunnel\n"
            f"t = tunnel.Tunnel({fake(tmp_path)!r}, tunnel.free_port(23000), 13000)\nprint(t.url, flush=True)\ntime.sleep(60)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    url = p.stdout.readline().strip()
    assert tunnel.answers(port(url))
    p.kill()
    p.wait()
    assert wait(lambda: not tunnel.answers(port(url)))


def test_without_a_tunnel_it_says_how_to_open_one(tmp_path, monkeypatch):
    class Runner:
        host, user, port, key_file, known_hosts = "192.0.2.1", "ubuntu", 2222, "/k", None

        def _argv(self, command):
            return fake(tmp_path, "raise SystemExit(255)\n")

    monkeypatch.setattr(tunnel.Tunnel.__init__, "__defaults__", ("/api/health", 0.5, 0.05))
    said = []
    assert cli._show(Runner(), said.append) is None
    assert "ssh -N -L 127.0.0.1:3000:127.0.0.1:13000 -p 2222" in said[0]
