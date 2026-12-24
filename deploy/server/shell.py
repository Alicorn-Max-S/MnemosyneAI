"""MCP server with one tool: run a command as root on the host.

Runs in a privileged container that shares the host's PID namespace, and steps
into the host with nsenter. Standard library only: code with this much power
should not pull in packages.
"""
import hmac, json, os, secrets, signal, subprocess, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY_FILE = "/key/key"
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
MAX_OUTPUT = 30000
HOST = ["nsenter", "-t", "1", "-m", "-u", "-i", "-n", "-p", "--", "env", "-i",
        "HOME=/root", "USER=root", "LANG=C.UTF-8",
        "PATH=/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"]
TOOL = {
    "name": "run_command",
    "title": "Run a command on the server",
    "description": (
        "Run a bash command as root on the user's Linux server and return its exit code and "
        "output. Each call is a new shell starting in /root. For anything that may take longer "
        "than the timeout, set background: it returns a systemd unit name at once, and the job "
        "outlives this connection."),
    "inputSchema": {"type": "object", "required": ["command"], "properties": {
        "command": {"type": "string"},
        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 240, "default": 60},
        "background": {"type": "boolean", "default": False}}},
    "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True},
}


def load_key():
    if not os.path.exists(KEY_FILE):
        with open(os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(secrets.token_urlsafe(32))
    with open(KEY_FILE) as f:
        return f.read().strip()


def run(command, timeout_seconds=60, background=False):
    print("run:", json.dumps(command[:300]), "background" if background else "", flush=True)
    if background:
        unit = "job-" + secrets.token_hex(4)
        code, out = execute(HOST + ["systemd-run", "--unit", unit, "--setenv=HOME=/root",
                                    "--working-directory=/root", "bash", "-lc", command], 20)
        if code:
            return code, out
        return 0, f"Started {unit}. Check: systemctl status {unit}; output: journalctl -o cat -u {unit}"
    return execute(HOST + ["bash", "-lc", "cd; " + command], max(1, min(int(timeout_seconds), 240)))


def execute(argv, timeout):
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, start_new_session=True) as p:
        try:
            out, note = p.communicate(timeout=timeout)[0], ""
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, note = p.communicate()[0], f"\n[killed after {timeout} s]"
    text = out.decode(errors="replace")
    if len(text) > MAX_OUTPUT:
        half = MAX_OUTPUT // 2
        text = f"{text[:half]}\n[... {len(text) - MAX_OUTPUT} characters cut ...]\n{text[-half:]}"
    return p.returncode, text + note


def answer(method, params):
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {"protocolVersion": asked if asked in VERSIONS else VERSIONS[0],
                "capabilities": {"tools": {}}, "serverInfo": {"name": "server-shell", "version": "1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "tools/call" and params.get("name") == TOOL["name"]:
        try:
            code, text = run(**params.get("arguments", {}))
        except Exception as e:
            code, text = 1, f"{type(e).__name__}: {e}"
        return {"content": [{"type": "text", "text": f"exit code {code}\n{text}"}], "isError": code != 0}
    return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 300

    def reply(self, status, body=None):
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        if data:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(405)

    do_DELETE = do_GET

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        given = self.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(given, b"Bearer " + KEY) or size > 1_000_000:
            time.sleep(1)
            self.close_connection = True
            return self.reply(401)
        try:
            msg = json.loads(self.rfile.read(size))
            method, params = msg["method"], msg.get("params") or {}
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.reply(400)
        if "id" not in msg:
            return self.reply(202)
        result = answer(method, params)
        body = {"jsonrpc": "2.0", "id": msg["id"]}
        if result is None:
            body["error"] = {"code": -32601, "message": "Unknown method or tool"}
        else:
            body["result"] = result
        self.reply(200, body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    KEY = load_key().encode()
    print("ready", flush=True)
    ThreadingHTTPServer(("", 8000), Handler).serve_forever()
