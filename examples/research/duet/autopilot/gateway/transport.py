"""Bounded loopback API and an optional TLS relay with independent authentication."""
from contextlib import contextmanager
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import socket
import secrets
import ssl
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request

from . import wire
from .policy import authenticate, authorized_principal, credential_slots, deadline

ASSERTION = "X-Research-Assertion"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def upstream_result(response):
    if (response.headers.get_content_type() != "application/json"
            or response.headers.get("Content-Encoding", "identity") != "identity"):
        wire.fail(503, "upstream_format", "Research host sent an unexpected response.", retry=15)
    data = response.read(wire.RESPONSE_BYTES + 1)
    if len(data) > wire.RESPONSE_BYTES:
        wire.fail(503, "upstream_size", "Research host response exceeded the relay limit.", retry=15)
    return response.code, data, response.headers.get("Retry-After")


def signature(key, principal, stamp, nonce, method, target, body):
    values = [principal, stamp, nonce, method, target, wire.sha(body)]
    return hmac.digest(key, wire.encode(values), "sha256").hex()


def assertion(key, principal, method, target, raw, now):
    stamp = str(int(now))
    nonce = secrets.token_hex(16)
    mac = signature(key, principal, stamp, nonce, method, target, raw)
    return ":".join((principal, stamp, nonce, mac))


def verify_assertion(coordinator, key, policy, header, method, target, raw, now):
    match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9_.-]{0,95}):([0-9]{1,12}):([a-f0-9]{32}):([a-f0-9]{64})", header or "")
    if match is None:
        wire.fail(401, "relay_authentication", "A current internal service assertion is required.")
    principal, stamp, nonce, supplied = match.groups()
    expected = signature(key, principal, stamp, nonce, method, target, raw)
    if abs(now - int(stamp)) > 30 or not hmac.compare_digest(expected, supplied):
        wire.fail(401, "relay_authentication", "A current internal service assertion is required.")
    current = authorized_principal(policy, principal, now)
    if not coordinator.consume_nonce(nonce, now):
        wire.fail(401, "relay_replay", "The internal service assertion was already used.")
    return current


class Server(ThreadingHTTPServer):
    daemon_threads = False
    allow_reuse_address = True
    block_on_close = True
    request_queue_size = 32

    def __init__(self, address, handler, *, bind_and_activate=True):
        self.slots = threading.BoundedSemaphore(16)
        self.rates = {}
        self.rate_lock = threading.Lock()
        super().__init__(address, handler, bind_and_activate=bind_and_activate)

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(8)
        return conn, address

    def process_request(self, connection, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(connection)
            return
        try:
            super().process_request(connection, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, connection, address):
        try:
            super().process_request_thread(connection, address)
        finally:
            self.slots.release()

    def handle_error(self, request, address):
        # The default traceback can include an attacker-controlled target or payload.
        pass

    def limit(self, principal, method):
        now = int(time.monotonic() // 60)
        key = (principal, method)
        with self.rate_lock:
            if len(self.rates) > 1024:
                self.rates = {k: v for k, v in self.rates.items() if v[0] == now}
            started, count = self.rates.get(key, (0, 0))
            count = count + 1 if started == now else 1
            if count > (30 if method == "POST" else 60):
                wire.fail(429, "rate_limit", "Research request rate exceeded.", retry=60)
            self.rates[key] = (now, count)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ERG/1"
    sys_version = ""

    def log_message(self, *_):
        pass

    def single_header(self, name):
        values = self.headers.get_all(name, [])
        if len(values) > 1:
            wire.fail(400, "ambiguous_headers", "Unexpected repeated header.")
        return values[0] if values else None

    def body(self):
        if (self.single_header("Transfer-Encoding") is not None
                or self.single_header("Content-Encoding") not in (None, "identity")):
            wire.fail(400, "unsupported_encoding", "Unsupported request encoding.")
        size = self.single_header("Content-Length")
        if size is not None and not re.fullmatch(r"[0-9]{1,9}", size):
            wire.fail(400, "invalid_length", "Invalid request length.")
        count = int(size) if size is not None else 0
        if count > wire.REQUEST_BYTES:
            wire.fail(413, "request_size", "Request exceeds the byte limit.")
        if self.command == "POST":
            media = self.single_header("Content-Type")
            if not count or media not in ("application/json", "application/json; charset=utf-8"):
                wire.fail(400, "invalid_content", "Expected a bounded JSON request with Content-Length.")
        elif count:
            wire.fail(400, "unexpected_body", "Read requests have no body.")
        raw = self.rfile.read(count)
        if len(raw) != count:
            wire.fail(400, "incomplete_body", "Request body ended before its declared length.")
        return raw

    def bearer(self):
        header = self.single_header("Authorization")
        self.authorization_stage = "missing" if header is None else "malformed"
        if header is None or not re.fullmatch(r"(?i:Bearer) [A-Za-z0-9._~+/-]{1,1000}={0,2}", header):
            wire.fail(401, "authentication_required", "A current research credential is required.")
        self.authorization_stage = "received"
        return header.split(" ", 1)[1]

    def handle_expect_100(self):
        self.send_error(HTTPStatus.EXPECTATION_FAILED)
        return False

    def send_error(self, code, message=None, explain=None):
        self.reply(code, wire.encode(wire.Error(code, "http_error", "Request unavailable.").body()))

    def reply(self, status, data, retry=None):
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        probe = getattr(self, "auth_probe", None)
        if probe:
            self.send_header("X-Research-Probe", probe)
            match = getattr(self, "credential_match", "unknown")
            current = getattr(self, "credential_current", "unknown")
            length = getattr(self, "credential_length", 0)
            self.send_header("X-Research-Credential-Match", match)
            self.send_header("X-Research-Credential-Current", current)
            self.send_header("X-Research-Token-Length", str(length))
            print(f"erg-auth-probe id={probe} match={match} current={current} length={length} status={status}",
                  file=sys.stderr, flush=True)
        if status == 401:
            self.send_header("WWW-Authenticate", 'Bearer realm="emergence-research"')
            stage = getattr(self, "authorization_stage", None)
            if stage is not None:
                self.send_header("X-Research-Authorization", stage)
        if retry and str(retry).isdigit() and 1 <= int(retry) <= 3600:
            self.send_header("Retry-After", str(retry))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        target = self.requestline.split()[1]
        site = getattr(self.server.dispatch, "dashboard_origin", None)
        if site and target in {wire.MOUNT + suffix for suffix in ("/dashboard", "/dashboard.js", "/openapi.json")}:
            from pathlib import Path
            if target.endswith(".json"):
                content = wire.encode(dict(wire.SPEC, servers=[{"url": site + wire.MOUNT}]))
                mime = "application/json"
            else:
                script = target.endswith(".js")
                name = "dashboard.js" if script else "dashboard.html"
                content = Path(__file__).with_name(name).read_bytes()
                mime = "text/javascript" if script else "text/html"
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; "
                             "form-action 'none'; frame-ancestors 'none'")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)
            return
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        self.close_connection = True
        try:
            # BaseHTTPRequestHandler normalizes // paths. Validate the original target.
            target = self.requestline.split()[1]
            header_bytes = sum(len(key) + len(value) + 4 for key, value in self.headers.items())
            if header_bytes > 8192:
                wire.fail(413, "header_size", "Request headers exceed the byte limit.")
            spec, identifier, query = wire.operation(self.command, target)
            probe = self.single_header("X-Research-Probe")
            if probe is not None:
                if not wire.ID.fullmatch(probe):
                    wire.fail(400, "invalid_probe", "Invalid diagnostic request marker.")
                self.auth_probe = probe
            origin = self.single_header("Origin")
            if origin is not None and self.command == "POST" and not (
                    origin == getattr(self.server.dispatch, "dashboard_origin", None)
                    and self.single_header("Sec-Fetch-Site") == "same-origin"
                    and spec["operationId"] == "edit_pipeline"):
                wire.fail(403, "browser_mutation", "Browser-origin mutation is unavailable.")
            status, data, retry = self.server.dispatch(self, target, spec, identifier, query)
            if len(data) > wire.RESPONSE_BYTES:
                wire.fail(503, "response_size", "Response exceeds the configured size limit.", retry=15)
        except wire.Error as error:
            status, data, retry = error.status, wire.encode(error.body()), error.retry
        except (OSError, ValueError, sqlite3.Error):
            status, data, retry = 503, wire.encode(wire.Error(
                503, "host_unavailable", "Research host unavailable.", retry=15).body()), 15
        try:
            self.reply(status, data, retry)
        except OSError:
            pass


def host_dispatch(coordinator, key):
    def dispatch(handler, target, spec, identifier, query):
        header = handler.single_header(ASSERTION)
        now = coordinator.clock()
        policy = coordinator.policy.load()
        if key is None:
            if header is not None:
                wire.fail(401, "unexpected_assertion", "This listener uses direct research credentials.")
            principal = authenticate(policy, handler.bearer(), now)
            handler.server.limit(principal.id, handler.command)
            raw = handler.body()
        else:
            if handler.single_header("Authorization") is not None:
                wire.fail(401, "unexpected_bearer", "This listener requires an internal service assertion.")
            raw = handler.body()
            principal = verify_assertion(coordinator, key, policy, header, handler.command, target, raw, now)
            handler.server.limit(principal.id, handler.command)
        status, value = coordinator.request(principal, policy, spec, identifier, query, raw)
        return status, wire.encode(value), None
    return dispatch


def relay_dispatch(policy, key, upstream):
    def dispatch(handler, target, spec, identifier, query):
        now = time.time()
        loaded = policy.load()
        bearer = handler.bearer()
        if getattr(handler, "auth_probe", None):
            digest = wire.sha(bearer.encode("utf-8"))
            matches = [slot for auth in loaded["principals"].values() for slot in credential_slots(auth)
                       if hmac.compare_digest(digest, slot["token_sha256"])]
            handler.credential_match = "yes" if matches else "no"
            handler.credential_current = "yes" if any(now < deadline(auth["expires_at"]) for auth in matches) else "no"
            handler.credential_length = len(bearer)
        current = authenticate(loaded, bearer, now)
        handler.server.limit(current.id, handler.command)
        if spec["x-required-scope"] not in current.scopes:
            wire.fail(403, "missing_scope", "The requested operation is outside the credential scope.")
        raw = handler.body()
        if handler.command == "POST":
            wire.validate(spec["requestBody"]["content"]["application/json"]["schema"], wire.decode(raw))
        headers = {ASSERTION: assertion(key, current.id, handler.command, target, raw, now)}
        if raw:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(upstream + target, raw or None, headers, method=handler.command)
        try:
            with opener().open(request, timeout=5) as response:
                return upstream_result(response)
        except urllib.error.HTTPError as error:
            with error:
                if 400 <= error.code < 600:
                    return upstream_result(error)
            wire.fail(503, "upstream_status", "Research host returned an unexpected status.", retry=15)
        except (OSError, urllib.error.URLError):
            wire.fail(503, "host_unavailable", "Research host unavailable.", retry=15)
    dispatch.dashboard_origin = policy.load().get("dashboard_origin")
    return dispatch


@contextmanager
def serve_on(address, dispatch, tls=None):
    with Server(address, Handler) as server:
        server.dispatch = dispatch
        if tls:
            cert, key = tls
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)
            server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
        yield server


@contextmanager
def serve_activated(listener, dispatch):
    """Serve an already listening Unix socket owned by the reverse proxy boundary."""
    if listener.family != socket.AF_UNIX or not listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN):
        raise ValueError("the activation descriptor must be a listening Unix socket")
    with Server(listener.getsockname(), Handler, bind_and_activate=False) as server:
        server.socket.close()
        server.socket = listener
        server.dispatch = dispatch
        yield server
