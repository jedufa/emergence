"""Run an opt-in gateway service or issue a typed research request."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from .client import Client, origin
from .policy import Policy, private_file
from .transport import host_dispatch, relay_dispatch, serve_activated, serve_on
from .wire import Error, SPEC, decode


def key_bytes(path):
    if path is None:
        return None
    data = bytes.fromhex(private_file(path, 256).decode("ascii").strip())
    if len(data) != 32:
        raise ValueError("relay key file must contain 32 random bytes encoded in hex")
    return data


def schedule(coordinator, halt):
    from . import history, monitor, native

    next_sample = 0
    seen = set()
    export_policy = None
    while not halt.is_set():
        try:
            if time.monotonic() >= next_sample:
                policy = coordinator.policy.load()
                identities = {}
                try:
                    snapshot = monitor.sample(policy, identities=identities)
                except (OSError, ValueError, KeyError):
                    snapshot = None
                approvals = policy.get("approved_report_sha256")
                if approvals != export_policy or len(seen) > 4096:
                    seen.clear()
                    export_policy = approvals
                reports = list(history.recent_reports(policy, seen)) if policy.get("monitor_owner") else []
                known = coordinator.known_campaigns(policy.get("monitor_owner"))
                active = {item["id"] for item in snapshot["campaigns"]} if snapshot is not None else set()
                stopped = list(monitor.stopped_statuses(policy, known, active))
                coordinator.reconcile_monitor(policy, snapshot, identities, reports, stopped)
                next_sample = time.monotonic() + 10
            coordinator.tick()
            native.tick(coordinator)
        except Error as error:
            if error.code != "policy_unavailable":
                raise
        halt.wait(0.25)


def serve(args):
    if args.command == "serve" and not ipaddress.ip_address(args.listen).is_loopback:
        raise ValueError("workstation ingress binds to loopback")
    policy = Policy(args.policy, relay=args.command == "relay")
    policy.load()
    key = key_bytes(args.relay_key)
    if args.command == "relay":
        if key is None:
            raise ValueError("relay requires its independent service key")
        address = (args.listen, args.port)
        dispatch = relay_dispatch(policy, key, origin(args.upstream, loopback_only=True))
        if args.socket_activation:
            if (args.cert or args.tls_key or os.environ.get("LISTEN_PID") != str(os.getpid())
                    or os.environ.get("LISTEN_FDS") != "1"):
                raise ValueError("one systemd-owned Unix listener is required")
            with socket.socket(fileno=3) as listener, serve_activated(listener, dispatch) as server:
                server.serve_forever()
        else:
            if not args.cert or not args.tls_key:
                raise ValueError("a TCP relay requires TLS")
            with serve_on(address, dispatch, tls=(args.cert, args.tls_key)) as server:
                server.serve_forever()
        return
    from .coordinator import Coordinator

    with Coordinator(args.state, policy) as coordinator:
        stop = threading.Event()
        dispatch = host_dispatch(coordinator, key)
        with serve_on((args.listen, args.port), dispatch) as server:
            worker = threading.Thread(target=schedule, args=(coordinator, stop), name="erg-coordinator")
            worker.start()
            try:
                server.serve_forever()
            finally:
                stop.set()
                worker.join()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("serve", "relay"):
        service = commands.add_parser(name)
        service.add_argument("--policy", type=Path, required=True)
        service.add_argument("--listen", default="127.0.0.1")
        service.add_argument("--port", type=int, default=8765 if name == "serve" else 8443)
        service.add_argument("--relay-key", type=Path, required=name == "relay")
        if name == "serve":
            service.add_argument("--state", type=Path, required=True)
        else:
            service.add_argument("--upstream", required=True)
            service.add_argument("--cert", type=Path)
            service.add_argument("--tls-key", type=Path)
            service.add_argument("--socket-activation", action="store_true",
                                 help="use one systemd-owned Unix socket behind a TLS reverse proxy")
    for name in ("call", "download"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--config", type=Path, required=True)
        if name == "call":
            operations = sorted(spec["operationId"] for methods in SPEC["paths"].values() for spec in methods.values())
            cmd.add_argument("operation", choices=operations)
            cmd.add_argument("--id")
            cmd.add_argument("--query", action="append", default=[])
            cmd.add_argument("--body", type=Path, help="JSON file containing the complete typed request")
        else:
            cmd.add_argument("artifact_id")
            cmd.add_argument("output", type=Path)
    grant_cmd = commands.add_parser("grant", help="Owner-local grant administration")
    grant_cmd.add_argument("--policy", type=Path, default=Path.home()/".config/emergence-gateway/policy.json")
    grant_cmd.add_argument("--state", type=Path, default=Path.home()/".local/state/emergence-gateway")
    choices = grant_cmd.add_subparsers(dest="action", required=True)
    choices.add_parser("list")
    for action in ("approve", "deny", "revoke", "auto-on", "auto-off"):
        item = choices.add_parser(action)
        item.add_argument("identifier", metavar={"auto-on": "POOL_GRANT_ID",
                          "auto-off": "PRINCIPAL"}.get(action, "REQUEST_ID"))
    observe = commands.add_parser("observe-stopped")
    observe.add_argument("--policy", type=Path, required=True)
    observe.add_argument("--state", type=Path, required=True)
    observe.add_argument("--approval", type=Path, required=True, help="owner-only exact observation descriptor")
    args = cli.parse_args(argv)
    try:
        if args.command in {"serve", "relay"}:
            serve(args)
            return 0
        if args.command == "grant":
            from .grants import manage
            result = manage(args.state, args.policy, args.action, getattr(args, "identifier", None), time.time())
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "observe-stopped":
            from .coordinator import Coordinator
            from .observe import read_stopped, reduced_panel
            approval = decode(private_file(args.approval))
            spec = approval["spec"]
            manifest, rows, receipts, audited = read_stopped(
                approval["root"], approval["checkout"], spec, approval["manifest_sha256"],
                approval["source_revision"])
            fields = reduced_panel(spec, approval["control_arm"], rows)
            with Coordinator(args.state, Policy(args.policy)) as coordinator:
                job = coordinator.import_observation(approval["principal"], fields, manifest, audited, receipts)
            print(json.dumps(job, indent=2))
            return 0
        client = Client.from_config(args.config)
        if args.command == "download":
            response = client.download(args.artifact_id, args.output)
            status = 200
        else:
            if args.body is None:
                body = None
            else:
                with args.body.open("rb") as stream:
                    body = decode(stream.read(65537))
            status, response = client.call(args.operation, resource_id=args.id,
                                           query=dict(item.split("=", 1) for item in args.query), body=body)
        print(json.dumps(response, indent=2, ensure_ascii=False))
        return int(status >= 400)
    except KeyboardInterrupt:
        return 0
    except (Error, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        # Keep raw paths, transport errors and credentials out of user-facing output.
        print(str(error) if isinstance(error, Error) else "Gateway operation failed.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
