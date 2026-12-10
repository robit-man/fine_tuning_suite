"""python -m training_suite.observatory {launch,serve,window,status,push,attach,detach,stage,mcp}"""

from __future__ import annotations

import argparse
import json
import sys

from training_suite.observatory import client


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m training_suite.observatory")
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch", help="start the daemon and open the window (idempotent)")
    launch.add_argument("--no-window", action="store_true")
    commands.add_parser("serve", help="run the daemon in the foreground")
    commands.add_parser("window", help="open the window")
    commands.add_parser("status", help="print the current state summary")
    commands.add_parser("mcp", help="run the MCP server on stdio")
    push = commands.add_parser("push", help="report a workflow state: push WORKFLOW key=value ... or a JSON object")
    push.add_argument("workflow")
    push.add_argument("fields", nargs="*", help="key=value (numbers parsed; metric.NAME=value; resources=a,b)")
    attach = commands.add_parser("attach", help="attach a source: a JSON spec (see sources.py)")
    attach.add_argument("spec")
    detach = commands.add_parser("detach")
    detach.add_argument("id")
    stage = commands.add_parser("stage", help="set a curriculum stage: stage CURRICULUM STAGE status=done note=...")
    stage.add_argument("curriculum")
    stage.add_argument("stage")
    stage.add_argument("fields", nargs="*")
    fit = commands.add_parser("fit", help="size a GPU lease to what Ollama and leases leave free (no daemon needed)")
    fit.add_argument("--want", type=int, required=True, help="MiB wanted")
    fit.add_argument("--floor", type=int, required=True, help="least MiB the job can run in")
    fit.add_argument("--gpus", default="", help="comma-separated indexes or uuids to choose from")
    fit.add_argument("--shell", action="store_true", help="print FIT_UUID= FIT_MIB= lines for eval")
    args = parser.parse_args()

    if args.command == "fit":
        from training_suite.observatory.broker import fit as size

        chosen = size(args.want, args.floor, [g for g in args.gpus.split(",") if g] or None)
        if chosen is None:
            print(json.dumps({"error": f"no GPU has {args.floor} MiB free of Ollama and leases"}), file=sys.stderr)
            sys.exit(3)
        if args.shell:
            return print(f"FIT_INDEX={chosen['index']}\nFIT_UUID={chosen['uuid']}\nFIT_MIB={chosen['mib']}")
        return print(json.dumps(chosen))

    if args.command == "serve":
        from training_suite.observatory.server import serve

        return serve()
    if args.command == "window":
        from training_suite.observatory.window import main as window

        return window()
    if args.command == "mcp":
        from training_suite.observatory.mcp_server import main as mcp

        return mcp()
    if args.command == "launch":
        return print(json.dumps(client.launch(window=not args.no_window)))
    client.ensure_running()
    if args.command == "status":
        from training_suite.observatory.summary import summary

        return print(summary(client.call("/api/state", timeout=10)))
    if args.command == "push":
        result = client.report(args.workflow, **parse_fields(args.fields))
    elif args.command == "attach":
        result = client.call("/api/attach", json.loads(args.spec))
    elif args.command == "detach":
        result = client.call("/api/detach", {"id": args.id})
    else:
        result = client.call("/api/stage", {"curriculum": args.curriculum, "stage": args.stage,
                                            **parse_fields(args.fields)})
    if result.get("ignored"):
        print(f"warning: ignored keys {result['ignored']} (use message= for a log line)", file=sys.stderr)
    print(json.dumps(result))
    sys.exit(1 if "error" in result else 0)


def parse_fields(pairs: list[str]) -> dict:
    if len(pairs) == 1 and pairs[0].startswith("{"):
        return json.loads(pairs[0])
    fields: dict = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        try:
            parsed = float(value) if value.strip() else value
        except ValueError:
            parsed = value
        if key.startswith("metric."):
            fields.setdefault("metrics", {})[key[7:]] = parsed
        elif key in ("resources", "workflows"):
            fields[key] = [part for part in value.split(",") if part]
        else:
            fields[key] = parsed
    return fields


if __name__ == "__main__":
    main()
