"""Drive a Colab VM over the REST API, independently of the CLI session record.

    ~/.local/share/uv/tools/google-colab-cli/bin/python colab/drive.py <cmd> ...

Run it with the colab-cli tool env's own interpreter; a system python3 fails on
pydantic_core.

Why this exists: the runtime proxy token has a 1-hour TTL. When it expires the
CLI prunes the local session record and kills the keep-alive daemon with it, and
the VM is reclaimed roughly 40 minutes later -- long after the event that doomed
it. `colab upload` then reports `File or directory not found` for a remote path
that is perfectly fine; that error is the symptom of the prune, not evidence
about the VM. So once a job is launched, nothing here routes through
`colab -s <name>`: every call re-mints credentials, calls keep_alive before it
does anything else, and depends on no local state.

Do NOT run `colab new` to recover an orphaned session -- it provisions a second
billable GPU rather than reattaching to the first.

    keepalive                      touch the VM and report what is assigned
    ls    <remote_dir>             list a directory
    cat   <remote_file> [--tail N] read a text file
    get   <remote_file> <local>    download (handles base64 payloads)
    put   <local> <remote>         upload
    run   <local_py> [--timeout N] execute a local script on the VM
    watch <remote_log> --done M    poll a log, refreshing keep-alive each pass
"""

import argparse
import base64
import os
import shutil
import sys
import time

import requests

CONFIG = os.path.expanduser("~/.colab-cli-oauth-config.json")
MATCH = os.environ.get("COLAB_MATCH", "a100")


def connect():
    """Mint fresh credentials, keep the VM alive, return its proxy info."""
    from colab_cli.auth import AuthProvider, get_credentials
    from colab_cli.client import Client, Prod

    try:
        creds = get_credentials(CONFIG, provider=AuthProvider.ADC)
    except Exception:
        creds = get_credentials(CONFIG, provider=AuthProvider.OAUTH2)

    client = Client(Prod(), creds)
    assignment = next(
        (a for a in client.list_assignments() if MATCH.lower() in a.endpoint.lower()),
        None,
    )
    if assignment is None:
        raise SystemExit(f"no assignment matching {MATCH!r} -- the VM may be gone")

    # Before anything else. Reading a log does not reset the idle timer.
    client.keep_alive_assignment(assignment.endpoint)
    return assignment, assignment.runtime_proxy_info


def contents(proxy, path, method="GET", payload=None, params=None):
    query = {"authuser": "0", "colab-runtime-proxy-token": proxy.token}
    query.update(params or {})
    url = f"{proxy.url}/api/contents/{path.lstrip('/')}"
    response = requests.request(method, url, params=query, json=payload, timeout=300)
    response.raise_for_status()
    return response.json() if response.content else {}


def read_text(proxy, path):
    """Return a remote file as text, whatever format the API chose."""
    payload = contents(proxy, path, params={"content": "1"})
    if payload.get("format") == "base64":
        return base64.b64decode(payload["content"]).decode("utf-8", "replace")
    return payload.get("content", "")


def cmd_keepalive(args, assignment, proxy):
    print(f"assignment {assignment.endpoint}")
    print(f"proxy      {proxy.url}")
    print("keep-alive ok")


def cmd_ls(args, assignment, proxy):
    listing = contents(proxy, args.path, params={"content": "1"})
    for entry in sorted(listing.get("content", []), key=lambda c: c["name"]):
        size = entry.get("size")
        print(f"  {entry['type']:<9} {str(size if size is not None else '-'):>12}  "
              f"{entry['name']}")


def cmd_cat(args, assignment, proxy):
    text = read_text(proxy, args.path)
    lines = text.splitlines()
    for line in (lines[-args.tail:] if args.tail else lines):
        print(line)


def download(proxy, remote, local):
    """Stream a remote file to disk.

    Jupyter's /files/ endpoint serves raw bytes. The contents API would wrap a
    170 MB checkpoint in base64 inside a JSON document -- a third larger on the
    wire and fully buffered in memory at both ends -- so that is only the
    fallback.
    """
    os.makedirs(os.path.dirname(os.path.abspath(local)) or ".", exist_ok=True)
    query = {"authuser": "0", "colab-runtime-proxy-token": proxy.token}
    url = f"{proxy.url}/files/{remote.lstrip('/')}"

    try:
        with requests.get(url, params=query, stream=True, timeout=900) as response:
            response.raise_for_status()
            written = 0
            with open(local, "wb") as handle:
                for chunk in response.iter_content(1 << 20):
                    handle.write(chunk)
                    written += len(chunk)
        return written
    except requests.HTTPError:
        payload = contents(proxy, remote, params={"content": "1"})
        blob = (base64.b64decode(payload["content"])
                if payload.get("format") == "base64"
                else payload.get("content", "").encode())
        with open(local, "wb") as handle:
            handle.write(blob)
        return len(blob)


def cmd_get(args, assignment, proxy):
    written = download(proxy, args.remote, args.local)
    print(f"{args.remote} -> {args.local} ({written} bytes)")


def newest_checkpoint(proxy, remote_dir):
    listing = contents(proxy, remote_dir, params={"content": "1"})
    checkpoints = [
        (int(c["name"].split("-")[1]), c["name"])
        for c in listing.get("content", [])
        if c["type"] == "directory" and c["name"].startswith("checkpoint-")
        and c["name"].split("-")[-1].isdigit()
    ]
    return max(checkpoints) if checkpoints else (None, None)


def cmd_pull(args, assignment, proxy):
    """Copy the newest checkpoint down, so a VM reclaim costs minutes not hours.

    Checkpoints live only on the VM. Keep-alive makes a reclaim unlikely, not
    impossible, and save_total_limit prunes the VM's own copies as it goes.
    """
    deadline = time.time() + args.max_seconds if args.max_seconds else None
    os.makedirs(args.out_dir, exist_ok=True)
    pulled = set()

    while True:
        try:
            if pulled:
                assignment, proxy = connect()

            step, name = newest_checkpoint(proxy, args.remote_dir)
            log = read_text(proxy, args.log) if args.log else ""

            if name and name not in pulled:
                target = os.path.join(args.out_dir, name)
                listing = contents(proxy, f"{args.remote_dir}/{name}",
                                   params={"content": "1"})
                total = 0
                for entry in listing.get("content", []):
                    if entry["type"] != "file":
                        continue
                    got = download(proxy, f"{args.remote_dir}/{name}/{entry['name']}",
                                   os.path.join(target, entry["name"]))
                    if entry.get("size") and got != entry["size"]:
                        raise IOError(f"{entry['name']}: got {got} of {entry['size']}")
                    total += got
                pulled.add(name)
                print(f"[pull] {time.strftime('%H:%M:%S')} {name} "
                      f"-> {target} ({total/1e6:.0f} MB)", flush=True)

                # Keep only the newest few; each is ~277 MB.
                local = sorted(
                    (int(d.split("-")[1]), d) for d in os.listdir(args.out_dir)
                    if d.startswith("checkpoint-") and d.split("-")[-1].isdigit())
                for _, old in local[:-args.keep]:
                    shutil.rmtree(os.path.join(args.out_dir, old), ignore_errors=True)
                    print(f"[pull] pruned local {old}", flush=True)
            else:
                print(f"[pull] {time.strftime('%H:%M:%S')} newest={name} "
                      f"already held, keep-alive ok", flush=True)

            if args.done and args.done in log:
                print(f"[pull] saw {args.done}", flush=True)
                return 0
        except Exception as exc:
            print(f"[pull] retry: {type(exc).__name__}: {str(exc)[:140]}", flush=True)

        if deadline and time.time() > deadline:
            return 0
        time.sleep(args.interval)


# A single base64 PUT of a large file is accepted and then silently dropped:
# 170 MB of weights became a 227 MB JSON body and never landed, while the call
# returned success. Anything above this goes up in parts and is verified.
PUT_CHUNK = 24 * 1024 * 1024


def remote_size(proxy, path):
    try:
        return contents(proxy, path, params={"content": "0"}).get("size")
    except requests.HTTPError:
        return None


def put_blob(proxy, blob, remote):
    contents(proxy, remote, method="PUT", payload={
        "type": "file", "format": "base64",
        "content": base64.b64encode(blob).decode(),
    })


def cmd_put(args, assignment, proxy):
    blob = open(args.local, "rb").read()

    if len(blob) <= PUT_CHUNK:
        put_blob(proxy, blob, args.remote)
        got = remote_size(proxy, args.remote)
        if got != len(blob):
            raise SystemExit(f"upload verify failed: remote {got} of {len(blob)} bytes")
        print(f"{args.local} -> {args.remote} ({len(blob)} bytes, verified)")
        return

    parts = [blob[i:i + PUT_CHUNK] for i in range(0, len(blob), PUT_CHUNK)]
    for index, part in enumerate(parts):
        name = f"{args.remote}.part{index:03d}"
        assignment, proxy = connect()          # each part re-mints and keeps alive
        put_blob(proxy, part, name)
        got = remote_size(proxy, name)
        if got != len(part):
            raise SystemExit(f"part {index} failed: remote {got} of {len(part)} bytes")
        print(f"  part {index + 1}/{len(parts)} ok ({len(part)} bytes)", flush=True)

    print(f"{args.local} -> {args.remote} ({len(blob)} bytes in {len(parts)} parts)")
    print("  now run:  drive.py join <remote> <nparts> <expected_bytes>")


def cmd_join(args, assignment, proxy):
    """Concatenate uploaded parts on the VM and verify the result."""
    from colab_cli.runtime import ColabRuntime

    code = (
        "import os\n"
        f"target = {args.remote!r}\n"
        f"n = {args.nparts}\n"
        "with open(target, 'wb') as out:\n"
        "    for i in range(n):\n"
        "        p = f'{target}.part{i:03d}'\n"
        "        with open(p, 'rb') as fh:\n"
        "            out.write(fh.read())\n"
        "        os.remove(p)\n"
    )
    runtime = ColabRuntime(url=proxy.url, token=proxy.token)
    try:
        runtime.execute_code(code, timeout=args.timeout)
    except Exception as exc:
        print(f"[join] execute returned {type(exc).__name__}; verifying anyway", flush=True)

    deadline = time.time() + 300
    while time.time() < deadline:
        assignment, proxy = connect()
        got = remote_size(proxy, args.remote)
        if got == args.expect:
            print(f"{args.remote} joined and verified ({got} bytes)")
            return 0
        time.sleep(10)

    raise SystemExit(f"join failed: remote {remote_size(proxy, args.remote)} "
                     f"of {args.expect} bytes")


def cmd_run(args, assignment, proxy):
    from colab_cli.runtime import ColabRuntime

    runtime = ColabRuntime(url=proxy.url, token=proxy.token)
    code = open(args.script, encoding="utf-8").read()
    for reply in runtime.execute_code(code, timeout=args.timeout):
        for key in ("text", "traceback", "evalue"):
            if key in reply:
                value = reply[key]
                print("".join(value) if isinstance(value, list) else value, end="")
    print()


def cmd_watch(args, assignment, proxy):
    """Poll a log. Every pass reconnects, so no single expiry ends the watch."""
    deadline = time.time() + args.max_seconds if args.max_seconds else None
    seen = 0

    while True:
        try:
            if seen:                                    # first pass already connected
                assignment, proxy = connect()
            text = read_text(proxy, args.path)
        except Exception as exc:
            # An unreadable poll is a retry, not a failure. The job outlives it.
            print(f"[watch] retry: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            time.sleep(args.interval)
            continue

        seen += 1
        lines = text.splitlines()
        print(f"--- {time.strftime('%H:%M:%S')}  {len(lines)} lines  keep-alive ok",
              flush=True)
        for line in lines[-args.tail:]:
            print(line, flush=True)

        for marker in filter(None, [args.done, args.fail]):
            if marker in text:
                print(f"[watch] saw {marker}", flush=True)
                return 0 if marker == args.done else 1

        if deadline and time.time() > deadline:
            print("[watch] time budget reached; the job is unaffected", flush=True)
            return 0
        time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("keepalive")

    p = sub.add_parser("ls"); p.add_argument("path", nargs="?", default="/content")
    p = sub.add_parser("cat"); p.add_argument("path"); p.add_argument("--tail", type=int, default=0)
    p = sub.add_parser("get"); p.add_argument("remote"); p.add_argument("local")
    p = sub.add_parser("put"); p.add_argument("local"); p.add_argument("remote")
    p = sub.add_parser("run"); p.add_argument("script"); p.add_argument("--timeout", type=float, default=300)

    p = sub.add_parser("join")
    p.add_argument("remote"); p.add_argument("nparts", type=int)
    p.add_argument("expect", type=int); p.add_argument("--timeout", type=float, default=120)

    p = sub.add_parser("pull")
    p.add_argument("--remote-dir", default="/content/outputs/qwen3_5_4b_fairleap")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--log", default="/content/logs/train.log")
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--done", default="TRAINING_COMPLETE")
    p.add_argument("--max-seconds", type=int, default=0)

    p = sub.add_parser("watch")
    p.add_argument("path")
    p.add_argument("--tail", type=int, default=20)
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--done", default="TRAINING_COMPLETE")
    p.add_argument("--fail", default="")
    p.add_argument("--max-seconds", type=int, default=0)

    args = parser.parse_args()
    assignment, proxy = connect()
    handler = globals()[f"cmd_{args.cmd}"]
    return handler(args, assignment, proxy) or 0


if __name__ == "__main__":
    sys.exit(main())
