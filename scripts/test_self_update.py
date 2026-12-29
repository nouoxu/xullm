#!/usr/bin/env python3
"""Offline loopback end-to-end test for xullm self-update + scripts/package.py."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import platform
import struct
import subprocess
import tarfile
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "xullm"


def host_target() -> str:
    s = platform.system().lower()
    m = platform.machine().lower()
    os_n = "macos" if s == "darwin" else ("windows" if "win" in s else "linux")
    arch_n = "arm64" if ("arm" in m or "aarch64" in m) else "x64"
    return f"{os_n}-{arch_n}"


def fake_bin(target: str, fill: int) -> bytes:
    if target.startswith("macos-"):
        cpu = 0x0100000C if target == "macos-arm64" else 0x01000007
        return struct.pack("<II", 0xFEEDFACF, cpu) + bytes([fill]) * 120
    em = 183 if target == "linux-arm64" else 62
    return b"\x7fELF" + b"\x00" * 14 + struct.pack("<H", em) + bytes([fill]) * 108


def make_targz(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name=name)
        ti.size = len(data)
        ti.mode = 0o755
        tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def main() -> int:
    tgt = host_target()
    ver = "9.9.9"
    arch_name = f"xullm-{ver}-{tgt}.tar.gz"
    old_b = fake_bin(tgt, 0x41)
    new_b = fake_bin(tgt, 0x5A)
    good = make_targz(f"xullm-{ver}-{tgt}/xullm", new_b)
    bad = good + b"CORRUPT"
    sha = hashlib.sha256(good).hexdigest()
    sums = f"{sha}  {arch_name}\n".encode()
    latest = json.dumps({"tag_name": f"v{ver}"}).encode()

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/latest", "/bad/latest"):
                b, ct = latest, "application/json"
            elif self.path in (f"/download/v{ver}/SHA256SUMS.txt", f"/bad/download/v{ver}/SHA256SUMS.txt"):
                b, ct = sums, "text/plain"
            elif self.path == f"/download/v{ver}/{arch_name}":
                b, ct = good, "application/octet-stream"
            elif self.path == f"/bad/download/v{ver}/{arch_name}":
                b, ct = bad, "application/octet-stream"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        v = subprocess.check_output([str(BIN), "--version"], text=True).strip()
        assert "0.3.0" in v, v
        r_http = subprocess.run([str(BIN), "self-update", "--check", "--url", "http://evil.example/rel"], capture_output=True, text=True)
        assert r_http.returncode != 0 and "insecure" in (r_http.stdout + r_http.stderr).lower()
        chk = json.loads(subprocess.check_output([str(BIN), "self-update", "--check", "--json", "--url", base], text=True))
        assert chk["ok"] is True and chk["update_available"] is True and chk["latest_version"] == ver, chk
        with tempfile.TemporaryDirectory(prefix="xullm-upd-") as td:
            dst = Path(td) / "xullm"
            dst.write_bytes(old_b)
            rbd = subprocess.run([str(BIN), "self-update", "--url", f"{base}/bad", "--install-dir", td], capture_output=True, text=True)
            assert rbd.returncode != 0 and "SHA-256" in (rbd.stdout + rbd.stderr) and dst.read_bytes() == old_b
            ap = json.loads(subprocess.check_output([str(BIN), "self-update", "--json", "--url", base, "--install-dir", td], text=True))
            assert ap["ok"] is True and ap["relaunch_required"] is True and dst.read_bytes() == new_b, ap
            rb = json.loads(subprocess.check_output([str(BIN), "self-update", "--rollback", "--json", "--install-dir", td], text=True))
            assert rb["ok"] is True and rb["rolled_back"] is True and dst.read_bytes() == old_b, rb
        print("[XULLM SELF-UPDATE TESTS] PASS (5/5)")
        return 0
    finally:
        srv.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
