#!/usr/bin/env python3
"""Package xullm release archive and update SHA256SUMS.txt."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def read_version() -> str:
    txt = (ROOT / "xu.xun").read_text(encoding="utf-8")
    m = re.search(r"^version:\s*!ver\s+([^\s]+)$", txt, re.MULTILINE)
    if not m:
        raise SystemExit("Missing version in xu.xun")
    return m.group(1)


def write_checksums(dist_dir: Path) -> None:
    lines = []
    for p in sorted(dist_dir.iterdir()):
        if p.is_file() and (p.name.endswith(".tar.gz") or p.name.endswith(".zip")):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}")
    (dist_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--bin", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "build" / "dist")
    ap.add_argument("--version", default="")
    args = ap.parse_args()

    ver = (args.version or read_version()).lstrip("v")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"xullm-{ver}-{args.target}"
    is_win = args.target.startswith("windows-")
    ext = "zip" if is_win else "tar.gz"
    archive = out_dir / f"{stem}.{ext}"
    exe_name = "xullm.exe" if is_win else "xullm"

    with tempfile.TemporaryDirectory(prefix="xullm-pkg-") as td:
        stage = Path(td) / stem
        stage.mkdir(parents=True)
        dst = stage / exe_name
        shutil.copy2(args.bin, dst)
        if not is_win:
            dst.chmod(0o755)
        for doc in ("LICENSE", "README.md", "README.zh-CN.md", "REFERENCES.md"):
            p = ROOT / doc
            if p.is_file():
                shutil.copy2(p, stage / doc)
        if is_win:
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for f in sorted(stage.rglob("*")):
                    if f.is_file():
                        zf.write(f, f.relative_to(stage.parent))
        else:
            with tarfile.open(archive, "w:gz") as tf:
                tf.add(stage, arcname=stem)
    write_checksums(out_dir)
    print(f"Packaged {archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
