"""Fail closed on official-test access unless an approved committed v2 lock matches."""

import json
from pathlib import Path
import subprocess

from ..data import digest

DEVELOPMENT = ("train", "val")


def require_partition(split, *, final=False, lock=Path("research/heldout_lock_v2.json")):
    if split in DEVELOPMENT:
        return
    if split != "test":
        raise ValueError(f"Unknown official partition: {split}")
    if not final or not lock.is_file():
        raise PermissionError("Official test partition is quarantined under protocol v2")
    permission = json.loads(lock.read_text(encoding="utf-8"))
    approval_path = lock.with_name("heldout_approval_v2.json")
    if not approval_path.is_file():
        raise PermissionError("A separate written approval is required for this v2 lock")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    committed = subprocess.run(["git", "show", f"HEAD:{lock.as_posix()}"], capture_output=True)
    if (permission.get("protocol_version") != 2 or not approval.get("owner_written_confirmation")
            or approval.get("approved_lock_sha256") != digest(lock)
            or committed.returncode or committed.stdout != lock.read_bytes()):
        raise PermissionError("The current v2 lock does not have matching written authorization")
