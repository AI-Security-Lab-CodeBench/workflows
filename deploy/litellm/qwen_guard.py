"""Fence the Qwen pool if an earlier gateway may still own upstream work."""

import os
from pathlib import Path


class QwenGuard:
    def __init__(self, path: Path) -> None:
        self.marker = path
        self.active = 0
        self.fenced = path.exists()

    def _sync_directory(self) -> None:
        fd = os.open(self.marker.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def begin(self) -> bool:
        if self.fenced:
            return False
        if not self.active:
            try:
                # Create the fence before dispatch. The volume survives
                # replacement and an exclusive create rejects a stale marker.
                with self.marker.open("xb") as file:
                    file.write(b"Qwen work may be outstanding\n")
                    file.flush()
                    os.fsync(file.fileno())
                self._sync_directory()
            except OSError:
                self.fenced = True
                return False
        self.active += 1
        return True

    def finish(self, confirmed: bool) -> None:
        self.active -= 1
        if not confirmed:
            self.fenced = True
        if not self.active and not self.fenced:
            try:
                self.marker.unlink()
                self._sync_directory()
            except OSError:
                self.fenced = True
