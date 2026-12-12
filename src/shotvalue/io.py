"""Safe file writes.

Files under a synced folder (OneDrive, Dropbox…) can be locked for a moment
while the sync client uploads them, so overwriting a figure fails with
`OSError: [Errno 22] Invalid argument`. We write to a temporary file next to
the target, then swap it in, retrying while the target is locked.
"""
import os
import time
from pathlib import Path


def replace_with_retry(tmp, target, tries=20, wait=0.5):
    for i in range(tries):
        try:
            os.replace(tmp, target)
            return Path(target)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)


def save_fig(fig, path, **kwargs):
    """fig.savefig that survives a sync-client lock on the target."""
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, **kwargs)
    return replace_with_retry(tmp, path)
