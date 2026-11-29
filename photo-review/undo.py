#!/usr/bin/env python3
"""
undo.py - put files moved by photo_review.py back where they came from.

  python undo.py C:\\PhotoReview\\_logs\\moves_20261129_101500.csv            (restore)
  python undo.py C:\\PhotoReview\\_logs\\moves_20261129_101500.csv --dry-run  (just show)

Never overwrites: if something already exists at the original location, that
file is skipped and reported. Empty folders left in the review folder are
removed afterwards. Running it twice is harmless.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def move_back(src: Path, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dest)
        return
    except OSError:
        pass
    shutil.copy2(src, dest)
    if sha256_file(src) != sha256_file(dest):
        dest.unlink()
        raise OSError("copy verification failed")
    os.remove(src)


def main():
    p = argparse.ArgumentParser(description="Undo moves made by photo_review.py")
    p.add_argument("move_log", help="moves_*.csv written by photo_review.py --apply")
    p.add_argument("--dry-run", action="store_true", help="only show what would be restored")
    a = p.parse_args()

    log_path = Path(a.move_log)
    with open(log_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    restored = skipped = 0
    touched_dirs = set()
    for r in reversed(rows):
        orig, moved = Path(r["original_path"]), Path(r["moved_to"])
        if not moved.exists():
            if orig.exists():
                continue  # already restored
            print(f"MISSING  {moved}")
            skipped += 1
            continue
        if orig.exists():
            print(f"SKIP (something already at original location) {orig}")
            skipped += 1
            continue
        if a.dry_run:
            print(f"would restore {moved} -> {orig}")
            restored += 1
            continue
        try:
            move_back(moved, orig)
            touched_dirs.add(moved.parent)
            restored += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {moved}: {e}")
            skipped += 1

    # tidy empty folders inside the review folder (never touches the photo library)
    review_root = log_path.resolve().parent.parent
    for d in sorted(touched_dirs, key=lambda x: len(str(x)), reverse=True):
        cur = d
        while cur != review_root and review_root in cur.parents:
            try:
                cur.rmdir()  # only succeeds when empty
            except OSError:
                break
            cur = cur.parent

    verb = "Would restore" if a.dry_run else "Restored"
    print(f"\n{verb} {restored} file(s); {skipped} skipped/failed.")
    if not a.dry_run:
        done = log_path.with_name(log_path.stem + f".undone_{datetime.now():%Y%m%d_%H%M%S}.txt")
        done.write_text(f"Undo run {datetime.now().isoformat()}: restored {restored}, skipped {skipped}\n",
                        encoding="utf-8")
    return 0 if skipped == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
