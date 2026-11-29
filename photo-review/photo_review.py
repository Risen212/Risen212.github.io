#!/usr/bin/env python3
"""
photo_review.py - offline review of an old photo library.

Finds exact and near duplicates, and "junk" photos (receipts, documents,
screenshots, whiteboards, blurry shots) with a local CLIP model.

SAFETY
  * Dry run by default: only the report is written. Nothing is moved.
  * With --apply, flagged files are MOVED (never deleted, never edited) into
    <review-dir>\\<category>\\<same relative path>, every move is logged to a
    CSV, and an undo script is written next to the log.
  * The network is blocked inside this process for every normal run. Only
    `--download-model` (which fetches model weights, nothing else) may connect.

Usage
  python photo_review.py --download-model            (once, needs internet)
  python photo_review.py "C:\\Users\\Ryan\\Pictures"   (dry run -> report)
  python photo_review.py "C:\\Users\\Ryan\\Pictures" --apply
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# Configuration you may want to edit
# --------------------------------------------------------------------------
IMAGE_EXTS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp", ".3g2", ".wmv",
              ".mts", ".m2ts", ".mpg", ".mpeg", ".webm", ".flv", ".vob", ".mod"}

# Content labels: each category is scored by its best-matching prompt and a
# softmax is taken over the categories. "normal" is the label junk has to
# clearly beat before anything is flagged.
LABELS: dict[str, list[str]] = {
    "receipt": [
        "a photo of a receipt",
        "a photo of a printed shopping receipt",
        "a photo of a bill or invoice",
    ],
    "document": [
        "a photo of a document",
        "a photo of a sheet of paper with printed text",
        "a scanned page of text",
        "a photo of a form, letter or handwritten notes on paper",
    ],
    "screenshot": [
        "a screenshot of a phone screen",
        "a screenshot of a computer screen",
        "a screenshot of a website or app",
        "a screenshot of a text message conversation",
    ],
    "whiteboard": [
        "a photo of a whiteboard",
        "a photo of a whiteboard with writing and diagrams",
        "a photo of a chalkboard",
    ],
    "meme": [
        "an internet meme with a text caption",
        "an image macro meme with bold white text",
        "a funny picture with a caption",
        "a good morning greeting image with decorative text",
        "an inspirational quote image",
        "a cartoon or comic strip",
        "a screenshot of a social media post",
    ],
    "screen_photo": [
        "a photo of a computer monitor taken with a phone",
        "a photo of a laptop screen",
        "a photo of a TV screen",
        "a photo of a projector slide in a presentation",
        "a photo of a presentation slide on a screen in a meeting room",
    ],
    "sensitive": [
        "a photo of a credit card",
        "a photo of a bank card",
        "a photo of a passport",
        "a photo of a driver's license",
        "a photo of an ID card",
        "a photo of a boarding pass",
        "a photo of a bank check",
        "a QR code",
        "a barcode",
    ],
    "accidental": [
        "an accidental photo taken inside a pocket",
        "a finger covering the camera lens",
        "an accidental photo of the floor",
        "an accidental photo of the ceiling",
        "an almost completely black photo",
        "a blank, featureless photo",
    ],
    "normal": [
        "a photo of people",
        "a photo of a person",
        "a family photo",
        "a group photo of friends",
        "a selfie",
        "a photo of a child",
        "a photo of a landscape",
        "a photo of a place",
        "a travel photo",
        "a photo of a city street",
        "a photo of nature",
        "a photo of a pet",
        "a photo of an animal",
        "a photo of food",
        "a photo of a building",
        "a photo of a party or event",
        "a photo of a beach",
        "a photo of a house or room",
        "a photo of a car",
        "a photo of flowers",
        "a photo taken at night",
        "a photo of fireworks",
        "a photo of a concert",
        "a photo of a sunset",
    ],
}
CONTENT_JUNK = [c for c in LABELS if c != "normal"]
# Blur is independent of what is in the picture, so it is scored separately:
# CLIP "blurry vs sharp" plus a local edge-sharpness measure (see blur_flag).
BLUR_PROMPTS = {
    "blurry": ["a blurry photo", "an out of focus photo", "a photo with heavy motion blur",
               "a very blurry, unfocused picture"],
    "sharp": ["a sharp photo", "an in-focus photo", "a clear, detailed photo",
              "a crisp, well focused picture"],
}
JUNK_CATEGORIES = CONTENT_JUNK + ["blurry", "tiny"]

# "meme" is only flagged when CLIP agrees AND the file looks forwarded/downloaded:
# no camera make/model in EXIF, or a messaging/download file or folder name.
# (WhatsApp strips EXIF from real family photos too, so no-EXIF alone never flags.)
FORWARD_NAME_PATTERNS = [
    r"^IMG-\d{8}-WA\d+",                  # WhatsApp
    r"-WA\d{4}",                           # WhatsApp variants
    r"^FB_IMG_",                           # Facebook
    r"^received_",                         # Messenger
    r"^Messenger_",
    r"^Snapchat-",
    r"^(tumblr|pinterest)_",
    r"^photo_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}",  # Telegram
    r"^(images|image|download|unnamed)(\s*\(\d+\))?\.\w+$",  # browser "save image"
    r"^inshot_",
]
FORWARD_FOLDER_WORDS = ["whatsapp", "telegram", "messenger", "download", "saved pictures",
                        "memes", "reddit", "signal", "viber", "wechat"]

# Accidental-shot heuristics on a grayscale copy (0-255)
ACCIDENTAL_BLACK_P99 = 25     # brightest 1% of pixels still nearly black -> lens covered / pocket
ACCIDENTAL_WHITE_P1 = 235     # darkest 1% still nearly white -> blown out frame
ACCIDENTAL_MIN_STD = 5        # almost no variation at all -> blank frame

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"
SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_VERSION = 3


def default_review_dir() -> Path:
    if os.name == "nt":
        return Path(r"C:\PhotoReview")
    return Path.home() / "PhotoReview"


# --------------------------------------------------------------------------
# Offline guard
# --------------------------------------------------------------------------
def block_network() -> None:
    """Make any outbound connection from this process fail loudly."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    def _blocked(*_a, **_k):
        raise ConnectionError("photo_review: network access is disabled for this run")

    socket.socket.connect = _blocked          # type: ignore[assignment]
    socket.socket.connect_ex = _blocked       # type: ignore[assignment]
    socket.create_connection = _blocked       # type: ignore[assignment]
    socket.getaddrinfo = _blocked             # type: ignore[assignment]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} PB"


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def import_imaging():
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 400_000_000  # allow big panoramas
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        log("WARNING: pillow-heif not installed; HEIC files will be reported as unreadable.")
    return Image, ImageOps


# --------------------------------------------------------------------------
# Cache (SQLite)
# --------------------------------------------------------------------------
EXTRA_META = ["make", "model", "taken", "mean", "std", "p1", "p99"]


class Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
        ver = self.db.execute("SELECT value FROM meta WHERE key='version'").fetchone()
        if ver and ver[0] != str(CACHE_VERSION):
            self.db.executescript("DROP TABLE IF EXISTS files; DROP TABLE IF EXISTS sha; "
                                  "DROP TABLE IF EXISTS emb; DELETE FROM meta;")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS files(
                path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER,
                width INTEGER, height INTEGER, phash TEXT, sharpness REAL, extra TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS sha(
                path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, sha256 TEXT);
            CREATE TABLE IF NOT EXISTS emb(
                path TEXT, model TEXT, size INTEGER, mtime_ns INTEGER, vec BLOB,
                PRIMARY KEY(path, model));
            """
        )
        self.db.execute("INSERT OR IGNORE INTO meta VALUES('version', ?)", (str(CACHE_VERSION),))
        self.db.commit()

    def get_meta(self, rec):
        r = self.db.execute("SELECT size, mtime_ns, width, height, phash, sharpness, extra, error FROM files "
                            "WHERE path=?", (rec["abs"],)).fetchone()
        if r and r[0] == rec["size"] and r[1] == rec["mtime_ns"]:
            m = {"width": r[2], "height": r[3], "phash": r[4], "sharpness": r[5], "error": r[7]}
            m.update(json.loads(r[6] or "{}"))
            return m
        return None
        return None

    def put_meta(self, rec, meta):
        extra = {k: meta.get(k) for k in EXTRA_META}
        self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?,?,?,?)",
                        (rec["abs"], rec["size"], rec["mtime_ns"], meta["width"], meta["height"],
                         meta["phash"], meta["sharpness"], json.dumps(extra), meta["error"]))

    def get_sha(self, rec):
        r = self.db.execute("SELECT size, mtime_ns, sha256 FROM sha WHERE path=?", (rec["abs"],)).fetchone()
        if r and r[0] == rec["size"] and r[1] == rec["mtime_ns"]:
            return r[2]
        return None

    def put_sha(self, rec, digest):
        self.db.execute("INSERT OR REPLACE INTO sha VALUES(?,?,?,?)",
                        (rec["abs"], rec["size"], rec["mtime_ns"], digest))

    def get_emb(self, rec, model):
        r = self.db.execute("SELECT size, mtime_ns, vec FROM emb WHERE path=? AND model=?",
                            (rec["abs"], model)).fetchone()
        if r and r[0] == rec["size"] and r[1] == rec["mtime_ns"]:
            return r[2]
        return None

    def put_emb(self, rec, model, blob):
        self.db.execute("INSERT OR REPLACE INTO emb VALUES(?,?,?,?,?)",
                        (rec["abs"], model, rec["size"], rec["mtime_ns"], blob))

    def commit(self):
        self.db.commit()

    def close(self):
        self.db.commit()
        self.db.close()


# --------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------
def scan(root: Path, review_dir: Path):
    images, videos = [], []
    review_res = review_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        # never descend into the review folder or hidden/system folders
        keep = []
        for d in dirnames:
            full = dp / d
            if d.startswith(".") or d.lower() in {"$recycle.bin", "system volume information"}:
                continue
            if full.resolve() == review_res:
                continue
            keep.append(d)
        dirnames[:] = sorted(keep)
        for name in sorted(filenames):
            ext = os.path.splitext(name)[1].lower()
            if ext not in IMAGE_EXTS and ext not in VIDEO_EXTS:
                continue
            full = dp / name
            try:
                st = full.stat()
            except OSError:
                continue
            rec = {"abs": str(full.resolve()), "rel": str(full.relative_to(root)),
                   "size": st.st_size, "mtime_ns": st.st_mtime_ns}
            (images if ext in IMAGE_EXTS else videos).append(rec)
    return images, videos


# --------------------------------------------------------------------------
# CLIP model
# --------------------------------------------------------------------------
def load_clip(args, allow_download: bool):
    import torch
    import open_clip

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            args.model, pretrained=args.pretrained, cache_dir=str(models_dir), device=device)
    except Exception as e:  # noqa: BLE001
        if allow_download:
            raise
        sys.exit(
            f"\nCould not load the CLIP model from {models_dir}\n  ({type(e).__name__}: {e})\n\n"
            "Download it once (needs internet) with:\n"
            "  python photo_review.py --download-model\n"
            "or run with --no-junk to skip junk detection.\n")
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)
    return model, preprocess, tokenizer, device


def text_features(model, tokenizer, device, labels):
    import torch
    prompts, owners = [], []
    for cat, ps in labels.items():
        for p in ps:
            prompts.append(p)
            owners.append(cat)
    with torch.no_grad():
        tok = tokenizer(prompts).to(device)
        tf = model.encode_text(tok).float()
        tf = tf / tf.norm(dim=-1, keepdim=True)
    return tf.cpu().numpy(), owners


def classify(embs, tf, owners, logit_scale: float, cats):
    """Returns array (N, len(cats)) of probabilities (best prompt per category, softmax)."""
    import numpy as np
    sims = embs @ tf.T                                   # (N, P)
    cat_logits = np.stack([sims[:, [i for i, o in enumerate(owners) if o == c]].max(axis=1)
                           for c in cats], axis=1) * logit_scale
    cat_logits -= cat_logits.max(axis=1, keepdims=True)
    e = np.exp(cat_logits)
    return e / e.sum(axis=1, keepdims=True), cats


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def analyse(images, args, cache: Cache):
    import numpy as np
    import imagehash
    from tqdm import tqdm
    Image, ImageOps = import_imaging()

    model_key = f"{args.model}/{args.pretrained}"
    need_emb = not args.no_junk
    clip = None

    meta = {}
    embs = {}
    todo = []
    for rec in images:
        m = cache.get_meta(rec)
        e = cache.get_emb(rec, model_key) if need_emb else None
        if m is not None:
            meta[rec["abs"]] = m
        if e is not None:
            embs[rec["abs"]] = np.frombuffer(e, dtype=np.float16).astype(np.float32)
        if m is None or (need_emb and e is None and not (m and m["error"])):
            todo.append(rec)

    log(f"Cache: {len(images) - len(todo)} of {len(images)} images already analysed.")

    if todo:
        if need_emb:
            clip = load_clip(args, allow_download=False)
            model, preprocess, _, device = clip
            log(f"CLIP model {model_key} on {device.upper()}")
        import torch

        def work(rec):
            out = {"width": None, "height": None, "phash": None, "sharpness": None, "error": None}
            out.update({k: None for k in EXTRA_META})
            tensor = None
            try:
                with Image.open(rec["abs"]) as im:
                    out.update(read_exif(im))
                    im = ImageOps.exif_transpose(im)
                    out["width"], out["height"] = im.size
                    if getattr(im, "format", None) == "JPEG":
                        im.draft("RGB", (512, 512))
                    im = im.convert("RGB")
                    im.thumbnail((768, 768))
                    out["phash"] = str(imagehash.phash(im))
                    out["sharpness"] = sharpness(im)
                    out.update(brightness_stats(im))
                    if need_emb:
                        tensor = preprocess(im)
            except Exception as e:  # noqa: BLE001
                out["error"] = f"{type(e).__name__}: {e}"[:300]
            return rec, out, tensor

        batch_recs, batch_tensors = [], []

        def flush_batch():
            if not batch_tensors:
                return
            with torch.no_grad():
                x = torch.stack(batch_tensors).to(device)
                if device == "cuda":
                    with torch.autocast("cuda", dtype=torch.float16):
                        f = model.encode_image(x)
                else:
                    f = model.encode_image(x)
                f = f.float()
                f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
            for r, v in zip(batch_recs, f):
                embs[r["abs"]] = v
                cache.put_emb(r, model_key, v.astype(np.float16).tobytes())
            batch_recs.clear()
            batch_tensors.clear()
            cache.commit()

        with ThreadPoolExecutor(max_workers=args.workers) as pool, \
                tqdm(total=len(todo), desc="Analysing photos", unit="img") as bar:
            pending = deque()
            it = iter(todo)
            for rec in it:
                pending.append(pool.submit(work, rec))
                if len(pending) >= args.workers * 4:
                    break
            while pending:
                rec, out, tensor = pending.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(pool.submit(work, nxt))
                meta[rec["abs"]] = out
                cache.put_meta(rec, out)
                if tensor is not None:
                    batch_recs.append(rec)
                    batch_tensors.append(tensor)
                    if len(batch_tensors) >= args.batch_size:
                        flush_batch()
                bar.update(1)
            flush_batch()
        cache.commit()

    # ---- exact duplicates: only hash files whose size collides ----------
    sha = {}
    if not args.no_dups:
        by_size = defaultdict(list)
        for rec in images:
            by_size[rec["size"]].append(rec)
        candidates = [r for g in by_size.values() if len(g) > 1 for r in g]
        need = []
        for r in candidates:
            d = cache.get_sha(r)
            if d:
                sha[r["abs"]] = d
            else:
                need.append(r)
        if need:
            for r in tqdm(need, desc="Hashing same-size files", unit="file"):
                try:
                    sha[r["abs"]] = sha256_file(Path(r["abs"]))
                    cache.put_sha(r, sha[r["abs"]])
                except OSError as e:
                    log(f"  could not hash {r['rel']}: {e}")
            cache.commit()

    # ---- junk classification -------------------------------------------
    probs = {}
    if need_emb and embs:
        if clip is None:
            clip = load_clip(args, allow_download=False)
        model, _, tokenizer, device = clip
        keys = [r["abs"] for r in images if r["abs"] in embs]
        mat = np.stack([embs[k] for k in keys])
        tf, owners = text_features(model, tokenizer, device, LABELS)
        p, cats = classify(mat, tf, owners, args.logit_scale, list(LABELS))
        tfb, ownersb = text_features(model, tokenizer, device, BLUR_PROMPTS)
        pb, catsb = classify(mat, tfb, ownersb, args.logit_scale, list(BLUR_PROMPTS))
        for k, row, rowb in zip(keys, p, pb):
            probs[k] = dict(zip(cats, row.tolist()))
            probs[k]["clip_blurry"] = float(rowb[0])
            probs[k]["clip_sharp"] = float(rowb[1])

    return meta, sha, embs, probs


def read_exif(im) -> dict:
    """Camera make/model and capture time (epoch seconds, local clock) if present."""
    out = {"make": None, "model": None, "taken": None}
    try:
        ex = im.getexif()
    except Exception:  # noqa: BLE001
        return out
    if not ex:
        return out
    clean = lambda v: (str(v).replace("\x00", "").strip() or None) if v else None  # noqa: E731
    out["make"], out["model"] = clean(ex.get(0x010F)), clean(ex.get(0x0110))
    dt = None
    try:
        sub = ex.get_ifd(0x8769)
        dt = sub.get(0x9003) or sub.get(0x9004)
    except Exception:  # noqa: BLE001
        pass
    dt = dt or ex.get(0x0132)
    if dt:
        try:
            out["taken"] = datetime.strptime(str(dt).strip("\x00 ")[:19], "%Y:%m:%d %H:%M:%S").timestamp()
        except (ValueError, OSError, OverflowError):
            pass
    return out


def brightness_stats(im) -> dict:
    import numpy as np
    from PIL import ImageOps
    g = ImageOps.grayscale(im)
    g.thumbnail((256, 256))
    a = np.asarray(g, dtype=np.float32)
    p1, p99 = np.percentile(a, [1, 99])
    return {"mean": round(float(a.mean()), 1), "std": round(float(a.std()), 1),
            "p1": round(float(p1), 1), "p99": round(float(p99), 1)}


def source_hint(rel_path: str) -> str:
    """Why a file looks forwarded/downloaded, judging by its name or folder ('' if not)."""
    p = Path(rel_path)
    for pat in FORWARD_NAME_PATTERNS:
        if re.search(pat, p.name, re.IGNORECASE):
            return f"name looks forwarded/downloaded ({p.name})"
    folders = [f.lower() for f in p.parts[:-1]]
    for word in FORWARD_FOLDER_WORDS:
        for f in folders:
            if word in f:
                return f"in folder '{f}'"
    return ""


def fmt_time(t) -> str:
    if not t:
        return ""
    try:
        return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return ""


def sharpness(im) -> float:
    """Edge strength of the sharpest edges (99.5th pct of |Laplacian|) on a 512px
    grayscale copy, normalised for contrast so dark/low-contrast photos aren't
    mistaken for blurry ones. Sharp photos are usually > 50, heavy blur < 20."""
    import numpy as np
    from PIL import ImageOps
    g = ImageOps.grayscale(im)
    g.thumbnail((512, 512))
    a = np.asarray(g, dtype=np.float32)
    if a.shape[0] < 8 or a.shape[1] < 8:
        return 0.0
    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:])
    lo, hi = np.percentile(a, [1, 99])
    contrast = max(float(hi - lo), 48.0)
    return round(float(np.percentile(lap, 99.5)) * 255.0 / contrast, 2)


def hamming_groups(keys, phashes, threshold, embs, clip_min, times=None, burst_threshold=-1,
                   burst_seconds=0):
    """Union-find over perceptual hash distance (optionally confirmed by CLIP).
    Shots taken within burst_seconds of each other may differ by up to burst_threshold."""
    import numpy as np
    n = len(keys)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if n < 2:
        return parent, find, union, {}
    h = np.array([int(p, 16) for p in phashes], dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        popcount = np.bitwise_count
    else:  # numpy < 2.0
        table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

        def popcount(x):
            b = x.view(np.uint8).reshape(-1, 8)
            return table[b].sum(axis=1)
    dist_to = {}
    use_burst = times is not None and burst_seconds > 0 and burst_threshold > threshold
    limit = burst_threshold if use_burst else threshold
    for i in range(n - 1):
        d = popcount(h[i + 1:] ^ h[i])
        for j in (np.nonzero(d <= limit)[0] + i + 1).tolist():
            dij = int(d[j - i - 1])
            if dij > threshold:  # only allowed as part of a burst
                if not (times[i] and times[j] and abs(times[i] - times[j]) <= burst_seconds):
                    continue
            if clip_min > 0 and keys[i] in embs and keys[j] in embs:
                if float(embs[keys[i]] @ embs[keys[j]]) < clip_min:
                    continue
            dist_to[(i, j)] = int(d[j - i - 1])
            union(i, j)
    return parent, find, union, dist_to


def judge_junk(r, m, p, args):
    """Return (category, score, reason) for a non-duplicate image, or None to keep it."""
    on = set(args.junk_categories)
    w, h = m.get("width") or 0, m.get("height") or 0

    # 1. accidental frames: almost black / white / blank (pure pixel statistics)
    if "accidental" in on and m.get("p99") is not None:
        if m["p99"] < ACCIDENTAL_BLACK_P99:
            return "accidental", "1.000", f"almost completely black (brightest pixels {m['p99']:.0f}/255)"
        if m["p1"] > ACCIDENTAL_WHITE_P1:
            return "accidental", "1.000", f"almost completely white (darkest pixels {m['p1']:.0f}/255)"
        if m["std"] < ACCIDENTAL_MIN_STD:
            return "accidental", "1.000", f"blank frame (contrast {m['std']:.1f})"

    # 2. CLIP content labels
    if p and r.get("_margin", -1) >= args.junk_margin and r["junk_label"] in on:
        label, margin = r["junk_label"], r["_margin"]
        base = f"{label} {p[label]:.2f} vs normal photo {p['normal']:.2f}"
        has_camera = bool(m.get("make") or m.get("model"))
        if label == "screenshot" and has_camera:
            # real screenshots never carry a camera make/model: this is a photo OF a screen
            return "screen_photo", f"{margin:.3f}", f"{base}; has camera info, so a photo of a screen"
        if label != "meme":
            return label, f"{margin:.3f}", base
        # A real camera photo (make/model in EXIF) is never called a meme. Forwarded and
        # downloaded images have no camera info; a forwarded-looking name/folder is noted.
        if has_camera:
            r["reason"] = f"looks like a meme but has camera info ({r['camera']}) - kept"
        else:
            hint = r.get("source_hint", "")
            return "meme", f"{margin:.3f}", f"{base}; no camera info" + (f"; {hint}" if hint else "")

    # 3. blur: local sharpness, with CLIP as a tie-breaker
    sh = m.get("sharpness")
    if "blurry" in on and sh is not None:
        cm = (p["clip_blurry"] - p["clip_sharp"]) if p else -1.0
        very_blurry = sh < args.blur_threshold
        clip_agrees = sh < 2 * args.blur_threshold and cm >= args.junk_margin
        if very_blurry or clip_agrees:
            return "blurry", f"{sh:.1f}", (f"sharpness {sh:.1f} (< {args.blur_threshold:g}"
                                           f"{'' if very_blurry else ' x2, and CLIP says blurry'})")
        if sh < 2 * args.blur_threshold:
            r["_blur_border"] = sh

    # 4. tiny images: thumbnails, avatars, icons
    if "tiny" in on and w and h and max(w, h) < args.tiny_px:
        return "tiny", str(max(w, h)), f"only {w}x{h} pixels (< {args.tiny_px})"
    return None


def decide(images, meta, sha, embs, probs, args):
    """Returns list of row dicts (one per image)."""
    rows = {}
    for rec in images:
        m = meta.get(rec["abs"], {})
        rows[rec["abs"]] = {
            "rec": rec, "path": rec["rel"], "full_path": rec["abs"], "size_bytes": rec["size"],
            "width": m.get("width") or "", "height": m.get("height") or "",
            "category": "ok", "action": "keep", "score": "", "dup_group": "", "dup_keeper": "",
            "phash_dist": "", "junk_label": "", "junk_prob": "", "normal_prob": "",
            "reason": "", "dest_path": "",
        }
        if m.get("error"):
            rows[rec["abs"]].update(category="unreadable", action="skip", reason=m["error"])

    # ---- duplicates ------------------------------------------------------
    if not args.no_dups:
        valid = [r for r in images if not meta.get(r["abs"], {}).get("error") and meta.get(r["abs"], {}).get("phash")]
        keys = [r["abs"] for r in valid]
        idx = {k: i for i, k in enumerate(keys)}
        phashes = [meta[k]["phash"] for k in keys]
        threshold = args.near_threshold if not args.no_near else -1
        times = [meta[k].get("taken") for k in keys]
        parent, find, union, _ = hamming_groups(
            keys, phashes, threshold, embs, args.near_clip_min, times=times,
            burst_threshold=args.burst_threshold if not args.no_near else -1,
            burst_seconds=args.burst_seconds)
        # exact matches by sha256 (always grouped)
        by_sha = defaultdict(list)
        for k in keys:
            if k in sha:
                by_sha[sha[k]].append(idx[k])
        for g in by_sha.values():
            for i in g[1:]:
                union(g[0], i)
        groups = defaultdict(list)
        for i in range(len(keys)):
            groups[find(i)].append(i)
        gid = 0
        import numpy as np
        for members in sorted((m for m in groups.values() if len(m) > 1), key=lambda m: keys[m[0]]):
            gid += 1
            gname = f"G{gid:05d}"
            ts = [meta[keys[i]].get("taken") for i in members]
            burst = (args.burst_seconds > 0 and all(ts) and max(ts) - min(ts) <= args.burst_seconds
                     and len({sha.get(keys[i]) or keys[i] for i in members}) > 1)

            def rank(i):
                r = rows[keys[i]]
                px = (r["width"] or 0) * (r["height"] or 0)
                sh = meta[keys[i]].get("sharpness") or 0
                # bursts: same camera, so prefer the sharpest shot; copies: the biggest file
                return (-px, -sh if burst else 0, -r["size_bytes"], len(r["path"]), r["path"].lower())
            members.sort(key=rank)
            keeper = keys[members[0]]
            kp = int(meta[keeper]["phash"], 16)
            kpx = (rows[keeper]["width"] or 0) * (rows[keeper]["height"] or 0)
            rows[keeper].update(dup_group=gname, dup_keeper="yes",
                                reason="kept: sharpest shot of the burst" if burst
                                else "kept: largest/highest resolution in group")
            for i in members[1:]:
                k = keys[i]
                r = rows[k]
                dist = bin(int(meta[k]["phash"], 16) ^ kp).count("1")
                exact = k in sha and keeper in sha and sha[k] == sha[keeper]
                same_px = (r["width"] or 0) * (r["height"] or 0) == kpx
                if exact:
                    cat, why = "duplicates_exact", "identical file"
                elif burst and same_px:
                    cat, why = "duplicates_burst", f"burst shot, less sharp than (distance {dist})"
                else:
                    cat, why = "duplicates_near", f"looks like (phash distance {dist})"
                r.update(dup_group=gname, dup_keeper="no", category=cat, action="move",
                         phash_dist=dist, score=0 if exact else dist,
                         reason=f"{why} {rows[keeper]['path']}")

    # ---- junk ------------------------------------------------------------
    if not args.no_junk:
        for k, r in rows.items():
            if r["category"] == "unreadable":
                continue
            m = meta.get(k, {})
            p = probs.get(k)
            r["sharpness"] = m.get("sharpness") if m.get("sharpness") is not None else ""
            r["camera"] = " ".join(x for x in (m.get("make"), m.get("model")) if x)
            r["taken"] = fmt_time(m.get("taken"))
            r["brightness"] = m.get("mean") if m.get("mean") is not None else ""
            r["source_hint"] = source_hint(r["path"])
            if p:
                junk_label = max(CONTENT_JUNK, key=lambda c: p[c])
                jp, np_ = p[junk_label], p["normal"]
                r.update(junk_label=junk_label, junk_prob=f"{jp:.3f}", normal_prob=f"{np_:.3f}")
                r["_margin"] = jp - np_
                r["clip_blur_margin"] = f"{p['clip_blurry'] - p['clip_sharp']:.3f}"
            if r["action"] == "move":       # already a duplicate
                continue
            verdict = judge_junk(r, m, p, args)
            if verdict:
                cat, score, why = verdict
                r.update(category=cat, action="move", score=score, reason=why)
            elif "_margin" in r and r["score"] == "":
                r["score"] = f"{r['_margin']:.3f}"

    for r in rows.values():
        if r["action"] == "move":
            r["dest_path"] = str(Path(args.review_dir) / r["category"] / r["path"])
    return list(rows.values())


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
REPORT_FIELDS = ["path", "category", "action", "score", "dup_group", "dup_keeper", "phash_dist",
                 "junk_label", "junk_prob", "normal_prob", "sharpness", "clip_blur_margin",
                 "camera", "taken", "brightness", "source_hint",
                 "width", "height", "size_bytes",
                 "reason", "full_path", "dest_path"]


def write_report_csv(rows, videos, out: Path):
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_FIELDS, extrasaction="ignore")
        w.writeheader()
        order = {"duplicates_exact": 0, "duplicates_near": 1}
        for r in sorted(rows, key=lambda r: (r["action"] != "move", order.get(r["category"], 2),
                                              r["category"], r["dup_group"], r["path"].lower())):
            w.writerow(r)
        for v in videos:
            w.writerow({"path": v["rel"], "category": "video", "action": "skip",
                        "size_bytes": v["size"], "reason": "video - not analysed",
                        "full_path": v["abs"]})


def make_thumbs(rows, thumb_dir: Path, size: int):
    from tqdm import tqdm
    Image, ImageOps = import_imaging()
    thumb_dir.mkdir(parents=True, exist_ok=True)
    for r in tqdm(rows, desc="Thumbnails", unit="img"):
        name = hashlib.sha1(r["full_path"].encode("utf-8")).hexdigest()[:20] + ".jpg"
        out = thumb_dir / name
        r["_thumb"] = f"thumbs/{name}"
        if out.exists():
            continue
        try:
            with Image.open(r["full_path"]) as im:
                if getattr(im, "format", None) == "JPEG":
                    im.draft("RGB", (size * 2, size * 2))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((size, size))
                im.save(out, "JPEG", quality=80)
        except Exception:  # noqa: BLE001
            r["_thumb"] = ""


CATEGORY_HELP = {
    "meme": "Memes, greeting images and forwards: CLIP says meme AND the file has no camera info.",
    "screen_photo": "Phone photos of a monitor, TV or projector slide.",
    "sensitive": "Cards, IDs, passports, boarding passes, QR codes and barcodes. "
                 "Not necessarily junk - consider keeping these somewhere private and safe.",
    "accidental": "Pocket shots, covered lens, floor/ceiling, blank or black frames.",
}


def write_html(rows, videos, out_dir: Path, args, stats):
    flagged = [r for r in rows if r["action"] == "move"]
    dup_groups = defaultdict(list)
    for r in rows:
        if r["dup_group"]:
            dup_groups[r["dup_group"]].append(r)
    borderline = sorted((r for r in rows if r["action"] == "keep" and "_margin" in r
                         and r["_margin"] > args.junk_margin - 0.35),
                        key=lambda r: -r["_margin"])[:150]
    blur_border = sorted((r for r in rows if r["action"] == "keep" and "_blur_border" in r),
                         key=lambda r: r["_blur_border"])[:150]
    to_thumb = {r["full_path"]: r for r in flagged + borderline + blur_border}
    for g in dup_groups.values():
        for r in g:
            to_thumb[r["full_path"]] = r
    make_thumbs(list(to_thumb.values()), out_dir / "thumbs", args.thumb_size)

    e = html.escape

    def card(r, badge="", cls=""):
        target = r["dest_path"] if (args.apply and r["action"] == "move" and r["dest_path"]) else r["full_path"]
        uri = Path(target).as_uri()
        img = (f'<img loading="lazy" src="{e(r.get("_thumb", ""))}" alt="">' if r.get("_thumb")
               else '<div class="noimg">no preview</div>')
        dims = f'{r["width"]}×{r["height"]}' if r["width"] else ""
        return (f'<figure class="{cls}"><a href="{e(uri)}" target="_blank">{img}</a>'
                f'<figcaption>{badge}<b>{e(r["path"])}</b><br>{dims} · {human(r["size_bytes"])}'
                f'<br><span class="why">{e(str(r["reason"]))}</span></figcaption></figure>')

    sections = []
    nav = []
    # duplicates, one row per group
    dg = [g for g in dup_groups.values() if any(r["action"] == "move" and r["category"].startswith("dup") for r in g)]
    if dg:
        nav.append(f'<a href="#dups">Duplicates ({sum(1 for r in flagged if r["category"].startswith("dup"))})</a>')
        parts = []
        for g in sorted(dg, key=lambda g: g[0]["dup_group"]):
            g = sorted(g, key=lambda r: r["dup_keeper"] != "yes")
            cards = "".join(card(r, '<span class="keep">KEEP</span> ' if r["dup_keeper"] == "yes"
                                 else f'<span class="move">MOVE → {e(r["category"])}</span> ',
                                 "kept" if r["dup_keeper"] == "yes" else "moved") for r in g)
            parts.append(f'<div class="group"><h3>{e(g[0]["dup_group"])}</h3><div class="grid">{cards}</div></div>')
        sections.append(f'<section id="dups"><h2>Duplicates</h2><p>Green = kept in place, red = would be moved to the review folder.</p>{"".join(parts)}</section>')
    for cat in JUNK_CATEGORIES:
        blur = cat in ("blurry", "tiny")
        items = sorted((r for r in flagged if r["category"] == cat),
                       key=lambda r: float(r["score"]) * (1 if blur else -1))
        if not items:
            continue
        nav.append(f'<a href="#{cat}">{cat.title()} ({len(items)})</a>')
        unit = {"blurry": "sharpness", "tiny": "px"}.get(cat, "score")
        cards = "".join(card(r, f'<span class="move">{unit} {e(r["score"])}</span> ', "moved") for r in items)
        how = CATEGORY_HELP.get(cat, "") + " " + (
            f"Sorted blurriest first (sharpness, lower = blurrier). Threshold: --blur-threshold {args.blur_threshold:g}"
            if cat == "blurry" else f"Smallest first. Threshold: --tiny-px {args.tiny_px}" if cat == "tiny"
            else f"Sorted by score (junk probability minus normal-photo probability). "
                 f"Threshold: --junk-margin {args.junk_margin}")
        sections.append(f'<section id="{cat}"><h2>{cat.title()}</h2><p>{how}</p><div class="grid">{cards}</div></section>')
    if borderline:
        nav.append(f'<a href="#borderline">Borderline, not flagged ({len(borderline)})</a>')
        cards = "".join(card(r, f'<span class="near">{e(r["junk_label"])} {r["_margin"]:.3f}</span> ') for r in borderline)
        sections.append(f'<section id="borderline"><h2>Borderline – NOT flagged</h2><p>Closest to the threshold but kept. If these are junk, lower --junk-margin; if flagged photos above are good photos, raise it.</p><div class="grid">{cards}</div></section>')
    if blur_border:
        nav.append(f'<a href="#blurborder">Slightly soft, not flagged ({len(blur_border)})</a>')
        cards = "".join(card(r, f'<span class="near">sharpness {r["_blur_border"]:.1f}</span> ') for r in blur_border)
        sections.append(f'<section id="blurborder"><h2>Slightly soft – NOT flagged</h2><p>Sharpness between --blur-threshold and twice it. Raise --blur-threshold to flag more of these.</p><div class="grid">{cards}</div></section>')
    unread = [r for r in rows if r["category"] == "unreadable"]
    if unread:
        nav.append(f'<a href="#unreadable">Unreadable ({len(unread)})</a>')
        lis = "".join(f'<li>{e(r["path"])} – {e(str(r["reason"]))}</li>' for r in unread)
        sections.append(f'<section id="unreadable"><h2>Unreadable images (skipped)</h2><ul>{lis}</ul></section>')
    if videos:
        nav.append(f'<a href="#videos">Videos ({len(videos)})</a>')
        lis = "".join(f'<li>{e(v["rel"])} ({human(v["size"])})</li>' for v in videos)
        sections.append(f'<section id="videos"><h2>Videos (skipped, never moved)</h2><ul>{lis}</ul></section>')

    mode = "APPLIED – files were moved" if args.apply else "DRY RUN – nothing was moved"
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Photo review</title>
<style>
body{{font-family:Segoe UI,system-ui,sans-serif;margin:0;background:#f4f4f5;color:#18181b}}
header{{background:#18181b;color:#fff;padding:16px 20px;position:sticky;top:0;z-index:2}}
header h1{{margin:0 0 6px;font-size:20px}} header a{{color:#a5d8ff;margin-right:14px;font-size:14px}}
main{{padding:16px 20px}} h2{{border-bottom:2px solid #d4d4d8;padding-bottom:4px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}}
figure{{margin:0;background:#fff;border:3px solid #e4e4e7;border-radius:8px;overflow:hidden}}
figure.kept{{border-color:#22c55e}} figure.moved{{border-color:#ef4444}}
figure img,.noimg{{width:100%;height:180px;object-fit:contain;background:#27272a;display:block}}
.noimg{{color:#aaa;text-align:center;line-height:180px}}
figcaption{{font-size:12px;padding:6px;word-break:break-all}} .why{{color:#52525b}}
.keep{{background:#22c55e;color:#fff;padding:1px 5px;border-radius:4px}}
.move{{background:#ef4444;color:#fff;padding:1px 5px;border-radius:4px}}
.near{{background:#f59e0b;color:#fff;padding:1px 5px;border-radius:4px}}
.group{{background:#fff;padding:4px 10px 10px;border-radius:8px;margin-bottom:12px}}
.group h3{{margin:6px 0;font-size:14px}} .stats{{font-size:13px;color:#d4d4d8}}
</style></head><body><header><h1>Photo review – {e(mode)}</h1>
<div class="stats">{e(stats)}</div><nav>{''.join(nav) or 'Nothing flagged.'}</nav></header>
<main>{''.join(sections) or '<p>Nothing flagged.</p>'}</main></body></html>"""
    (out_dir / "report.html").write_text(page, encoding="utf-8")


# --------------------------------------------------------------------------
# Moving
# --------------------------------------------------------------------------
def unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    i = 1
    while True:
        cand = dest.with_name(f"{dest.stem}__{i}{dest.suffix}")
        if not cand.exists():
            return cand
        i += 1


def safe_move(src: Path, dest: Path) -> str:
    """Move without ever losing data. Same drive: rename. Other drive: copy, verify, remove."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dest)
        return "rename"
    except OSError:
        pass
    shutil.copy2(src, dest)
    if dest.stat().st_size != src.stat().st_size or sha256_file(dest) != sha256_file(src):
        dest.unlink()
        raise OSError(f"copy verification failed for {src}")
    os.remove(src)
    return "copy+verify"


def apply_moves(moves, review_dir: Path, root: Path):
    """moves: list of (src, dest, category, expected_size)."""
    logs = review_dir / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs / f"moves_{stamp}.csv"
    done = failed = 0
    from tqdm import tqdm
    with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["time", "category", "original_path", "moved_to", "size_bytes", "method"])
        f.flush()
        for src, dest, cat, size in tqdm(moves, desc="Moving", unit="file"):
            src, dest = Path(src), Path(dest)
            try:
                if not src.exists():
                    raise FileNotFoundError("source no longer exists")
                if size is not None and src.stat().st_size != int(size):
                    raise OSError("file changed since the report was made")
                if not is_within(dest, review_dir):
                    raise OSError(f"destination {dest} is outside the review folder")
                if not is_within(src, root):
                    raise OSError(f"source {src} is outside the photo folder")
                dest = unique_dest(dest)
                method = safe_move(src, dest)
                w.writerow([datetime.now().isoformat(timespec="seconds"), cat, str(src), str(dest),
                            dest.stat().st_size, method])
                f.flush()
                done += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                log(f"  NOT moved: {src} ({e})")
    undo_py = SCRIPT_DIR / "undo.py"
    bat = logs / f"undo_{stamp}.bat"
    bat.write_text(f'@echo off\r\n"{sys.executable}" "{undo_py}" "{log_path}" %*\r\npause\r\n', encoding="utf-8")
    sh = logs / f"undo_{stamp}.sh"
    sh.write_text(f'#!/bin/sh\n"{sys.executable}" "{undo_py}" "{log_path}" "$@"\n', encoding="utf-8")
    log(f"\nMoved {done} file(s), {failed} failed.")
    log(f"Move log : {log_path}")
    log(f"Undo     : {bat if os.name == 'nt' else sh}")
    log(f"   or    : python \"{undo_py}\" \"{log_path}\"")


def moves_from_report(report: Path):
    moves = []
    with open(report, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("action", "").strip().lower() == "move" and r.get("dest_path"):
                moves.append((r["full_path"], r["dest_path"], r["category"], r.get("size_bytes") or None))
    return moves


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Offline review of a photo library: duplicates + junk. Dry run unless --apply.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("photo_dir", nargs="?", help=r"photo folder, e.g. C:\Users\Ryan\Pictures")
    p.add_argument("--review-dir", default=str(default_review_dir()),
                   help="where flagged files are moved (<review-dir>\\<category>\\...) and reports written")
    p.add_argument("--apply", action="store_true", help="actually MOVE flagged files (default is dry run)")
    p.add_argument("--from-report", metavar="CSV",
                   help="with --apply: move exactly the rows whose action is 'move' in this (optionally "
                        "hand-edited) report.csv instead of re-analysing")
    p.add_argument("--download-model", action="store_true", help="download the CLIP model once and exit")
    g = p.add_argument_group("duplicates")
    g.add_argument("--no-dups", action="store_true", help="skip duplicate detection")
    g.add_argument("--no-near", action="store_true", help="exact duplicates only")
    g.add_argument("--near-threshold", type=int, default=6,
                   help="max perceptual-hash distance (0-64) for near duplicates; lower = stricter")
    g.add_argument("--near-clip-min", type=float, default=0.90,
                   help="near duplicates must also have CLIP similarity >= this (0 disables)")
    g.add_argument("--burst-seconds", type=float, default=10,
                   help="photos taken within this many seconds (EXIF time) are treated as a burst: "
                        "keep the sharpest. 0 disables")
    g.add_argument("--burst-threshold", type=int, default=12,
                   help="max perceptual-hash distance for shots in the same burst")
    g = p.add_argument_group("junk")
    g.add_argument("--no-junk", action="store_true", help="skip junk detection (no model needed)")
    g.add_argument("--junk-margin", type=float, default=0.30,
                   help="flag when junk probability minus normal-photo probability >= this (0-1). "
                        "Higher = fewer, safer flags")
    g.add_argument("--blur-threshold", type=float, default=20.0,
                   help="flag as blurry when sharpness is below this (or below 2x this when CLIP also "
                        "says blurry). Sharp photos are usually 50+. Lower = fewer flags")
    g.add_argument("--tiny-px", type=int, default=400,
                   help="flag images whose longest side is below this many pixels")
    g.add_argument("--junk-categories", default=",".join(JUNK_CATEGORIES),
                   help="comma-separated junk categories that may be flagged")
    g.add_argument("--logit-scale", type=float, default=100.0, help=argparse.SUPPRESS)
    g = p.add_argument_group("model / performance")
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    g.add_argument("--models-dir", default=str(SCRIPT_DIR / "models"))
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 4))))
    g.add_argument("--thumb-size", type=int, default=320)
    args = p.parse_args(argv)
    args.junk_categories = [c.strip() for c in args.junk_categories.split(",") if c.strip()]
    bad = [c for c in args.junk_categories if c not in JUNK_CATEGORIES]
    if bad:
        p.error(f"unknown junk categories {bad}; choose from {JUNK_CATEGORIES}")
    if not args.download_model and not args.photo_dir:
        p.error("photo_dir is required (or use --download-model)")
    if args.from_report and not args.apply:
        p.error("--from-report is only used together with --apply")
    return args


def main(argv=None):
    args = parse_args(argv)

    if args.download_model:
        log(f"Downloading {args.model} / {args.pretrained} into {args.models_dir} ...")
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        load_clip(args, allow_download=True)
        log("Model ready. All later runs are fully offline.")
        return 0

    block_network()

    root = Path(args.photo_dir).expanduser()
    if not root.is_dir():
        sys.exit(f"Photo folder not found: {root}")
    root = root.resolve()
    review_dir = Path(args.review_dir).expanduser().resolve()
    args.review_dir = str(review_dir)
    if is_within(root, review_dir):
        sys.exit("The photo folder must not be inside the review folder.")
    if is_within(review_dir, root):
        log("NOTE: the review folder is inside the photo folder; it will be skipped while scanning.")
    report_dir = review_dir / "_report"
    report_dir.mkdir(parents=True, exist_ok=True)

    if args.from_report:
        moves = moves_from_report(Path(args.from_report))
        log(f"{len(moves)} file(s) marked 'move' in {args.from_report}")
        apply_moves(moves, review_dir, root)
        return 0

    t0 = time.time()
    log(f"Photo folder : {root}")
    log(f"Review folder: {review_dir}")
    log(f"Mode         : {'APPLY (files will be moved)' if args.apply else 'DRY RUN (report only)'}")
    log("Network      : disabled for this run\n")

    images, videos = scan(root, review_dir)
    log(f"Found {len(images)} images and {len(videos)} videos.")

    cache = Cache(review_dir / "_cache" / "photo_review_cache.sqlite")
    try:
        meta, sha, embs, probs = analyse(images, args, cache)
    finally:
        cache.close()
    rows = decide(images, meta, sha, embs, probs, args)

    flagged = [r for r in rows if r["action"] == "move"]
    counts = defaultdict(int)
    for r in flagged:
        counts[r["category"]] += 1
    stats = (f"{len(images)} images, {len(videos)} videos scanned in {root} · "
             f"{len(flagged)} flagged ({human(sum(r['size_bytes'] for r in flagged))}): "
             + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none")
             + f" · junk margin {args.junk_margin}, blur threshold {args.blur_threshold:g}, "
               f"near threshold {args.near_threshold}")

    csv_path = report_dir / "report.csv"
    write_report_csv(rows, videos, csv_path)
    write_html(rows, videos, report_dir, args, stats)

    log("\n" + stats)
    log(f"\nReport CSV : {csv_path}")
    log(f"Report HTML: {report_dir / 'report.html'}")

    if args.apply:
        moves = [(r["full_path"], r["dest_path"], r["category"], r["size_bytes"]) for r in flagged]
        apply_moves(moves, review_dir, root)
    else:
        log("\nDry run: nothing was moved. Check report.html, then re-run with --apply.")
    log(f"Done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
