# Photo Review

An offline Windows tool for cleaning up an old photo library. It finds:

* **exact duplicates** (identical files, SHA-256)
* **near duplicates** (resized, recompressed or slightly edited copies: perceptual hash, confirmed by CLIP similarity)
* **bursts**: several shots taken within seconds of each other. It keeps the sharpest one.
* **junk**, each category in its own review folder:

| Folder | What goes there | How it's detected |
|---|---|---|
| `receipt`, `document`, `screenshot`, `whiteboard` | the obvious ones | local CLIP model |
| `meme` | memes, "good morning" greetings, quote images, forwarded or downloaded pictures | CLIP says meme **and** the file has no camera info. WhatsApp strips camera info from real family photos too, so "no camera info" alone never flags anything, and a photo *with* camera info is never called a meme |
| `screen_photo` | phone photos of a monitor, TV or projector slide | CLIP, plus: a "screenshot" that has camera info must be a photo of a screen |
| `sensitive` | credit/bank cards, IDs, passports, licences, boarding passes, cheques, QR codes, barcodes | CLIP. **Not necessarily junk:** move these somewhere private rather than delete them |
| `accidental` | pocket shots, covered lens, floor/ceiling, black, white or blank frames | brightness statistics, plus CLIP |
| `blurry` | out-of-focus or shaky shots | local sharpness measure, plus CLIP |
| `tiny` | thumbnails, avatars, icons (longest side under 400 px) | image size |

Safety rules:

* **Dry run by default.** Without `--apply`, it only writes `report.csv` and `report.html`. Nothing is moved.
* **Originals are never deleted or edited.** With `--apply`, flagged files are **moved** to
  `C:\PhotoReview\<category>\<same relative path>`. Each move is logged to a CSV, and an undo script is written next to the log.
* **Offline.** Normal runs block all network access inside the program. Only `--download-model` connects to the internet, once, to download the model weights (about 600 MB). Your photos are never uploaded anywhere.
* Videos are never touched. They are listed in the report as `video`.

---

## 1. One-time setup (Windows)

You need **Python 3.11, 3.12 or 3.13** (64-bit) from <https://www.python.org/downloads/>. During setup, tick **"Add python.exe to PATH"**. You also need **Git** from <https://git-scm.com/download/win>.

Open **PowerShell** and run:

```powershell
cd $HOME
git clone -b claude/zen-faraday-do87zm https://github.com/Risen212/Risen212.github.io.git
cd Risen212.github.io\photo-review

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell says *"running scripts is disabled"*, run this once and then try activating again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
> (In `cmd.exe`, use `.venv\Scripts\activate.bat` instead.)

### GPU (NVIDIA) or CPU

**NVIDIA GPU:** install the CUDA build of PyTorch **first**:

```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

`GPU: True` means it will use the GPU automatically. `cu128` works with recent NVIDIA drivers, including RTX 50-series cards. On an older driver, update it or use `cu126`.

**No NVIDIA GPU, or `GPU: False`:**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This works the same on the CPU, just slower: roughly 5–20 photos per second on the first run. Later runs use the cache and are fast.

### Download the model (once, needs internet)

```powershell
python photo_review.py --download-model
```

The model is saved to `photo-review\models\`. Every later run is offline.

---

## 2. First dry run on a small sample folder (recommended)

Try it on **copies** of about 50–200 photos first. Use a few duplicates, a receipt, a screenshot and a blurry shot.

```powershell
mkdir C:\PhotoSample
# copy some photos into C:\PhotoSample with Explorer (subfolders are fine)

python photo_review.py "C:\PhotoSample" --review-dir "C:\PhotoReviewTest"
start C:\PhotoReviewTest\_report\report.html
```

Look through `report.html`:

* **Duplicates:** green = kept in place, red = would be moved.
* Each junk category is sorted by score.
* **Borderline – NOT flagged** shows what is just under the threshold, to help you tune it.

Try `--apply` and the undo on the sample:

```powershell
python photo_review.py "C:\PhotoSample" --review-dir "C:\PhotoReviewTest" --apply
dir C:\PhotoReviewTest\_logs
# double-click C:\PhotoReviewTest\_logs\undo_<timestamp>.bat, or:
python undo.py "C:\PhotoReviewTest\_logs\moves_<timestamp>.csv"
```

---

## 3. Your real library

```powershell
cd $HOME\Risen212.github.io\photo-review
.\.venv\Scripts\Activate.ps1

# dry run: writes C:\PhotoReview\_report\report.csv + report.html
python photo_review.py "C:\Users\Ryan\Pictures"
start C:\PhotoReview\_report\report.html

# when you're happy with the report:
python photo_review.py "C:\Users\Ryan\Pictures" --apply
```

**Moving only what you checked:** open `C:\PhotoReview\_report\report.csv` in Excel. Change `action` from `move` to `keep` on any rows you want left alone, then save as CSV. Then run:

```powershell
python photo_review.py "C:\Users\Ryan\Pictures" --apply --from-report "C:\PhotoReview\_report\report.csv"
```

This moves exactly the rows still marked `move`. A file is skipped if it has changed since the report was made.

**Undo:** every `--apply` writes `C:\PhotoReview\_logs\moves_<timestamp>.csv` and `undo_<timestamp>.bat`. Double-click the `.bat`, or run `python undo.py <moves csv>` (add `--dry-run` to preview first). Undo never overwrites anything, and it is safe to run twice.

---

## Tuning

| Option | Default | Meaning |
|---|---|---|
| `--junk-margin` | `0.30` | Receipts, documents, screenshots and whiteboards are flagged when *junk probability − normal-photo probability* is at least this (0–1). Raise it (e.g. `0.5`) for fewer, safer flags. Lower it to catch more. |
| `--blur-threshold` | `20` | Flags a photo as blurry when its sharpness is below this, or below 2× this when CLIP also says blurry. Sharp photos usually score 50+. |
| `--near-threshold` | `6` | Max perceptual-hash distance (0–64) for near duplicates. Lower = stricter. |
| `--near-clip-min` | `0.90` | Near duplicates must also look alike to CLIP. `0` disables this check. |
| `--tiny-px` | `400` | Images whose longest side is smaller than this go to `tiny`. |
| `--burst-seconds` | `10` | Shots taken within this many seconds of each other (camera time) count as a burst, and the sharpest is kept. `0` turns this off. |
| `--burst-threshold` | `12` | How different shots in one burst may look (perceptual-hash distance). It's looser than `--near-threshold` because people move between shots. |
| `--junk-categories` | all | Comma-separated list of categories to flag, from `receipt,document,screenshot,whiteboard,meme,screen_photo,sensitive,accidental,blurry,tiny`. For example, `--junk-categories receipt,screenshot,meme`. |
| `--no-junk` / `--no-dups` / `--no-near` | | Skip parts of the analysis. `--no-junk` needs no model. |
| `--review-dir` | `C:\PhotoReview` | Where flagged files go and where the report, logs and cache live. |
| `--device` | `auto` | `cuda` or `cpu` to force one. |
| `--batch-size` / `--workers` | `32` / CPU count | Lower these if you run out of GPU memory or RAM. |

The accidental-shot thresholds and the forwarded-file name patterns are listed near the top of `photo_review.py` (`ACCIDENTAL_*`, `FORWARD_NAME_PATTERNS`, `FORWARD_FOLDER_WORDS`).

To change the label wording (for example, to add "a photo of a parking ticket" to receipts), edit `LABELS` at the top of `photo_review.py`.

**Changing thresholds is instant.** Hashes, sharpness and CLIP embeddings are cached in `C:\PhotoReview\_cache\`, so only new or changed files are analysed again.

## How duplicates are resolved

All copies in a group are compared. The tool **keeps** the one with the most pixels, using file size as the tie-breaker, and flags the rest. In a **burst** (every shot has a camera time within `--burst-seconds`), it keeps the **sharpest** shot instead. The biggest file in a burst is often the blurry one.

Flagged files go to one of three folders:

* `duplicates_exact`: byte-identical to the kept file.
* `duplicates_burst`: another shot from the same burst.
* `duplicates_near`: anything else, such as a resized or recompressed copy. Near-duplicate groups can chain, for example a burst of very similar shots. Check them in the report, where every group is shown with its kept photo.

## Report columns

`path` (relative to the photo folder), `category` (`ok`, `duplicates_exact`, `duplicates_near`, `duplicates_burst`, any junk folder above, `unreadable`, `video`), `action` (`move`, `keep`, `skip`), and `score`. The score is the junk margin for junk categories, sharpness for `blurry`, and hash distance for duplicates. The other columns are `dup_group`, `dup_keeper`, the raw CLIP probabilities, `sharpness`, `camera` (make and model), `taken` (camera time), `brightness`, `source_hint` (a WhatsApp, Facebook or download-style name or folder), the image size, `reason`, `full_path` and `dest_path`.

## Notes

* **OneDrive:** if `Pictures` is synced by OneDrive with "Files On-Demand", reading online-only photos makes OneDrive download them. Moving a file out of the OneDrive folder also removes it from OneDrive in the cloud; it then lives only in `C:\PhotoReview`. Undo puts it back, and it syncs again.
* The photo folder can't be inside the review folder; the tool refuses to run. If the review folder is inside the photo folder, it is skipped while scanning.
* HEIC support comes from `pillow-heif`. If a file can't be decoded, it is listed under *Unreadable* and left alone.
* Very long paths (over 260 characters) need Windows long-path support turned on (`LongPathsEnabled`).
