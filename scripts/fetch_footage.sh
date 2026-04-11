#!/usr/bin/env bash
# Fetch the demo footage and sample images Spectra ships with.
#
# Run from the repo root:   bash scripts/fetch_footage.sh
#
# Three asset groups:
#   1. Cleanroom / gowning videos (Pexels, royalty-free, by Bhavesh Mariyappa)
#   2. Manufacturing line video (re-uses the label-application clip — see note)
#   3. Instrument display image (synthesized in Python — see scripts/make_instrument_image.py)
#
# Requires:
#   yt-dlp   (brew install yt-dlp)  for video downloads
#   uv       for the synthetic instrument image generator

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${SPECTRA_FOOTAGE_DIR:-${ROOT}/footage}"
SAMPLES="${SPECTRA_SAMPLES_DIR:-${ROOT}/samples}"
mkdir -p "$DEST" "$SAMPLES"

# ---- 1. Pharma cleanroom videos (Pexels) ------------------------------------
# Numeric IDs at the end of the page URLs are the canonical Pexels IDs.
# We use yt-dlp because Pexels rotates CDN paths and yt-dlp handles redirects.
declare -a PEXELS_PAGES=(
  "https://www.pexels.com/video/efficient-pharmaceutical-storage-in-cleanroom-31522472/"
  "https://www.pexels.com/video/pharmaceutical-cleanroom-label-application-process-31522473/"
  "https://www.pexels.com/video/efficient-pharmaceutical-transportation-in-cleanroom-31522463/"
)

if ! command -v yt-dlp >/dev/null 2>&1; then
  echo "yt-dlp not found. Install it with:  brew install yt-dlp"
  exit 1
fi

for page in "${PEXELS_PAGES[@]}"; do
  slug="$(basename "$page")"
  out="${DEST}/${slug}.mp4"
  if [[ -f "$out" ]]; then
    echo "skip   $out"
    continue
  fi
  echo "fetch  $page  ->  $out"
  yt-dlp -q --no-warnings -f "best[ext=mp4]/best" -o "$out" "$page"
done

# ---- 2. Industrial manufacturing line (shop floor / assembly) --------------
# Real factory-floor footage from Pexels. This is the second demo scenario —
# manufacturing as its own vertical (shop floor PPE, assembly line safety),
# NOT pharma packaging. The prompt in vlm.py looks for: workers without hard
# hats / hi-vis vests / safety glasses, machine guarding issues, unsafe
# proximity to moving equipment, slips/trips/fall hazards.
declare -a MFG_PEXELS_PAGES=(
  "https://www.pexels.com/video/factory-worker-15459705/"
)

for page in "${MFG_PEXELS_PAGES[@]}"; do
  slug="$(basename "$page")"
  out="${DEST}/${slug}.mp4"
  if [[ -f "$out" ]]; then
    echo "skip   $out"
    continue
  fi
  echo "fetch  $page  ->  $out"
  yt-dlp -q --no-warnings -f "best[ext=mp4]/best" -o "$out" "$page"
done

# Remove the old stale symlink from v0.2 if it exists — the Pexels clip it
# pointed at was pharma cleanroom footage, not real manufacturing.
MFG_OLD_LINK="${DEST}/manufacturing-line-packaging.mp4"
if [[ -L "$MFG_OLD_LINK" ]]; then
  rm "$MFG_OLD_LINK"
  echo "clean  removed stale symlink $MFG_OLD_LINK"
fi

# ---- 3. Instrument display sample image -------------------------------------
# Generated procedurally so the demo never depends on a fragile image URL.
# See scripts/make_instrument_image.py for the (deterministic) PIL drawing.
INSTRUMENT_IMG="${SAMPLES}/balance-display.png"
if [[ ! -f "$INSTRUMENT_IMG" ]]; then
  echo "build  $INSTRUMENT_IMG  (synthetic balance display via PIL)"
  uv run python "${ROOT}/scripts/make_instrument_image.py" "$INSTRUMENT_IMG"
fi

echo
echo "Done. Assets:"
echo "  videos:   $DEST/"
ls -lh "$DEST"
echo "  samples:  $SAMPLES/"
ls -lh "$SAMPLES"
