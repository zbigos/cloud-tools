#!/usr/bin/env bash
# Build one page end to end: validate transcription, make Ramki/Pewność
# overlays, generate HTML, copy the downsampled scan next to it.
#
# Usage: tools/build_page.sh <scan.png> <transcription.json>
# Outputs (pages/): <stem>.jpg, <stem>_boxes.jpg, <stem>_certainty.jpg,
#                   <stem>.html
set -euo pipefail
cd "$(dirname "$0")/.."

SCAN="$1"; JSON="$2"
STEM=$(basename "$SCAN" | sed 's/\.[^.]*$//')
mkdir -p pages

python3 -I tools/validate.py "$JSON"
.venv/bin/python -I tools/make_views.py "$SCAN" "$JSON" --out-dir pages
# Crop the 16px position strip off page.jpg for the published page
# (the strip is a subagent aid, not part of the recipe page).
python3 -I -c "
from PIL import Image
im = Image.open('work/$STEM/page.jpg')
im.crop((16, 0, im.width, im.height)).save('pages/$STEM.jpg', quality=90)
"
python3 -I tools/make_page.py "$JSON" "pages/$STEM.html"
echo "built pages/$STEM.html"
