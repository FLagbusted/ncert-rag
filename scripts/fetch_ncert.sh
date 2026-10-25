#!/usr/bin/env bash
# Download official chapter-wise NCERT textbooks from ncert.nic.in into a folder that
# `rag import-ncert` understands (one <book>dd/ folder of kech201.pdf-style files per book).
#
#   scripts/fetch_ncert.sh Dataset                 # every book the importer knows
#   scripts/fetch_ncert.sh Dataset 12              # one class
#   scripts/fetch_ncert.sh Dataset leph1 leph2     # specific books
#
# Book code = <class letter i/j/k/l = 9/10/11/12><medium e/h><subject><part>.
set -euo pipefail

declare -A BOOKS=(
  [9]="iebe1 iemh1 iemh2 iesc1 iest1 iest2 ihga1 ihsh1 isanskritr21"
  [10]="jemh1 jesc1 jess1 jess2 jess3 jess4 jhks1 jhsp1"
  [11]="kebo1 kech1 kech2 kemh1 keph1 keph2"
  [12]="lebo1 lech1 lech2 lemh1 lemh2 leph1 leph2"
)

out="${1:?usage: fetch_ncert.sh <out_dir> [class|book_code ...]}"
shift
sel=("$@")
[ ${#sel[@]} -eq 0 ] && sel=(9 10 11 12)

codes=()
for s in "${sel[@]}"; do
  if [ -n "${BOOKS[$s]:-}" ]; then codes+=(${BOOKS[$s]}); else codes+=("$s"); fi
done

mkdir -p "$out"
for c in "${codes[@]}"; do
  dir="$out/${c}dd"
  if [ -d "$dir" ] && ls "$dir"/*.pdf >/dev/null 2>&1; then
    echo "skip  $c (already in $dir)"; continue
  fi
  echo "fetch $c"
  tmp="$(mktemp --suffix=.zip)"
  if curl -fL --retry 3 -m 600 -o "$tmp" "https://ncert.nic.in/textbook/pdf/${c}dd.zip"; then
    mkdir -p "$dir" && unzip -qo "$tmp" -d "$dir"
  else
    echo "  FAILED $c (check the code at ncert.nic.in/textbook.php)" >&2
  fi
  rm -f "$tmp"
done
echo "Next: ./rag import-ncert --tenant <tenant> $out --dry-run"
