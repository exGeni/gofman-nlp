#!/bin/bash
# Runs in WSL (distro "code") with colab-gn (~/.local/bin/colab-gn, signed in once by the owner); no credentials here.
# upl.sh <local file>... : upload each to /content/<name>
C="$HOME/.local/bin/colab-gn"; S="${SESSION:-asr}"; cd "${WORK:-$HOME/work/gofman-asr}"
for f in "$@"; do "$C" upload -s "$S" "$f" "/content/$(basename "$f")" </dev/null >/dev/null 2>&1 && echo "up $f" || { echo "UP FAIL $f"; rc=1; }; done
exit "${rc:-0}"
