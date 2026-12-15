#!/bin/bash
# Runs in WSL (distro "code") with colab-gn (~/.local/bin/colab-gn, signed in once by the owner); no credentials here.
# cmd.sh go <local script>  : upload it as /content/go.sh (the heartbeat runs it)
# cmd.sh status             : print /content/status.txt
# cmd.sh get <remote> <local>
set -u
C="$HOME/.local/bin/colab-gn"
S="${SESSION:-asr}"
case "$1" in
  go) "$C" upload -s "$S" "$2" /content/go.sh </dev/null >/dev/null 2>&1 && echo sent || { echo "SEND FAIL"; exit 1; } ;;
  status) "$C" download -s "$S" /content/status.txt /tmp/gofman_status.txt </dev/null >/dev/null 2>&1 && cat /tmp/gofman_status.txt || { echo "STATUS FAIL"; exit 1; } ;;
  get) "$C" download -s "$S" "$2" "$3" </dev/null >/dev/null 2>&1 && echo got || { echo "GET FAIL"; exit 1; } ;;
  *) echo "usage: cmd.sh go <script> | status | get <remote> <local>"; exit 2 ;;
esac
