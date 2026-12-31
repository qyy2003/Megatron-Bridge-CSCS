#!/bin/bash
# Brief T: rebuild xdc_codec.py from main's module (fa10766) + edit_codec.py, then the worktree's 0001-xdc-codec.patch
# (header and the two hook hunks unchanged; the new-file diff of the module replaced) and 0004-xdc-wire.patch (new file).
set -euo pipefail
T=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work
PY=$T/venv-torchcpu-d1/bin/python3.11
B=$T/t-build; S=$T/t-scripts
PD=$T/t-worktree/patches/optional/xdc-codec/megatron-lm
cd "$B"
cp xdc_codec.orig.py xdc_codec.py
$PY -I "$S/edit_codec.py" xdc_codec.py
$PY -I -m py_compile xdc_codec.py xdc_wire.py
newfile() {  # <path in the tree> <file>
    printf 'diff --git a/%s b/%s\nnew file mode 100644\nindex 0000000..%s\n--- /dev/null\n+++ b/%s\n@@ -0,0 +1,%s @@\n' \
        "$1" "$1" "$(git hash-object "$2" | cut -c1-7)" "$1" "$(wc -l < "$2")"
    sed 's/^/+/' "$2"
}
HDR=$(grep -n '^diff --git a/megatron/core/optimizer/xdc_codec.py' 0001.orig.patch | cut -d: -f1)
{ awk -v n="$HDR" 'NR<n' 0001.orig.patch; newfile megatron/core/optimizer/xdc_codec.py xdc_codec.py; } > 0001.cur.patch
awk 'f {print substr($0,2)} /^@@ -0,0 \+1,[0-9]+ @@$/ && prev ~ /xdc_codec.py$/ {f=1} {prev=$0}' 0001.cur.patch > rt.py
cmp rt.py xdc_codec.py
cp 0001.cur.patch "$PD/0001-xdc-codec.patch"
{ cat "$S/0004.header"; newfile megatron/core/optimizer/xdc_wire.py xdc_wire.py; } > "$PD/0004-xdc-wire.patch"
echo "patches rebuilt: codec module $(wc -l < xdc_codec.py) lines (sha256 $(sha256sum xdc_codec.py | cut -c1-16)), wire module $(wc -l < xdc_wire.py) lines (sha256 $(sha256sum xdc_wire.py | cut -c1-16))"
