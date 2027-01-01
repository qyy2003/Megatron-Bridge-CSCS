#!/bin/bash
# Brief T2: rebuild the three modules and the worktree's patches.
#   xdc_codec.py = main's module (fa10766) + edit_codec.py (round one) + edit_codec_t2.py (with wire_methods_t2.py)
#   xdc_wire.py  = round one's module + edit_wire_t2.py
#   xdc_adam.py  = the module patches 0002 + 0003 give + edit_adam_t2.py  -> 0005-xdc-wire-adam.patch (a diff)
set -euo pipefail
T=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work
PY=$T/venv-torchcpu-d1/bin/python3.11
B=$T/t-build; S=$T/t-scripts
PD=$T/t-worktree/patches/optional/xdc-codec/megatron-lm
cd "$B"
cp xdc_codec.orig.py xdc_codec.py
$PY -I "$S/edit_codec.py" xdc_codec.py
cmp xdc_codec.py xdc_codec.r1.py
$PY -I "$S/edit_codec_t2.py" xdc_codec.py "$S/wire_methods_t2.py"
cp xdc_wire.r1.py xdc_wire.py
$PY -I "$S/edit_wire_t2.py" xdc_wire.py
cp xdc_adam.orig.py xdc_adam.py
$PY -I "$S/edit_adam_t2.py" xdc_adam.py
$PY -I -m py_compile xdc_codec.py xdc_wire.py xdc_adam.py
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
F=megatron/core/optimizer/xdc_adam.py
{ cat "$S/0005.header"; printf 'diff --git a/%s b/%s\n' "$F" "$F"
  diff -u --label "a/$F" --label "b/$F" xdc_adam.orig.py xdc_adam.py || true; } > "$PD/0005-xdc-wire-adam.patch"
for f in xdc_codec xdc_wire xdc_adam; do echo "$f.py: $(wc -l < $f.py) lines, sha256 $(sha256sum $f.py | cut -c1-16)"; done
