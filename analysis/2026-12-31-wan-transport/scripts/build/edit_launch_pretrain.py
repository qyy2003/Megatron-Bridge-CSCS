"""Brief T: XDC_CODEC_WIRE / XDC_CODEC_WIRE_SCHEDULE pass-through in the worktree's launch.sh and train/pretrain.py."""
import sys

W = sys.argv[1]


def edit(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, (path, n, old[:100])
        s = s.replace(old, new)
    open(path, "w").write(s)
    print("edited", path)


edit(W + "/launch.sh", [
    ('''#                       XDC_CODEC_LINK_DARK [step] hold (with XDC_CODEC_LINK rand / out and +h): in a step in which
''', '''#                       XDC_CODEC_WIRE [0] 1 | 2 (brief T, analysis/2026-12-31-wan-transport; needs XDC_CODEC=B:*, no
#                       XDC_CODEC_CLOCK / LEAN / RC_EVERY / BASIS_EVERY, and no XDC_CODEC_LINK or <h>:acc:lag:1 with
#                       XDC_CODEC_EF=1 and none of its extras): the coded matrices cross as packed bytes over one TCP
#                       connection per rank pair instead of the all-reduce (module xdc_wire); lag:1 = head class
#                       blocking, bulk class late in background threads. 2 = also compares, every step, with the
#                       emulator's all-reduces bitwise. XDC_CODEC_WIRE_SCHEDULE [] <file>: limited link (capacity,
#                       delay, outages by step; absolute path). Run name tag "-wire[2]" (+ "-ws<first 8 hex of the
#                       schedule file's sha256>") after the link tags; xdc_wire_r<rank>.csv in the codec's log folder
#                       XDC_CODEC_LINK_DARK [step] hold (with XDC_CODEC_LINK rand / out and +h): in a step in which
'''),
    ('''XDC_CODEC_LINK_DARK=${XDC_CODEC_LINK_DARK:-}
if [ -n "$XDC_CODEC_LINK_DARK" ]; then''', '''XDC_CODEC_WIRE=${XDC_CODEC_WIRE:-0}; XDC_CODEC_WIRE_SCHEDULE=${XDC_CODEC_WIRE_SCHEDULE:-}   # brief T
[[ $XDC_CODEC_WIRE =~ ^[012]$ ]] || { echo "XDC_CODEC_WIRE must be 0, 1 or 2, got '$XDC_CODEC_WIRE'"; exit 1; }
if [ "$XDC_CODEC_WIRE" != 0 ]; then
    { [[ $XDC_CODEC == B:* ]] && [ -z "$XDC_CODEC_CLOCK" ] && [ "$XDC_CODEC_LEAN" = 0 ] && [ "$XDC_CODEC_RC_EVERY" = 0 ] \\
      && [ "$XDC_CODEC_BASIS_EVERY" = 1 ]; } \\
        || { echo "XDC_CODEC_WIRE needs XDC_CODEC=B:<alpha> without XDC_CODEC_CLOCK, LEAN, RC_EVERY or BASIS_EVERY"; exit 1; }
    [ -z "$XDC_CODEC_LINK" ] || { [[ $XDC_CODEC_LINK =~ ^[0-9]+:acc:lag:1$ ]] && [ "$XDC_CODEC_EF" = 1 ]; } \\
        || { echo "XDC_CODEC_WIRE takes no XDC_CODEC_LINK or <h>:acc:lag:1 with XDC_CODEC_EF=1, got '$XDC_CODEC_LINK'"; exit 1; }
    { [ -z "${XDC_CODEC_LINK_DARK:-}" ] && [ -z "${XDC_CODEC_LINK_GAP:-}" ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] \\
      && [ -z "${XDC_CODEC_LINK_EXTRAP:-}" ] && [ -z "${XDC_CODEC_LINK_MEXTRAP:-}" ] && [ -z "${XDC_CODEC_LINK_HEXTRAP:-}" ] \\
      && [ -z "${XDC_CODEC_SNAP:-}" ] && [ "${XDC_CODEC_LINK_AVG:-0}" = 0 ]; } \\
        || { echo "XDC_CODEC_WIRE takes no XDC_CODEC_LINK_DARK, GAP, CATCHUP, EXTRAP, MEXTRAP, HEXTRAP, AVG or XDC_CODEC_SNAP"; exit 1; }
    if [ -n "$XDC_CODEC_WIRE_SCHEDULE" ]; then
        [[ $XDC_CODEC_WIRE_SCHEDULE == /* ]] && [ -f "$XDC_CODEC_WIRE_SCHEDULE" ] \\
            || { echo "XDC_CODEC_WIRE_SCHEDULE must be the absolute path of an existing file, got '$XDC_CODEC_WIRE_SCHEDULE'"; exit 1; }
    fi
else
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || { echo "XDC_CODEC_WIRE_SCHEDULE needs XDC_CODEC_WIRE"; exit 1; }
fi
XDC_CODEC_LINK_DARK=${XDC_CODEC_LINK_DARK:-}
if [ -n "$XDC_CODEC_LINK_DARK" ]; then'''),
    ('''    [ "$XDC_CODEC_LAGS" = 0 ] || TRAIN_ARGS+=(--xdc-codec-lags)   # brief G0
''', '''    [ "$XDC_CODEC_LAGS" = 0 ] || TRAIN_ARGS+=(--xdc-codec-lags)   # brief G0
    [ "$XDC_CODEC_WIRE" = 0 ] || TRAIN_ARGS+=(--xdc-codec-wire "$XDC_CODEC_WIRE")   # brief T
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || TRAIN_ARGS+=(--xdc-codec-wire-schedule "$XDC_CODEC_WIRE_SCHEDULE")
'''),
])
edit(W + "/train/pretrain.py", [
    ('''    parser.add_argument("--xdc-codec-lags", action="store_true",
''', '''    parser.add_argument("--xdc-codec-wire", type=int, default=0, choices=(0, 1, 2),
                        help="Brief T: 1 = the coded matrices cross as packed bytes over TCP between partner ranks "
                             "(module xdc_wire) instead of the all-reduce; 2 = also compared bitwise with the "
                             "emulator's all-reduces every step.")
    parser.add_argument("--xdc-codec-wire-schedule", default="",
                        help="Brief T: schedule file of the limited link (capacity, delay, outages by step).")
    parser.add_argument("--xdc-codec-lags", action="store_true",
'''),
    ('''                 link_mextrap: float = 0.0, link_snap: str = "", basis_every: int = 1, lags: bool = False) -> None:
        from megatron.core.optimizer import xdc_codec
''', '''                 link_mextrap: float = 0.0, link_snap: str = "", basis_every: int = 1, lags: bool = False,
                 wire: int = 0, wire_schedule: str = "") -> None:
        from megatron.core.optimizer import xdc_codec
'''),
    ('''        if lags:  # brief G0, only when set
            extra["lags"] = True
''', '''        if lags:  # brief G0, only when set
            extra["lags"] = True
        if wire:  # brief T, only when set
            extra["wire"] = wire
            if wire_schedule:
                extra["wire_schedule"] = wire_schedule
'''),
    ('''                                 lags=args.xdc_codec_lags)
''', '''                                 lags=args.xdc_codec_lags, wire=args.xdc_codec_wire,
                                 wire_schedule=args.xdc_codec_wire_schedule)
'''),
])
edit(W + "/launch.sh", [
    ('''if [ -n "$XDC_ADAM" ]; then OPT_TAG+="-xa${XDC_ADAM//:/}"; [ "$XDC_ADAM_EF" = 1 ] && OPT_TAG+="ef"; fi   # Q:4:g128 -> -xaQ4g128
''', '''if [ "$XDC_CODEC_WIRE" != 0 ]; then   # brief T: -wire / -wire2 [-ws<sha8 of the schedule file>]
    OPT_TAG+="-wire"; [ "$XDC_CODEC_WIRE" = 2 ] && OPT_TAG+=2
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || OPT_TAG+="-ws$(sha256sum "$XDC_CODEC_WIRE_SCHEDULE" | cut -c1-8)"
fi
if [ -n "$XDC_ADAM" ]; then OPT_TAG+="-xa${XDC_ADAM//:/}"; [ "$XDC_ADAM_EF" = 1 ] && OPT_TAG+="ef"; fi   # Q:4:g128 -> -xaQ4g128
'''),
    ('''    if [ "$XDC_CODEC_BASIS_EVERY$XDC_CODEC_LAGS" != 10 ]; then   # brief G4 / G0
''', '''    if [ "$XDC_CODEC_WIRE" != 0 ]; then   # brief T
        [ -f "$SRC"/patches/optional/xdc-codec/megatron-lm/0004-xdc-wire.patch ] && grep -qs -e --xdc-codec-wire "$SRC/train/pretrain.py" \\
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_WIRE (xdc-codec with 0004-xdc-wire.patch, 2026-12-31, brief T, or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC_BASIS_EVERY$XDC_CODEC_LAGS" != 10 ]; then   # brief G4 / G0
'''),
])
