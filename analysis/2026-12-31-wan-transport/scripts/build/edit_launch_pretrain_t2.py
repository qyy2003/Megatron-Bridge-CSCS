"""Brief T2: XDC_CODEC_WIRE_OPTS / XDC_ADAM_WIRE pass-through in the worktree's launch.sh and train/pretrain.py (on top of
round one's edit_launch_pretrain.py)."""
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
    ('''#                       schedule file's sha256>") after the link tags; xdc_wire_r<rank>.csv in the codec's log folder
''', '''#                       schedule file's sha256>") after the link tags; xdc_wire_r<rank>.csv in the codec's log folder
#                       XDC_CODEC_WIRE_OPTS [] (brief T2; needs XDC_CODEC_WIRE): comma list of demand (limited link
#                       shared by wire bytes per class), group (late bulk and state update per bucket group), once
#                       (one wait for the head per step), esc (escape packing); tag "-wo<first letters>" after
#                       "-wire[2]". XDC_ADAM_WIRE [0] 1 | 2 (brief T2; needs XDC_CODEC_WIRE, XDC_ADAM=S and
#                       XDC_ADAM_LINK=lag:1 or none): the Adam part's coded pieces as packed bytes over the same
#                       connections (lag:1: bulk class, one step late; no link: head class, awaited before the
#                       step); 2 = compared with the all-reduce every step; tag "-xaw[2]"
'''),
    ('''else
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || { echo "XDC_CODEC_WIRE_SCHEDULE needs XDC_CODEC_WIRE"; exit 1; }
fi
''', '''else
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || { echo "XDC_CODEC_WIRE_SCHEDULE needs XDC_CODEC_WIRE"; exit 1; }
fi
XDC_CODEC_WIRE_OPTS=${XDC_CODEC_WIRE_OPTS:-}; XDC_ADAM_WIRE=${XDC_ADAM_WIRE:-0}   # brief T2
XDC_WO_TAG=
if [ -n "$XDC_CODEC_WIRE_OPTS" ]; then
    [ "$XDC_CODEC_WIRE" != 0 ] || { echo "XDC_CODEC_WIRE_OPTS needs XDC_CODEC_WIRE"; exit 1; }
    [[ $XDC_CODEC_WIRE_OPTS =~ ^(demand|group|once|esc)(,(demand|group|once|esc))*$ ]] \\
        || { echo "XDC_CODEC_WIRE_OPTS must be a comma list of demand, group, once, esc, got '$XDC_CODEC_WIRE_OPTS'"; exit 1; }
    for o in demand group once esc; do
        n=$(tr ',' '\\n' <<< "$XDC_CODEC_WIRE_OPTS" | grep -cx "$o" || true)
        [ "$n" -le 1 ] || { echo "XDC_CODEC_WIRE_OPTS names $o twice"; exit 1; }
        [ "$n" = 0 ] || XDC_WO_TAG+=${o:0:1}
    done
fi
[[ $XDC_ADAM_WIRE =~ ^[012]$ ]] || { echo "XDC_ADAM_WIRE must be 0, 1 or 2, got '$XDC_ADAM_WIRE'"; exit 1; }
if [ "$XDC_ADAM_WIRE" != 0 ]; then
    { [ "$XDC_CODEC_WIRE" != 0 ] && [ "${XDC_ADAM:-}" = S ] && { [ -z "${XDC_ADAM_LINK:-}" ] || [ "${XDC_ADAM_LINK:-}" = lag:1 ]; }; } \\
        || { echo "XDC_ADAM_WIRE needs XDC_CODEC_WIRE, XDC_ADAM=S and XDC_ADAM_LINK=lag:1 or none"; exit 1; }
fi
'''),
    ('''    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || TRAIN_ARGS+=(--xdc-codec-wire-schedule "$XDC_CODEC_WIRE_SCHEDULE")
''', '''    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || TRAIN_ARGS+=(--xdc-codec-wire-schedule "$XDC_CODEC_WIRE_SCHEDULE")
    [ -z "$XDC_CODEC_WIRE_OPTS" ] || TRAIN_ARGS+=(--xdc-codec-wire-opts "$XDC_CODEC_WIRE_OPTS")   # brief T2
'''),
    ('''    [ -n "$XDC_ADAM_LINK" ] && TRAIN_ARGS+=(--xdc-adam-link "$XDC_ADAM_LINK")
''', '''    [ -n "$XDC_ADAM_LINK" ] && TRAIN_ARGS+=(--xdc-adam-link "$XDC_ADAM_LINK")
    [ "$XDC_ADAM_WIRE" = 0 ] || TRAIN_ARGS+=(--xdc-adam-wire "$XDC_ADAM_WIRE")   # brief T2
'''),
    ('''    OPT_TAG+="-wire"; [ "$XDC_CODEC_WIRE" = 2 ] && OPT_TAG+=2
''', '''    OPT_TAG+="-wire"; [ "$XDC_CODEC_WIRE" = 2 ] && OPT_TAG+=2
    [ -z "$XDC_WO_TAG" ] || OPT_TAG+="-wo$XDC_WO_TAG"   # brief T2
'''),
    ('''if [ -n "$XDC_ADAM_LINK" ]; then OPT_TAG+="-xl${XDC_ADAM_LINK//:/}"; fi   # brief L11: own:2 -> -xlown2
''', '''if [ -n "$XDC_ADAM_LINK" ]; then OPT_TAG+="-xl${XDC_ADAM_LINK//:/}"; fi   # brief L11: own:2 -> -xlown2
if [ "$XDC_ADAM_WIRE" != 0 ]; then OPT_TAG+="-xaw"; [ "$XDC_ADAM_WIRE" = 2 ] && OPT_TAG+=2; fi   # brief T2
'''),
    ('''    if [ "$XDC_CODEC_BASIS_EVERY$XDC_CODEC_LAGS" != 10 ]; then   # brief G4 / G0
''', '''    if [ -n "$XDC_CODEC_WIRE_OPTS" ] || [ "$XDC_ADAM_WIRE" != 0 ]; then   # brief T2
        [ -f "$SRC"/patches/optional/xdc-codec/megatron-lm/0005-xdc-wire-adam.patch ] && grep -qs -e --xdc-codec-wire-opts "$SRC/train/pretrain.py" \\
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_WIRE_OPTS / XDC_ADAM_WIRE (xdc-codec with 0005-xdc-wire-adam.patch, 2027-01-01, brief T2, or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC_BASIS_EVERY$XDC_CODEC_LAGS" != 10 ]; then   # brief G4 / G0
'''),
])
edit(W + "/train/pretrain.py", [
    ('''    parser.add_argument("--xdc-codec-lags", action="store_true",
''', '''    parser.add_argument("--xdc-codec-wire-opts", default="",
                        help="Brief T2: comma list of demand, group, once, esc (xdc_codec.configure wire_opts).")
    parser.add_argument("--xdc-adam-wire", type=int, default=0, choices=(0, 1, 2),
                        help="Brief T2: the Adam part's coded pieces (scheme S, lag:1) as packed bytes over the codec's "
                             "connections; 2 = also compared with the all-reduce every step.")
    parser.add_argument("--xdc-codec-lags", action="store_true",
'''),
    ('''                 wire: int = 0, wire_schedule: str = "") -> None:
        from megatron.core.optimizer import xdc_codec
''', '''                 wire: int = 0, wire_schedule: str = "", wire_opts: str = "") -> None:
        from megatron.core.optimizer import xdc_codec
'''),
    ('''            if wire_schedule:
                extra["wire_schedule"] = wire_schedule
''', '''            if wire_schedule:
                extra["wire_schedule"] = wire_schedule
            if wire_opts:  # brief T2, only when set
                extra["wire_opts"] = wire_opts
'''),
    ('''                                 wire_schedule=args.xdc_codec_wire_schedule)
''', '''                                 wire_schedule=args.xdc_codec_wire_schedule, wire_opts=args.xdc_codec_wire_opts)
'''),
    ('''                 link: str = "") -> None:
        from megatron.core.optimizer import xdc_adam

        extra = {"link": link} if link else {}  # brief L11, only when set (older snapshots have no such argument)
''', '''                 link: str = "", wire: int = 0) -> None:
        from megatron.core.optimizer import xdc_adam

        extra = {"link": link} if link else {}  # brief L11, only when set (older snapshots have no such argument)
        if wire:  # brief T2, only when set
            extra["wire"] = wire
'''),
    ('''                                 args.xdc_adam_bench, args.xdc_adam_link)
''', '''                                 args.xdc_adam_bench, args.xdc_adam_link, args.xdc_adam_wire)
'''),
])
