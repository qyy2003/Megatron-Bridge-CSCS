"""Read system-metric (stats) records from a local .wandb file without the wandb package.
Format: 7-byte header (":W&B", version), then LevelDB log blocks of 32 KiB with chunks
(crc32:4, length:2, type:1, data). Records are protobuf; decoded generically here."""
import sys, struct, json, re
BLOCK = 32768

def records(path):
    data = open(path, 'rb').read()
    pos = 7  # header
    buf = b''
    while pos + 7 <= len(data):
        block_left = BLOCK - (pos % BLOCK)
        if block_left < 7:
            pos += block_left; continue
        crc, length, typ = struct.unpack('<IHB', data[pos:pos+7])
        if typ == 0 and length == 0:
            pos += block_left; continue
        chunk = data[pos+7:pos+7+length]; pos += 7 + length
        if typ == 1: yield chunk
        elif typ == 2: buf = chunk
        elif typ == 3: buf += chunk
        elif typ == 4: buf += chunk; yield buf; buf = b''

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7f) << s; s += 7
        if c < 0x80: return r, i

def fields(b):
    i, out = 0, []
    while i < len(b):
        k, i = varint(b, i); f, w = k >> 3, k & 7
        if w == 0: v, i = varint(b, i)
        elif w == 2: n, i = varint(b, i); v = b[i:i+n]; i += n
        elif w == 1: v = b[i:i+8]; i += 8
        elif w == 5: v = b[i:i+4]; i += 4
        else: raise ValueError(w)
        out.append((f, w, v))
    return out

def stats(path):
    for rec in records(path):
        try: top = fields(rec)
        except Exception: continue
        for f, w, v in top:
            if f == 7 and w == 2:  # Record.stats
                try: sf = fields(v)
                except Exception: continue
                ts = None; items = {}
                for f2, w2, v2 in sf:
                    if f2 == 2 and w2 == 2:  # Timestamp
                        t = dict((a, c) for a, _, c in fields(v2)); ts = t.get(1, 0) + t.get(2, 0) / 1e9
                    elif f2 == 3 and w2 == 2:  # StatsItem
                        it = dict((a, c) for a, _, c in fields(v2))
                        if 1 in it and 16 in it:
                            items[it[1].decode()] = it[16].decode()
                if items: yield ts, items

if __name__ == '__main__':
    path = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else 'keys'
    keys = set(); n = 0; rows = []
    for ts, items in stats(path):
        n += 1; keys.update(items)
        if mode == 'power':
            rows.append((ts, {k: v for k, v in items.items() if re.search(r'power|Power|energy', k)}))
    if mode == 'keys':
        print('stats records:', n); print(sorted(keys))
    else:
        for ts, it in rows: print(json.dumps({'t': ts, **it}))
