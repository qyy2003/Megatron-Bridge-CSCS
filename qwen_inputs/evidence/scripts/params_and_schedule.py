#!/usr/bin/env python3
"""Parameter count of Qwen3.5-35B-A3B as built by Megatron-Bridge, and the batch-size ramp in steps.

Arithmetic from the HF text config (Qwen/Qwen3.5-35B-A3B-Base, config.json) and the model's vocab
size (248,077 tokenizer tokens padded to 248,192, job 3705060 log line 4702). Checked against the
per-rank counts Megatron prints at startup (job 3705060 lines 11125 / 11054, job 3702547): with
expert parallelism EP=4, a rank holds 1/4 of each layer's routed experts.
"""

H = 2048                      # hidden_size
V = 248_192                   # padded vocab used by the model (log line 4702)
E, F_MOE = 256, 512           # num_experts, moe_intermediate_size
F_SH = 512                    # shared_expert_intermediate_size
LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]
LAYER_TYPES = LAYER_TYPES * 10                       # 40 layers, full attention every 4th
EP = 4

# Routed experts: SwiGLU fc1 (H -> 2*F) + fc2 (F -> H), per expert.
expert_per_layer = E * (H * 2 * F_MOE + F_MOE * H)                       # 805,306,368
# Per-layer dense parts shared by both layer types.
router = E * H                                                           # 524,288
shared_expert = H * 2 * F_SH + F_SH * H + H                              # incl. its sigmoid gate (H -> 1)
norms = 2 * H                                                            # input + pre-MLP RMSNorm
moe_dense = router + shared_expert + norms
# Gated DeltaNet (linear attention): 16 QK heads x 128, 32 V heads x 128, conv kernel 4.
qk, v = 16 * 128, 32 * 128
gdn = (H * (2 * qk + 2 * v)        # in_proj q, k, v, z
       + H * (32 + 32)             # in_proj b, a
       + (2 * qk + v) * 4          # depthwise conv1d over q, k, v
       + 32 + 32                   # dt_bias, A_log
       + 128                       # gated RMSNorm (head dim)
       + v * H)                    # out_proj
# Gated full attention: 16 heads x 256 with output gate (q and gate), 2 KV groups, q/k norm.
attn = H * (16 * 256 * 2) + 2 * H * (2 * 256) + 16 * 256 * H + 2 * 256
dense_layer = {"linear_attention": gdn + moe_dense, "full_attention": attn + moe_dense}
embedding = V * H
output_layer = V * H                                                     # tie_word_embeddings = false
final_norm = H
mtp_dense = dense_layer["full_attention"] + 2 * H * H + 3 * H            # layer + eh_proj + enorm/hnorm/norm
moe_layers = 40 + 1                                                      # 40 decoder layers + 1 MTP layer

params_expert = moe_layers * expert_per_layer
params_dense = (sum(dense_layer[t] for t in LAYER_TYPES) + embedding + output_layer + final_norm
                + mtp_dense)
print(f"expert params per MoE layer           {expert_per_layer:>16,}")
print(f"dense per linear-attention layer      {dense_layer['linear_attention']:>16,}")
print(f"dense per full-attention layer        {dense_layer['full_attention']:>16,}")
print(f"MTP dense (layer + eh_proj + norms)   {mtp_dense:>16,}")
print(f"embedding / output layer              {embedding:>16,} each")
print(f"params_expert (41 MoE layers)         {params_expert:>16,}")
print(f"params_dense (unique)                 {params_dense:>16,}")
print(f"params_total (unique)                 {params_expert + params_dense:>16,}")


def stage_rank_count(layers, first, last):
    """Per-rank count of a pipeline stage with EP=4 (embedding on the first stage; output layer,
    final norm, MTP and a replica of the embedding (MTP shares it) on the last)."""
    n = sum(dense_layer[t] + expert_per_layer // EP for t in layers)
    if first:
        n += embedding
    if last:
        n += final_norm + output_layer + mtp_dense + expert_per_layer // EP + embedding
    return n


checks = [("3705060 stage 0 (21 layers)", stage_rank_count(LAYER_TYPES[:21], True, False), 5_489_167_872),
          ("3705060 stage 1 (19 layers + MTP)", stage_rank_count(LAYER_TYPES[21:], False, True), 5_760_685_696),
          ("3702547 stage 0 (20 layers)", stage_rank_count(LAYER_TYPES[:20], True, False), 5_250_446_656)]
for name, calc, logged in checks:
    print(f"check {name:<34} calc {calc:>14,}  log {logged:>14,}  diff {calc - logged}")
held_dense = params_dense + embedding
print(f"dense params held across the 2 stages (embedding replica counted twice): {held_dense:,}")

# Batch-size ramp: thresholds in tokens (log line 1519, "thresholds interpreted as tokens" line 1810).
SEQ = 4096
sched = [(0, 512), (7_500_000_000, 1024), (15_000_000_000, 1536), (22_500_000_000, 2048),
         (30_000_000_000, 2560)]
step, tokens, out = 0, 0, []
for k, (thr, gbs) in enumerate(sched):
    nxt = sched[k + 1][0] if k + 1 < len(sched) else None
    first = step + 1
    if nxt is None:
        out.append((gbs, first, 99_958))
        break
    while tokens < nxt:
        step += 1
        tokens += gbs * SEQ
    out.append((gbs, first, step))
for gbs, a, b in out:
    print(f"GBS {gbs}: steps {a}..{b}")
