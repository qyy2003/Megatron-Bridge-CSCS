#!/bin/bash
#
# Usage: ./launch.sh <mode> [nodes] [steps | tokens]
#
# Modes:
#   smoke       Pipeline check (2 nodes, debug partition): the real Qwen3.5 architecture
#               (Gated DeltaNet + gated attention + MoE + MTP) shrunk to one 4-layer block and
#               32 experts, mock data, 20 steps, one eval and one checkpoint save, network
#               logging (NETLOG=2) and an nsys capture of steps 10-12 on rank 0.
#   throughput  Full Qwen3.5-35B-A3B, default 8 nodes, 30 steps, no eval, no checkpoints.
#               Mock data unless BLEND is set.
#   train       Full model on the tokenized Lightning blend (BLEND) for a token budget (1T, 500B,
#               2.5e12; a plain integer is an iteration count), checkpoints every SAVE_INTERVAL
#               steps, auto-resume and auto-resubmit until done. The global batch size ramps up
#               DeepSeek-style from 2.1M to 10.5M tokens over the first 3% of the run (GBS_RAMP).
#
# Examples:
#   ./launch.sh smoke
#   ./launch.sh throughput 8
#   EP=8 GRAD_FP32=1 ./launch.sh throughput 16 50
#   NSYS=1 NSYS_STEPS=20:22 NSYS_RANKS=0,4 ./launch.sh throughput 8 30
#   ./launch.sh train 16 1T                   # batch 512 -> 2560 sequences over the first 30B tokens
#   GBS_RAMP=none GBS=1024 ./launch.sh train 16 500B   # constant global batch size
#   DRYRUN=1 ./launch.sh train 16 1T          # resolve + print the config (1-node debug job)
#   SUBMIT=0 ./launch.sh train 16 1T          # only write logs/<job>.sbatch
#
# Knobs (environment variables, [default]):
#   MODEL [35b-a3b]     35b-a3b: Qwen3.5-35B-A3B (MoE, the official recipe) | 0.8b | 2b | 4b | 9b: Qwen3.5
#                       dense (hybrid Gated DeltaNet / gated attention, MTP; recipe = NVIDIA's GB200
#                       Qwen3.5-9B text recipe built from the size's own HF config, train/pretrain.py).
#                       Dense defaults: EP=1, PP=1 (pure data parallelism), no MoE knobs; run names
#                       start with q35-<size> instead of q35a3b. GLOBAL_DP and every OPTIMIZER work.
#                       W&B project: qwen35-<MODEL>-cscs (WANDB_PROJECT_FIXED=1: the one in config.sh)
#   EP [4] TP [1] PP [2] CP [1] ETP [1]   parallel sizes; EP=4 keeps the expert all-to-all
#                                         inside a node (NVLink), only DP/PP traffic crosses Slingshot;
#                                         PP=2 halves the static memory (PP=1 does not fit, WORKLOG.md).
#                                         A train run may continue on another node count (data-parallel
#                                         size); the layout itself is fixed once checkpoints exist
#   VPP [none]          virtual pipeline stages per PP rank (interleaved 1F1B: bubble / VPP)
#   PP_LAYOUT [PP=2: Et*21|t*19mL]  uneven pipeline split (Megatron layout string: E embedding,
#                       t layer, m MTP, L loss, stages split by |, PP*VPP stages); the last stage also
#                       carries both 248k-vocab output heads and the MTP layer. "" = even split
#   GLOBAL_DP [1]       >1 = split the nodes into GLOBAL_DP "datacenters", each a full model replica
#                       (inter-datacenter training): pipeline, expert all-to-all and the gradient
#                       reduce-scatter / parameter all-gather stay inside a datacenter, and once per
#                       step the gradient shards are all-reduced between datacenters
#                       (ddp.num_distributed_optimizer_instances). With PP=2 on 8 nodes and GLOBAL_DP=2:
#                       nodes 1,2,5,6 | 3,4,7,8. Each datacenter keeps its own optimizer state, so that
#                       state takes GLOBAL_DP x the memory (~+13 GB/GPU on stage 0 at 8 nodes)
#   EP_OVERLAP [0]      1 = overlap the MoE dispatch/combine of one microbatch with another's compute
#                       (comm_overlap.overlap_moe_expert_parallel_comm; needs VPP when PP > 1)
#   MBS [1] GBS [512] SEQ_LEN [4096]      micro/global batch, sequence length (recipe values)
#   GBS_RAMP [train: 512:2560:4:3%, else none]   START:FINAL:STEPS:LENGTH: the global batch grows
#                       from START to FINAL sequences in STEPS equal steps over the first LENGTH
#                       tokens (or % of the run), like DeepSeek-V2/V3; none = constant GBS.
#                       Each step ends the training process at a checkpoint and restarts it in the
#                       same job (CUDA graphs are captured per microbatch count).
#   GBS_SCHEDULE        explicit schedule instead: "TOKENS:BATCH TOKENS:BATCH ..." (first at 0)
#   WARMUP_TOKENS [1.05B]  LR warmup with a batch schedule (= the recipe's 500 steps x 512 x 4096)
#   GRAD_FP32 [0]       1 = fp32 gradient reduction as in the GB200 recipe (+~20 GB/GPU at EP=4);
#                       0 = bf16, as NVIDIA's Hopper MoE recipes (Qwen3-30B-A3B H100) do
#   CUDA_GRAPHS [1]     0 = disable the recipe's TE-scoped CUDA graphs (attn, moe_router, moe_preprocess)
#   DISPATCHER [auto]   MoE token dispatcher: hybridep (the GB200 recipe's fused NVLink dispatcher,
#                       +10% at 8 nodes; only with the expert group inside a node, EP*ETP <= 4) |
#                       alltoall (NCCL) | auto = hybridep if EP*ETP <= 4, else alltoall
#   RECOMPUTE [none]    selective = recompute moe_act + layernorm (activation memory)
#   LR MIN_LR WARMUP    learning-rate schedule [recipe: 3e-4 -> 3e-5 cosine, 500 warmup steps;
#                       with a batch schedule the warmup is WARMUP_TOKENS and the cosine spans the run]
#   BLEND               blend JSON from data/build_blend.py [train: $DATA_ROOT/blends/lightning35_qwen35.json]
#   NETLOG [2]          0 off | 1 NIC + NVLink counters and per-step W&B net metrics
#                       | 2 + NCCL inspector, every collective and P2P op | 3 + per-op timestamps
#   NSYS [0]            1 = raw nsys timeline of NSYS_STEPS [10:12] on NSYS_RANKS [0]
#   SAVE_INTERVAL [train: 100]  checkpoint every N steps (~77 min at GBS 2560 on 8 nodes; a save blocks
#                       ~25-105 s, median ~50 s). Jobs on Clariden get killed by node failures every few
#                       hours to days, and all steps since the last checkpoint are lost (WORKLOG.md)
#   EVAL_INTERVAL [500] EVAL_ITERS [16]
#   EXCLUDE_FLAKY [1]   1 = submit (and resubmit) with --exclude= the nodes that recently dropped out
#                       of Slurm ("Not responding", which kills the job): tools/flaky_nodes.sh
#   CRASH_RETRIES [2]   train mode: after a crashed job (NCCL timeout, GPU error, ...) resubmit from the last
#                       checkpoint, at most this many times without a new checkpoint in between
#   WALLTIME PARTITION MAX_RESUBMITS [200] EXP_SUFFIX
#   EXIT_MARGIN_MINS [train: 15, else 0 = off]  the job saves and exits at the first step end after
#                       (Slurm end time - this), read from squeue at every training launch (job_body.sh
#                       --exit-deadline). It only lowers train.exit_duration_in_mins (WALLTIME - 15 or EXTRA),
#                       which counts from Megatron's start, 3-30 min after the job's start (job 5593872)
#   EXIT_SIGNAL_SECS [train: 600, else 0 = off]  second safety net: #SBATCH --signal=USR1@<secs>; rank_wrapper.sh
#                       forwards USR1 to the trainer, whose exit-signal handler saves at the next step end and
#                       exits. By hand: scancel --signal=USR1 <job> (save and stop now). Only for snapshots whose
#                       rank_wrapper.sh forwards it (an older one would die of USR1 and take the step down)
#   OPTIMIZER [adam]    adam (recipe: distributed AdamW, ZeRO-1) | muon: Megatron-Core's layer-wise
#                       distributed Muon (dist_muon; Muon for weight matrices, Adam for embeddings,
#                       norms, router) with Kimi-K2's settings (momentum 0.95, Nesterov, spectral scaling,
#                       5 Newton-Schulz steps); same LR schedule, weight decay and bf16 gradient reduction
#                       as adam. Muon cannot use ZeRO-1, so it also turns off ddp/optimizer
#                       use_distributed_optimizer and overlap_param_gather. Run name "-muon"
#                       | muon-zero1: the same Muon with ZeRO-1 (DeepSeek-V4 style): gradients
#                       reduce-scattered into shard-aligned buffers so each rank holds whole Muon
#                       matrices, non-Muon params in a regular distributed optimizer. Applies the
#                       optional patch set muon-zero1 (which also supports GLOBAL_DP>1). Run name
#                       "-muon-zero1"
#                       | dion-zero1: Dion (Ahn et al. 2025; patch set dion, own implementation) for the
#                       weight matrices on the same ZeRO-1 layout, Adam for the rest. With GLOBAL_DP>1
#                       the matrix gradients are not all-reduced between datacenters: each keeps its
#                       own Dion momentum and only the rank-r factors (m+n)r per matrix cross, exactly
#                       equivalent to Dion on the global gradient. Update scaled like Muon (full rank
#                       = Muon's update size). Run name "-dion-zero1-r<fraction>"
#   DION_RANK_FRACTION [0.25]  Dion rank r = fraction x min(rows, cols) of each matrix
#   DION_COMM_DTYPE [bf16]     bf16 | fp32: dtype of the factors summed across datacenters
#   DION_SYNC_CHECK [0]        every N steps compare the Dion matrices across datacenters (log)
#   DION_SCALE [1]             multiply Dion's update (e.g. 2 = Muon's update RMS at r=1/4); run name "-x<s>"
#   DION_DRAIN [1-mu]          share of the applied part P R^T removed from Dion's buffer, (0, 1]; larger =
#                              faster subspace turnover (patch dion/0002); run name "-drain<d>"
#   DION_RANDOM [0]            share of the Dion rank spent on fresh random directions every step, [0, 1);
#                              run name "-rand<f>"
#   DION_DIAG [0]              every N steps log Dion's subspace diagnostics (overlap with the previous
#                              step / previous diagnostic step, share of the buffer seen, best rank-r
#                              share; patch dion/0003: cancellation ratios cancel_p/r/b) to W&B "dion/*"
#                              and <run>/logs/dion_diag.jsonl; 0 = off
#   DION_QUANT [0]             round each datacenter's Dion factors to steps of this x the column's rms
#                              before they are summed (patch dion/0004): the error of a coder of the
#                              cross-datacenter traffic with such steps (rms error = DION_QUANT/sqrt(12)
#                              of the column). DION_QUANT_P / DION_QUANT_R set B Q and B^T P apart;
#                              DION_QUANT_DITHER [1]: shared-seed dither (unbiased error). Run name
#                              "-quant<d>" or "-quantP<d>R<d>", "-nodither"
#   DION_PREDICT [0]           1: round the difference between each factor and a prediction from the last
#                              step instead of the factor itself (patch dion/0006; needs DION_QUANT*).
#                              With DION_DIAG the entropy of the rounded symbols is logged as
#                              "dion/bits*" (bits per value an ideal coder needs). Run name "-pred"
#   DION_CONSENSUS [0]         share in (0, 1] of each datacenter's deviation from the mean Dion momentum,
#                              on the subspaces exchanged in the step, removed from its momentum every
#                              step (patch dion/0005): no extra traffic, the update is unchanged, the
#                              momenta stop drifting apart. Run name "-cons<c>". DION_CONSENSUS_RIDGE [0.1]
#                              regularizes the inverse in it (not in the run name)
#   DION_TRACE []              "first:steps[,first:steps...]": in these windows of iterations write Dion's
#                              inputs and factors of single matrices (patch dion/0003; ~0.2 GB per step at
#                              0.8B) to $MBCSCS_CAP/traces/<run name> (outside the run directory, which the
#                              daily backup copies to the store)
#   MUON_SPECTRAL [ns]  muon / muon-zero1 only (patch set muon-spectral): how the momentum becomes the
#                       update. ns = Newton-Schulz (Muon); with an exact SVD, rescaled to Muon's update
#                       RMS: polar (all singular values 1), power:<p> (singular values ** p; 1 = normalized
#                       gradient), top:<f> (top f of the singular directions only, the rest dropped).
#                       damp:<f>:<a> = Newton-Schulz as in ns, with the step along the top f of the
#                       momentum's singular directions multiplied by a; the rest unchanged, no rescaling.
#                       band:<lo>:<hi>:<a> = damp for the momentum's singular directions of rank fraction
#                       in (lo, hi] (0 <= lo < hi <= 1, ranks ceil(lo k)+1 .. ceil(hi k)): their step
#                       multiplied by a, every other direction unchanged, no rescaling (band:0:<f>:<a> =
#                       damp:<f>:<a>; config muon_spectral_mode=damp + muon_spectral_lo=<lo>, 2026-12-24).
#                       Run name "-spec-band<lo>to<hi>x<a>".
#                       nesthead:<frac> = Newton-Schulz as in ns of buf + (1 - mu)[(g - buf) - P_bulk(g - buf)]
#                       instead of Nesterov's buf + (1 - mu)(g - buf): the fresh gradient enters only along the
#                       top ceil(frac k) singular directions of the momentum buf (both sides; 0 <= frac <= 1,
#                       0 = Nesterov off, 1 = plain Muon; config muon_spectral_nesthead=<frac> with mode ns,
#                       2026-12-24, analysis/2026-12-22-wan-link-model/BRIEF_split_tests.md S3). Run name
#                       "-spec-nesthead<frac>".
#                       nesthead:<frac>:<k> (k >= 0, 2026-12-27, analysis/2026-12-25-adaptive-link-codec
#                       THEORY_link.md 14 point 3): the bulk gets the k-step Nesterov look-ahead
#                       mu^k buf + (1 - mu^k) g instead of heavy ball, the head plain Muon's input
#                       (N_std + (mu - mu^k) P_bulk(g - buf); config muon_spectral_nesthead_k=<k>). k omitted or 0
#                       = nesthead:<frac> unchanged (same script, same run name); 1 = plain Muon. Run name
#                       "-spec-nesthead<frac>k<k>".
#                       nesthead:<frac>:<k>:<d> (d 0 or 1, 2026-12-27): d = 1 emulates the bulk one step late in the
#                       optimizer, without a link: Newton-Schulz of N_std + P_bulk(L_(n-1) - N_std), L_(n-1) =
#                       mu^k M_(n-1) + (1 - mu^k) G_(n-1) kept from the previous step (pinned host memory, fp32), the
#                       momentum on time, N_std on the first step (config muon_spectral_nesthead_late=1). k = 1: plain
#                       Nesterov with the bulk one late, k = 2: the two-step look-ahead with the bulk one late. d omitted
#                       or 0 = nesthead:<frac>:<k> unchanged (same script, same run name). Run name
#                       "-spec-nesthead<frac>k<k>late1" (k written also when 0).
#                       nesthead:<frac>:<k>:1:<basis> (2026-12-27): whose top singular directions span the head of
#                       the late input: buf (this step's momentum; = omitted, same script and run name), nest (this
#                       step's N_std), prev (mu^2 M_(n-1) + (1 - mu^2) G_(n-1), the codec link's basis rule; factors
#                       kept from the previous step in pinned host memory). nest / prev need d = 1 and 0 < frac < 1
#                       (config muon_spectral_nesthead_basis). Run name "-spec-nesthead<frac>k<k>late1<basis>".
#                       adapt:<gain>:<floor> = Newton-Schulz with a step factor per matrix and rank bin
#                       of the momentum's singular directions (largest, to 1, 2, 5, 10, 25, 50, 100%),
#                       steered online: the next gradient gives the slope of the loss along the step's
#                       directions; a bin whose slope is negative on average (the step went beyond the
#                       optimum) shrinks by up to exp(-gain) per step, a positive one grows back, within
#                       [floor, 1]. gain 0 only measures. Log (per step, matrix shape and bin) and
#                       controller state: <run>/logs/spectral_adapt (a restart continues from the
#                       state). MUON_ADAPT_STEP0 [0] = iteration of the checkpoint a first start
#                       resumes from (labels the log), MUON_ADAPT_BETA [0.9] = decay of the slope sums,
#                       MUON_ADAPT_CEIL [1] = highest factor (above 1 a bin that keeps descending after
#                       its steps may get a longer step than Muon's; run name "...x<floor>to<ceil>").
#                       MUON_ADAPT_EVERY [1] = measurement stagger K, gain 0 only: each matrix part is
#                       measured on every K-th step (1/K of the parts per step), so the monitor's
#                       memory and time are 1/K (for 9B / 35B-A3B); run name "-ev<K>" when K != 1.
#                       bl:<k> = Newton-Schulz with a sliding-mode boundary layer (BoundaryLayerAdapter): the
#                       step along each singular direction of the momentum is min(Muon's step, k x the
#                       deadbeat step sigma / ((1 - mu) H)), H = curvature per matrix and rank bin from an
#                       out-of-sample secant; k = 1 deadbeat, stable below 1.345. Same log directory and
#                       columns as adapt (+ f_lt1, hhat, secant sums); MUON_ADAPT_STEP0 / MUON_ADAPT_BETA apply.
#                       analysis/2026-12-09-muon-boundary-layer/README.md. Run name "-spec-bl<k>".
#                       bl needs the extra patch set muon-boundary-layer (on top of muon-spectral), which
#                       bl:<k> adds by itself and no other run may get (listing it in PATCHES is refused).
#                       Run name "-spec-<mode><param>" (damp, adapt: "-spec-<mode><f>x<a>")
#   FINAL_EVAL [1; 0 with MAX_STEPS]  1 = Bridge's validation + test passes after the run's last step
#                       (a MAX_STEPS run already evaluates at its last step with EVAL_INTERVAL=MAX_STEPS)
#   MAX_STEPS           stop the run at this step while the batch-size schedule and the LR schedule stay
#                       those of the full token budget (a short run identical to the start of the long
#                       one); train runs get "-max<N>" in their name, so they never share the full run's
#                       checkpoints
#   GRADSTAT [0]        1 = muon-zero1 with GLOBAL_DP>1 only (patch set xdc-gradstat): every step, per-matrix
#                       statistics of the gradients that cross between the datacenters (both sides' norms
#                       and inner product, sign and profile agreement, inner products with the reduced
#                       gradients of 1/2/4/8 steps before and with the momentum, how well earlier steps'
#                       row x column and per-element energy predict this step's) to
#                       <run>/logs/gradstat/stats_r<rank>_s<step>.npz. Training is unchanged. Run name
#                       "-gradstat". It keeps 8 past gradients + copies per matrix: too much memory for 35B-A3B.
#                       norms = norm-only mode (fits 35B-A3B: no copies, no history): every datacenter
#                       writes, per parameter segment of its shards, |own gradient|^2 before the
#                       cross-datacenter all-reduce and |reduced gradient|^2 after it (global layer and
#                       expert numbers in the names), and the routers' tokens per expert, to
#                       <run>/logs/gradnorms/norms_r<rank>_s<step>.npz. Run name "-gnorms".
#                       both = 1 and norms together (validation). Run name "-gradstat-gnorms"
#   GRADSTAT_LAGS []    with GRADSTAT=norms or both, lags "k[,k...]" (e.g. 1,2,4,8): the norm records also hold,
#                       per whole Muon matrix, |M|^2, <G, M> (momentum before the step) and <G_t, G_{t-k}>
#                       (fields mm, gm, gg_l<k>); the last max(k) reduced gradients of the rank's Muon
#                       matrices are kept in pinned host memory (9B: ~2 GB per lag slot and rank). The run
#                       stops with an error if a lag's field is missing on the step it first becomes available
#   GRADSTAT_TRACE []   with GRADSTAT=1, "first:steps[,first:steps...]": in these windows of iterations
#                       every datacenter writes its own gradient of every Muon matrix, as sent (bf16;
#                       2.6 GB per step for 0.8B with two datacenters), and at the first step of a
#                       window and the step after it the momenta and reduced gradients, to
#                       $MBCSCS_CAP/traces/<run name> (not backed up to the store)
#   XDC_CODEC []        muon-zero1 with GLOBAL_DP=2 only (patch set xdc-codec): emulate a compressed exchange
#                       of the Muon gradients between the two datacenters. B:<alpha> = quantization in the
#                       singular basis of the shared Nesterov-like matrix with a step per rank bin from the
#                       Newton-Schulz gain, capped at the bin's noise; E:<alpha> = dithered uniform
#                       quantization, step alpha x rms (analysis/2026-12-09-xdc-gradient-codec);
#                       N:<group>:<lambda> = band noise, no quantization (analysis/2026-12-24-band-noise-
#                       baselines): the exact gradient plus zero-mean uniform noise of energy lambda x |A|^2
#                       per part on the coefficients of one group of rank bins of B's basis (T = top 1%,
#                       U = 1-10%, M = 10-50%, L = 50-100%, W = all), no XDC_CODEC_EF. Baselines (brief B2,
#                       meant with XDC_CODEC_EF=1): S = scaled sign (mean|X| sign(X)); K:<frac> = top-k, the
#                       frac largest entries as signed powers of two (natural compression); R:<frac> = rank
#                       r = frac x min(m, n), one warm-started power iteration per step, factors in bf16. SB =
#                       scaled sign per rank bin in B's shared basis (s_b sign(C), s_b = mean|C_b|, 8 scales
#                       per part; brief F2, analysis/2026-12-27-programme-additions). X = pass-through: the
#                       message is the exact gradient (no quantization, bits 0), B's shared basis built as for
#                       N; with XDC_CODEC_EF=1 and XDC_CODEC_LINK <h>:acc:per:1 (nothing late) or lag:<d>,
#                       headlag:<d>, alllag:<d>, headlag:<dh>+lag:<db> (pieces of the exact mean late; brief G1.1,
#                       analysis/2026-12-28-review-holes); run name "-xdcXef-lk<link>". Each
#                       datacenter's gradient of every Muon matrix is replaced by its decoded message before
#                       the cross-datacenter all-reduce; other parameters are exchanged exactly. The first
#                       step after a start is exchanged exactly (warm-up). Per-step diagnostics (bits per
#                       value, gradient and update errors against an exact shadow momentum, bias) to
#                       <run>/logs/xdc_codec/xdc_r<rank>.csv and one line per step in the job log.
#                       XDC_CODEC_DIAG_EVERY [5] (one-step error and d_noise), XDC_CODEC_GAIN_EVERY [10]
#                       (B: gain measurement). XDC_CODEC_EF [0] 1 = error feedback: each datacenter adds its
#                       residual (what it did not send) to the next step's gradient before encoding.
#                       Run name "-xdc<scheme><alpha>[ef]" (N: "-xdcN<group><lambda>")
#                       Accounting (2026-12-24, off by default, no run-name tag): XDC_CODEC_BINS_EVERY [0] = K: per
#                       rank bin CSV (bits, entropy conditional on the dither, noise / cap share, gains) every K-th
#                       coded step, scheme B; schemes B, S, SB, X (2026-12-28, brief G2.3), not with XDC_CODEC_LEAN=1: per rank
#                       bin error of the Muon input in the basis of the shadow's N (xdc_nb_r<rank>.csv: |dN_b|^2,
#                       |N_b|^2, |dg_b|^2, |g_b|^2; two-clock summary S.5's quantity) every K-th coded step;
#                       XDC_CODEC_RC_EVERY [0] = K: arithmetic coder on the rank's smallest
#                       part every K-th coded step (stream size vs entropy), scheme B; XDC_CODEC_LEAN [0] 1 = no
#                       shadow momentum and bias sums (12 B per value less; shadow diagnostics nan); with
#                       XDC_CODEC_LINK only <h>:acc:lag:<d> (2026-12-27: no acc / D_send, late-bulk ring in pinned
#                       host memory; no GAP=head, CATCHUP, EXTRAP, MEXTRAP, SNAP or XDC_ADAM with it)
#                       XDC_CODEC_BASIS_EVERY [1] K (brief G4, analysis/2026-12-28-review-holes; XDC_CODEC=B:*, SB
#                       or N:*, not with XDC_CODEC_CLOCK / XDC_CODEC_LINK): the shared basis rebuilt every K-th
#                       state update and kept in between (K = 1 = without the option); run-name tag "-bk<K>" after
#                       the ef tag. XDC_CODEC_LAGS [0] 1 (brief G0; not with XDC_CODEC_LEAN=1; no run-name tag): lag
#                       terms <G_t, G_t-1>, <G_t, G_t-2> of the exact sum per step and part kind (xdc_g_r<rank>.csv)
#                       XDC_CODEC_CLOCK [] <k>:<h>:<mode> (needs XDC_CODEC=B:* or SB and XDC_CODEC_EF=1; SB: brief
#                       G2.5, head and accumulated bulk coded as SB, not with XDC_CODEC_LEAN): two clocks
#                       (analysis/2026-12-22-codec-two-clock). The head (rank bins 0-1 for h=1, 0-2 for h=2,
#                       0-3 for h=5, 0-4 for h=10, 0-5 for h=25, 0-6 for h=50)
#                       is sent every coded step, the bulk only every k-th coded step (accumulated in between,
#                       per datacenter); mode burst applies a bulk when it arrives, hold applies 1/k of it in
#                       the send step and the k-1 steps after it. k=1 burst = plain B+EF. Run name tag
#                       "-ck<k>h<h><b|h>" after the ef tag
#                       XDC_CODEC_LINK [] <h>:<mode>:<pattern> (needs XDC_CODEC=B:* or X and XDC_CODEC_EF=1, not with
#                       XDC_CODEC_CLOCK or XDC_CODEC_RC_EVERY, XDC_CODEC_LEAN=1 only with <h>:acc:lag:<d>;
#                       analysis/2026-12-25-adaptive-link-codec): link impairments on the two
#                       clocks' burst path. h = head as for the clock; mode acc (what was not delivered is sent
#                       later) or drop (discarded); pattern per:<k> (bulk every k-th coded step; acc = clock
#                       <k>:<h>:burst), rand:<p> (a step's bulk lost with probability p), out:<P>:<L> (no bulk in
#                       the last L of every P coded steps), pkt:<p> (packets of 32768 coefficients lost with
#                       probability p per datacenter); "+h" after rand / out / pkt: the head is hit too (rand /
#                       out: nothing arrives in a lost step). Run name tag "-lk<h><a|d><pattern>" after the ef
#                       tag, e.g. 5:acc:out:50:5+h -> -lk5aout50x5h. Brief L2 (2026-12-25): lag:<d> (head on time,
#                       the whole bulk of a step applied d coded steps later; sender as per:1 = plain B+EF) and
#                       lag:<d>+pkt:<p>[+h] (packet loss as pkt, the delivered bulk d steps late); tags -lk5alag1,
#                       -lk5alag1pkt0.1. Brief L4: per:<k>+lag:<d> (per:k's sender, the bulk of a send step applied
#                       d coded steps later, head-only steps in between); tag -lk5aper2lag1. Brief L6: alllag:<d> (the
#                       whole message applied d coded steps late; nothing for the coded matrices on steps 1..d, Muon
#                       steps on momentum) and headlag:<d> (the head d steps late, the bulk on time); tags -lk5aalllag1,
#                       -lk5aheadlag1. Brief L7: own:<d> / own:inf (one weight set, instance 0's view: the step takes
#                       its own uncoded gradient now and the other's decoded message d steps late, or never; full
#                       Muon step; no gap head / catch-up); tags -lk5aown2, -lk5aowninf. Brief L8: own2:<d> (two
#                       weight sets: each instance keeps its own Muon weights and momenta of the coded matrices and
#                       steps on x_n - x_(n-d) + g_hat_(n-d), x = its own uncoded gradient, g_hat = the decoded mean
#                       of per:1; the codec's state from a shared proxy; CSV xdc_w_r<rank>.csv with wdist / wmove;
#                       no gap head / catch-up / dark hold; needs checkpoint.save=null in EXTRA); tag -lk5aown2d2.
#                       Brief L9 (2026-12-26): ownhead:<d> (one weight set, instance 0's view: the step takes the head
#                       piece H_n(a_n) of its own uncoded gradient now (coefficients in rank bins 0..h% of the codec's
#                       basis) and the decoded mean d steps late for everything else and in place of that head:
#                       H_n(a_n) - H_(n-d)(a_(n-d)) + g_hat_(n-d)); tag -lk5aownhead1. ownhead2:<d> (the same with two
#                       weight sets, as own2: xdc_w CSV, XDC_CODEC_LINK_AVG, checkpoint.save=null); tag -lk5aownhead2d1.
#                       Both: CSV xdc_h_r<rank>.csv (do the two datacenters' own heads agree?); no gap head / catch-up
#                       / dark hold. Brief L10: ownhead:<d1>+tail:<t>:<d2> and ownhead2:<d1>+tail:<t>:<d2> (t 2, 5,
#                       10, 25 or 50 with t > h, d2 > d1): the decoded mean's tail (rank bins below t% of the codec's
#                       basis) arrives d2 steps late, the band between h% and t% d1 steps late; tags
#                       -lk5aownhead1tail25d2, -lk5aownhead2d1tail25d2
#                       XDC_CODEC_WIRE [0] 1 | 2 (brief T, analysis/2026-12-31-wan-transport; needs XDC_CODEC=B:*, no
#                       XDC_CODEC_CLOCK / LEAN / RC_EVERY / BASIS_EVERY, and no XDC_CODEC_LINK or <h>:acc:lag:1 with
#                       XDC_CODEC_EF=1 and none of its extras): the coded matrices cross as packed bytes over one TCP
#                       connection per rank pair instead of the all-reduce (module xdc_wire); lag:1 = head class
#                       blocking, bulk class late in background threads. 2 = also compares, every step, with the
#                       emulator's all-reduces bitwise. XDC_CODEC_WIRE_SCHEDULE [] <file>: limited link (capacity,
#                       delay, outages by step; absolute path). Run name tag "-wire[2]" (+ "-ws<first 8 hex of the
#                       schedule file's sha256>") after the link tags; xdc_wire_r<rank>.csv in the codec's log folder
#                       XDC_CODEC_WIRE_OPTS [] (brief T2; needs XDC_CODEC_WIRE): comma list of demand (limited link
#                       shared by wire bytes per class), group (late bulk and state update per bucket group), once
#                       (one wait for the head per step), esc (escape packing); tag "-wo<first letters>" after
#                       "-wire[2]". XDC_ADAM_WIRE [0] 1 | 2 (brief T2; needs XDC_CODEC_WIRE, XDC_ADAM=S and
#                       XDC_ADAM_LINK=lag:1 or none): the Adam part's coded pieces as packed bytes over the same
#                       connections (lag:1: bulk class, one step late; no link: head class, awaited before the
#                       step); 2 = compared with the all-reduce every step; tag "-xaw[2]"
#                       XDC_CODEC_LINK_DARK [step] hold (with XDC_CODEC_LINK rand / out and +h): in a step in which
#                       nothing arrives no optimizer step at all (no Muon / Adam step, no state update; the
#                       learning-rate schedule counts the step); step = step on momentum alone. Run name tag
#                       "-hold" after the -lk tag
#                       XDC_CODEC_LINK_GAP [full] head (brief L3; with XDC_CODEC_LINK per:k (k >= 2), rand / out without
#                       +h, or lag): in a coded step without bulk the Muon update of every coded matrix is restricted
#                       to the head directions of the codec's basis (P_U O P_V); momentum and weight decay unchanged.
#                       Run name tag "-gaphead" after the -lk tag
#                       XDC_CODEC_LINK_CATCHUP [] (brief L5; needs XDC_CODEC_LINK, since brief L6 not gap head): on a
#                       step with an applied bulk the Muon update of the coded matrices is H + c (O - H), H = its head
#                       part; c = a number > 0 (below 1 since brief L6), auto (coded steps since the previous bulk step,
#                       1 for the first) or auto:<max>. Run name tag "-cu<c>" after -gaphead (auto:4 -> -cuauto4)
#                       XDC_CODEC_LINK_HEXTRAP [0] kappa_h (brief L13; with XDC_CODEC_LINK headlag:<d> or headlag:<dh>+lag:<db>,
#                       not with gap head / catch-up): the late head is applied as H_(n-dh) + kappa_h (H_(n-dh) -
#                       H_(n-dh-2)) (two steps apart: keeps the phase of a period-2 signal); 0 = off. Tag "-hx<kappa_h>"
#                       after the -lk tag (before -ex). Brief L13 also: XDC_CODEC_LINK pattern headlag:<dh>+lag:<db> (head of
#                       the decoded mean dh, bulk db coded steps late, one weight set; dh = db without extrapolation =
#                       alllag:<d>); tag -lk5aheadlag2lag1; XDC_CODEC_LINK_EXTRAP applies to its bulk
#                       XDC_CODEC_LINK_MEXTRAP [0] kappa_m (brief L14; the same patterns as XDC_CODEC_LINK_EXTRAP, not together
#                       with it, not with gap head / catch-up): the late piece applied as P + kappa_m (S_n - S_(n-1)), S the
#                       EMA (Muon's mu) of the raw late pieces; 0 = off. Tag "-mx<kappa_m>". Brief L14 also:
#                       XDC_CODEC_LINK_EXTRAP=<kappa>:2 = the raw difference over two steps (tag "-ex<kappa>g2")
#                       XDC_CODEC_LINK_EXTRAP [0] kappa (brief L12; with XDC_CODEC_LINK lag:<d> or ownhead[2]:<d1>+tail:<t>:<d2>,
#                       not with gap head / catch-up): the late bulk (lag) / the late tail (+tail) is applied as
#                       x_(n-d) + kappa (x_(n-d) - x_(n-d-1)); 0 = off. Run name tag "-ex<kappa>" after the -lk tag
#                       XDC_CODEC_SNAP [] <phi>:<r> (brief S5, analysis/2026-12-22-wan-link-model; with XDC_CODEC_LINK
#                       <h>:<mode>:per:1 or <h>:<mode>:lag:<d> only, not with gap head / catch-up / an extrapolation): the
#                       head piece of every coded message from a snapshot of the instance's reduced gradient after the
#                       first k = phi K of the step's K microbatches per rank (times K / k; k must be an integer, else the
#                       run stops), quantized at r x the codec's step with its own dither; the rest of the message, the
#                       error feedback and the noise estimates as without it. Tag "-sn<phi>r<r>" (0.875:0.5 ->
#                       -sn0.875r0.5) after the -lk tag
#                       XDC_CODEC_LINK_AVG [0] R (brief L8; with XDC_CODEC_LINK own2:<d> or ownhead2:<d>): after every R-th coded
#                       step the two instances' coded Muon weights are replaced by their mean (momenta not); 0 =
#                       never. Run name tag "-avg<R>" after the -lk tag
#   XDC_ADAM []         muon-zero1 with GLOBAL_DP=2 only (patch set xdc-codec, module xdc_adam; 2026-12-25,
#                       analysis/2026-12-25-adaptive-link-codec, brief A1): emulate a compressed exchange of the
#                       Adam-trained part (embedding / output matrix; tensors under 65,536 values stay exact, 16 bits
#                       per value) between the two datacenters, alone or together with XDC_CODEC. Schemes (per row =
#                       per token): Q:<b>[:max|g128|g128h|sig] = stochastic uniform quantization to b bits (QSGD),
#                       scale per-row max (default) / max per group of 128 values (SDP4Bit; g128h after a 32 x 32
#                       Hadamard rotation) / clipped at 3 (b <= 3) or 6 x the per-row rms; QS:<b> = statistical
#                       quantization (MuLoCo: 2^b bins over mean +- 6 sigma per row, decoded to the bin's mean);
#                       E:<alpha> = dithered uniform, step alpha x per-row rms, entropy coded; S = scaled sign per
#                       row; K:<frac> = top-k with natural compression; KR:<frac> = the frac rows of largest norm
#                       in bf16; V:<alpha> = dithered uniform with the step alpha x sqrt(v_hat) per coordinate
#                       (Adam's second moment, shared state). XDC_ADAM_EF [0] 1 = error feedback. The first step
#                       after a start is exchanged exactly. Diagnostics (bits, errors against a shadow Adam state,
#                       adam_mismatch) to <run>/logs/xdc_codec/xdc_adam_r<rank>.csv and one line per step in the
#                       job log; XDC_ADAM_DIAG_EVERY [5]. Run name tag "-xa<scheme>[ef]" (Q:4:g128 -> -xaQ4g128).
#                       XDC_ADAM_BENCH [0] 1 (without XDC_ADAM): nothing is coded (training bitwise unchanged);
#                       every XDC_ADAM_DIAG_EVERY-th step the candidates are evaluated one-step on the real
#                       gradients and Adam state (xdc_adam_bench_r<rank>.csv, xdc_adam_stats_r<rank>.csv); tag
#                       "-xabench". Brief L11 (2026-12-26): XDC_ADAM=X = no coding (the exact bf16 exchange through
#                       the same code path; tag -xaX). XDC_ADAM_LINK [] (needs XDC_ADAM): lag:<d> = the Adam part's
#                       decoded mean applied d coded steps late (nothing before), own:<d> / own:inf = instance 0's own
#                       gradient now and the other's message d steps late (never corrected); tag "-xl<link>" after
#                       the -xa tag (own:2 -> -xlown2)
#   SAVE_STEPS []       comma-separated iterations: checkpoint exactly there and nowhere else (pretrain.py
#                       --save-steps; overrides SAVE_INTERVAL at run time). Add EXTRA checkpoint.most_recent_k=-1
#                       or the recipe's most_recent_k (3) deletes the older ones
#   LOOKAHEAD []        comma-separated steps S (TP=PP=CP=1, GLOBAL_DP=1, MAX_STEPS >= max S + 2): one-step
#                       lookahead (train/lookahead.py; analysis/2026-12-11-adam-vs-muon-early README 9) at the
#                       end of step S+1 from theta_S: real / sign / NS / power:0.5 / momentum candidate updates
#                       at several step sizes, actual vs first-order LM-loss change on batch S+1 and held-out
#                       batch S+2, then training goes on unchanged. CSVs in <run>/logs/lookahead/.
#                       LOOKAHEAD_EVAL_SEQS [128] sequences per evaluation batch
#   PERBIN []           "first:count" (OPTIMIZER=muon-zero1, GLOBAL_DP>=2, GRADSTAT=1 or both, TP=PP=CP=1): at the
#                       end of iterations first .. first+count-1, per Muon matrix part and rank bin of the Nesterov
#                       momentum's singular basis: signal and half-batch noise of the gradient, the deterministic
#                       response to the step (the same batch re-evaluated at the new weights), the two-sided
#                       uphill share, and the basis overlap with 1 and 5 steps before (train/perbin.py;
#                       analysis/2026-12-14-perbin-snr). One extra forward-backward per measured step; on the
#                       first one a smoke check (re-evaluation at the old weights must reproduce training's loss
#                       and gradients, else the run stops). Training is unchanged. CSVs in <run>/logs/perbin/
#   SPLITPROBE []       "first:count" (requirements as PERBIN; not with PERBIN / LOOKAHEAD): at the end of
#                       iterations first .. first+count-1, with the weights set back to the step's start, the
#                       step's microbatches are re-evaluated (control), then only the first 16 / 24 / 28 of them
#                       (the snapshot a datacenter could send early), then with every instance at the provisional
#                       weights it could take without the other instances' bulk (train/splitprobe.py;
#                       analysis/2026-12-22-wan-link-model). About 4 extra forward-backward passes per measured
#                       step; the control must reproduce training's loss and gradients on every measured step,
#                       else the run stops. Training is unchanged. CSVs in <run>/logs/splitprobe/
#   SPLITPROBE_HEAD_BINS [4]  (with SPLITPROBE) rank bins that the provisional step shares: 4 = top 5% of the
#                       directions, 2 = top 1%, 0 = nothing (every instance steps on its own gradient alone).
#                       SPLITPROBE_KS [16,24,28], SPLITPROBE_RATIOS [0.5,1.0], SPLITPROBE_FS [0.05,0.1,0.25,1.0]:
#                       snapshot sizes, snapshot step ratios and shares f of the probe. All four are written
#                       into the job script as export lines, so the script records what the job ran with
#   ADAMSTAT [0]        1 = (OPTIMIZER=adam, GLOBAL_DP=1, TP=PP=CP=1; not with LOOKAHEAD / PERBIN) every step, per
#                       hidden matrix (Muon's set, 101 at 0.8B): |G|^2 of the pre-clip reduced gradient, the ranks'
#                       own gradients before the reduction (noise split, halves a/b as two "datacenters"), lags
#                       1/2/4/8, Adam's m before the step, the real update D (before <G_t,D_t> / after
#                       <G_{t+1},D_t>) and (ADAMSTAT_SVD [1]) the top singular value and its signed overlap with the
#                       previous step (train/adamstat.py; analysis/2026-12-15-adam-consistency). In-run checks stop
#                       the run if they fail. Training is unchanged. CSVs in <run>/logs/adamstat/
#   ADAMSTAT_TRACE []   with ADAMSTAT=1, "first:steps[,first:steps...]": in these windows write both half-batch
#                       gradients a, b of every hidden matrix (bf16; 2.07 GB per step at 0.8B) and Adam's first
#                       and second moments before the first and after the last step of each window (float32,
#                       4.14 GB per edge) to $MBCSCS_CAP/traces/<run name> (analysis/2026-12-24-adam-profiles-decay)
#   PATCHES             optional patch sets for this job only, comma-separated:
#                       patches/optional/<set>/{megatron-bridge,megatron-lm}/*.patch, applied after the
#                       always-on patches. Each combination gets its own code snapshot and the run its own
#                       name ("-p<set>"), so jobs with different sets can be queued together
#   SRC_SNAPSHOT []     reuse an existing snapshot of train/ tools/ conf/ patches/ (name src-<hash> or its
#                       path under $MBCSCS_IOPS/code), job body included, instead of snapshotting the
#                       working tree: continues a run on exactly its code, no hand-edited script. Its
#                       pretrain.py must accept the arguments this launch.sh passes
#   EXTRA              more KEY=VALUE overrides, e.g. EXTRA="optimizer.weight_decay=0.05"
#   DEPENDENCY []      passed to sbatch --dependency (e.g. afterok:<job id>); sbatch has no environment
#                      variable for it. SBATCH_NO_REQUEUE=1 in the environment submits with requeue off
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$WORKDIR/config.sh" ] || { echo "copy config.sh.example to config.sh first"; exit 1; }
source "$WORKDIR/config.sh"
source "$WORKDIR/env/versions.env"

USAGE="Usage: ./launch.sh <smoke|throughput|train> [nodes] [steps]"
MODE=${1:?$USAGE}

MODEL=${MODEL:-35b-a3b}
case $MODEL in
    35b-a3b) MOE=1; MODEL_LAYERS=40; MTAG=q35a3b; DEFAULT_RECIPE=qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config ;;
    0.8b|2b) MOE=0; MODEL_LAYERS=24 ;;
    4b|9b)   MOE=0; MODEL_LAYERS=32 ;;
    *) echo "MODEL must be 35b-a3b, 0.8b, 2b, 4b or 9b"; exit 1 ;;
esac
if [ "$MOE" = 0 ]; then
    MTAG=q35-$MODEL; DEFAULT_RECIPE="qwen35_text_dense:${MODEL^^}"
fi
# One W&B project per model: qwen35-<MODEL>-cscs (qwen35-35b-a3b-cscs, qwen35-9b-cscs, ...), so runs of
# different models never share charts. WANDB_PROJECT_FIXED=1 keeps WANDB_PROJECT from config.sh.
[ "${WANDB_PROJECT_FIXED:-0}" = 1 ] || WANDB_PROJECT="qwen35-${MODEL}-cscs"

model_layers() {  # transformer layers of this run (the smoke model has 4)
    if [ "$MODE" = smoke ]; then echo 4; else echo "$MODEL_LAYERS"; fi
}

hms_to_mins() {
    local h m s
    IFS=: read -r h m s <<< "$1"
    echo $((10#$h * 60 + 10#$m + (10#${s:-0} + 59) / 60))
}

if [ "$MOE" = 1 ]; then EP=${EP:-4}; PP=${PP:-2}; else EP=${EP:-1}; PP=${PP:-1}; fi
TP=${TP:-1}; CP=${CP:-1}; ETP=${ETP:-1}
MBS=${MBS:-1}; SEQ_LEN=${SEQ_LEN:-4096}
GRAD_FP32=${GRAD_FP32:-0}; CUDA_GRAPHS=${CUDA_GRAPHS:-1}; RECOMPUTE=${RECOMPUTE:-none}
DISPATCHER=${DISPATCHER:-auto}
EXCLUDE_FLAKY=${EXCLUDE_FLAKY:-1}
PATCHES=${PATCHES:-}
GLOBAL_DP=${GLOBAL_DP:-1}
OPTIMIZER=${OPTIMIZER:-adam}
case $OPTIMIZER in adam|muon|muon-zero1|dion-zero1) ;; *) echo "OPTIMIZER must be adam, muon, muon-zero1 or dion-zero1"; exit 1 ;; esac
IMPLIED_SETS=""   # optional patch sets an OPTIMIZER needs (in this order, not repeated in the run name)
case $OPTIMIZER in muon-zero1) IMPLIED_SETS="muon-zero1" ;; dion-zero1) IMPLIED_SETS="muon-zero1 dion" ;; esac
MUON_SPECTRAL=${MUON_SPECTRAL:-ns}
SPEC_NK=   # look-ahead k of nesthead:<frac>:<k> (empty: none, i.e. k = 0)
SPEC_ND=   # late d of nesthead:<frac>:<k>:<d> (empty: none, i.e. d = 0)
SPEC_NB=   # basis of nesthead:<frac>:<k>:1:<basis> (empty: none, i.e. buf)
case $MUON_SPECTRAL in
    ns) SPEC_MODE=ns; SPEC_PARAM=0 ;;
    polar) SPEC_MODE=polar; SPEC_PARAM=0 ;;
    power:*|top:*) SPEC_MODE=${MUON_SPECTRAL%%:*}; SPEC_PARAM=${MUON_SPECTRAL#*:} ;;
    damp:*:*|adapt:*:*) SPEC_MODE=${MUON_SPECTRAL%%:*}; SPEC_PARAM=${MUON_SPECTRAL#*:}; SPEC_FACTOR=${SPEC_PARAM#*:}; SPEC_PARAM=${SPEC_PARAM%%:*} ;;
    band:*:*:*) SPEC_MODE=band; IFS=: read -r _ SPEC_LO SPEC_PARAM SPEC_FACTOR <<< "$MUON_SPECTRAL"
                awk -v l="$SPEC_LO" -v h="$SPEC_PARAM" -v a="$SPEC_FACTOR" 'BEGIN { r = "^[0-9]*[.]?[0-9]+$"
                    exit !(l ~ r && h ~ r && a ~ r && l + 0 < h + 0 && h + 0 <= 1) }' \
                    || { echo "MUON_SPECTRAL=band:<lo>:<hi>:<a> needs numbers 0 <= lo < hi <= 1 and a >= 0, got '$MUON_SPECTRAL'"; exit 1; } ;;
    nesthead:*) SPEC_MODE=nesthead; SPEC_PARAM=${MUON_SPECTRAL#nesthead:}
                # optional fifth field nesthead:<frac>:<k>:<d>:<basis> (2026-12-27): the head's basis of the late input
                case $SPEC_PARAM in
                    *:*:*:*) SPEC_NB=${SPEC_PARAM##*:}; SPEC_PARAM=${SPEC_PARAM%:*}
                             case $SPEC_NB in buf) SPEC_NB= ;; nest|prev) ;;   # buf: as omitted
                                 *) echo "MUON_SPECTRAL=nesthead:<frac>:<k>:<d>:<basis> needs basis buf, nest or prev, got '$MUON_SPECTRAL'"; exit 1 ;; esac ;;
                esac
                # optional fourth field nesthead:<frac>:<k>:<d> (2026-12-27): d = 1 = the bulk one step late, emulated
                case $SPEC_PARAM in
                    *:*:*) SPEC_ND=${SPEC_PARAM##*:}; SPEC_PARAM=${SPEC_PARAM%:*}
                           case $SPEC_ND in 0) SPEC_ND= ;; 1) ;;   # d = 0: as omitted
                               *) echo "MUON_SPECTRAL=nesthead:<frac>:<k>:<d> needs d = 0 or 1, got '$MUON_SPECTRAL'"; exit 1 ;; esac ;;
                esac
                # optional third field nesthead:<frac>:<k> (2026-12-27): k-step look-ahead in the bulk; k = 0 = omitted
                case $SPEC_PARAM in
                    *:*) SPEC_NK=${SPEC_PARAM#*:}; SPEC_PARAM=${SPEC_PARAM%%:*}
                         awk -v k="$SPEC_NK" 'BEGIN { exit !(k ~ /^[0-9]*[.]?[0-9]+$/) }' \
                             || { echo "MUON_SPECTRAL=nesthead:<frac>:<k> needs a number k >= 0, got '$MUON_SPECTRAL'"; exit 1; }
                         if awk -v k="$SPEC_NK" 'BEGIN { exit !(k + 0 == 0) }'; then SPEC_NK=; fi ;;   # k = 0: as omitted
                esac
                awk -v f="$SPEC_PARAM" 'BEGIN { exit !(f ~ /^[0-9]*[.]?[0-9]+$/ && f + 0 <= 1) }' \
                    || { echo "MUON_SPECTRAL=nesthead:<frac> needs a number 0 <= frac <= 1, got '$MUON_SPECTRAL'"; exit 1; }
                if [ -n "$SPEC_NB" ]; then   # basis nest / prev: only with the bulk late and a head that is neither empty nor all
                    [ "$SPEC_ND" = 1 ] || { echo "MUON_SPECTRAL=nesthead:<frac>:<k>:<d>:$SPEC_NB needs d = 1, got '$MUON_SPECTRAL'"; exit 1; }
                    awk -v f="$SPEC_PARAM" 'BEGIN { exit !(f + 0 > 0 && f + 0 < 1) }' \
                        || { echo "MUON_SPECTRAL=nesthead:<frac>:<k>:1:$SPEC_NB needs 0 < frac < 1, got '$MUON_SPECTRAL'"; exit 1; }
                fi ;;
    bl:*) SPEC_MODE=bl; SPEC_PARAM=${MUON_SPECTRAL#bl:}
          awk -v k="$SPEC_PARAM" 'BEGIN { exit !(k ~ /^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/ && k + 0 > 0) }' \
              || { echo "MUON_SPECTRAL=bl:<k> needs a number k > 0, got '$SPEC_PARAM'"; exit 1; } ;;
    *) echo "MUON_SPECTRAL must be ns, polar, power:<p>, top:<f>, damp:<f>:<a>, band:<lo>:<hi>:<a>, adapt:<gain>:<floor>, nesthead:<frac> or bl:<k>"; exit 1 ;;
esac
if [ "$SPEC_MODE" != ns ]; then
    case $OPTIMIZER in muon|muon-zero1) ;; *) echo "MUON_SPECTRAL needs OPTIMIZER=muon or muon-zero1"; exit 1 ;; esac
    IMPLIED_SETS="$IMPLIED_SETS muon-spectral"
    # mode bl lives in its own set on top of muon-spectral (2026-12-10): no other run gets its code
    [ "$SPEC_MODE" != bl ] || IMPLIED_SETS="$IMPLIED_SETS muon-boundary-layer"
fi
[[ ",$PATCHES," != *,muon-boundary-layer,* ]] \
    || { echo "PATCHES: do not list muon-boundary-layer; MUON_SPECTRAL=bl:<k> adds it (after muon-spectral), nothing else may use it"; exit 1; }
MUON_ADAPT_EVERY=${MUON_ADAPT_EVERY:-1}
[[ $MUON_ADAPT_EVERY =~ ^[1-9][0-9]*$ ]] || { echo "MUON_ADAPT_EVERY must be an integer >= 1"; exit 1; }
if [ "$MUON_ADAPT_EVERY" != 1 ]; then
    [ "$SPEC_MODE" = adapt ] || { echo "MUON_ADAPT_EVERY needs MUON_SPECTRAL=adapt:0:<floor>"; exit 1; }
    awk -v g="$SPEC_PARAM" 'BEGIN { exit !(g + 0 == 0) }' || { echo "MUON_ADAPT_EVERY > 1 needs gain 0 (MUON_SPECTRAL=adapt:0:<floor>)"; exit 1; }
fi
GRADSTAT=${GRADSTAT:-0}; GRADSTAT_TRACE=${GRADSTAT_TRACE:-}
case $GRADSTAT in 0|1|norms|both) ;; *) echo "GRADSTAT must be 0, 1, norms or both"; exit 1 ;; esac
GRADSTAT_FULL=0; GRADSTAT_NORMS=0
case $GRADSTAT in 1) GRADSTAT_FULL=1 ;; norms) GRADSTAT_NORMS=1 ;; both) GRADSTAT_FULL=1; GRADSTAT_NORMS=1 ;; esac
[[ -z $GRADSTAT_TRACE || $GRADSTAT_TRACE =~ ^[1-9][0-9]*:[1-9][0-9]*(,[1-9][0-9]*:[1-9][0-9]*)*$ ]] \
    || { echo "GRADSTAT_TRACE must be first:steps[,first:steps...]"; exit 1; }
if [ "$GRADSTAT" != 0 ]; then
    { [ "$OPTIMIZER" = muon-zero1 ] && (( GLOBAL_DP > 1 )); } || { echo "GRADSTAT=$GRADSTAT needs OPTIMIZER=muon-zero1 and GLOBAL_DP>1"; exit 1; }
    IMPLIED_SETS="$IMPLIED_SETS xdc-gradstat"
fi
if [ -n "$GRADSTAT_TRACE" ] && [ "$GRADSTAT_FULL" != 1 ]; then
    echo "GRADSTAT_TRACE needs GRADSTAT=1 or both"; exit 1
fi
GRADSTAT_LAGS=${GRADSTAT_LAGS:-}
if [ -n "$GRADSTAT_LAGS" ]; then
    [[ $GRADSTAT_LAGS =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || { echo "GRADSTAT_LAGS must be k[,k...] with k >= 1"; exit 1; }
    [ "$GRADSTAT_NORMS" = 1 ] || { echo "GRADSTAT_LAGS needs GRADSTAT=norms or both"; exit 1; }
fi
XDC_CODEC=${XDC_CODEC:-}; XDC_CODEC_DIAG_EVERY=${XDC_CODEC_DIAG_EVERY:-5}; XDC_CODEC_GAIN_EVERY=${XDC_CODEC_GAIN_EVERY:-10}
XDC_CODEC_EF=${XDC_CODEC_EF:-0}
[[ $XDC_CODEC_EF =~ ^[01]$ ]] || { echo "XDC_CODEC_EF must be 0 or 1"; exit 1; }
[ "$XDC_CODEC_EF" = 0 ] || [ -n "$XDC_CODEC" ] || { echo "XDC_CODEC_EF=1 needs XDC_CODEC"; exit 1; }
XDC_CODEC_CLOCK=${XDC_CODEC_CLOCK:-}
XDC_CODEC_BINS_EVERY=${XDC_CODEC_BINS_EVERY:-0}; XDC_CODEC_RC_EVERY=${XDC_CODEC_RC_EVERY:-0}; XDC_CODEC_LEAN=${XDC_CODEC_LEAN:-0}
[[ $XDC_CODEC_BINS_EVERY =~ ^[0-9]+$ && $XDC_CODEC_RC_EVERY =~ ^[0-9]+$ && $XDC_CODEC_LEAN =~ ^[01]$ ]] \
    || { echo "XDC_CODEC_BINS_EVERY and XDC_CODEC_RC_EVERY must be integers >= 0, XDC_CODEC_LEAN 0 or 1"; exit 1; }
if [ "$XDC_CODEC_RC_EVERY" != 0 ]; then
    [[ $XDC_CODEC == B:* ]] || { echo "XDC_CODEC_RC_EVERY needs XDC_CODEC=B:<alpha>"; exit 1; }
fi
if [ "$XDC_CODEC_BINS_EVERY" != 0 ]; then   # brief G2.3: B, S, SB, X (xdc_nb CSV; scheme B also xdc_bins)
    [[ $XDC_CODEC == B:* || $XDC_CODEC = S || $XDC_CODEC = SB || $XDC_CODEC = X ]] \
        || { echo "XDC_CODEC_BINS_EVERY needs XDC_CODEC=B:<alpha>, S, SB or X"; exit 1; }
    [[ $XDC_CODEC == B:* || $XDC_CODEC_LEAN = 0 ]] || { echo "XDC_CODEC_BINS_EVERY with XDC_CODEC_LEAN=1 needs XDC_CODEC=B:<alpha>"; exit 1; }
fi
[ "$XDC_CODEC_LEAN" = 0 ] || [ -n "$XDC_CODEC" ] || { echo "XDC_CODEC_LEAN=1 needs XDC_CODEC"; exit 1; }
XDC_CODEC_BASIS_EVERY=${XDC_CODEC_BASIS_EVERY:-1}; XDC_CODEC_LAGS=${XDC_CODEC_LAGS:-0}   # brief G4 / G0
[[ $XDC_CODEC_BASIS_EVERY =~ ^[1-9][0-9]*$ && $XDC_CODEC_LAGS =~ ^[01]$ ]] \
    || { echo "XDC_CODEC_BASIS_EVERY must be an integer >= 1, XDC_CODEC_LAGS 0 or 1"; exit 1; }
if [ "$XDC_CODEC_BASIS_EVERY" != 1 ]; then
    { [[ $XDC_CODEC == B:* || $XDC_CODEC = SB || $XDC_CODEC == N:* ]] && [ -z "${XDC_CODEC_CLOCK:-}" ] && [ -z "${XDC_CODEC_LINK:-}" ]; } \
        || { echo "XDC_CODEC_BASIS_EVERY needs XDC_CODEC=B:<alpha>, SB or N:<group>:<lambda>, without XDC_CODEC_CLOCK / XDC_CODEC_LINK"; exit 1; }
fi
if [ "$XDC_CODEC_LAGS" = 1 ]; then
    [ -n "$XDC_CODEC" ] && [ "$XDC_CODEC_LEAN" = 0 ] || { echo "XDC_CODEC_LAGS=1 needs XDC_CODEC and no XDC_CODEC_LEAN"; exit 1; }
fi
if [ -n "$XDC_CODEC_CLOCK" ]; then
    [[ $XDC_CODEC_CLOCK =~ ^[1-9][0-9]*:(1|2|5|10|25|50):(burst|hold)$ ]] \
        || { echo "XDC_CODEC_CLOCK must be <k>:<h>:<mode> (k >= 1, h 1, 2, 5, 10, 25 or 50, mode burst or hold), got '$XDC_CODEC_CLOCK'"; exit 1; }
    { [[ $XDC_CODEC == B:* || $XDC_CODEC = SB ]] && [ "$XDC_CODEC_EF" = 1 ]; } \
        || { echo "XDC_CODEC_CLOCK needs XDC_CODEC=B:<alpha> or SB and XDC_CODEC_EF=1"; exit 1; }
    [[ $XDC_CODEC != SB || $XDC_CODEC_LEAN = 0 ]] || { echo "XDC_CODEC=SB with XDC_CODEC_CLOCK takes no XDC_CODEC_LEAN (brief G2.5)"; exit 1; }
fi
XDC_CODEC_LINK=${XDC_CODEC_LINK:-}
if [ -n "$XDC_CODEC_LINK" ]; then
    [[ $XDC_CODEC_LINK =~ ^(1|2|5|10|25|50):(acc|drop):(per:[1-9][0-9]*|(rand|pkt):0*\.?[0-9]+(\+h)?|out:[1-9][0-9]*:[0-9]+(\+h)?|lag:[1-9][0-9]*|lag:[1-9][0-9]*\+pkt:0*\.?[0-9]+(\+h)?|per:[1-9][0-9]*\+lag:[1-9][0-9]*|(all|head)lag:[1-9][0-9]*|headlag:[1-9][0-9]*\+lag:[1-9][0-9]*|own:([1-9][0-9]*|inf)|own2:[1-9][0-9]*|ownhead2?:[1-9][0-9]*(\+tail:(2|5|10|25|50):[1-9][0-9]*)?)$ ]] \
        || { echo "XDC_CODEC_LINK must be <h>:<acc|drop>:<per:k|rand:p|out:P:L|pkt:p|lag:d|lag:d+pkt:p|per:k+lag:d|alllag:d|headlag:d|headlag:dh+lag:db|own:d|own:inf|own2:d|ownhead:d|ownhead2:d|ownhead[2]:d+tail:t:d2>[+h] (h 1, 2, 5, 10, 25 or 50; +h after rand / out / pkt only), got '$XDC_CODEC_LINK'"; exit 1; }
    IFS=: read -r XDC_LH XDC_LM XDC_LP XDC_LA XDC_LB <<< "${XDC_CODEC_LINK%+h}"
    XDC_LPAT=${XDC_CODEC_LINK#*:*:}; XDC_LPAT=${XDC_LPAT%+h}   # the pattern, e.g. out:50:5, lag:1+pkt:0.1
    if [[ $XDC_LPAT == *+tail:* ]]; then   # brief L10: ownhead[2]:d1+tail:t:d2 needs t > h and d2 > d1
        XDC_LT=${XDC_LPAT#*+tail:}; XDC_LD1=${XDC_LPAT%%+tail:*}; XDC_LD1=${XDC_LD1#*:}
        (( ${XDC_LT%%:*} > XDC_LH && ${XDC_LT#*:} > XDC_LD1 )) \
            || { echo "XDC_CODEC_LINK +tail:t:d2 needs t > h and d2 > d1, got '$XDC_CODEC_LINK'"; exit 1; }
    fi
    if [ "$XDC_LP" = out ]; then
        (( XDC_LB < XDC_LA )) || { echo "XDC_CODEC_LINK out:P:L needs L < P, got '$XDC_CODEC_LINK'"; exit 1; }
    elif [ "$XDC_LP" = rand ] || [ "$XDC_LP" = pkt ] || [[ $XDC_LPAT == *+pkt:* ]]; then
        XDC_LPP=${XDC_LPAT##*:}
        awk -v p="$XDC_LPP" 'BEGIN { exit !(p + 0 >= 0 && p + 0 < 1) }' || { echo "XDC_CODEC_LINK: p needs 0 <= p < 1, got '$XDC_CODEC_LINK'"; exit 1; }
    fi
    { [[ $XDC_CODEC == B:* || $XDC_CODEC = X ]] && [ "$XDC_CODEC_EF" = 1 ] && [ -z "$XDC_CODEC_CLOCK" ] && [ "$XDC_CODEC_RC_EVERY" = 0 ]; } \
        || { echo "XDC_CODEC_LINK needs XDC_CODEC=B:<alpha> or X and XDC_CODEC_EF=1, and takes no XDC_CODEC_CLOCK or XDC_CODEC_RC_EVERY"; exit 1; }
    [ "$XDC_CODEC" != X ] || { [[ $XDC_CODEC_LINK =~ ^[0-9]+:acc:(per:1|lag:[1-9][0-9]*|headlag:[1-9][0-9]*|alllag:[1-9][0-9]*|headlag:[1-9][0-9]*\+lag:[1-9][0-9]*)$ ]] && [ "$XDC_CODEC_LEAN" = 0 ]; } \
        || { echo "XDC_CODEC=X takes XDC_CODEC_LINK <h>:acc:per:1, lag:<d>, headlag:<d>, alllag:<d> or headlag:<dh>+lag:<db> only, without XDC_CODEC_LEAN (brief G1.1), got '$XDC_CODEC_LINK'"; exit 1; }
    [ "$XDC_CODEC_LEAN" = 0 ] || [[ $XDC_CODEC_LINK =~ ^[0-9]+:acc:lag:[1-9][0-9]*$ ]] \
        || { echo "XDC_CODEC_LEAN=1 takes only XDC_CODEC_LINK=<h>:acc:lag:<d> (2026-12-27), got '$XDC_CODEC_LINK'"; exit 1; }
fi
XDC_CODEC_WIRE=${XDC_CODEC_WIRE:-0}; XDC_CODEC_WIRE_SCHEDULE=${XDC_CODEC_WIRE_SCHEDULE:-}   # brief T
[[ $XDC_CODEC_WIRE =~ ^[012]$ ]] || { echo "XDC_CODEC_WIRE must be 0, 1 or 2, got '$XDC_CODEC_WIRE'"; exit 1; }
if [ "$XDC_CODEC_WIRE" != 0 ]; then
    { [[ $XDC_CODEC == B:* ]] && [ -z "$XDC_CODEC_CLOCK" ] && [ "$XDC_CODEC_LEAN" = 0 ] && [ "$XDC_CODEC_RC_EVERY" = 0 ] \
      && [ "$XDC_CODEC_BASIS_EVERY" = 1 ]; } \
        || { echo "XDC_CODEC_WIRE needs XDC_CODEC=B:<alpha> without XDC_CODEC_CLOCK, LEAN, RC_EVERY or BASIS_EVERY"; exit 1; }
    [ -z "$XDC_CODEC_LINK" ] || { [[ $XDC_CODEC_LINK =~ ^[0-9]+:acc:lag:1$ ]] && [ "$XDC_CODEC_EF" = 1 ]; } \
        || { echo "XDC_CODEC_WIRE takes no XDC_CODEC_LINK or <h>:acc:lag:1 with XDC_CODEC_EF=1, got '$XDC_CODEC_LINK'"; exit 1; }
    { [ -z "${XDC_CODEC_LINK_DARK:-}" ] && [ -z "${XDC_CODEC_LINK_GAP:-}" ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] \
      && [ -z "${XDC_CODEC_LINK_EXTRAP:-}" ] && [ -z "${XDC_CODEC_LINK_MEXTRAP:-}" ] && [ -z "${XDC_CODEC_LINK_HEXTRAP:-}" ] \
      && [ -z "${XDC_CODEC_SNAP:-}" ] && [ "${XDC_CODEC_LINK_AVG:-0}" = 0 ]; } \
        || { echo "XDC_CODEC_WIRE takes no XDC_CODEC_LINK_DARK, GAP, CATCHUP, EXTRAP, MEXTRAP, HEXTRAP, AVG or XDC_CODEC_SNAP"; exit 1; }
    if [ -n "$XDC_CODEC_WIRE_SCHEDULE" ]; then
        [[ $XDC_CODEC_WIRE_SCHEDULE == /* ]] && [ -f "$XDC_CODEC_WIRE_SCHEDULE" ] \
            || { echo "XDC_CODEC_WIRE_SCHEDULE must be the absolute path of an existing file, got '$XDC_CODEC_WIRE_SCHEDULE'"; exit 1; }
    fi
else
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || { echo "XDC_CODEC_WIRE_SCHEDULE needs XDC_CODEC_WIRE"; exit 1; }
fi
XDC_CODEC_WIRE_OPTS=${XDC_CODEC_WIRE_OPTS:-}; XDC_ADAM_WIRE=${XDC_ADAM_WIRE:-0}   # brief T2
XDC_WO_TAG=
if [ -n "$XDC_CODEC_WIRE_OPTS" ]; then
    [ "$XDC_CODEC_WIRE" != 0 ] || { echo "XDC_CODEC_WIRE_OPTS needs XDC_CODEC_WIRE"; exit 1; }
    [[ $XDC_CODEC_WIRE_OPTS =~ ^(demand|group|once|esc)(,(demand|group|once|esc))*$ ]] \
        || { echo "XDC_CODEC_WIRE_OPTS must be a comma list of demand, group, once, esc, got '$XDC_CODEC_WIRE_OPTS'"; exit 1; }
    for o in demand group once esc; do
        n=$(tr ',' '\n' <<< "$XDC_CODEC_WIRE_OPTS" | grep -cx "$o" || true)
        [ "$n" -le 1 ] || { echo "XDC_CODEC_WIRE_OPTS names $o twice"; exit 1; }
        [ "$n" = 0 ] || XDC_WO_TAG+=${o:0:1}
    done
fi
[[ $XDC_ADAM_WIRE =~ ^[012]$ ]] || { echo "XDC_ADAM_WIRE must be 0, 1 or 2, got '$XDC_ADAM_WIRE'"; exit 1; }
if [ "$XDC_ADAM_WIRE" != 0 ]; then
    { [ "$XDC_CODEC_WIRE" != 0 ] && [ "${XDC_ADAM:-}" = S ] && { [ -z "${XDC_ADAM_LINK:-}" ] || [ "${XDC_ADAM_LINK:-}" = lag:1 ]; }; } \
        || { echo "XDC_ADAM_WIRE needs XDC_CODEC_WIRE, XDC_ADAM=S and XDC_ADAM_LINK=lag:1 or none"; exit 1; }
fi
XDC_CODEC_LINK_DARK=${XDC_CODEC_LINK_DARK:-}
if [ -n "$XDC_CODEC_LINK_DARK" ]; then
    [[ $XDC_CODEC_LINK_DARK =~ ^(step|hold)$ ]] || { echo "XDC_CODEC_LINK_DARK must be step or hold, got '$XDC_CODEC_LINK_DARK'"; exit 1; }
    [ -n "$XDC_CODEC_LINK" ] || { echo "XDC_CODEC_LINK_DARK needs XDC_CODEC_LINK"; exit 1; }
    [ "$XDC_CODEC_LINK_DARK" = step ] || [[ $XDC_CODEC_LINK =~ :(rand|out):.*\+h$ ]] \
        || { echo "XDC_CODEC_LINK_DARK=hold needs a link with lost steps (rand or out with +h), got '$XDC_CODEC_LINK'"; exit 1; }
fi
XDC_CODEC_LINK_GAP=${XDC_CODEC_LINK_GAP:-}
if [ -n "$XDC_CODEC_LINK_GAP" ]; then
    [[ $XDC_CODEC_LINK_GAP =~ ^(full|head)$ ]] || { echo "XDC_CODEC_LINK_GAP must be full or head, got '$XDC_CODEC_LINK_GAP'"; exit 1; }
    [ -n "$XDC_CODEC_LINK" ] || { echo "XDC_CODEC_LINK_GAP needs XDC_CODEC_LINK"; exit 1; }
    if [ "$XDC_CODEC_LINK_GAP" = head ]; then
        { [[ $XDC_CODEC_LINK != *+h ]] && [[ ! $XDC_CODEC_LINK =~ :(per:1|pkt:[^:]*|headlag:[0-9]+|headlag:[0-9]+\+lag:[0-9]+|own:[0-9a-z]+|own2:[0-9]+|ownhead2?:[0-9]+(\+tail:[0-9]+:[0-9]+)?)$ ]]; } \
            || { echo "XDC_CODEC_LINK_GAP=head needs a link with steps without bulk (per:k with k >= 2, rand or out without +h, lag:d), got '$XDC_CODEC_LINK'"; exit 1; }
    fi
fi
XDC_CODEC_LINK_CATCHUP=${XDC_CODEC_LINK_CATCHUP:-}
if [ -n "$XDC_CODEC_LINK_CATCHUP" ]; then
    [ -n "$XDC_CODEC_LINK" ] || { echo "XDC_CODEC_LINK_CATCHUP needs XDC_CODEC_LINK"; exit 1; }
    [[ $XDC_CODEC_LINK != *:own:* && $XDC_CODEC_LINK != *:own2:* && ! $XDC_CODEC_LINK =~ :ownhead2?: ]] || { echo "XDC_CODEC_LINK_CATCHUP does not apply to own:<d>, own2:<d>, ownhead:<d> or ownhead2:<d> (full Muon step every step)"; exit 1; }
    [[ ! $XDC_CODEC_LINK =~ :headlag:[0-9]+\+lag:[0-9]+$ ]] || { echo "XDC_CODEC_LINK_CATCHUP does not go with headlag:<dh>+lag:<db>"; exit 1; }
    [[ $XDC_CODEC_LINK_CATCHUP =~ ^(auto|auto:[0-9]*\.?[0-9]+|[0-9]*\.?[0-9]+)$ ]] \
        || { echo "XDC_CODEC_LINK_CATCHUP must be a number > 0, auto or auto:<max>, got '$XDC_CODEC_LINK_CATCHUP'"; exit 1; }
    if [[ $XDC_CODEC_LINK_CATCHUP == auto:* ]]; then
        awk -v c="${XDC_CODEC_LINK_CATCHUP#auto:}" 'BEGIN { exit !(c + 0 >= 1) }' \
            || { echo "XDC_CODEC_LINK_CATCHUP: the cap of auto must be >= 1, got '$XDC_CODEC_LINK_CATCHUP'"; exit 1; }
    elif [ "$XDC_CODEC_LINK_CATCHUP" != auto ]; then
        awk -v c="$XDC_CODEC_LINK_CATCHUP" 'BEGIN { exit !(c + 0 > 0) }' \
            || { echo "XDC_CODEC_LINK_CATCHUP: the factor must be > 0, got '$XDC_CODEC_LINK_CATCHUP'"; exit 1; }
    fi
fi
XDC_CODEC_LINK_AVG=${XDC_CODEC_LINK_AVG:-0}
[[ $XDC_CODEC_LINK_AVG =~ ^[0-9]+$ ]] || { echo "XDC_CODEC_LINK_AVG must be an integer >= 0, got '$XDC_CODEC_LINK_AVG'"; exit 1; }
XDC_CODEC_LINK_AVG=$((10#$XDC_CODEC_LINK_AVG))
(( XDC_CODEC_LINK_AVG == 0 )) || [[ $XDC_CODEC_LINK == *:own2:* || $XDC_CODEC_LINK == *:ownhead2:* ]] \
    || { echo "XDC_CODEC_LINK_AVG needs XDC_CODEC_LINK own2:<d> or ownhead2:<d> (two weight sets), got '$XDC_CODEC_LINK'"; exit 1; }
XDC_CODEC_LINK_EXTRAP=${XDC_CODEC_LINK_EXTRAP:-}   # brief L12
XDC_CODEC_LINK_EXTRAP_GAP=1   # brief L14: <kappa>:2 = the raw difference over two steps
if [ -n "$XDC_CODEC_LINK_EXTRAP" ]; then
    [[ $XDC_CODEC_LINK_EXTRAP =~ ^[0-9]*\.?[0-9]+(:2)?$ ]] || { echo "XDC_CODEC_LINK_EXTRAP must be a number >= 0, optionally with :2, got '$XDC_CODEC_LINK_EXTRAP'"; exit 1; }
    if [[ $XDC_CODEC_LINK_EXTRAP == *:2 ]]; then XDC_CODEC_LINK_EXTRAP_GAP=2; XDC_CODEC_LINK_EXTRAP=${XDC_CODEC_LINK_EXTRAP%:2}; fi
    if awk -v k="$XDC_CODEC_LINK_EXTRAP" 'BEGIN { exit !(k + 0 == 0) }'; then
        XDC_CODEC_LINK_EXTRAP=; XDC_CODEC_LINK_EXTRAP_GAP=1   # 0 = off (no tag, no argument)
    else
        [[ ${XDC_CODEC_LINK:-} =~ :lag:[1-9][0-9]*$ || ${XDC_CODEC_LINK:-} =~ :ownhead2?:[1-9][0-9]*\+tail:[0-9]+:[0-9]+$ \
           || ${XDC_CODEC_LINK:-} =~ :headlag:[1-9][0-9]*\+lag:[1-9][0-9]*$ ]] \
            || { echo "XDC_CODEC_LINK_EXTRAP needs XDC_CODEC_LINK lag:<d>, headlag:<dh>+lag:<db> or ownhead[2]:<d1>+tail:<t>:<d2>, got '${XDC_CODEC_LINK:-}'"; exit 1; }
        [ "${XDC_CODEC_LINK_GAP:-}" != head ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] \
            || { echo "XDC_CODEC_LINK_EXTRAP does not go with XDC_CODEC_LINK_GAP=head or XDC_CODEC_LINK_CATCHUP"; exit 1; }
    fi
fi
XDC_CODEC_LINK_MEXTRAP=${XDC_CODEC_LINK_MEXTRAP:-}   # brief L14
if [ -n "$XDC_CODEC_LINK_MEXTRAP" ]; then
    [[ $XDC_CODEC_LINK_MEXTRAP =~ ^[0-9]*\.?[0-9]+$ ]] || { echo "XDC_CODEC_LINK_MEXTRAP must be a number >= 0, got '$XDC_CODEC_LINK_MEXTRAP'"; exit 1; }
    if awk -v k="$XDC_CODEC_LINK_MEXTRAP" 'BEGIN { exit !(k + 0 == 0) }'; then
        XDC_CODEC_LINK_MEXTRAP=   # 0 = off (no tag, no argument)
    else
        [[ ${XDC_CODEC_LINK:-} =~ :lag:[1-9][0-9]*$ || ${XDC_CODEC_LINK:-} =~ :ownhead2?:[1-9][0-9]*\+tail:[0-9]+:[0-9]+$ \
           || ${XDC_CODEC_LINK:-} =~ :headlag:[1-9][0-9]*\+lag:[1-9][0-9]*$ ]] \
            || { echo "XDC_CODEC_LINK_MEXTRAP needs XDC_CODEC_LINK lag:<d>, headlag:<dh>+lag:<db> or ownhead[2]:<d1>+tail:<t>:<d2>, got '${XDC_CODEC_LINK:-}'"; exit 1; }
        [ -z "$XDC_CODEC_LINK_EXTRAP" ] || { echo "XDC_CODEC_LINK_MEXTRAP and XDC_CODEC_LINK_EXTRAP do not go together"; exit 1; }
        [ "${XDC_CODEC_LINK_GAP:-}" != head ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] \
            || { echo "XDC_CODEC_LINK_MEXTRAP does not go with XDC_CODEC_LINK_GAP=head or XDC_CODEC_LINK_CATCHUP"; exit 1; }
    fi
fi
XDC_CODEC_LINK_HEXTRAP=${XDC_CODEC_LINK_HEXTRAP:-}   # brief L13
if [ -n "$XDC_CODEC_LINK_HEXTRAP" ]; then
    [[ $XDC_CODEC_LINK_HEXTRAP =~ ^[0-9]*\.?[0-9]+$ ]] || { echo "XDC_CODEC_LINK_HEXTRAP must be a number >= 0, got '$XDC_CODEC_LINK_HEXTRAP'"; exit 1; }
    if awk -v k="$XDC_CODEC_LINK_HEXTRAP" 'BEGIN { exit !(k + 0 == 0) }'; then
        XDC_CODEC_LINK_HEXTRAP=   # 0 = off (no tag, no argument)
    else
        [[ ${XDC_CODEC_LINK:-} =~ :headlag:[1-9][0-9]*(\+lag:[1-9][0-9]*)?$ ]] \
            || { echo "XDC_CODEC_LINK_HEXTRAP needs XDC_CODEC_LINK headlag:<d> or headlag:<dh>+lag:<db>, got '${XDC_CODEC_LINK:-}'"; exit 1; }
        [ "${XDC_CODEC_LINK_GAP:-}" != head ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] \
            || { echo "XDC_CODEC_LINK_HEXTRAP does not go with XDC_CODEC_LINK_GAP=head or XDC_CODEC_LINK_CATCHUP"; exit 1; }
    fi
fi
XDC_CODEC_SNAP=${XDC_CODEC_SNAP:-}   # brief S5: head from a snapshot of the first k = phi K microbatches
if [ -n "$XDC_CODEC_SNAP" ]; then
    { [[ $XDC_CODEC_SNAP =~ ^[0-9]*\.?[0-9]+:[0-9]*\.?[0-9]+$ ]] \
      && awk -v s="$XDC_CODEC_SNAP" 'BEGIN { split(s, a, ":"); exit !(a[1] + 0 > 0 && a[1] + 0 <= 1 && a[2] + 0 > 0) }'; } \
        || { echo "XDC_CODEC_SNAP must be <phi>:<r> with 0 < phi <= 1 and r > 0, got '$XDC_CODEC_SNAP'"; exit 1; }
    [[ ${XDC_CODEC_LINK:-} =~ ^[0-9]+:(acc|drop):(per:1|lag:[1-9][0-9]*)$ ]] \
        || { echo "XDC_CODEC_SNAP needs XDC_CODEC_LINK <h>:<mode>:per:1 or <h>:<mode>:lag:<d>, got '${XDC_CODEC_LINK:-}'"; exit 1; }
    [ "${XDC_CODEC_LINK_GAP:-}" != head ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] && [ -z "$XDC_CODEC_LINK_EXTRAP" ] \
      && [ -z "$XDC_CODEC_LINK_MEXTRAP" ] && [ -z "$XDC_CODEC_LINK_HEXTRAP" ] \
        || { echo "XDC_CODEC_SNAP does not go with XDC_CODEC_LINK_GAP=head, XDC_CODEC_LINK_CATCHUP or an extrapolation"; exit 1; }
fi
if [ "$XDC_CODEC" = X ] && [ -n "$XDC_CODEC_LINK" ]; then   # brief G1.1: the pass-through is wired for the plain patterns only
    [ "${XDC_CODEC_LINK_GAP:-full}" = full ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] && [ -z "$XDC_CODEC_LINK_EXTRAP" ] \
      && [ -z "$XDC_CODEC_LINK_MEXTRAP" ] && [ -z "$XDC_CODEC_LINK_HEXTRAP" ] && [ -z "$XDC_CODEC_SNAP" ] \
      && [ "${XDC_CODEC_LINK_DARK:-step}" = step ] && (( XDC_CODEC_LINK_AVG == 0 )) \
        || { echo "XDC_CODEC=X with XDC_CODEC_LINK takes no XDC_CODEC_LINK_GAP=head, CATCHUP, an extrapolation, SNAP, DARK=hold or AVG"; exit 1; }
fi
if [ "$XDC_CODEC_LEAN" = 1 ] && [ -n "$XDC_CODEC_LINK" ]; then   # 2026-12-27: lean wired and tested for plain lag:<d> only
    [ "${XDC_CODEC_LINK_GAP:-full}" = full ] && [ -z "${XDC_CODEC_LINK_CATCHUP:-}" ] && [ -z "$XDC_CODEC_LINK_EXTRAP" ] \
      && [ -z "$XDC_CODEC_LINK_MEXTRAP" ] && [ -z "$XDC_CODEC_LINK_HEXTRAP" ] && [ -z "$XDC_CODEC_SNAP" ] \
      && [ "${XDC_CODEC_LINK_DARK:-step}" = step ] && (( XDC_CODEC_LINK_AVG == 0 )) && [ -z "${XDC_ADAM:-}" ] \
      && [ -z "${XDC_ADAM_LINK:-}" ] \
        || { echo "XDC_CODEC_LEAN=1 with XDC_CODEC_LINK takes no XDC_CODEC_LINK_GAP=head, CATCHUP, EXTRAP, MEXTRAP, HEXTRAP, DARK=hold, AVG, XDC_CODEC_SNAP or XDC_ADAM"; exit 1; }
fi
if [ -n "$XDC_CODEC" ]; then
    [[ $XDC_CODEC =~ ^[BE]:[0-9]*\.?[0-9]+$ || $XDC_CODEC =~ ^N:[TUMLW]:[0-9]*\.?[0-9]+$ || $XDC_CODEC = S || $XDC_CODEC = SB || $XDC_CODEC = X || $XDC_CODEC =~ ^[KR]:[0-9]*\.?[0-9]+$ ]] \
        || { echo "XDC_CODEC must be B:<alpha>, E:<alpha>, N:<group>:<lambda> (group T, U, M, L or W), S, SB, X, K:<frac> or R:<frac>, got '$XDC_CODEC'"; exit 1; }
    if [[ $XDC_CODEC == [KR]:* ]]; then
        awk -v f="${XDC_CODEC#?:}" 'BEGIN { exit !(f + 0 > 0 && f + 0 <= 1) }' || { echo "XDC_CODEC=$XDC_CODEC: the fraction must be in (0, 1]"; exit 1; }
    fi
    [[ $XDC_CODEC != N:* || $XDC_CODEC_EF = 0 ]] || { echo "XDC_CODEC=N:<group>:<lambda> (band noise) takes no XDC_CODEC_EF"; exit 1; }
    { [ "$OPTIMIZER" = muon-zero1 ] && (( GLOBAL_DP == 2 )); } || { echo "XDC_CODEC needs OPTIMIZER=muon-zero1 and GLOBAL_DP=2"; exit 1; }
    [ "$GRADSTAT" = 0 ] || { echo "XDC_CODEC and GRADSTAT patch the same lines (patch sets xdc-codec, xdc-gradstat): use one"; exit 1; }
    [[ $XDC_CODEC_DIAG_EVERY =~ ^[1-9][0-9]*$ && $XDC_CODEC_GAIN_EVERY =~ ^[1-9][0-9]*$ ]] \
        || { echo "XDC_CODEC_DIAG_EVERY and XDC_CODEC_GAIN_EVERY must be integers >= 1"; exit 1; }
    IMPLIED_SETS="$IMPLIED_SETS xdc-codec"
fi
XDC_ADAM=${XDC_ADAM:-}; XDC_ADAM_EF=${XDC_ADAM_EF:-0}; XDC_ADAM_BENCH=${XDC_ADAM_BENCH:-0}; XDC_ADAM_DIAG_EVERY=${XDC_ADAM_DIAG_EVERY:-5}
[[ $XDC_ADAM_EF =~ ^[01]$ && $XDC_ADAM_BENCH =~ ^[01]$ ]] || { echo "XDC_ADAM_EF and XDC_ADAM_BENCH must be 0 or 1"; exit 1; }
[ "$XDC_ADAM_EF" = 0 ] || [ -n "$XDC_ADAM" ] || { echo "XDC_ADAM_EF=1 needs XDC_ADAM"; exit 1; }
XDC_ADAM_LINK=${XDC_ADAM_LINK:-}   # brief L11
if [ -n "$XDC_ADAM_LINK" ]; then
    [[ $XDC_ADAM_LINK =~ ^(lag:[1-9][0-9]*|own:([1-9][0-9]*|inf))$ ]] || { echo "XDC_ADAM_LINK must be lag:<d>, own:<d> or own:inf (d >= 1), got '$XDC_ADAM_LINK'"; exit 1; }
    [ -n "$XDC_ADAM" ] || { echo "XDC_ADAM_LINK needs XDC_ADAM (X for the exact exchange)"; exit 1; }
fi
if [ -n "$XDC_ADAM" ] || [ "$XDC_ADAM_BENCH" = 1 ]; then
    [ -z "$XDC_ADAM" ] || [ "$XDC_ADAM_BENCH" = 0 ] || { echo "XDC_ADAM_BENCH=1 codes nothing: use it without XDC_ADAM"; exit 1; }
    if [ -n "$XDC_ADAM" ]; then
        [[ $XDC_ADAM =~ ^Q:[2-8](:(max|g128|g128h|sig))?$ || $XDC_ADAM =~ ^QS:[1-8]$ || $XDC_ADAM =~ ^(E|V|K|KR):[0-9]*\.?[0-9]+$ || $XDC_ADAM =~ ^(S|X)$ ]] \
            || { echo "XDC_ADAM must be Q:<b>[:max|g128|g128h|sig], QS:<b>, E:<alpha>, S, K:<frac>, KR:<frac>, V:<alpha> or X, got '$XDC_ADAM'"; exit 1; }
        if [[ $XDC_ADAM =~ ^(K|KR): ]]; then
            awk -v f="${XDC_ADAM#*:}" 'BEGIN { exit !(f + 0 > 0 && f + 0 <= 1) }' || { echo "XDC_ADAM=$XDC_ADAM: the fraction must be in (0, 1]"; exit 1; }
        elif [[ $XDC_ADAM =~ ^[EV]: ]]; then
            awk -v f="${XDC_ADAM#*:}" 'BEGIN { exit !(f + 0 > 0) }' || { echo "XDC_ADAM=$XDC_ADAM: alpha must be > 0"; exit 1; }
        fi
    fi
    { [ "$OPTIMIZER" = muon-zero1 ] && (( GLOBAL_DP == 2 )); } || { echo "XDC_ADAM / XDC_ADAM_BENCH need OPTIMIZER=muon-zero1 and GLOBAL_DP=2"; exit 1; }
    [ "$GRADSTAT" = 0 ] || { echo "XDC_ADAM and GRADSTAT patch the same lines (patch sets xdc-codec, xdc-gradstat): use one"; exit 1; }
    [[ $XDC_ADAM_DIAG_EVERY =~ ^[1-9][0-9]*$ ]] || { echo "XDC_ADAM_DIAG_EVERY must be an integer >= 1"; exit 1; }
    [[ " $IMPLIED_SETS " == *" xdc-codec "* ]] || IMPLIED_SETS="$IMPLIED_SETS xdc-codec"
fi
DION_SCALE=${DION_SCALE:-1}
for set in $IMPLIED_SETS; do
    [[ ",$PATCHES," == *,$set,* ]] || PATCHES=${PATCHES:+$PATCHES,}$set
done
DION_RANK_FRACTION=${DION_RANK_FRACTION:-0.25}
DION_COMM_DTYPE=${DION_COMM_DTYPE:-bf16}
DION_SYNC_CHECK=${DION_SYNC_CHECK:-0}
DION_DRAIN=${DION_DRAIN:-}; DION_RANDOM=${DION_RANDOM:-0}; DION_DIAG=${DION_DIAG:-0}
DION_TRACE=${DION_TRACE:-}
SAVE_STEPS=${SAVE_STEPS:-}; LOOKAHEAD=${LOOKAHEAD:-}; LOOKAHEAD_EVAL_SEQS=${LOOKAHEAD_EVAL_SEQS:-128}
if [ -n "$LOOKAHEAD" ] && (( GLOBAL_DP != 1 )); then echo "LOOKAHEAD needs GLOBAL_DP=1"; exit 1; fi
PERBIN=${PERBIN:-}
if [ -n "$PERBIN" ]; then
    [[ $PERBIN =~ ^[1-9][0-9]*:[1-9][0-9]*$ ]] || { echo "PERBIN must be first:count"; exit 1; }
    [ "$GRADSTAT_FULL" = 1 ] || { echo "PERBIN needs GRADSTAT=1 or both (the gradient copies of xdc-gradstat)"; exit 1; }
    [ -z "$LOOKAHEAD" ] || { echo "PERBIN and LOOKAHEAD both tap the data iterator: use one"; exit 1; }
fi
SPLITPROBE=${SPLITPROBE:-}
if [ -n "$SPLITPROBE" ]; then
    [[ $SPLITPROBE =~ ^[1-9][0-9]*:[1-9][0-9]*$ ]] || { echo "SPLITPROBE must be first:count"; exit 1; }
    [ "$GRADSTAT_FULL" = 1 ] || { echo "SPLITPROBE needs GRADSTAT=1 or both (the gradient copies of xdc-gradstat)"; exit 1; }
    { [ -z "$LOOKAHEAD" ] && [ -z "$PERBIN" ]; } || { echo "SPLITPROBE, PERBIN and LOOKAHEAD all tap the data iterator: use one"; exit 1; }
    [[ ${SPLITPROBE_HEAD_BINS:-4} =~ ^[0-7]$ ]] || { echo "SPLITPROBE_HEAD_BINS must be 0..7"; exit 1; }
    for v in SPLITPROBE_KS SPLITPROBE_RATIOS SPLITPROBE_FS; do
        [[ ${!v:-1} =~ ^[0-9.]+(,[0-9.]+)*$ ]] || { echo "$v must be a comma-separated list of numbers"; exit 1; }
    done
fi
ADAMSTAT=${ADAMSTAT:-0}; ADAMSTAT_SVD=${ADAMSTAT_SVD:-1}
case $ADAMSTAT in 0|1) ;; *) echo "ADAMSTAT must be 0 or 1"; exit 1 ;; esac
case $ADAMSTAT_SVD in 0|1) ;; *) echo "ADAMSTAT_SVD must be 0 or 1"; exit 1 ;; esac
if [ "$ADAMSTAT" = 1 ]; then
    [ "$OPTIMIZER" = adam ] || { echo "ADAMSTAT=1 needs OPTIMIZER=adam"; exit 1; }
    (( GLOBAL_DP == 1 )) || { echo "ADAMSTAT=1 needs GLOBAL_DP=1"; exit 1; }
    { [ -z "$LOOKAHEAD" ] && [ -z "$PERBIN" ] && [ -z "$SPLITPROBE" ]; } || { echo "ADAMSTAT=1 cannot be combined with LOOKAHEAD, PERBIN or SPLITPROBE"; exit 1; }
fi
ADAMSTAT_TRACE=${ADAMSTAT_TRACE:-}
[[ -z $ADAMSTAT_TRACE || $ADAMSTAT_TRACE =~ ^[1-9][0-9]*:[1-9][0-9]*(,[1-9][0-9]*:[1-9][0-9]*)*$ ]] \
    || { echo "ADAMSTAT_TRACE must be first:steps[,first:steps...]"; exit 1; }
[ -z "$ADAMSTAT_TRACE" ] || [ "$ADAMSTAT" = 1 ] || { echo "ADAMSTAT_TRACE needs ADAMSTAT=1"; exit 1; }
DION_QUANT=${DION_QUANT:-0}; DION_QUANT_P=${DION_QUANT_P:-$DION_QUANT}; DION_QUANT_R=${DION_QUANT_R:-$DION_QUANT}
DION_QUANT_DITHER=${DION_QUANT_DITHER:-1}
for x in "$DION_QUANT_P" "$DION_QUANT_R"; do
    awk -v x="$x" 'BEGIN { exit !(x ~ /^[0-9.]+$/ && x + 0 >= 0 && x + 0 <= 16) }' || { echo "DION_QUANT* must be a number in [0, 16]"; exit 1; }
done
case $DION_QUANT_DITHER in 0|1) ;; *) echo "DION_QUANT_DITHER must be 0 or 1"; exit 1 ;; esac
DION_CONSENSUS=${DION_CONSENSUS:-0}
awk -v x="$DION_CONSENSUS" 'BEGIN { exit !(x ~ /^[0-9.]+$/ && x + 0 >= 0 && x + 0 <= 1) }' || { echo "DION_CONSENSUS must be in [0, 1]"; exit 1; }
DION_PREDICT=${DION_PREDICT:-0}
case $DION_PREDICT in 0|1) ;; *) echo "DION_PREDICT must be 0 or 1"; exit 1 ;; esac
DION_QUANT_ON=0
if awk -v p="$DION_QUANT_P" -v r="$DION_QUANT_R" 'BEGIN { exit !(p + 0 > 0 || r + 0 > 0) }'; then DION_QUANT_ON=1; fi
case $DION_COMM_DTYPE in bf16|fp32) ;; *) echo "DION_COMM_DTYPE must be bf16 or fp32"; exit 1 ;; esac
if [ -n "$DION_DRAIN" ] && ! awk -v x="$DION_DRAIN" 'BEGIN { exit !(x + 0 > 0 && x + 0 <= 1) }'; then
    echo "DION_DRAIN must be in (0, 1]"; exit 1
fi
awk -v x="$DION_RANDOM" 'BEGIN { exit !(x + 0 >= 0 && x + 0 < 1) }' || { echo "DION_RANDOM must be in [0, 1)"; exit 1; }
[[ $DION_DIAG =~ ^[0-9]+$ ]] || { echo "DION_DIAG must be a number of steps"; exit 1; }
[[ -z $DION_TRACE || $DION_TRACE =~ ^[1-9][0-9]*:[1-9][0-9]*(,[1-9][0-9]*:[1-9][0-9]*)*$ ]] \
    || { echo "DION_TRACE must be first:steps[,first:steps...]"; exit 1; }
if [ "$OPTIMIZER" != dion-zero1 ] && { [ -n "$DION_DRAIN" ] || [ "$DION_RANDOM" != 0 ] || [ "$DION_DIAG" != 0 ] || [ -n "$DION_TRACE" ] || [ "$DION_QUANT_ON" = 1 ] || [ "$DION_CONSENSUS" != 0 ] || [ "$DION_PREDICT" != 0 ]; }; then
    echo "DION_DRAIN / DION_RANDOM / DION_DIAG / DION_TRACE / DION_QUANT / DION_CONSENSUS / DION_PREDICT need OPTIMIZER=dion-zero1"; exit 1
fi
for set in ${PATCHES//,/ }; do
    [ -d "$WORKDIR/patches/optional/$set" ] || { echo "PATCHES: no patch set patches/optional/$set"; exit 1; }
done
VPP=${VPP:-}; EP_OVERLAP=${EP_OVERLAP:-0}
# Default uneven split for PP=2: the last stage also runs both 248k-vocab output heads and the MTP
# layer. On real data 21/19 is as fast as 23/17 (the mock-data optimum, which assumes balanced
# expert routing) and leaves the fullest GPU 11 GB of HBM instead of 6.6 GB (WORKLOG.md).
# PP_LAYOUT="" keeps Megatron's even split.
if [ -z "${PP_LAYOUT+set}" ] && [ "$PP" = 2 ] && [ -z "$VPP" ] && [ "$MOE" = 1 ]; then
    if [ "$MODE" = smoke ]; then PP_LAYOUT="Et*3|tmL"; else PP_LAYOUT="Et*21|t*19mL"; fi
fi
PP_LAYOUT=${PP_LAYOUT:-}
if [ "$MOE" = 0 ]; then
    { [ "$DISPATCHER" = auto ] || [ "$DISPATCHER" = none ]; } || { echo "DISPATCHER: MODEL=$MODEL has no experts"; exit 1; }
    (( EP == 1 && ETP == 1 )) || { echo "EP/ETP: MODEL=$MODEL has no experts"; exit 1; }
    [ "$EP_OVERLAP" = 0 ] || { echo "EP_OVERLAP: MODEL=$MODEL has no experts"; exit 1; }
    DISPATCHER=none
elif [ "$DISPATCHER" = auto ]; then
    if (( EP * ETP <= 4 )); then DISPATCHER=hybridep; else DISPATCHER=alltoall; fi
fi
NSYS_STEPS=${NSYS_STEPS:-10:12}; NSYS_RANKS=${NSYS_RANKS:-0}; NSYS_TRACE=${NSYS_TRACE:-cuda,nvtx}
EVAL_ITERS=${EVAL_ITERS:-16}   # 16 x GBS 2560 = 168M tokens per evaluation (~1% of the run time at 8 nodes)
SUMMARIZE=1
OVERRIDES=()

################ Mode ################
case $MODE in
    smoke)
        NODES=${2:-2}; STEPS=${3:-20}
        GBS=${GBS:-32}
        PARTITION=${PARTITION:-debug}; WALLTIME=${WALLTIME:-00:30:00}  # Daint debug: max 30 min
        NETLOG=${NETLOG:-2}; NSYS=${NSYS:-1}
        export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,ENV}
        # One 4-layer block of the real pattern (3x Gated DeltaNet + 1 gated attention): the
        # bridge stores the 40-entry per-layer pattern, so replace it by its period.
        OVERRIDES+=(model.num_layers=4 model.linear_attention_freq=4
                    validation.eval_interval=10 validation.eval_iters=2)
        [ "$MOE" = 1 ] && OVERRIDES+=(model.num_moe_experts=32)
        WARMUP=${WARMUP:-5}; SAVE_INTERVAL=${SAVE_INTERVAL:-15}
        CKPT=save; RESUBMIT=false; MAX_RESUBMITS=0
        ;;
    throughput)
        NODES=${2:-8}; STEPS=${3:-30}
        GBS=${GBS:-512}
        PARTITION=${PARTITION:-normal}; WALLTIME=${WALLTIME:-01:00:00}
        NETLOG=${NETLOG:-2}; NSYS=${NSYS:-0}
        # No evaluation at all: Bridge would otherwise run the full validation + test sets after the
        # last step (32 iterations each at the global batch size, ~3 min each at GBS 512 on 8 nodes).
        OVERRIDES+=(validation.eval_interval=null validation.eval_iters=0 scheduler.lr_warmup_iters=10)
        CKPT=none; RESUBMIT=false; MAX_RESUBMITS=0
        ;;
    train)
        NODES=${2:?$USAGE}; BUDGET=${3:?$USAGE}
        if [[ $BUDGET =~ ^[0-9]+$ ]]; then STEPS=$BUDGET; else TRAIN_TOKENS_ARG=$BUDGET; STEPS=0; fi
        GBS=${GBS:-512}; GBS_RAMP=${GBS_RAMP:-512:2560:4:3%}
        PARTITION=${PARTITION:-normal}; WALLTIME=${WALLTIME:-12:00:00}
        NETLOG=${NETLOG:-2}; NSYS=${NSYS:-0}
        BLEND=${BLEND:-$DATA_ROOT/blends/lightning35_qwen35.json}
        OVERRIDES+=(validation.eval_interval=${EVAL_INTERVAL:-500} validation.eval_iters=$EVAL_ITERS)
        CKPT=save_load; RESUBMIT=true; MAX_RESUBMITS=${MAX_RESUBMITS:-200}
        SUMMARIZE=0
        EXIT_MARGIN_MINS=${EXIT_MARGIN_MINS:-15}; EXIT_SIGNAL_SECS=${EXIT_SIGNAL_SECS:-600}
        ;;
    *) echo "$USAGE"; exit 1 ;;
esac
EXIT_MARGIN_MINS=${EXIT_MARGIN_MINS:-0}; EXIT_SIGNAL_SECS=${EXIT_SIGNAL_SECS:-0}
[[ $EXIT_MARGIN_MINS =~ ^[0-9]+$ && $EXIT_SIGNAL_SECS =~ ^[0-9]+$ ]] \
    || { echo "EXIT_MARGIN_MINS and EXIT_SIGNAL_SECS must be non-negative integers"; exit 1; }

################ Sanity checks (cheap, before anything is queued) ################
WORLD=$((NODES * 4))
MP=$((TP * PP * CP))
if (( WORLD % MP != 0 )); then echo "world size $WORLD not divisible by TP*PP*CP=$MP"; exit 1; fi
DP=$((WORLD / MP))
if (( WORLD % (EP * ETP * PP) != 0 )); then echo "world size $WORLD not divisible by EP*ETP*PP"; exit 1; fi

################ Global batch size schedule ################
# Megatron-Core's step_batch_size_schedule (patches/megatron-bridge/0001-*): tools/batch_schedule.py
# turns the ramp into the schedule string, the iteration count for a token budget and LR
# warmup/decay lengths in final-size batches (Bridge counts the LR schedule in samples).
BATCH_SCHEDULE=0
GBS_RAMP=${GBS_RAMP:-none}
if [ -n "${GBS_SCHEDULE:-}" ] || [ "$GBS_RAMP" != none ] || [ -n "${TRAIN_TOKENS_ARG:-}" ]; then
    if [ -n "${GBS_SCHEDULE:-}" ]; then SCHED_ARG=(--schedule "$GBS_SCHEDULE")
    elif [ "$GBS_RAMP" != none ]; then SCHED_ARG=(--ramp "$GBS_RAMP")
    else SCHED_ARG=(--schedule "0:$GBS"); fi   # constant batch, token budget
    if [ -n "${TRAIN_TOKENS_ARG:-}" ]; then BUDGET_ARG=(--train-tokens "$TRAIN_TOKENS_ARG"); else BUDGET_ARG=(--train-iters "$STEPS"); fi
    SCHED_OUT=$(python3.11 "$WORKDIR/tools/batch_schedule.py" --seq-length "$SEQ_LEN" "${SCHED_ARG[@]}" \
        "${BUDGET_ARG[@]}" --warmup-tokens "$([ "$MODE" = train ] && echo "${WARMUP_TOKENS:-1048576000}" || echo 0)" \
        --divisor $((MBS * DP))) || exit 1
    eval "$SCHED_OUT"
    STEPS=$TRAIN_ITERS
    if [ -n "${GBS_SCHEDULE:-}" ] || [ "$GBS_RAMP" != none ]; then
        [ "$MODE" = throughput ] && { echo "batch-size schedules restart from checkpoints: smoke or train mode only"; exit 1; }
        [ -n "${WARMUP:-}" ] && [ "$MODE" = train ] && { echo "with a batch-size schedule set WARMUP_TOKENS, not WARMUP"; exit 1; }
        BATCH_SCHEDULE=1; GBS=$FINAL_GBS
        GBS_FIRST=${SCHEDULE#*:}; GBS_FIRST=${GBS_FIRST%% *}
        OVERRIDES+=("train.step_batch_size_schedule='$SCHEDULE'" scheduler.lr_decay_iters=$LR_DECAY_ITERS)
        [ "$MODE" = train ] && WARMUP=$LR_WARMUP_ITERS
        CKPT=save_load   # every batch-size step resumes from the checkpoint written at the step
    fi
fi
if [ -n "${MAX_STEPS:-}" ]; then
    (( MAX_STEPS > 0 && MAX_STEPS < STEPS )) || { echo "MAX_STEPS=$MAX_STEPS must be between 1 and the run's $STEPS steps"; exit 1; }
    # Keep the full run's LR decay length (with a batch schedule it is already set explicitly).
    [ "$BATCH_SCHEDULE" = 1 ] || OVERRIDES+=(scheduler.lr_decay_iters=${LR_DECAY_ITERS:-$STEPS})
    echo "MAX_STEPS: stopping at step $MAX_STEPS of $STEPS (schedules unchanged)"
    STEPS=$MAX_STEPS
fi
if (( GBS % (MBS * DP) != 0 )); then echo "GBS=$GBS must be a multiple of MBS*DP=$((MBS * DP))"; exit 1; fi
if [ "$OPTIMIZER" != adam ]; then
    [ "$OPTIMIZER" = muon ] && (( GLOBAL_DP > 1 )) && { echo "OPTIMIZER=muon with GLOBAL_DP>1: Megatron-Core's legacy layer-wise Muon has no optimizer instances; use OPTIMIZER=muon-zero1"; exit 1; }
    if [ "$OPTIMIZER" = dion-zero1 ]; then OPT_NAME=dist_dion; else OPT_NAME=dist_muon; fi
    OVERRIDES+=(optimizer.optimizer=$OPT_NAME optimizer.muon_momentum=0.95 optimizer.muon_nesterov=true
                optimizer.muon_scale_mode=spectral optimizer.muon_num_ns_steps=5 optimizer.muon_scalar_optimizer=adam
                ddp.use_distributed_optimizer=false optimizer.use_distributed_optimizer=false
                ddp.overlap_param_gather=false optimizer.overlap_param_gather=false
                comm_overlap.overlap_param_gather=false)
    [ "$OPTIMIZER" = muon ] || OVERRIDES+=(ddp.use_layer_wise_param_layout=true)
    case $SPEC_MODE in ns|nesthead) ;; *) OVERRIDES+=(optimizer.muon_spectral_mode=${SPEC_MODE/#band/damp} optimizer.muon_spectral_param=$SPEC_PARAM) ;; esac
    [ "$SPEC_MODE" != nesthead ] || OVERRIDES+=(optimizer.muon_spectral_nesthead=$SPEC_PARAM)   # nesthead = mode ns, another Nesterov input
    [ -z "$SPEC_NK" ] || OVERRIDES+=(optimizer.muon_spectral_nesthead_k=$SPEC_NK)   # nesthead:<frac>:<k>, look-ahead in the bulk
    [ -z "$SPEC_ND" ] || OVERRIDES+=(optimizer.muon_spectral_nesthead_late=$SPEC_ND)   # nesthead:<frac>:<k>:1, bulk one step late
    [ -z "$SPEC_NB" ] || OVERRIDES+=(optimizer.muon_spectral_nesthead_basis=$SPEC_NB)   # nesthead:<frac>:<k>:1:<basis>, head basis
    case $SPEC_MODE in damp|adapt|band) OVERRIDES+=(optimizer.muon_spectral_factor=$SPEC_FACTOR) ;; esac
    [ "$SPEC_MODE" != band ] || OVERRIDES+=(optimizer.muon_spectral_lo=$SPEC_LO)   # band = damp with a lower edge
    case $SPEC_MODE in adapt|bl) OVERRIDES+=(optimizer.muon_spectral_log_dir=RUN_DIR/logs/spectral_adapt
                                            optimizer.muon_spectral_step0=${MUON_ADAPT_STEP0:-0}
                                            optimizer.muon_spectral_beta=${MUON_ADAPT_BETA:-0.9}) ;; esac
    [ "$SPEC_MODE" != adapt ] || OVERRIDES+=(optimizer.muon_spectral_ceil=${MUON_ADAPT_CEIL:-1}
                                             optimizer.muon_spectral_every=$MUON_ADAPT_EVERY)
    if [ "$OPTIMIZER" = dion-zero1 ]; then
        (( TP == 1 && ETP == 1 )) || { echo "OPTIMIZER=dion-zero1 needs TP=1 and ETP=1 (whole matrices per rank)"; exit 1; }
        OVERRIDES+=(optimizer.muon_extra_scale_factor=$DION_SCALE)
        OVERRIDES+=(optimizer.dion_rank_fraction=$DION_RANK_FRACTION optimizer.dion_mu=0.95
                    optimizer.dion_comm_dtype=$DION_COMM_DTYPE optimizer.dion_sync_check_interval=$DION_SYNC_CHECK)
        if [ -n "$DION_DRAIN" ]; then OVERRIDES+=(optimizer.dion_drain=$DION_DRAIN); fi
        if [ "$DION_RANDOM" != 0 ]; then OVERRIDES+=(optimizer.dion_random_fraction=$DION_RANDOM); fi
        if [ "$DION_CONSENSUS" != 0 ]; then OVERRIDES+=(optimizer.dion_consensus=$DION_CONSENSUS); fi
        if [ "$DION_PREDICT" = 1 ]; then
            [ "$DION_QUANT_ON" = 1 ] || { echo "DION_PREDICT=1 needs DION_QUANT / DION_QUANT_P / DION_QUANT_R"; exit 1; }
            OVERRIDES+=(optimizer.dion_predict=true)
        fi
        if [ -n "${DION_CONSENSUS_RIDGE:-}" ]; then OVERRIDES+=(optimizer.dion_consensus_ridge=$DION_CONSENSUS_RIDGE); fi
        if [ "$DION_QUANT_ON" = 1 ]; then
            OVERRIDES+=(optimizer.dion_quant_delta_p=$DION_QUANT_P optimizer.dion_quant_delta_r=$DION_QUANT_R
                        optimizer.dion_quant_dither=$([ "$DION_QUANT_DITHER" = 1 ] && echo true || echo false))
        fi
        (( GLOBAL_DP > 1 )) && OVERRIDES+=(ddp.layer_wise_skip_inter_instance_grad_sync=true)
    fi
fi
if (( GLOBAL_DP > 1 )); then
    EXPT_DP=$(( NODES * 4 / (EP * ETP * PP) ))
    (( DP % GLOBAL_DP == 0 && EXPT_DP % GLOBAL_DP == 0 )) \
        || { echo "GLOBAL_DP=$GLOBAL_DP must divide DP=$DP and expert DP=$EXPT_DP"; exit 1; }
    OVERRIDES+=(ddp.num_distributed_optimizer_instances=$GLOBAL_DP)
    if [ "$GRADSTAT_FULL" = 1 ]; then OVERRIDES+=(ddp.record_pre_inter_instance_grads=true); fi
    if [ "$GRADSTAT_NORMS" = 1 ]; then OVERRIDES+=(ddp.record_pre_inter_instance_sqnorms=true); fi
fi
if [ -n "$VPP" ]; then
    (( PP > 1 )) || { echo "VPP needs PP > 1"; exit 1; }
    (( $(model_layers) % (PP * VPP) == 0 )) || { echo "layers ($(model_layers)) not divisible by PP*VPP=$((PP * VPP))"; exit 1; }
fi
if [ "$EP_OVERLAP" = 1 ] && (( PP > 1 )) && [ -z "$VPP" ]; then echo "EP_OVERLAP=1 with PP > 1 needs VPP"; exit 1; fi
if [ -n "$PP_LAYOUT" ]; then
    LAYOUT_CHECK=$(python3.11 - "$PP_LAYOUT" "$PP" "${VPP:-1}" "$(model_layers)" <<'PYCHK'
import re, sys
layout, pp, vpp, layers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
def expand(text):  # same grammar as Megatron's PipelineParallelLayerLayout: (x)*n, x*n
    while "(" in text:
        text = re.sub(r"\(([^()]*)\)\*(\d+)", lambda m: m.group(1) * int(m.group(2)), text)
    return re.sub(r"([EtmL])\*(\d+)", lambda m: m.group(1) * int(m.group(2)), text.replace(",", ""))
stages = expand(layout).split("|")
t = sum(st.count("t") for st in stages)
ok = len(stages) == pp * vpp and t == layers and stages[0].startswith("E") and stages[-1].endswith("L")
print("ok" if ok else f"layout has {len(stages)} stages / {t} layers; need PP*VPP={pp*vpp} stages, {layers} layers, E first, L last")
PYCHK
)
    [ "$LAYOUT_CHECK" = ok ] || { echo "PP_LAYOUT: $LAYOUT_CHECK"; exit 1; }
fi
[ -f "$IMAGE_DIR/$IMAGE_NAME" ] || { echo "image $IMAGE_DIR/$IMAGE_NAME missing: sbatch env/build_image.sbatch"; exit 1; }
[ -f "$HF_HOME/.prefetched-${HF_MODEL_ID//\//--}" ] || { echo "run tools/prefetch_hf.sh first (Qwen3.5 config/tokenizer for offline jobs)"; exit 1; }
if [ -n "${BLEND:-}" ] && [ ! -f "$BLEND" ]; then echo "BLEND=$BLEND does not exist (data/build_blend.py)"; exit 1; fi
for d in Megatron-Bridge Megatron-Bridge/3rdparty/Megatron-LM; do
    git -C "$WORKDIR/$d" cat-file -e "$( [ "$d" = Megatron-Bridge ] && echo "$MBRIDGE_COMMIT" || echo "$MLM_COMMIT")^{commit}" \
        || { echo "$d: pinned commit missing; git submodule update --init --recursive"; exit 1; }
done
# Patches must apply to the pinned commits (that is what the job snapshots), whatever state
# the submodule working trees are in: check them against a throw-away index.
check_patches() {  # <repo> <commit> <patch dir>
    local idx p
    idx=$(mktemp)
    GIT_INDEX_FILE=$idx git -C "$1" read-tree "$2"
    for p in "$3"/*.patch; do
        [ -e "$p" ] || continue
        p=$(realpath "$p")
        GIT_INDEX_FILE=$idx git -C "$1" apply --cached "$p" || { rm -f "$idx"; echo "patch does not apply: $p"; return 1; }
    done
    rm -f "$idx"
}
check_patches "$WORKDIR/Megatron-Bridge" "$MBRIDGE_COMMIT" "$WORKDIR/patches/megatron-bridge"
check_patches "$WORKDIR/Megatron-Bridge/3rdparty/Megatron-LM" "$MLM_COMMIT" "$WORKDIR/patches/megatron-lm"

################ Config overrides ################
OVERRIDES+=(
    model.tensor_model_parallel_size=$TP
    model.pipeline_model_parallel_size=$PP
    model.context_parallel_size=$CP
    model.expert_model_parallel_size=$EP
    model.expert_tensor_parallel_size=$ETP
    train.micro_batch_size=$MBS
    train.global_batch_size=$GBS
    train.train_iters=$STEPS
    dataset.seq_length=$SEQ_LEN
    dataset.path_to_cache=$CACHE_ROOT/dataset_index
    logger.tensorboard_dir=RUN_DIR/tensorboard
)
(( TP > 1 )) && OVERRIDES+=(model.sequence_parallel=true)
if [ "$GRAD_FP32" = 1 ]; then GF=true; else GF=false; fi
OVERRIDES+=(mixed_precision.grad_reduce_in_fp32=$GF ddp.grad_reduce_in_fp32=$GF)
[ "$CUDA_GRAPHS" = 0 ] && OVERRIDES+=(model.cuda_graph_impl=none)
[ -n "$VPP" ] && OVERRIDES+=(model.virtual_pipeline_model_parallel_size=$VPP)
[ -n "$PP_LAYOUT" ] && OVERRIDES+=("model.pipeline_model_parallel_layout='$PP_LAYOUT'")
[ "$EP_OVERLAP" = 1 ] && OVERRIDES+=(comm_overlap.overlap_moe_expert_parallel_comm=true)
case $DISPATCHER in
    alltoall|none) ;;
    hybridep)
        # HybridEP's NVLink path only: across nodes it needs InfiniBand GPU-initiated RDMA.
        # Expert groups are consecutive ranks (ETP innermost), so EP*ETP <= 4 stays in a node.
        (( EP * ETP <= 4 )) || { echo "DISPATCHER=hybridep needs EP*ETP <= 4 (expert group inside one node)"; exit 1; }
        OVERRIDES+=(model.moe_token_dispatcher_type=flex model.moe_flex_dispatcher_backend=hybridep) ;;
    *) echo "DISPATCHER must be alltoall or hybridep"; exit 1 ;;
esac
case $RECOMPUTE in
    none) ;;
    selective)
        if [ "$MOE" = 1 ]; then MODS="[moe_act,layernorm]"; else MODS="[mlp,layernorm]"; fi
        OVERRIDES+=(model.recompute_granularity=selective "model.recompute_modules=$MODS") ;;
    *) echo "RECOMPUTE must be none or selective"; exit 1 ;;
esac
[ -n "${LR:-}" ] && OVERRIDES+=(optimizer.lr=$LR)
[ -n "${MIN_LR:-}" ] && OVERRIDES+=(optimizer.min_lr=$MIN_LR)
[ -n "${WARMUP:-}" ] && OVERRIDES+=(scheduler.lr_warmup_iters=$WARMUP)
case $CKPT in
    none) OVERRIDES+=(checkpoint.save=null checkpoint.load=null) ;;
    save) OVERRIDES+=(checkpoint.save=RUN_DIR/checkpoints checkpoint.load=null checkpoint.save_interval=$SAVE_INTERVAL) ;;
    save_load)
        EXIT_MINS=$(( $(hms_to_mins "$WALLTIME") - 15 ))
        OVERRIDES+=(checkpoint.save=RUN_DIR/checkpoints checkpoint.load=RUN_DIR/checkpoints
                    checkpoint.save_interval=${SAVE_INTERVAL:-100} train.exit_duration_in_mins=$EXIT_MINS) ;;
esac
# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && OVERRIDES+=($EXTRA)
if [[ ${XDC_CODEC_LINK:-} == *:own2:* || ${XDC_CODEC_LINK:-} == *:ownhead2:* ]]; then   # brief L8 / L9: the two weight sets differ, saving is refused (as in train/pretrain.py)
    XDC_SAVE=; for o in "${OVERRIDES[@]}"; do [[ $o == checkpoint.save=* ]] && XDC_SAVE=${o#checkpoint.save=}; done
    [ "$XDC_SAVE" = null ] || { echo "XDC_CODEC_LINK own2:<d> / ownhead2:<d> (two weight sets) refuses saving: needs checkpoint.save=null (EXTRA), got '${XDC_SAVE}'"; exit 1; }
fi

################ Names and paths ################
TAG="${MTAG}-${NODES}n"
[ "$MOE" = 1 ] && TAG+="-ep${EP}"
(( TP > 1 )) && TAG+="-tp$TP"; (( PP > 1 )) && TAG+="-pp$PP"; [ -n "$VPP" ] && TAG+="-vpp$VPP"; (( CP > 1 )) && TAG+="-cp$CP"
[ -n "$PP_LAYOUT" ] && TAG+="-lay$(echo "$PP_LAYOUT" | tr -cd '0-9|' | tr '|' 'x')"
TAG+="-mbs${MBS}-gbs${GBS_FIRST:+${GBS_FIRST}to}${GBS}-sl${SEQ_LEN}"
[ "$GRAD_FP32" = 1 ] && TAG+="-gf32"; [ "$CUDA_GRAPHS" = 0 ] && TAG+="-nocg"; [ "$RECOMPUTE" != none ] && TAG+="-rc"
[ "$DISPATCHER" = hybridep ] && TAG+="-$DISPATCHER"; [ "$EP_OVERLAP" = 1 ] && TAG+="-epov"
GDP_TAG=""; (( GLOBAL_DP > 1 )) && GDP_TAG="-gdp$GLOBAL_DP"
OPT_TAG=""; [ "$OPTIMIZER" != adam ] && OPT_TAG="-$OPTIMIZER"
if [ "$OPTIMIZER" = dion-zero1 ]; then
    OPT_TAG+="-r$DION_RANK_FRACTION"
    if [ "$DION_COMM_DTYPE" = fp32 ]; then OPT_TAG+="-fp32comm"; fi
    if [ "$DION_SCALE" != 1 ]; then OPT_TAG+="-x$DION_SCALE"; fi
    if [ -n "$DION_DRAIN" ]; then OPT_TAG+="-drain$DION_DRAIN"; fi
    if [ "$DION_RANDOM" != 0 ]; then OPT_TAG+="-rand$DION_RANDOM"; fi
    if [ "$DION_QUANT_ON" = 1 ]; then
        if [ "$DION_QUANT_P" = "$DION_QUANT_R" ]; then OPT_TAG+="-quant$DION_QUANT_P"; else OPT_TAG+="-quantP${DION_QUANT_P}R${DION_QUANT_R}"; fi
        if [ "$DION_QUANT_DITHER" = 0 ]; then OPT_TAG+="-nodither"; fi
    fi
    if [ "$DION_PREDICT" = 1 ]; then OPT_TAG+="-pred"; fi
    if [ "$DION_CONSENSUS" != 0 ]; then OPT_TAG+="-cons$DION_CONSENSUS"; fi
fi
if [ "$SPEC_MODE" != ns ]; then
    OPT_TAG+="-spec-$SPEC_MODE"
    if [ "$SPEC_MODE" = band ]; then OPT_TAG+="${SPEC_LO}to"; fi   # -spec-band<lo>to<hi>x<a>
    if [ "$SPEC_MODE" != polar ]; then OPT_TAG+="$SPEC_PARAM"; fi
    if [ -n "$SPEC_NK" ]; then OPT_TAG+="k$SPEC_NK"; fi   # -spec-nesthead<frac>k<k>
    if [ -n "$SPEC_ND" ]; then [ -n "$SPEC_NK" ] || OPT_TAG+="k0"; OPT_TAG+="late$SPEC_ND"; fi   # -spec-nesthead<frac>k<k>late1
    if [ -n "$SPEC_NB" ]; then OPT_TAG+="$SPEC_NB"; fi   # -spec-nesthead<frac>k<k>late1<basis>
    case $SPEC_MODE in damp|adapt|band) OPT_TAG+="x$SPEC_FACTOR" ;; esac
    if [ "$SPEC_MODE" = adapt ] && [ "${MUON_ADAPT_CEIL:-1}" != 1 ]; then OPT_TAG+="to$MUON_ADAPT_CEIL"; fi
    if [ "$MUON_ADAPT_EVERY" != 1 ]; then OPT_TAG+="-ev$MUON_ADAPT_EVERY"; fi
fi
if [ "$GRADSTAT_FULL" = 1 ]; then OPT_TAG+="-gradstat"; fi
if [ "$GRADSTAT_NORMS" = 1 ]; then OPT_TAG+="-gnorms"; fi
if [ -n "$XDC_CODEC" ]; then OPT_TAG+="-xdc${XDC_CODEC//:/}"; [ "$XDC_CODEC_EF" = 1 ] && OPT_TAG+="ef"; fi
[ -n "$XDC_CODEC" ] && [ "$XDC_CODEC_BASIS_EVERY" != 1 ] && OPT_TAG+="-bk$XDC_CODEC_BASIS_EVERY"   # brief G4
if [ -n "$XDC_CODEC_CLOCK" ]; then   # -ck<k>h<h><b|h>
    IFS=: read -r XDC_CK XDC_CH XDC_CM <<< "$XDC_CODEC_CLOCK"; OPT_TAG+="-ck${XDC_CK}h${XDC_CH}${XDC_CM:0:1}"
fi
if [ -n "$XDC_CODEC_LINK" ]; then   # -lk<h><a|d><pattern><params>[h]: 5:acc:out:50:5+h -> -lk5aout50x5h
    XDC_LTAIL=; XDC_LPAT0=$XDC_LPAT   # brief L10: +tail:t:d2 -> tail<t>d<d2> after the mode's own tag
    if [[ $XDC_LPAT == *+tail:* ]]; then XDC_LT=${XDC_LPAT#*+tail:}; XDC_LTAIL=tail${XDC_LT%%:*}d${XDC_LT#*:}; XDC_LPAT=${XDC_LPAT%%+tail:*}; fi
    case $XDC_LPAT in
        out:*) XDC_LTAG=out${XDC_LPAT#out:}; XDC_LTAG=${XDC_LTAG/:/x} ;;   # out:50:5 -> out50x5
        own2:*) XDC_LTAG=own2d${XDC_LPAT#own2:} ;;   # own2:2 -> own2d2 (own22 would read as own:22)
        ownhead2:*) XDC_LTAG=ownhead2d${XDC_LPAT#ownhead2:} ;;   # brief L9: ownhead2:1 -> ownhead2d1 (ownhead:1 -> ownhead1 below)
        *) XDC_LTAG=${XDC_LPAT//+pkt:/pkt}; XDC_LTAG=${XDC_LTAG//+lag:/lag}; XDC_LTAG=${XDC_LTAG//:/} ;;   # pkt:0.1 -> pkt0.1, lag:1+pkt:0.1 -> lag1pkt0.1, per:2+lag:1 -> per2lag1
    esac
    XDC_LTAG+=$XDC_LTAIL; XDC_LPAT=$XDC_LPAT0
    OPT_TAG+="-lk${XDC_LH}${XDC_LM:0:1}${XDC_LTAG}"; [[ $XDC_CODEC_LINK == *+h ]] && OPT_TAG+=h
    [ "$XDC_CODEC_LINK_DARK" = hold ] && OPT_TAG+="-hold"
    [ "$XDC_CODEC_LINK_GAP" = head ] && OPT_TAG+="-gaphead"
    [ -n "$XDC_CODEC_LINK_CATCHUP" ] && OPT_TAG+="-cu${XDC_CODEC_LINK_CATCHUP//:/}"
    (( XDC_CODEC_LINK_AVG > 0 )) && OPT_TAG+="-avg${XDC_CODEC_LINK_AVG}"
    [ -n "$XDC_CODEC_LINK_HEXTRAP" ] && OPT_TAG+="-hx${XDC_CODEC_LINK_HEXTRAP}"   # brief L13: kappa_h 1 -> -hx1
    [ -n "$XDC_CODEC_LINK_EXTRAP" ] && OPT_TAG+="-ex${XDC_CODEC_LINK_EXTRAP}"   # brief L12: kappa 0.5 -> -ex0.5
    (( XDC_CODEC_LINK_EXTRAP_GAP == 2 )) && OPT_TAG+="g2"   # brief L14: 0.5:2 -> -ex0.5g2
    [ -n "$XDC_CODEC_LINK_MEXTRAP" ] && OPT_TAG+="-mx${XDC_CODEC_LINK_MEXTRAP}"   # brief L14: kappa_m 1 -> -mx1
    [ -n "$XDC_CODEC_SNAP" ] && OPT_TAG+="-sn${XDC_CODEC_SNAP/:/r}"   # brief S5: 0.875:0.5 -> -sn0.875r0.5
fi
if [ "$XDC_CODEC_WIRE" != 0 ]; then   # brief T: -wire / -wire2 [-ws<sha8 of the schedule file>]
    OPT_TAG+="-wire"; [ "$XDC_CODEC_WIRE" = 2 ] && OPT_TAG+=2
    [ -z "$XDC_WO_TAG" ] || OPT_TAG+="-wo$XDC_WO_TAG"   # brief T2
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || OPT_TAG+="-ws$(sha256sum "$XDC_CODEC_WIRE_SCHEDULE" | cut -c1-8)"
fi
if [ -n "$XDC_ADAM" ]; then OPT_TAG+="-xa${XDC_ADAM//:/}"; [ "$XDC_ADAM_EF" = 1 ] && OPT_TAG+="ef"; fi   # Q:4:g128 -> -xaQ4g128
if [ -n "$XDC_ADAM_LINK" ]; then OPT_TAG+="-xl${XDC_ADAM_LINK//:/}"; fi   # brief L11: own:2 -> -xlown2
if [ "$XDC_ADAM_WIRE" != 0 ]; then OPT_TAG+="-xaw"; [ "$XDC_ADAM_WIRE" = 2 ] && OPT_TAG+=2; fi   # brief T2
if [ "$XDC_ADAM_BENCH" = 1 ]; then OPT_TAG+="-xabench"; fi
PTAG=""   # optional patch sets in the run name, except those the OPTIMIZER implies
for set in ${PATCHES//,/ }; do
    [[ " $IMPLIED_SETS " == *" $set "* ]] && continue
    PTAG+="${PTAG:++}$set"
done
RUN_TAGS="${OPT_TAG}${GDP_TAG}${MAX_STEPS:+-max$MAX_STEPS}${PTAG:+-p$PTAG}"
if [ "$MODE" = train ]; then
    # Stable across resubmissions and node counts: torch_dist checkpoints reshard on load
    # across data-parallel sizes, so only data-semantic settings are in the name. The
    # optimizer state is saved DP-reshardable (Megatron default), so TP/PP/CP/EP/ETP/VPP must
    # stay fixed for the life of a run (checked below) unless it was saved with
    # checkpoint.dist_ckpt_optim_fully_reshardable=true.
    EXP_NAME="train-${MTAG}-gbs${GBS_FIRST:+${GBS_FIRST}to}${GBS}-sl${SEQ_LEN}${RUN_TAGS}${EXP_SUFFIX:+-$EXP_SUFFIX}"
else
    EXP_NAME="${MODE}-${TAG}${RUN_TAGS}${EXP_SUFFIX:+-$EXP_SUFFIX}"
fi
# A dry run gets its own run directory: it must not create (and leave files in) the real one.
[ "${DRYRUN:-0}" = 1 ] && EXP_NAME+="-dryrun"
JOB_NAME="mbcscs-${EXP_NAME}"
RUN_DIR=$RUN_ROOT/$EXP_NAME
SCRIPT="$WORKDIR/logs/${JOB_NAME}.sbatch"
mkdir -p "$WORKDIR/logs"
if [ "$MODE" = train ] && [ "${DRYRUN:-0}" != 1 ]; then
    LAYOUT="TP=$TP PP=$PP CP=$CP EP=$EP ETP=$ETP${VPP:+ VPP=$VPP}${PP_LAYOUT:+ LAYOUT=$PP_LAYOUT}${GDP_TAG:+ GLOBAL_DP=$GLOBAL_DP}${OPT_TAG:+ OPTIMIZER=$OPTIMIZER}"
    OLD_LAYOUT=$(cat "$RUN_DIR/layout" 2>/dev/null || true)
    if [ -s "$RUN_DIR/checkpoints/latest_checkpointed_iteration.txt" ] && [ -n "$OLD_LAYOUT" ] \
            && [ "$OLD_LAYOUT" != "$LAYOUT" ] && [ "${FORCE_LAYOUT:-0}" != 1 ]; then
        echo "$RUN_DIR has checkpoints written with $OLD_LAYOUT; requested $LAYOUT."
        echo "The optimizer state is only DP-reshardable: keep the layout (the node count may change),"
        echo "or FORCE_LAYOUT=1 if the checkpoints were saved with checkpoint.dist_ckpt_optim_fully_reshardable=true."
        exit 1
    fi
    # With EP > 1 Bridge saves the RNG state per data-parallel rank (a PP x TP x DP sharded object), so
    # a run continued on another node count cannot load it ("Missing key in checkpoint state_dict:
    # rng_state/...", job 3704823). Nothing in this model draws from it (dropout 0, no router jitter,
    # the data order comes from the samplers' own seeds): start the RNG from the seed instead.
    OLD_NODES=$(cat "$RUN_DIR/nodes" 2>/dev/null || true)
    if [ -s "$RUN_DIR/checkpoints/latest_checkpointed_iteration.txt" ] && [ "$OLD_NODES" != "$NODES" ]; then
        echo "node count $NODES, checkpoints from ${OLD_NODES:-an unknown node count}: checkpoint.load_rng=false"
        OVERRIDES+=(checkpoint.load_rng=false)
    fi
    [ "${SUBMIT:-1}" = 1 ] && mkdir -p "$RUN_DIR" && echo "$LAYOUT" > "$RUN_DIR/layout" && echo "$NODES" > "$RUN_DIR/nodes"
    # A launch by hand restarts the crash-retry budget of job_body.sh.
    [ "${SUBMIT:-1}" = 1 ] && rm -f "$RUN_DIR/logs/consecutive-failures"
fi

################ Snapshot of this repository's runtime files ################
# Jobs run train/, tools/, conf/ and patches/ from a content-addressed copy made at submission,
# never from the working tree: queued and resubmitted jobs run what was submitted, and editing a
# script cannot hit a running job (bash reads a script while executing it; an in-place edit of
# train/rank_wrapper.sh once made a running job start its training a second time).
SRC_FILES=$(cd "$WORKDIR" && find train tools conf patches -type f ! -name '*.pyc' ! -path '*/__pycache__/*' | LC_ALL=C sort)
SRC=$MBCSCS_IOPS/code/src-$(cd "$WORKDIR" && echo "$SRC_FILES" | xargs sha256sum | sha256sum | cut -c1-12)
if [ -n "${SRC_SNAPSHOT:-}" ]; then   # reuse an older snapshot (and its job body, below)
    SRC=$MBCSCS_IOPS/code/${SRC_SNAPSHOT##*/}
    [ -f "$SRC/train/job_body.sh" ] || { echo "SRC_SNAPSHOT: no code snapshot at $SRC"; exit 1; }
    echo "SRC_SNAPSHOT: reusing $SRC"
    if [ "$SPEC_MODE" = bl ] && [ ! -d "$SRC/patches/optional/muon-boundary-layer" ]; then
        # snapshots of 2026-12-09 have mode bl inside their muon-spectral set, older ones none
        grep -qs BoundaryLayerAdapter "$SRC"/patches/optional/muon-spectral/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no mode bl"; exit 1; }
        PATCHES=$(echo ",$PATCHES," | sed 's/,muon-boundary-layer,/,/; s/^,//; s/,$//')
        echo "SRC_SNAPSHOT: no set muon-boundary-layer there (bl is in its muon-spectral); patch sets: $PATCHES"
    fi
    # options of 2026-12-24 (analysis/2026-12-24-band-noise-baselines): older snapshots' patches lack them
    if [ "$SPEC_MODE" = band ]; then
        grep -qs damp_band_directions "$SRC"/patches/optional/muon-spectral/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no MUON_SPECTRAL=band (muon-spectral of 2026-12-24 or later)"; exit 1; }
    fi
    if [ "$SPEC_MODE" = nesthead ]; then
        grep -qs nesterov_head_input "$SRC"/patches/optional/muon-spectral/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no MUON_SPECTRAL=nesthead (muon-spectral of 2026-12-24, Brief S3, or later)"; exit 1; }
    fi
    if [ -n "$SPEC_NK" ]; then
        grep -qs spectral_nesthead_k "$SRC"/patches/optional/muon-spectral/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no MUON_SPECTRAL=nesthead:<frac>:<k> (muon-spectral of 2026-12-27 or later)"; exit 1; }
    fi
    if [ -n "$SPEC_ND" ]; then
        grep -qs spectral_nesthead_late "$SRC"/patches/optional/muon-spectral/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no MUON_SPECTRAL=nesthead:<frac>:<k>:<d> (muon-spectral with nesthead late, 2026-12-27 or later)"; exit 1; }
    fi
    if [ -n "$SPEC_NB" ]; then
        grep -qs spectral_nesthead_basis "$SRC"/patches/optional/muon-spectral/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no MUON_SPECTRAL=nesthead:<frac>:<k>:1:<basis> (muon-spectral with the late basis, 2026-12-27 or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC_BINS_EVERY$XDC_CODEC_RC_EVERY$XDC_CODEC_LEAN" != 000 ]; then
        grep -qs bin_entropies "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_BINS_EVERY / RC_EVERY / LEAN (xdc-codec of 2026-12-24, B3, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK" ]; then
        grep -qs parse_link "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK (xdc-codec of 2026-12-25, brief L1, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK" ] && [ "$XDC_CODEC_LEAN" = 1 ]; then
        grep -qs "Lean mode with lag (2026-12-27" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LEAN=1 with XDC_CODEC_LINK lag:<d> (xdc-codec of 2026-12-27 or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC_LINK == *+lag:* ]]; then
        grep -qs "Slow-link mode" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK per:k+lag:d (xdc-codec of 2026-12-25, brief L4, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC_LINK == *:lag:* ]]; then
        grep -qs lag_bulk "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK lag:<d> (xdc-codec of 2026-12-25, brief L2, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK_DARK" ]; then
        grep -qs "def hold_step" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK_DARK (xdc-codec of 2026-12-25, brief L2, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK_GAP" ]; then
        grep -qs "def gap_now" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK_GAP (xdc-codec of 2026-12-25, brief L3, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK_CATCHUP" ]; then
        grep -qs "def catchup_now" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK_CATCHUP (xdc-codec of 2026-12-25, brief L5, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC_LINK == *:own:* ]]; then
        grep -qs "Own gradient now, the other datacenter's part late" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK own:<d> (xdc-codec of 2026-12-25, brief L7, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC_LINK == *:own2:* ]]; then
        grep -qs "Two weight sets (2026-12-25, brief L8)" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            && grep -qs -- "--xdc-codec-link-avg" "$SRC"/train/pretrain.py \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK own2:<d> / XDC_CODEC_LINK_AVG (xdc-codec of 2026-12-25, brief L8, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK_MEXTRAP" ] || (( XDC_CODEC_LINK_EXTRAP_GAP == 2 )); then
        { grep -qs "Momentum-slope extrapolation (2026-12-26, brief L14" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
          && grep -qs -e --xdc-codec-link-mextrap "$SRC/train/pretrain.py"; } \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK_MEXTRAP / XDC_CODEC_LINK_EXTRAP=<kappa>:2 (xdc-codec of 2026-12-26, brief L14, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_SNAP" ]; then
        { grep -qs "Head from a snapshot (2026-12-27, brief S5" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
          && grep -qs -e --xdc-codec-snap "$SRC/train/pretrain.py"; } \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_SNAP (xdc-codec of 2026-12-27, brief S5, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK_HEXTRAP" ] || [[ $XDC_CODEC_LINK =~ :headlag:[0-9]+\+lag: ]]; then
        { grep -qs "Head and bulk late by different amounts (2026-12-26, brief L13" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
          && grep -qs -e --xdc-codec-link-hextrap "$SRC/train/pretrain.py"; } \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK headlag:<dh>+lag:<db> / XDC_CODEC_LINK_HEXTRAP (xdc-codec of 2026-12-26, brief L13, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_LINK_EXTRAP" ]; then
        { grep -qs "Extrapolated late piece (2026-12-26, brief L12" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
          && grep -qs -e --xdc-codec-link-extrap "$SRC/train/pretrain.py"; } \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK_EXTRAP (xdc-codec of 2026-12-26, brief L12, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC_LINK == *+tail:* ]]; then
        grep -qs "Later tail by rank (2026-12-26, brief L10" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK ownhead[2]:d1+tail:t:d2 (xdc-codec of 2026-12-26, brief L10, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC_LINK =~ :ownhead2?: ]]; then
        grep -qs "Own head now, the mean for the rest late (2026-12-26, brief L9" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            && grep -qs ":ownhead2:" "$SRC"/train/pretrain.py \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_LINK ownhead:<d> / ownhead2:<d> (xdc-codec of 2026-12-26, brief L9, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC_LINK =~ :(all|head)lag: ]] || { [ -n "$XDC_CODEC_LINK_CATCHUP" ] && [ "$XDC_CODEC_LINK_GAP" != head ]; } \
        || { [[ $XDC_CODEC_LINK_CATCHUP =~ ^[0-9]*\.?[0-9]+$ ]] && awk -v c="$XDC_CODEC_LINK_CATCHUP" 'BEGIN { exit !(c + 0 < 1) }'; }; then
        grep -qs "Delay tests (2026-12-25, brief L6)" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no alllag / headlag / catch-up below 1 or without gap head (xdc-codec of 2026-12-25, brief L6, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC == [SKR]* ]]; then
        grep -qs encode_k "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC=S / K / R (xdc-codec of 2026-12-24, stage 2, or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC" = SB ]; then
        grep -qs encode_sb "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC=SB (xdc-codec of 2026-12-27, brief F2, or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC" = X ] || { [ "$XDC_CODEC_BINS_EVERY" != 0 ] && [[ $XDC_CODEC != B:* ]]; }; then
        grep -qs encode_link_x "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC=X and no per-bin N error CSV (xdc-codec of 2026-12-28, brief G, or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC" = SB ] && [ -n "$XDC_CODEC_CLOCK" ]; then   # brief G2.5
        grep -qs encode_two_clock_sb "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC=SB with XDC_CODEC_CLOCK (xdc-codec of 2026-12-28, brief G2.5, or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC_WIRE" != 0 ]; then   # brief T
        [ -f "$SRC"/patches/optional/xdc-codec/megatron-lm/0004-xdc-wire.patch ] && grep -qs -e --xdc-codec-wire "$SRC/train/pretrain.py" \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_WIRE (xdc-codec with 0004-xdc-wire.patch, 2026-12-31, brief T, or later)"; exit 1; }
    fi
    if [ -n "$XDC_CODEC_WIRE_OPTS" ] || [ "$XDC_ADAM_WIRE" != 0 ]; then   # brief T2
        [ -f "$SRC"/patches/optional/xdc-codec/megatron-lm/0005-xdc-wire-adam.patch ] && grep -qs -e --xdc-codec-wire-opts "$SRC/train/pretrain.py" \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_WIRE_OPTS / XDC_ADAM_WIRE (xdc-codec with 0005-xdc-wire-adam.patch, 2027-01-01, brief T2, or later)"; exit 1; }
    fi
    if [ "$XDC_CODEC_BASIS_EVERY$XDC_CODEC_LAGS" != 10 ]; then   # brief G4 / G0
        grep -qs G_FIELDS "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch && grep -qs -e --xdc-codec-lags "$SRC/train/pretrain.py" \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC_BASIS_EVERY / XDC_CODEC_LAGS (xdc-codec of 2026-12-28, brief G round 2, or later)"; exit 1; }
    fi
    if [[ $XDC_CODEC == N:* ]] || { [ -n "$XDC_CODEC_CLOCK" ] && [[ ! $XDC_CODEC_CLOCK =~ ^[0-9]+:(1|5): ]]; }; then
        grep -qs NOISE_GROUPS "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_CODEC=N and no clock heads but 1 and 5 (xdc-codec of 2026-12-24 or later)"; exit 1; }
    fi
    if [ -n "$XDC_ADAM" ] || [ "$XDC_ADAM_BENCH" = 1 ]; then
        { grep -qs xdc_adam.py "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch && grep -qs -e --xdc-adam "$SRC/train/pretrain.py"; } \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_ADAM (xdc-codec with 0002-xdc-adam.patch, 2026-12-25, brief A1, or later)"; exit 1; }
    fi
    if [ -n "$XDC_ADAM_LINK" ] || [ "$XDC_ADAM" = X ]; then
        { grep -qs "Timing of the Adam part (2026-12-26, brief L11" "$SRC"/patches/optional/xdc-codec/megatron-lm/*.patch \
          && grep -qs -e --xdc-adam-link "$SRC/train/pretrain.py"; } \
            || { echo "SRC_SNAPSHOT: $SRC has no XDC_ADAM_LINK / XDC_ADAM=X (xdc-codec of 2026-12-26, brief L11, or later)"; exit 1; }
    fi
    if [ -n "$ADAMSTAT_TRACE" ]; then
        grep -qs adamstat-trace "$SRC/train/pretrain.py" \
            || { echo "SRC_SNAPSHOT: $SRC has no ADAMSTAT_TRACE (train/adamstat.py of 2026-12-24 or later)"; exit 1; }
    fi
elif [ ! -d "$SRC" ]; then
    mkdir -p "$MBCSCS_IOPS/code"
    SRC_TMP=$(mktemp -d "$MBCSCS_IOPS/code/.src-tmp-XXXXXX")
    (cd "$WORKDIR" && echo "$SRC_FILES" | tar -c -T -) | tar -x -C "$SRC_TMP"
    find "$SRC_TMP" -type f -exec chmod a-w {} +   # accidental edits fail loudly
    chmod 755 "$SRC_TMP"
    mv -T "$SRC_TMP" "$SRC" 2>/dev/null || rm -rf "$SRC_TMP"   # another launch made it first
fi
# Exit deadline and pre-limit signal need the job body / rank wrapper / pretrain.py of 2026-12-10 or
# later: an older rank_wrapper.sh has no handler, so USR1 would kill it and srun the whole step.
if ! grep -qs exit-deadline "$SRC/train/job_body.sh" || ! grep -qs EXIT_SIGNAL "$SRC/train/rank_wrapper.sh"; then
    (( EXIT_MARGIN_MINS + EXIT_SIGNAL_SECS > 0 )) \
        && echo "SRC_SNAPSHOT: $SRC predates the exit deadline and signal: train.exit_duration_in_mins only"
    EXIT_MARGIN_MINS=0; EXIT_SIGNAL_SECS=0
fi

TRAIN_ARGS=(--recipe "${RECIPE:-$DEFAULT_RECIPE}"
            --profile "$SRC/conf/qwen35_35b_a3b_gh200.yaml")
[ -n "${BLEND:-}" ] && TRAIN_ARGS+=(--blend "$BLEND")
[ "${DRYRUN:-0}" = 1 ] && TRAIN_ARGS+=(--dry-run)
for o in "${OVERRIDES[@]}"; do TRAIN_ARGS+=("${o//RUN_DIR/$RUN_DIR}"); done
if [ "$DION_DIAG" != 0 ]; then TRAIN_ARGS+=(--dion-diag-interval "$DION_DIAG"); fi
if [ -n "$DION_TRACE" ]; then TRAIN_ARGS+=(--dion-trace "$DION_TRACE" --dion-trace-dir "$MBCSCS_CAP/traces/$EXP_NAME"); fi
if [ "$GRADSTAT_FULL" = 1 ]; then TRAIN_ARGS+=(--gradstat-dir "$RUN_DIR/logs/gradstat"); fi
if [ "$GRADSTAT_NORMS" = 1 ]; then TRAIN_ARGS+=(--gradstat-norms-dir "$RUN_DIR/logs/gradnorms"); fi
if [ -n "$GRADSTAT_LAGS" ]; then TRAIN_ARGS+=(--gradstat-norms-lags "$GRADSTAT_LAGS"); fi
if [ -n "$GRADSTAT_TRACE" ]; then TRAIN_ARGS+=(--gradstat-trace "$GRADSTAT_TRACE" --gradstat-trace-dir "$MBCSCS_CAP/traces/$EXP_NAME"); fi
if [ -n "$SAVE_STEPS" ]; then TRAIN_ARGS+=(--save-steps "$SAVE_STEPS"); fi
if [ -n "$LOOKAHEAD" ]; then
    TRAIN_ARGS+=(--lookahead "$LOOKAHEAD" --lookahead-dir "$RUN_DIR/logs/lookahead" --lookahead-eval-seqs "$LOOKAHEAD_EVAL_SEQS")
fi
if [ -n "$PERBIN" ]; then TRAIN_ARGS+=(--perbin "$PERBIN" --perbin-dir "$RUN_DIR/logs/perbin"); fi
if [ -n "$SPLITPROBE" ]; then TRAIN_ARGS+=(--splitprobe "$SPLITPROBE" --splitprobe-dir "$RUN_DIR/logs/splitprobe"); fi
if [ "$ADAMSTAT" = 1 ]; then TRAIN_ARGS+=(--adamstat-dir "$RUN_DIR/logs/adamstat" --adamstat-svd "$ADAMSTAT_SVD"); fi
if [ -n "$ADAMSTAT_TRACE" ]; then TRAIN_ARGS+=(--adamstat-trace "$ADAMSTAT_TRACE" --adamstat-trace-dir "$MBCSCS_CAP/traces/$EXP_NAME"); fi
if [ -n "$XDC_CODEC" ]; then
    TRAIN_ARGS+=(--xdc-codec "$XDC_CODEC" --xdc-codec-dir "$RUN_DIR/logs/xdc_codec"
                 --xdc-codec-diag-every "$XDC_CODEC_DIAG_EVERY" --xdc-codec-gain-every "$XDC_CODEC_GAIN_EVERY")
    [ "$XDC_CODEC_EF" = 1 ] && TRAIN_ARGS+=(--xdc-codec-ef)
    [ -n "$XDC_CODEC_CLOCK" ] && TRAIN_ARGS+=(--xdc-codec-clock "$XDC_CODEC_CLOCK")
    [ -n "$XDC_CODEC_LINK" ] && TRAIN_ARGS+=(--xdc-codec-link "$XDC_CODEC_LINK")
    [ -n "$XDC_CODEC_LINK_DARK" ] && TRAIN_ARGS+=(--xdc-codec-link-dark "$XDC_CODEC_LINK_DARK")
    [ -n "$XDC_CODEC_LINK_GAP" ] && TRAIN_ARGS+=(--xdc-codec-link-gap "$XDC_CODEC_LINK_GAP")
    [ -n "$XDC_CODEC_LINK_CATCHUP" ] && TRAIN_ARGS+=(--xdc-codec-link-catchup "$XDC_CODEC_LINK_CATCHUP")
    (( XDC_CODEC_LINK_AVG > 0 )) && TRAIN_ARGS+=(--xdc-codec-link-avg "$XDC_CODEC_LINK_AVG")
    [ -n "$XDC_CODEC_LINK_EXTRAP" ] && TRAIN_ARGS+=(--xdc-codec-link-extrap "$XDC_CODEC_LINK_EXTRAP")
    (( XDC_CODEC_LINK_EXTRAP_GAP == 2 )) && TRAIN_ARGS+=(--xdc-codec-link-extrap-gap 2)
    [ -n "$XDC_CODEC_LINK_MEXTRAP" ] && TRAIN_ARGS+=(--xdc-codec-link-mextrap "$XDC_CODEC_LINK_MEXTRAP")
    [ -n "$XDC_CODEC_LINK_HEXTRAP" ] && TRAIN_ARGS+=(--xdc-codec-link-hextrap "$XDC_CODEC_LINK_HEXTRAP")
    [ -n "$XDC_CODEC_SNAP" ] && TRAIN_ARGS+=(--xdc-codec-snap "$XDC_CODEC_SNAP")
    [ "$XDC_CODEC_BINS_EVERY" = 0 ] || TRAIN_ARGS+=(--xdc-codec-bins-every "$XDC_CODEC_BINS_EVERY")
    [ "$XDC_CODEC_BASIS_EVERY" = 1 ] || TRAIN_ARGS+=(--xdc-codec-basis-every "$XDC_CODEC_BASIS_EVERY")   # brief G4
    [ "$XDC_CODEC_LAGS" = 0 ] || TRAIN_ARGS+=(--xdc-codec-lags)   # brief G0
    [ "$XDC_CODEC_WIRE" = 0 ] || TRAIN_ARGS+=(--xdc-codec-wire "$XDC_CODEC_WIRE")   # brief T
    [ -z "$XDC_CODEC_WIRE_SCHEDULE" ] || TRAIN_ARGS+=(--xdc-codec-wire-schedule "$XDC_CODEC_WIRE_SCHEDULE")
    [ -z "$XDC_CODEC_WIRE_OPTS" ] || TRAIN_ARGS+=(--xdc-codec-wire-opts "$XDC_CODEC_WIRE_OPTS")   # brief T2
    [ "$XDC_CODEC_RC_EVERY" = 0 ] || TRAIN_ARGS+=(--xdc-codec-rc-every "$XDC_CODEC_RC_EVERY")
    [ "$XDC_CODEC_LEAN" = 0 ] || TRAIN_ARGS+=(--xdc-codec-lean)
fi
if [ -n "$XDC_ADAM" ] || [ "$XDC_ADAM_BENCH" = 1 ]; then
    TRAIN_ARGS+=(--xdc-adam-dir "$RUN_DIR/logs/xdc_codec" --xdc-adam-diag-every "$XDC_ADAM_DIAG_EVERY")
    [ -n "$XDC_ADAM" ] && TRAIN_ARGS+=(--xdc-adam "$XDC_ADAM")
    [ "$XDC_ADAM_EF" = 1 ] && TRAIN_ARGS+=(--xdc-adam-ef)
    [ "$XDC_ADAM_BENCH" = 1 ] && TRAIN_ARGS+=(--xdc-adam-bench)
    [ -n "$XDC_ADAM_LINK" ] && TRAIN_ARGS+=(--xdc-adam-link "$XDC_ADAM_LINK")
    [ "$XDC_ADAM_WIRE" = 0 ] || TRAIN_ARGS+=(--xdc-adam-wire "$XDC_ADAM_WIRE")   # brief T2
fi

if [ "${DRYRUN:-0}" = 1 ]; then
    NODES=1; PARTITION=debug; WALLTIME=00:15:00; NETLOG=0; NSYS=0; RESUBMIT=false; SUMMARIZE=0
    EXIT_MARGIN_MINS=0; EXIT_SIGNAL_SECS=0
    SCRIPT="$WORKDIR/logs/${JOB_NAME}.sbatch"
    # The dry run resolves the config for the real world size on a single node.
    export WORLD_SIZE=$WORLD
fi

################ Generate the self-contained sbatch ################
{
cat <<EOF
#!/bin/bash
#SBATCH --account=${SBATCH_ACCOUNT}
#SBATCH --partition=${PARTITION}
#SBATCH --time=${WALLTIME}
#SBATCH --job-name=${JOB_NAME}
#SBATCH --nodes=${NODES}
#SBATCH --ntasks-per-node=$([ "${DRYRUN:-0}" = 1 ] && echo 1 || echo 4)
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --output=${WORKDIR}/logs/%x-%j.log
#SBATCH --error=${WORKDIR}/logs/%x-%j.log
#SBATCH $([ "$MODE" = train ] && echo --requeue || echo --no-requeue)
#SBATCH --open-mode=append
$( (( EXIT_SIGNAL_SECS > 0 )) && echo "#SBATCH --signal=USR1@${EXIT_SIGNAL_SECS}" || echo "# no pre-limit signal (EXIT_SIGNAL_SECS=0)")
#
# Generated by launch.sh on $(date -Iseconds) -- self-contained, resubmittable as is.

################ Settings ################
WORKDIR=$(printf %q "$WORKDIR")
SRC=$(printf %q "$SRC")
SCRIPT_PATH=$(printf %q "$SCRIPT")
MODE=$MODE
EXP_NAME=$EXP_NAME
RUN_DIR=$(printf %q "$RUN_DIR")
IMAGE=$(printf %q "$IMAGE_DIR/$IMAGE_NAME")
CODE_ROOT=$(printf %q "$MBCSCS_IOPS/code")
CACHE_ROOT=$(printf %q "$CACHE_ROOT")
HF_HOME=$(printf %q "$HF_HOME")
MBRIDGE_COMMIT=$MBRIDGE_COMMIT
MLM_COMMIT=$MLM_COMMIT
NETLOG=$NETLOG
NETMON_INTERVAL=${NETMON_INTERVAL:-1}
NETMON_NVLINK_EVERY=${NETMON_NVLINK_EVERY:-5}
NSYS=$NSYS
NSYS_STEPS=$NSYS_STEPS
NSYS_RANKS=$NSYS_RANKS
NSYS_TRACE=$NSYS_TRACE
SUMMARIZE=$SUMMARIZE
RESUBMIT=$RESUBMIT
MAX_RESUBMITS=$MAX_RESUBMITS
EXCLUDE_FLAKY=$EXCLUDE_FLAKY
PATCHES=$(printf %q "$PATCHES")
CRASH_RETRIES=${CRASH_RETRIES:-2}
EXIT_MARGIN_MINS=$EXIT_MARGIN_MINS
EXIT_SIGNAL=$( (( EXIT_SIGNAL_SECS > 0 )) && echo USR1 || true)
TRAIN_ITERS=$STEPS
BATCH_SCHEDULE=$BATCH_SCHEDULE
FINAL_EVAL=${FINAL_EVAL:-$([ -n "${MAX_STEPS:-}" ] && echo 0 || echo 1)}
WANDB_PROJECT=$(printf %q "${WANDB_PROJECT:-}")
WANDB_ENTITY=$(printf %q "${WANDB_ENTITY:-}")
WANDB_MODE=$(printf %q "${WANDB_MODE:-}")
WANDB_ON=$([ -n "${WANDB_API_KEY:-}" ] && echo 1 || echo 0)
EOF
[ -n "${NCCL_DEBUG:-}" ] && echo "export NCCL_DEBUG=$NCCL_DEBUG"
[ -n "${NCCL_DEBUG_SUBSYS:-}" ] && echo "export NCCL_DEBUG_SUBSYS=$NCCL_DEBUG_SUBSYS"
[ -n "${WORLD_SIZE:-}" ] && echo "export WORLD_SIZE=$WORLD_SIZE RANK=0"
if [ -n "$SPLITPROBE" ]; then
    for v in SPLITPROBE_KS SPLITPROBE_RATIOS SPLITPROBE_FS SPLITPROBE_HEAD_BINS; do
        if [ -n "${!v:-}" ]; then echo "export $v=${!v}"; fi
    done
fi
printf 'TRAIN_ARGS=('; printf ' %q' "${TRAIN_ARGS[@]}"; printf ' )\n\n'
cat "$SRC/train/job_body.sh"   # = the working tree's, unless SRC_SNAPSHOT
} > "$SCRIPT"
chmod +x "$SCRIPT"
bash -n "$SCRIPT"

echo "Generated: $SCRIPT"
echo "  run dir: $RUN_DIR"
echo "  scripts: $SRC"
echo "  layout : nodes=$NODES world=$WORLD TP=$TP PP=$PP CP=$CP EP=$EP DP=$DP MBS=$MBS GBS=$GBS seq=$SEQ_LEN"
echo "  W&B project: ${WANDB_PROJECT:-none}"
echo "  logging: NETLOG=$NETLOG NSYS=$NSYS W&B=$([ -n "${WANDB_API_KEY:-}" ] && echo "on${WANDB_MODE:+ ($WANDB_MODE)}" || { [ "${WANDB_MODE:-}" = offline ] && echo "offline (no key)" || echo off; })"
echo "  exit   : $( (( EXIT_MARGIN_MINS > 0 )) && echo "save + exit at the first step end after Slurm end - ${EXIT_MARGIN_MINS} min" || echo "train.exit_duration_in_mins only"); $( (( EXIT_SIGNAL_SECS > 0 )) && echo "USR1 at Slurm end - ${EXIT_SIGNAL_SECS} s" || echo "no signal")"
# logs/<job>.sbatch is rewritten by every launch with the same name (5595680's rewrite with --time=02:00:00
# made a worker take 5593872's 2:10 limit for 2:00 and "extend" it to 2:06 with scontrol, which can only
# lower it). Each submitted job keeps its own copy, logs/<job>-<id>.sbatch.
ACTIVE=$(squeue -h -u "$USER" -n "$JOB_NAME" -o %i 2>/dev/null | paste -sd, - || true)
[ -n "$ACTIVE" ] && echo "  note   : job(s) $ACTIVE with this name are queued/running; their own scripts are" \
    "logs/${JOB_NAME}-<id>.sbatch (or \$RUN_DIR/logs/sbatch-<id>.sh), their live limit: squeue -j <id> -o '%l %e'"
if [ "${SUBMIT:-1}" = 1 ]; then
    FLAKY=$([ "$EXCLUDE_FLAKY" = 1 ] && "$WORKDIR/tools/flaky_nodes.sh" || true)
    [ -n "$FLAKY" ] && echo "  exclude: $(scontrol show hostnames "$FLAKY" | wc -l) nodes that recently dropped out of Slurm"
    OUT=$(sbatch ${FLAKY:+--exclude="$FLAKY"} ${DEPENDENCY:+--dependency="$DEPENDENCY"} "$SCRIPT") || { echo "$OUT"; exit 1; }
    echo "$OUT"
    JID=${OUT##* }
    if [[ $JID =~ ^[0-9]+$ ]]; then cp "$SCRIPT" "${SCRIPT%.sbatch}-$JID.sbatch"; fi
fi
