"""Unit tests of the patch set xdc-codec (emulated compressed cross-datacenter exchange of Muon gradients).

One node, two GPUs, one process per "datacenter":

    SNAP=<snapshot with muon-zero1,muon-spectral,xdc-codec> TEST=tests/test_xdc_codec.py NPROC=2 \
        sbatch --job-name=mbcscs-xdccodec-unit --no-requeue tests/run_dion_tests.sbatch

1. Building blocks: bins, basis (orthonormal, equal to the bench's Basis), dither variance, entropy
   and Newton-Schulz equal to the bench's, QKV split / merge, codec at a very fine rate = exact.
2. Real Muon (TensorParallelMuon): what the codec assumes (group["momentum"], opt.nesterov,
   state "momentum_buffer", M' = lerp(M, g, 1 - mu), orthogonalize input = lerp(g, M', mu)).
3. The glue end to end (fake bucket group, real Muon, both schemes, with and without error
   feedback, both datacenters over NCCL):
   decoded sums and momenta bitwise identical on both, the diagnostic exact sum = the all-reduce of
   the exact gradients, warm-up step exact, very fine rate = exact up to bf16, logs written, no
   mismatch flags.
4. Bits per value against the bench script on the same tensors (trace of run 5553596, steps
   492-497, window 494; one real matrix per process): E and B with the bench's (exact) state within
   5%; B with the in-loop state from decoded data reported (warning above 10%).
5. Timing per part (1024 x 3584, 1024 x 8224).
6. Two clocks (configure(..., clock="k:h:mode"), B + EF): (a) k = 1 burst (h 1 and 5) = plain B + EF
   bitwise (decoded sums, momenta, weights, every CSV column but the timings); clock off = the previous
   module (snapshot p-f5a3e8fb582d, loaded by path) bitwise, new columns acc2 = 0, send = 1; (b) 2:1:burst,
   4:1:hold, 2:5:hold, 8:1:burst: decoded sums, momenta and bases bitwise equal on both datacenters at every
   step, telescoping sum of pure messages = sum A - eps - acc, hold: sum of views + pending held bulk = sum
   of pure messages; (d) CSV bits = an independent count (send steps all bins, other steps head bins only),
   send column, acc2 = 0 exactly on send steps.
7. Two clocks against the replay (analysis/2026-12-22-codec-two-clock/scripts/twoclock.py, imported with
   this module as its xc): encode_two_clock = enc_t and two_clock_state = update_two bitwise on random
   spectral matrices (send / non-send, burst / hold, h 1 / 5; since 2026-12-24 also h 2 / 10 / 25 / 50); send
   without accumulator = _Part.encode (B).
8. Brief B, stage 1 (2026-12-24, analysis/2026-12-24-band-noise-baselines): (a) every new option off = the
   two-clock module (snapshot p-819623a7f9c5, sha256 3e62dabc..., loaded by path) bitwise for B1.4+EF, B0.35,
   E0.71 and the clocks 2:1:hold, 2:5:burst, 4:5:hold (decoded sums, momenta, weights at every step, every CSV
   column but the timings); (b) scheme N's encode_n on 2048 x 8192 per group T, U, M, L, W: injected energy
   = lambda |A|^2 within 1%, noise exactly 0 outside the group (and fwd(A_hat - A) outside the group at the
   fp32 rounding level), zero mean, lambda = 0 -> A_hat = A bitwise; (c) N in the glue: lambda = 0 = exact
   exchange bitwise (decoded sum = exact sum at every step, e_G = 0); T/U/M/L/W at 0.05 and T at 0.2:
   decoded sums, momenta, bases identical on both datacenters, injected lambda (eA2 / A2) within 25% of lambda
   (tiny matrices; the 1% test is (b)), bits 0;
   (d) clock heads 2, 10, 25, 50: parse_clock, and 2:2:hold, 4:10:hold, 4:25:burst, 8:50:hold in the glue with
   section 6's checks; (e) configure refuses N with EF, N with a clock, unknown groups, lambda < 0, a group
   with B.
9. Brief B, stage 2 (baselines S, K, R): (a) pure functions on synthetic parts: S = mean|X| sign(X), bits = an
   independent entropy count (+ the closed form h(p) for a part with a known sign share); K keeps exactly the k
   largest entries, as signed powers of two bracketing them, natural rounding unbiased (mean over 400 draws),
   bits = independent joint-symbol count and = N h(k/N) + k H(sign, exponent | kept) (chain rule); R = P P^T X up
   to the bf16 factors, converges to the top-r SVD projection under repeated steps on a fixed X, bits 16 r (m + n);
   (b) in the glue with error feedback (S, K:0.05, K:0.15, R:0.07): residual eps_t = A + eps_(t-1) - A_hat as
   sent, summed message errors = -(last residual), decoded sums and momenta identical on both datacenters, CSV
   bits = an independent count every step; configure refuses K / R fractions outside (0, 1].
10. Brief B, B3 (accounting): (a) bin_entropies: ent + TABLE used = entropy_per_bin, conditional <= marginal, 0
   when the symbols are a function of the dither bucket; (b) the arithmetic coder decodes its stream back to the
   symbols (per-bin contexts) and its size is the entropy term + < 0.1 % + 64 bits; (c) in the glue (B1.4 + EF,
   bins every 2 and coder every 3 coded steps; two clocks 2:5:hold with bins every step): per (step, kind) the bins
   CSV's bits summed over the bins = the main CSV's bits, head-only steps mark bins 0-3 sent only, shares finite,
   coder rows with stream >= entropy; (d) bins / coder / lean on: decoded sums, momenta, weights bitwise as without
   them, main CSV identical but the columns lean sets to nan; lean frees the shadow and the bias sums.
11. Link impairments (brief L1, 2026-12-25, configure(..., link="h:mode:pattern")): (a) parse_link / tags of the brief's
   runs, refusals (spec and configure); link_step: out:P:L exact, per:k = the clock's send steps, rand:p lost share within
   3 binomial s.e.; link_packets: pkt:p share within 3 s.e., deterministic, different between datacenters / steps / parts;
   packet_counts = the mask's per-bin counts, head always delivered without +h; encode_link send / head / pkt without
   losses = encode_two_clock bitwise, lost: message 0, pkt with losses: message = inv(C_hat S), undelivered = inv(C ~S);
   (b) in the glue (packets of 512 coefficients): 5:acc:per:2 = clock 2:5:burst bitwise over 6 coded steps (messages,
   eps, acc, decoded sums, momenta, weights, every CSV column); 5:acc:pkt:0 = B1.4 + EF bitwise (bits + 1 per packet);
   rand:0.5, out:6:3, pkt:0.3, pkt:0.3+h, out:6:3+h, rand:0.5+h in mode acc: sum of (message - A) = -(eps_T + acc_T);
   pkt:0.3, out:6:3, rand:0.5, out:6:3+h, pkt:0.3+h in mode drop: = -(eps_T + sum of dropped), CSV drop2 = |dropped|^2,
   acc 0; every run: decoded sums, momenta, bases identical on both datacenters every step, mismatch flags 0, step kinds
   identical on both (rand / out), a lost +h step sends exactly 0 (decoded Muon sums 0), CSV bits = an own count from
   the masks / kinds, CSV send = delivered bulk share, per-bin CSV bits + mask bits = main bits (bins every step).
12. Late bulk and dark-step hold (brief L2, 2026-12-25): (a) parse_link / link_tag / link_step for lag:d and lag:d+pkt:p,
   refusals (lag specs, dark='hold' without lost steps); encode_link split = without split bitwise (message, symbols,
   steps, eps input, undelivered), head piece = inv(C_hat S H), bulk piece = inv(C_hat S ~H) up to the bf16 pieces;
   (b) 5:acc:per:1 = B1.4 + EF bitwise (messages, eps, sums, momenta, weights, every CSV column incl. bits), so the
   reference run without the link is the exact control of the lag runs; lag 1 and 2: the bulk applied at n is the bulk
   piece of n - d bitwise (none before 1 + d), view = head_n + bulk_(n-d) and its bf16 as sent bitwise, residual = A +
   eps_(n-1) - the message as sent without lag bitwise every step, first coded step = per:1 bitwise (message, eps, bits),
   CSV bits = all bins, applied views + bulks in flight = sum of messages, sums / momenta / bases identical on both,
   flags 0; lag 1 + pkt 0.3: the same, sender as pkt + acc, telescoping, bits = own count from the masks;
   (c) dark 'step' = unset = the L1 module (code snapshot p-3f57c5239cc3, sha256 checked) bitwise for out:6:3+h,
   pkt:0.3, drop:rand:0.5+h (every L1 CSV column); hold on out:6:3+h with an AdamW parameter: hold_step() true exactly on
   the lost steps on both datacenters, weights / Muon momenta / Adam param, m, v and step count bitwise unchanged over a
   held step and changed on the others, CSV held column and held-step lines, the step after the outage sends the
   accumulated message, telescoping; (d) the real optimizer hooks (LayerWiseDistributedOptimizer, DistributedOptimizer
   .step_with_ready_grads on objects built without __init__) skip their inner step and return success exactly when
   hold_step() is true.
13. Gap steps restricted to the head (brief L3, 2026-12-25): (a) configure refuses gap='head' without steps without
   bulk (pkt, per:1, +h, no link) and gap values but full / head; gap_now per coded step for per:2, lag:2, out:6:3,
   lag:1+pkt, never with gap full; (b) gap unset = 'full' = the L2 module (code snapshot p-3eac97ee0b62, sha256 checked)
   bitwise for per:2, rand:0.5, out:6:3, lag:1 (every L2 CSV column), gap columns 0; (c) gap head on per:2, out:6:3,
   rand:0.5, lag:2, drop:out:6:3 against the same run with gap full: restricted exactly on the steps without bulk (the
   same on both datacenters), decoded sums, momenta and Muon's own update O bitwise as with full (every step), weights
   differ, every other CSV column equal; on a restricted step the update the optimizer adds = P_U O P_V computed from the
   basis' raw factors (U, Householder Q, signs; not Basis.fwd / inv), no component outside the head subspace, identical
   on both datacenters; on a step with bulk the update is O bitwise; CSV gapn / gapO2 / gapP2 = an own count; one
   gap-step line per restricted step.
14. Slow-link mode per:k+lag:d (brief L4, 2026-12-25): (a) parse_link / link_tag / link_step, refusals, gap_now
   restricted iff no bulk applied (n <= d or step n - d sent none) for (k, d) = (2, 1), (2, 2), (4, 1), (3, 2);
   (b) per:2, per:4 + gap head, lag:2 + gap head, lag:1+pkt:0.3 + gap head = the L3 module (code snapshot
   p-dd72c4b0fde9, sha256 checked) bitwise, every CSV column; (c) per:2+lag:1 (with and without gap head),
   per:2+lag:2, per:4+lag:1 (gap head), per:3+lag:2: the sender is per:k's (kinds, bulk piece only on send steps,
   head-only message = head piece), the bulk applied at n is the bulk piece sent at n - d bitwise (none otherwise),
   view and its bf16 bitwise, head + bulk piece = message, applied views + bulks in flight = sum of messages, sender
   telescoping, CSV bits / send = per:k's own count, coded steps 1..k bitwise per:k without lag (same state),
   restricted exactly on the steps without an applied bulk with P_U O P_V there and O bitwise elsewhere, sums /
   momenta / bases identical on both datacenters, flags 0.
15. Catch-up on bulk steps (brief L5, 2026-12-25): (a) parse_catchup (numbers > 0 since brief L6, auto, auto:<max>),
   refusals (<= 0, bad cap, non-numeric, infinite, without a link; gap head no longer needed); catchup_now per coded step for per:2+lag:1 auto, per:4 auto:2,
   per:4+lag:1 auto, rand:0.5 auto:4, per:2+lag:1 fixed 2: fixed c on bulk steps, auto = steps since the previous bulk
   step (k for per:k with and without lag, the run rule for rand), capped, 1 on the first bulk step, 0 on gap steps;
   (b) per:2+lag:1 gap head without the knob = the L4 module (code snapshot p-42ff3364a411, sha256 checked) bitwise,
   catch-up 1 = no knob bitwise; catch-up 2 on per:2+lag:1, auto on per:2 and per:4+lag:1, auto:2 on per:4, auto:4 on
   rand:0.5: CSV catchup = the expected factor every step; with the spies: bulk steps apply H + c (O - H) (H from the
   basis' raw factors), gap steps H, c = 1 steps O bitwise, identical on both datacenters; with catch-up 2 the decoded
   sums, momenta and O stay bitwise those of the run without it.
16. Delay tests (brief L6, 2026-12-25): (a) parse_link / link_tag / link_step for alllag:d and headlag:d, refusals (and
   gap head with headlag), the bulk-step rule (alllag:2 and lag:2 from n = 3, headlag every step) with catch-up 0.5
   exactly there; (b) alllag 1 / 2: the message applied at n = that of n - d bitwise, nothing before 1 + d (decoded sums
   exactly 0, momenta 0.95 x the previous), headlag 1 / 2: view = head_(n-d) + bulk_n bitwise (bulk alone before 1 + d);
   both: views and their bf16 bitwise, per:1's residual formula bitwise, first coded step bitwise per:1, bits all bins,
   applied views + pieces in flight = sum of messages, identical on both datacenters; (c) catch-up 0.5 on per:1 (no gap
   head): H + 0.5 (O - H) on every coded step, sums / momenta / O bitwise as per:1 without it, catch-up 1 = no knob
   bitwise; on lag:2: O bitwise on steps 1-2 (no bulk), H + 0.5 (O - H) from step 3; CSV catchup; (d) lag:1,
   per:2+lag:1 gap head catch-up 2, per:2 gap head catch-up auto, lag:1+pkt:0.3+h = the L5 module (code snapshot
   p-23adf5abf58c, sha256 checked) bitwise, every CSV column.
17. Own gradient now, the other datacenter's part late (brief L7, 2026-12-25): (a) parse_link / link_tag / link_step for
   own:d and own:inf, refusals (and own with gap head, catch-up, dark hold); (b) own:1, own:2, own:8 (13 steps), own:inf:
   rank 0 (A) puts a_n - a_(n-d)/2 (a_n before step 1 + d), rank 1 (B) puts b_hat_(n-d)/2 (0), bitwise against copies
   gathered from both ranks; the decoded sum = a_n + (b_hat_(n-d) - a_(n-d))/2 to the bf16 buffer's rounding; the total
   over the run = sum (a + b_hat)/2 up to the last d steps (own:inf: sum a, and the decoded sum = a_n exactly); per:1's
   residual formula bitwise, first coded step bitwise per:1, bits all bins; sums / momenta / bases identical on both
   datacenters, flags 0; (c) lag:1, alllag:1, per:1 catch-up 0.5 = the L6 module (capstor code snapshot p-09fc15b2feeb,
   sha256 checked) bitwise, every CSV column.
18. Two weight sets (brief L8, 2026-12-25): (a) parse_link / link_tag / link_step for own2:d (kind per, k 1: the exchange
   is per:1's), refusals (malformed specs; own2 with gap head, catch-up, dark hold; avg without own2 or not an integer
   >= 0); (b) own2:1, own2:2, own2:8 (13 steps) against per:1 with the same gradients (the glue's gradients do not depend
   on the weights): decoded sums, messages, residuals and every main-CSV column bitwise per:1's, bases identical on both
   datacenters, the shared proxy momentum = per:1's Muon momentum bitwise; Muon's input on each datacenter = x_n -
   x_(n-d) + g_hat_(n-d) (x_n for n <= d) bitwise from independent copies (times the clip factor on the clipped step,
   rel 1e-6 against float64), each datacenter's Muon momentum = lerp(M, its input, 1 - mu) bitwise, the applied total
   = sum g_hat up to n - d + the last d own gradients, the two totals differ by the last d own gradients; xdc_w rows
   (w2, wd2, wm2, wdist, wmove) = own count from the recorded weights, wd2 > 0 every coded step, weights and momenta
   differ between the datacenters; an Adam parameter whose gradient depends on each datacenter's own weights and is
   averaged stays bitwise equal on both; (c) own2:2 with avg 3: weights bitwise equal on both exactly right after the
   averaging steps, = the mean of the run without averaging's two weight sets at the first, momenta those of that run
   (not averaged), avg column, model params = averaged main params; (d) per:1, own:2, per:2+lag:1 gap head catch-up 2
   = the L7 module (capstor code snapshot p-c611ca2b34cb, sha256 checked) bitwise, every CSV column, no xdc_w CSV.
19. Own head now (brief L9, 2026-12-26): (a) parse_link / link_tag / link_step for ownhead:d (kind lag as own:d) and
   ownhead2:d (kind per, own2 = d), refusals (malformed specs; gap head, catch-up, dark hold; avg with ownhead);
   (b) ownhead:1, ownhead:2 (10 steps): A puts H_n(a_n) + a_hat_(n-d)/2 - H_(n-d)(a_(n-d)) and B b_hat_(n-d)/2, with H
   computed here from the basis' raw factors in float64 (not Basis.fwd / inv) and the messages gathered from both ranks;
   decoded sum = H_n(a_n) - H_(n-d)(a_(n-d)) + g_hat_(n-d) to bf16 rounding, total = sum g_hat up to n - d + the last d
   own heads; per:1's residual formula, first step and bits; sums / momenta / bases identical on both, flags 0;
   (c) ownhead2:1, ownhead2:2 against per:1: exchange and main CSV bitwise per:1's, proxy = per:1's momentum, Muon's
   input = the formula against the float64 heads, momenta = lerp of the input, totals and their difference, xdc_w rows,
   Adam parameter equal on both; ownhead2:1 avg 3 as own2's averaging checks; (d) xdc_h rows (head coefficients = the
   L-shaped count, |x|^2, |H(x)|^2, |H(a) - H(b)|^2, |H(g_hat)|^2, hdiff) = own count; h = 50 has more head coefficients
   than h = 5; (e) own:1, own2:1, alllag:1 = the L8 module (capstor code snapshot p-b26b3d14e72d, sha256 checked)
   bitwise, every CSV column and the xdc_w rows, no xdc_h CSV.
20. Later tail by rank (brief L10, 2026-12-26): (a) parse_link / link_tag for ownhead[2]:d1+tail:t:d2, the L9 patterns'
   parse and tags = the L9 module's, refusals (t <= h, d2 <= d1, t not a head size, malformed, +h, other modes; gap head,
   catch-up, dark hold); (b) (d1, t, d2) = (1, 25, 2), (1, 25, 8), (1, 50, 4) in both modes, H and T computed here from
   the basis' raw factors in float64: ownhead's two views ([a_hat/2 - T(a_hat)/2 - H(a)]_(n-d1) + [T(a_hat)/2]_(n-d2) + H_n
   (a_n) on A, the same without H on B), decoded sum = the formula to bf16 rounding, total up to the pieces in flight,
   per:1's residual formula, first step, bits, identical on both; ownhead2: exchange and main CSV = per:1's, Muon's input
   = H_n(x_n) + [g_hat - T(g_hat) - H(x)]_(n-d1) + [T(g_hat)]_(n-d2), momenta, totals and their difference, Adam equal;
   (c) ownhead:1, ownhead2:1 = the L9 module (capstor code snapshot p-febaa92fa550, sha256 checked) bitwise, every CSV
   column, xdc_w and xdc_h rows.
21. Extrapolated late piece (brief L12, 2026-12-26): (a) configure refuses extrap without lag:d / +tail, for negative /
   non-finite / non-numbers, with gap head or catch-up; extrap 0 = off; (b) lag:1, lag:2, lag:3 with kappa 1 and 2: view =
   head_n + B_(n-d) + kappa (B_(n-d) - B_(n-d-1)) (B_(n-d) alone at n = d + 1, head alone before) bitwise from the recorded
   bulk pieces, as sent its bf16 / 2, decoded sum to bf16 rounding, total = today's total + kappa (B_last - B_first),
   per:1's residual formula, identical on both; (c) ownhead:1+tail:25:2 kappa 1: both views with the late tail
   extrapolated, against H and T from the basis' raw factors in float64, decoded sum and telescoped total;
   ownhead2:1+tail:25:2 kappa 1: exchange = per:1's, Muon's input with the extrapolated tail; (d) lag:2 extrap 0,
   ownhead:1+tail:25:2, ownhead2:1+tail:25:2 extrap 0 = the L10 module (capstor code snapshot p-d3d51f0ec7df, sha256
   checked) bitwise, every CSV column, xdc_w / xdc_h rows.
22. Head and bulk late by different amounts (brief L13, 2026-12-26): (a) parse_link / link_tag / link_step for
   headlag:dh+lag:db, the other patterns parse as in L12, refusals (malformed; gap head; catch-up; hextrap without headlag,
   negative, nan, with catch-up; extrap on headlag:d), the split path vs alllag's path; (b) (dh, db) = (2, 1), (2, 2), (4,
   1), (3, 1) without and with kappa_h 1, (2, 1) with kappa_h 1 and kappa 1, headlag:2 with kappa_h 1: view = H_(n-dh) +
   kappa_h (H_(n-dh) - H_(n-dh-2)) + B_(n-db) + kappa (B_(n-db) - B_(n-db-1)) bitwise from the recorded head / bulk pieces
   (headlag:2+lag:2 without extrapolation: the message of n - 2, and = alllag:2 bitwise), as sent its bf16 / 2, decoded
   sum and telescoped total to bf16 rounding, per:1's residual formula, identical on both; (c) headlag:2, lag:1, alllag:2
   = the L12 module (capstor code snapshot p-b025a4ba8f50, sha256 checked) bitwise.
23. Momentum-slope extrapolation and the raw difference over two steps (brief L14, 2026-12-26): (a) configure refusals
   (mextrap without lag / headlag+lag / +tail, with extrap, non-numbers, gap head, catch-up; extrap_gap without extrap or
   other than 1, 2); (b) lag:2 and lag:4 with kappa_m 1 and 3, headlag:2+lag:2 with kappa_m 1: view = head + B_(n-d) +
   kappa_m (S_n - S_(n-1)) bitwise from the recorded pieces and an EMA computed here, S's start = the bulk of Muon's
   momentum after the warm-up step in the basis of step 1 (float64 from the basis factors), S bitwise the independent
   EMA; lag:2 and headlag:2+lag:1 with extrap 0.5:2: the raw difference over two steps bitwise; ownhead:1+tail:25:2 and
   ownhead2:1+tail:25:2 with kappa_m 1 against H, T and the EMA in float64; (c) lag:2, lag:2 extrap 1, headlag:2+lag:1
   extrap 1, ownhead:1+tail:25:2 extrap 1 = the L13 module (capstor code snapshot p-a7c74e4388c8, sha256 checked) bitwise.
24. Head from a snapshot of the first k microbatches (brief S5, 2026-12-27; part 2): run_link(micro=K) accumulates K
   microbatch gradients per step in the bf16 buffer and calls on_forward before every one (validation calls in between).
   (a) parse_snap, configure refusals (no per:1 / lag:d pattern, gap head, catch-up, extrapolations) and acceptance; the
   step's k: a phi with non-integer k stops the run, validation is ignored, K followed from step to step, a K changing
   within a step stops; the snapshot's reduce-scatter in an instance of two ranks (SUM, AVG) = the scaled copies' sum to
   bf16 rounding, the buffer untouched; refusals (reduction under way, main_grad outside the buffer, fp32 accumulation);
   a run without on_forward stops at the first coded exchange. (b) per:1 / lag:1 with snap 1:1 = per:1 / lag:1 bitwise
   (messages, eps, sums, momenta, weights, every CSV column but bits, bits to 1e-12); per:1 with 0.75:0.5 and 0.5:1, lag:1
   and lag:2 with 0.75:0.5, per:1 0.75:0.5 with K 4 -> 8: E = K / k x the test's own copy of the buffer after k microbatches
   bitwise (and the exact mean of the first k to bf16 accumulation), today's message and head piece re-encoded here from the
   recorded state bitwise, the snapshot head re-quantized here bitwise (symbols too), message as sent = message + (head_s -
   head piece) in bf16, eps = X - message, view (per:1) / head_s_n + bulk_(n-d) (lag), telescoped total, xdc_s rows (k, K, bits_snap +
   bits_rest = bits, hs2 and dk2 recomputed here); training's own gradient, the uncoded values and Adam bitwise as without
   the knob; the first coded step's message = per:1's; weights identical on both. (c) per:1 and lag:1, with and without
   microbatches = the L14 module (capstor code snapshot p-3cf1f31759dd, sha256 checked) bitwise.
25. Lean mode with lag:d (2026-12-27, 9B G1 / D2 on 4 nodes; part 1): (a) configure: lean takes h:acc:lag:d (h 5 / 1,
   d 1-3) and refuses every other link pattern and mode (drop, per, rand, out, pkt, lag+pkt, per+lag, alllag, headlag,
   headlag+lag, own, own:inf, own2, ownhead, ownhead2, +tail) and lag:d with gap head, catch-up, extrap, mextrap or snap,
   each of which configure accepts without lean. (b) 5:acc:lag:1, 5:acc:lag:2, 1:acc:lag:3 (9 steps, bins every 2, clip at
   step 4), lean against non-lean: decoded sums, momenta, weights, Muon's input, the view as sent, message, residual,
   head / bulk / late pieces, the pure messages' sum bitwise every step; main CSV identical but the six lean columns
   (nan), bits included; bins CSV identical but sig2 / nu2n (below); lag_checks on the lean run. acc and D_send hold nothing that is read: in
   the non-lean run acc is 0 after every exchange, and a non-lean run with acc and D_send set to NaN before every
   exchange and every optimizer step is bitwise the clean run (everything above, every CSV column but timings; bins CSV
   but sig2 / nu2n, which are within 1e-12: float64 CUDA index_add_ sums whose order varies from run to run, shown by
   the same non-lean configuration run twice; nu2 feeds noise_caps, caps and messages stayed identical). Lean
   keeps no acc / D_send, the late-bulk ring and the residual / previous gradient in pinned host memory, frees the
   symbols and the shard copies (psum included) after the step.
26. Scheme SB, scaled sign per rank bin in B's shared basis (brief F2, 2026-12-27; part 1): (a) with one bin and the
   identity basis SB = S bitwise (encode_sb against encode_s: message, symbols, scale; a _Part with one bin and the identity
   basis against an S part: message, symbols, bits, errors); (b) in a real basis (Basis.build of a spectral matrix), 8 bins:
   scales = mean |C_b| per bin (float64, boolean masks), symbols = sign(C), message in the basis = s_b sign(C), |A_hat - A|^2
   = the coefficient error, not above one-scale sign in the same basis (least squares per bin); (c) bits on a synthetic part
   with exactly 25 % negative coefficients in the basis = N h(0.25) + 2 TABLE + 8 SIDE = an independent count; (d)
   configure accepts SB with EF, refuses it with a clock, a link, bins_every, a noise group, alpha 0; (e) in the glue with
   error feedback (and once without): residual eps_t = A + eps_(t-1) - A_hat as sent, summed message errors = -(last
   residual), decoded sums, momenta and bases identical on both datacenters at every step, warm-up exact, CSV bits = an
   independent count (entropy of the signs + TABLE per used symbol + 8 SIDE) every step, mismatch flags 0.
   (d) since brief G2.3 (2026-12-28): configure accepts SB with bins_every (section 28); since G2.5 SB + EF with a clock
   (section 32).
27. Scheme X, the exact-gradient frame for the delay runs (brief G1.1, 2026-12-28; pure part 1, glue part 2): (a)
   configure accepts X with and without EF, with EF and the links h:acc:per:1, lag:1, lag:2, headlag:1, headlag:2,
   (bins_every: B, S, SB, X; E, N, K, R still refused, also section 10),
   alllag:1, headlag:2+lag:1, with bins_every; refuses it with a link without EF, mode drop, per:k (k >= 2), rand, pkt,
   out, own, own2, ownhead[2], +tail, lag+pkt, per+lag, with lean, gap head, catch-up, extrap, mextrap, hextrap, snap, a
   clock, a noise group, alpha 0, rc_every; N with a link, S with a link and S with rc_every still refused, B with
   headlag:1 accepted; x_link_ok. (b) encode_link_x: message = the coded input bitwise (a bf16 value), eps 0; head =
   inv(fwd(X) H) in bf16 bitwise, bulk = message - head; against B's encode_link with the quantizer replaced by the
   identity (same input and basis): head bitwise, message up to B's basis round trip in bf16; other step kinds refused;
   the part: encode = A, |A_hat - A|^2 0, bits / bits_lowmem / bits_link 0. (c) glue: X and X + EF without a link and X
   + EF + 5:acc:per:1 (link active, nothing late) = the glue's loop without the codec (run_plain) bitwise: decoded sums,
   momenta, weights at every step; decoded sum = the exact sum, bits / e_A / e_G / eps 0. 5:acc:lag:1, lag:2,
   headlag:1, headlag:2, alllag:1 (and per:1): message = 2 x own bitwise, eps 0; head = inv(fwd(X) H) in the step's
   encode basis (spy factors, the module's Basis) bitwise and within bf16 rounding of a float64 projection; view =
   head_n + bulk_(n-d) / head_(n-d) + bulk_n / message_(n-d) (fp32) and its bf16 / 2 as sent, bitwise; applied views +
   pieces in flight = sum of the exact gradients; encode basis = Basis.build(mu^2 M + (1 - mu^2) g_hat) of the previous
   step bitwise (as N); CSV bits / eA2 / eps2 0, send 1; sums, momenta, bases identical on both datacenters, mismatch
   flags 0. lag:1 and headlag:1 against B:1.4 + EF with the identity quantizer at the first coded step (same basis):
   head pieces bitwise, message and view up to B's round trip.
28. Per-bin error of the Muon input in the shadow N's basis (brief G2.3, 2026-12-28; part 2): bins_every 2 with S + EF,
   SB + EF, B1.4 + EF, X + EF + 5:acc:lag:1, X + EF: xdc_nb rows on coded steps 0, 2, 4 (one per kind and bin), values =
   the bins' counts, dN2 / N2 / dG2 / G2 = an independent float64 count (Muon's and the shadow's Nesterov inputs from the
   momenta before the step, g_hat, c and the exact sum recorded by a probe; full SVD of N*; boolean bins) within 1e-4
   of the kind's total; X without a link ~0; B's xdc_bins still written, none for S / SB.
29. Round-2 options off (brief G, 2026-12-28; part 1): B1.4 + EF, SB + EF, S + EF, B1.4 + EF + clock 2:5:hold, N:T:0.05
   (run_glue) and X + EF + 5:acc:lag:1 (run_link) = the stage-2 module (code snapshot p-7b3e662224cd, sha256 checked)
   bitwise (decoded sums, momenta, weights every step, every CSV column but timings); basis_every=1 = without it.
30. basis_every (brief G4; part 2): configure accepts K with B / SB / N (also lean), refuses it with a clock, a link,
   schemes S / X / E, K 0 / 2.0 / True; SB + EF and B1.4 + EF with K 3 over 8 steps: the basis of coded step t is the
   one rebuilt in state update 3 floor((t - 1) / 3) (the warm-up's for steps 1-3) bitwise, each refresh =
   Basis.build(mu^2 M + (1 - mu^2) g_hat) of that step bitwise, the basis changes at step 4, bases / sums / momenta
   identical on both datacenters, mismatch flags 0.
31. lags (brief G0; part 2): configure refuses lean; B1.4 + EF, SB + EF, X + EF + 5:acc:lag:1 over 6 steps: xdc_g rows
   every coded step and kind; G2, gg1 = <G_t, G_(t-1)>, gg2 = <G_t, G_(t-2)> = a float64 count from the exact sums a probe
   recorded (the warm-up's plain sum for gg1 at the first coded step, gg2 nan there) within 1e-9 of |G_t|^2; G2 = the
   main CSV's; lag-1 cosines in [-1, 1].
32. SB with two clocks (brief G2.5; pure part 1, glue part 2): encode_two_clock_sb: send step without acc, burst =
   encode_sb bitwise; non-send step: head scales = mean |C_b|, bulk scales 0, bulk = inv(C ~H) and inp = X - bulk bitwise,
   message in the basis = s_b sign(C) on the head; send step with acc, hold: inp = X + acc, scales of fwd(Y), message =
   head + bulk; bits of a head-only / send step = independent counts; configure (SB + EF + clock yes, without EF / with
   lean / S no). Glue: SB + EF + 1:5:burst = SB + EF bitwise (sums, momenta, weights, every CSV column but timings);
   2:5:hold, 2:5:burst, 4:5:hold through run_glue's clock checks (send pattern, telescoping, hold sums, bits = own
   count with SB's counting, send column, acc2 0 on send steps, bases identical on both datacenters).
33. Accuracy over a two-clock send period (2026-12-29; part 2): SB + EF and B1.4 + EF with 2:5:hold, with EF and with the
   residual zeroed before each exchange (no EF), 8 steps, periods (n, s, s+1) = (1, 2, 3), (3, 4, 5), (5, 6, 7): (a) the
   bulk is applied once in total (view_s + view_(s+1) = msg_s + msg_(s+1)); SB: bulk on s and s+1 = bulkm / 2 each, bulkm
   = inv(s_b sign(fwd(Y)) ~H) of the accumulated Y = X_s + acc_n with all bins' s_b = mean |C_b|, reproduced here; (b) SB:
   the head on every step = that step's own SB head; (c) e_clock = |msg_n + msg_s - Z| / |Z| (Z = the exact two-step
   input) = the reproduced arithmetic's error (SB), and against Z coded in one go in the send step's basis (ratio <= 1.5;
   numbers printed); (d) with EF the residual after the period = Z - applied messages.

XDC_TEST_PART=1/2 or 2/2 (tests/run_xdc_adam_tests.sbatch with PARALLEL=1 and TESTS entries tests/test_xdc_codec.py:1/2,
...:2/2, 2026-12-26, brief L13): only the sections of that part run (part 2 = PART2 below, part 1 = the others), with
the output directory suffixed -p1 / -p2; unset = all sections, as before.

Prints "CHECK PASS/FAIL ..." lines and "ALL PASSED" (exit 0) or "FAILED: ..." (exit 1).
"""

import importlib.util
import csv
import math
import os
import sys
import time
import zlib
from collections import defaultdict
from types import SimpleNamespace

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "analysis/2026-12-09-xdc-gradient-codec/scripts/xdc_codec_bench.py")
TRACE = "/capstor/scratch/cscs/yqin/mbcscs/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000"
STATS = "/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat"
PART = os.environ.get("XDC_TEST_PART", "")  # brief L13: "1/2" or "2/2" = a subset of the sections (see main); "" = all
OUT = os.path.join(ROOT, "logs", f"xdc-codec-unit-{os.environ.get('SLURM_JOB_ID', 'local')}" + (f"-p{PART[0]}" if PART else ""))
# the sections of part 2 (the long glue sections of briefs L3, L4, L6, the bench and the newest), about 40% of the time
PART2 = {"gap-pure", "gap-glue", "perlag-pure", "perlag-glue", "delay-pure", "delay-glue", "bench", "headdelay-pure",
         "headdelay-glue", "mextrap-pure", "mextrap-glue", "snap-pure", "snap-glue", "x-glue", "nbins-glue",
         "basis-every", "lags-glue", "sbclock-glue", "clock-acc"}
# the module before the two clocks (patch sha256 39a76457...; snapshot of 5598743 / 5604116)
OLD_MODULE = os.environ.get("XDC_OLD_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-f5a3e8fb582d/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
OLD_SHA256 = "f52ec80cf91b8476659be94c7a26cbd2c51955a6c7f9e877b60bc961ade9261d"
TWOCLOCK = os.path.join(ROOT, "analysis/2026-12-22-codec-two-clock/scripts")
# the two-clock module (patch sha256 9fab887a...; snapshot of 5690936), reference for "new options off" (section 8)
PREV_MODULE = os.environ.get("XDC_PREV_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-xdcclock/mb-c0e164ed2a_mlm-a0f793dfa4_p-819623a7f9c5/"
                             "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
PREV_SHA256 = "3e62dabcd09e05c9cb5f096c76e0e6dac62421da4336d0189635a4624107be2b"

dist.init_process_group("nccl")
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
DEV = torch.device("cuda", torch.cuda.current_device())
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

from megatron.core.optimizer import xdc_codec as X  # noqa: E402

spec = importlib.util.spec_from_file_location("xdc_codec_bench", BENCH)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

FAILS = []


def check(name, ok, detail=""):
    print(f"[r{RANK}] CHECK {'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    return float((a - b).double().norm() / b.double().norm().clamp_min(1e-300))


def spectral_matrix(m, n, seed, decay=3.0):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(m, m, generator=g, device=DEV))
    V, _ = torch.linalg.qr(torch.randn(n, m, generator=g, device=DEV))
    s = torch.logspace(0, -decay, m, device=DEV)
    return (U * s) @ V.T + 1e-4 * torch.randn(m, n, generator=g, device=DEV)


# ------------------------------------------------------------------------------------------------
# 1. Building blocks
# ------------------------------------------------------------------------------------------------


def test_blocks():
    for m, n in ((37, 90), (64, 64), (100, 300)):
        rb = X.rank_bins(m, DEV)
        cnt = torch.bincount(X.coef_bins(m, n, rb).flatten(), minlength=X.NB).tolist()
        check(f"bin counts {m}x{n}", cnt == X.bin_counts(m, n) and X.cuts_of(m) == bench.cuts_of(m), str(cnt))
    m, n = 96, 240
    N = spectral_matrix(m, n, 1)
    B = X.Basis.build(N)
    Xr = torch.randn(m, n, device=DEV)
    C = B.fwd(Xr)
    check("basis round trip", rel(B.inv(C), Xr) < 1e-5, f"{rel(B.inv(C), Xr):.1e}")
    check("basis U orthonormal", rel(B.U.T @ B.U, torch.eye(m, device=DEV)) < 1e-5)
    Uh, sh, Vh = bench.thin_svd(N)
    bb = bench.Basis(Uh, bench.full_v(Vh))
    d = rel(C, bb.fwd(Xr))
    check("basis = bench Basis(U, full_v(V))", d < 1e-4, f"coefficients differ by {d:.1e}")
    Cn = B.fwd(N)
    diag_share = float(torch.diagonal(Cn[:, :m]).double().pow(2).sum() / Cn.double().pow(2).sum())
    check("basis diagonalizes its matrix", diag_share > 1 - 1e-6, f"diagonal share {diag_share:.8f}")
    x = torch.randn(1_000_000, device=DEV)
    xh, _ = X.quantize(x, torch.tensor(0.3, device=DEV), X.make_gen(DEV, "dither"))
    ratio = float((xh - x).double().pow(2).mean() / (0.09 / 12))
    check("dither error variance = step^2/12", abs(ratio - 1) < 0.01, f"ratio {ratio:.4f}")
    q = torch.round(torch.randn(200, 300, device=DEV) * 3)
    bm = X.coef_bins(200, 300, X.rank_bins(200, DEV))
    e1, e2 = X.entropy_bits(q), bench.entropy_bits(q)
    e3, e4 = X.entropy_bits(q, bm, X.NB), bench.entropy_bits(q, bm, X.NB + 1)
    check("entropy = bench", abs(e1 - e2) < 1e-6 * e2 and abs(e3 - e4) < 1e-6 * e4, f"{e1:.1f}/{e2:.1f}, {e3:.1f}/{e4:.1f}")
    check("NS = bench", torch.equal(X.ns(N), bench.ns(N)))
    try:
        from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz as eo_ns

        Y = torch.randn(64, 256, device=DEV)
        d = rel(X.ns(Y), eo_ns(Y, steps=5, coefficient_type="quintic"))
        check("NS = emerging_optimizers.newton_schulz", d < 1e-2, f"{d:.1e}")
    except Exception as e:  # informative only
        print(f"[r{RANK}] INFO emerging_optimizers.newton_schulz not compared: {e}", flush=True)
    x = torch.randn(160, 64, device=DEV)
    qkv = [32, 32, 8, 8]
    parts = X.split_parts(x, qkv)
    ref = [p for _, p in bench.pieces(x, qkv)]
    ok = all(torch.equal(a, b) for a, b in zip(parts, ref)) and torch.equal(X.merge_parts(parts, qkv, x.shape), x)
    check("QKV split = bench pieces, merge = inverse", ok, str([tuple(p.shape) for p in parts]))
    # very fine rate = exact
    A = spectral_matrix(m, n, 2, decay=2.0)
    bmap = X.coef_bins(m, n, X.rank_bins(m, DEV))
    ones = torch.ones(X.NB, device=DEV)
    Ah, _, _ = X.encode_b(A, B, bmap, ones, torch.ones(1, device=DEV), torch.zeros(X.NB, device=DEV), 1e-4, X.make_gen(DEV, 1))
    Ae, _, _ = X.encode_e(A, 1e-4, X.make_gen(DEV, 2))
    check("B at alpha 1e-4 exact", rel(Ah, A) < 1e-3, f"{rel(Ah, A):.1e}")
    check("E at alpha 1e-4 exact", rel(Ae, A) < 1e-3, f"{rel(Ae, A):.1e}")


# ------------------------------------------------------------------------------------------------
# 2. Real Muon
# ------------------------------------------------------------------------------------------------


def make_muon(params, qkv_param=None, qkv=None):
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

    kw = dict(lr=1e-3, momentum=0.95, nesterov=True, weight_decay=0.0)
    if qkv_param is not None:
        kw.update(split_qkv=True, is_qkv_fn=lambda p: p is qkv_param, qkv_split_shapes=qkv)
    return TensorParallelMuon(params, **kw)


def test_muon():
    p = torch.nn.Parameter(torch.randn(64, 160, device=DEV))
    opt = make_muon([p])
    seen = []
    orig = opt.orthogonalize

    def spy(param, grad, **kw):
        seen.append(grad.clone())
        return orig(param, grad, **kw)

    opt.orthogonalize = spy
    g1, g2 = torch.randn(64, 160, device=DEV), torch.randn(64, 160, device=DEV)
    p.grad = g1
    opt.step()
    st = opt.state[p]
    check("Muon state has momentum_buffer", "momentum_buffer" in st, str(list(st.keys())))
    M1 = st["momentum_buffer"].clone()
    p.grad = g2
    opt.step()
    M2 = st["momentum_buffer"]
    check("Muon momentum = lerp(M, g, 1 - mu)", torch.equal(M2, torch.lerp(M1, g2, 0.05)), f"{rel(M2, torch.lerp(M1, g2, 0.05)):.1e}")
    check("Muon NS input = lerp(g, M', mu)", rel(seen[1], torch.lerp(g2, M2, 0.95)) < 1e-6, f"{rel(seen[1], torch.lerp(g2, M2, 0.95)):.1e}")
    grp = opt.param_groups[0]
    check("codec reads group['momentum'] and opt.nesterov", grp.get("momentum") == 0.95 and getattr(opt, "nesterov", None) is True,
          f"group keys {sorted(k for k in grp if k != 'params')}")
    check("Muon leaves p.grad unchanged", torch.equal(p.grad, g2))


# ------------------------------------------------------------------------------------------------
# 3. The glue end to end
# ------------------------------------------------------------------------------------------------

SHAPES = {
    "module.decoder.layers.0.mlp.linear_fc1.weight": (96, 256),
    "module.decoder.layers.0.mlp.linear_fc2.weight": (256, 96),
    "module.decoder.layers.1.self_attention.linear_qkv.weight": (160, 64),
}
QKV = [32, 32, 8, 8]
INTRA = None


def fake_model(ngroups=1):
    names = list(SHAPES)
    offs = []
    total = sum(r * c for r, c in SHAPES.values()) + 40  # padding at the end of the shard
    grad_data = torch.zeros(total, dtype=torch.bfloat16, device=DEV)
    models, mains, off = [], [], 8  # first 8 values: not a Muon parameter
    for name in names:
        r, c = SHAPES[name]
        mp = torch.nn.Parameter(torch.zeros(r, c, dtype=torch.bfloat16, device=DEV))
        mp.main_grad = grad_data[off : off + r * c].view(r, c)
        offs.append(off)
        off += r * c
        models.append(mp)
        torch.manual_seed(7)
        mains.append(torch.nn.Parameter(0.02 * torch.randn(r, c, device=DEV)))
    muon = make_muon(mains, mains[2], QKV)
    child = SimpleNamespace(optimizer=muon, float16_groups=[models], fp32_from_float16_groups=[mains])
    chunk = SimpleNamespace(
        named_parameters=lambda: list(zip(names, models)),
        ddp_config=SimpleNamespace(num_distributed_optimizer_instances=2),
    )
    opt = SimpleNamespace(chained_optimizers=[child], model_chunks=[chunk], distributed_optimizer_instance_id=RANK)
    bucket = SimpleNamespace(grad_data=grad_data, params_list=models)
    group = SimpleNamespace(
        buckets=[bucket],
        cached_grad_buffer_shard_list=[None],
        intra_distributed_optimizer_instance_size=1,
        intra_distributed_optimizer_instance_rank=0,
        inter_distributed_optimizer_instance_group=dist.group.WORLD,
        intra_distributed_optimizer_instance_group=INTRA,
    )
    if ngroups > 1:  # brief T2: the parameters in ngroups bucket groups, each a slice of the same buffer
        per = -(-len(names) // ngroups)
        group = []
        for i in range(0, len(names), per):
            a = 0 if i == 0 else offs[i]
            b = total if i + per >= len(names) else offs[i + per]
            group.append(SimpleNamespace(
                buckets=[SimpleNamespace(grad_data=grad_data[a:b], params_list=models[i : i + per])],
                cached_grad_buffer_shard_list=[None],
                intra_distributed_optimizer_instance_size=1,
                intra_distributed_optimizer_instance_rank=0,
                inter_distributed_optimizer_instance_group=dist.group.WORLD,
                intra_distributed_optimizer_instance_group=INTRA,
            ))
    return names, models, mains, muon, opt, group, grad_data


def same_on_both(x):
    xs = [torch.empty_like(x) for _ in range(WORLD)]
    dist.all_gather(xs, x.contiguous())
    return all(torch.equal(xs[0], y) for y in xs[1:])


def gradient(name, t, shape):
    """Shared signal (low rank + spectrum) plus this datacenter's own noise."""
    r, c = shape
    seed = zlib.crc32(f"{name}:{t}".encode()) % (2**31)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    U = torch.randn(r, 4, generator=g, device=DEV)
    V = torch.randn(4, c, generator=g, device=DEV)
    sig = U @ V / 4 + 0.3 * torch.randn(r, c, generator=g, device=DEV)
    g.manual_seed(seed + 1000 * (RANK + 1))
    return sig + 0.5 * torch.randn(r, c, generator=g, device=DEV)


def run_glue(spec_s, alpha, steps, tag, ef=False, clock=None, mod=None, record=None, group=None, extra=None):
    """clock: two clocks 'k:h:mode' (B + EF); mod: the codec module (default: the snapshot's); record: a list that
    gets (decoded sum, momenta, weights) after every step and the CSV rows at the end."""
    M = X if mod is None else mod
    out = os.path.join(OUT, tag)
    kw = {}
    if clock is not None:
        kw["clock"] = clock
    if group is not None:  # scheme N
        kw["group"] = group
    kw.update(extra or {})  # B3 options
    M.configure(spec_s, alpha, out, diag_every=2, gain_every=3, ef=ef, **kw)
    ck = X.parse_clock(clock)
    if ck is not None:
        M._codec.debug = {}
    names, models, mains, muon, opt, group, grad_data = fake_model()
    ok_sum = ok_mom = ok_exact = ok_warm = ok_resid = ok_basis = ok_dsend = True
    dec_exact = True  # decoded sum = exact sum at every step (scheme N at lambda 0)
    cum = None  # error feedback: sum over coded steps of (sent - own), units of A
    tel = {}  # two clocks, per matrix, float64 sums over coded steps: pure messages, A, views as applied, views before bf16
    exp_bits = defaultdict(float)  # two clocks: (step, kind) -> bits counted here (send: all bins, else head bins)
    full_bits = defaultdict(float)  # (step, kind) -> bits of all bins
    base_bits = defaultdict(float)  # baselines S / K / R: (step, kind) -> bits counted here
    for t in range(steps):
        M.set_step(100 + t)
        for name, mp in zip(names, models):
            mp.main_grad.copy_((gradient(name, t, mp.shape) / 2).to(torch.bfloat16))
        exact = grad_data.clone()
        dist.all_reduce(exact)
        entries = M._codec.entries
        old = [e.resid.to(DEV).clone() for e in entries] if ef and ck is None and entries is not None else None  # lean: host
        M.on_grad_sync(group, dist.ReduceOp.SUM)
        # the diagnostic exact sum of this step (lean frees the own / exact copies at the end of before_step)
        exact_now = next(iter(M._codec.recs.values())).exact.clone() if t >= 1 else None
        if ck is not None and entries is not None:  # coded step (t >= 1): n_coded = t - 1
            for e in entries:
                d = M._codec.debug[e.name]
                ok_dsend &= d["send"] == (t % ck[0] == 0)
                s = tel.setdefault(e.name, [torch.zeros(e.shape, dtype=torch.float64, device=DEV) for _ in range(4)])
                s[0] += d["msg"].double()
                s[1] += d["A"].double()
                s[2] += (e.slice(e.rec.view).float() * 2).double()
                s[3] += d["view"].double()
        if old is not None:  # eps_t = A + eps_{t-1} - A_hat as sent (bitwise as the codec computes it)
            if cum is None:
                cum = [torch.zeros(e.shape, device=DEV) for e in entries]
            for e, o, c in zip(entries, old, cum):
                A = e.slice(e.rec.own).float() * 2
                sent = e.slice(e.rec.view).float() * 2
                ok_resid &= torch.equal(e.resid.to(DEV), (A + o) - sent)
                c += sent - A
        dist.all_reduce(grad_data)
        clip = 0.8 if t == 4 else 1.0
        for mp, main in zip(models, mains):
            main.grad = mp.main_grad.float() * clip
        M.before_step(opt)
        if ck is not None and t >= 1 and not (extra or {}).get("lean"):  # bits counted independently (lean frees the symbols)
            hb = X.CLOCK_HEAD_BINS[ck[1]]
            for e in M._codec.entries:
                for p in e.parts:
                    bm = p.bmap()
                    H = bm <= hb
                    if spec_s == "SB":  # brief G2.5: one entropy of the signs sent (all / head) + SIDE per scale sent
                        allb = indep_bits(p.q) + X.SIDE * X.NB
                        head = indep_bits(p.q[H]) + X.SIDE * (hb + 1)
                    else:
                        allb = X.entropy_bits(p.q, bm, X.NB) + X.SIDE * X.NB
                        head = X.entropy_bits(p.q[H], bm[H], X.NB) + X.SIDE * (hb + 1)
                    exp_bits[(100 + t, p.kind)] += allb if t % ck[0] == 0 else head
                    full_bits[(100 + t, p.kind)] += allb
        if spec_s in ("S", "K", "R", "SB") and t >= 1 and ck is None:  # SB (brief F2): one side scalar per rank bin
            for e in M._codec.entries:
                for p in e.parts:
                    base_bits[(100 + t, p.kind)] += (16.0 * p.r * (p.m + p.n) if spec_s == "R"
                                                     else indep_bits(p.q) + X.SIDE * (X.NB if spec_s == "SB" else 1))
        muon.step()
        M.after_step(opt)
        ok_sum &= same_on_both(grad_data)
        ok_mom &= all(same_on_both(muon.state[p]["momentum_buffer"]) for p in mains)
        if ck is not None or spec_s == "SB":
            bases = [x for e in M._codec.entries for p in e.parts for x in (p.basis.U, p.basis.hh)]
            ok_basis &= same_on_both(X.int_checksum(bases, DEV))
        if record is not None:
            record.append((grad_data.clone(), [muon.state[p]["momentum_buffer"].clone() for p in mains],
                           [p.detach().clone() for p in mains]))
        dec_exact &= torch.equal(grad_data, exact)
        if t == 0:
            ok_warm &= torch.equal(grad_data, exact)
        else:
            ok_exact &= torch.equal(exact_now, exact)
    M.finish()
    if ck is not None:
        k, h, mode = ck
        cdc = M._codec
        tmax = hmax = vmax = 0.0
        for e in cdc.entries:
            s = tel[e.name]
            tmax = max(tmax, rel(s[1] - e.resid.to(DEV).double() - e.acc.double(), s[0]))
            if mode == "hold":
                pend = e.hold.double() * (cdc.hold_left / k)
                hmax = max(hmax, rel(s[3] + pend, s[0]))
                vmax = max(vmax, rel(s[2] + pend, s[0]))
        check(f"{tag}: send step iff (n_coded + 1) % k == 0", ok_dsend)
        check(f"{tag}: telescoping, sum of pure messages = sum A - eps - acc", tmax < 1e-3, f"max rel diff {tmax:.1e}")
        check(f"{tag}: bases bitwise identical on both datacenters (every step)", ok_basis)
        if mode == "hold":
            check(f"{tag}: hold, sum of views (fp32, before the bf16 buffer) + pending held bulk = sum of pure messages",
                  hmax < 1e-5, f"max rel diff {hmax:.1e}, hold_left {cdc.hold_left}")
            # the views go through the bf16 gradient buffer every step (relative rounding ~2^-9 per value and step)
            check(f"{tag}: hold, sum of applied views (bf16) + pending held bulk = sum of pure messages", vmax < 1e-2,
                  f"max rel diff {vmax:.1e}")
    if ef and ck is None:
        check(f"{tag}: residual update eps_t = A + eps_(t-1) - A_hat (as sent)", ok_resid and cum is not None)
        # telescoping: the coded steps' errors add up to minus the last residual (not sqrt(T) x)
        tel = max(rel(c, -e.resid.to(DEV)) for c, e in zip(cum, X._codec.entries))
        check(f"{tag}: summed message errors = -(last residual)", tel < 1e-4, f"max rel diff {tel:.1e}")
    check(f"{tag}: decoded sums bitwise identical on both datacenters", ok_sum)
    check(f"{tag}: momenta bitwise identical on both datacenters", ok_mom)
    check(f"{tag}: warm-up step exchanged exactly", ok_warm)
    check(f"{tag}: diagnostic exact sum = all-reduce of the exact gradients", ok_exact)
    path = os.path.join(out, f"xdc_r{RANK:03d}.csv")
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    check(f"{tag}: log written", len(rows) > 0 and {int(r["step"]) for r in rows} == set(range(101, 100 + steps)),
          f"{len(rows)} rows, steps {sorted({int(r['step']) for r in rows})}")
    if ck is not None:
        k = ck[0]
        sends = [(int(r["step"]) - 100) % k == 0 for r in rows]
        ok_col = all(float(r["send"]) == (1.0 if s else 0.0) for r, s in zip(rows, sends))
        check(f"{tag}: CSV send column", ok_col and any(sends) and (k == 1 or not all(sends)),
              f"{sum(sends)} send rows of {len(rows)}")
        ok_acc = all((float(r["acc2"]) == 0.0) == s for r, s in zip(rows, sends))
        check(f"{tag}: CSV acc2 = 0 exactly on send steps", ok_acc)
        if not (extra or {}).get("lean"):  # lean: its bits = non-lean's, checked by the CSV comparison
            berr = max(abs(float(r["bits"]) - exp_bits[(int(r["step"]), r["kind"])]) / exp_bits[(int(r["step"]), r["kind"])]
                       for r in rows)
            check(f"{tag}: CSV bits = own count (send steps: all bins; else head bins only)", berr < 1e-9, f"max rel diff {berr:.1e}")
            fewer = all(float(r["bits"]) < full_bits[(int(r["step"]), r["kind"])] for r, s in zip(rows, sends) if not s)
            check(f"{tag}: non-send steps count fewer bits than all bins", fewer)
    if spec_s == "SB":
        check(f"{tag}: bases bitwise identical on both datacenters (every step)", ok_basis)
    if spec_s in ("S", "K", "R", "SB") and rows and ck is None:  # with a clock (SB, G2.5) the clock's own count
        berr = max(abs(float(r["bits"]) - base_bits[(int(r["step"]), r["kind"])]) / base_bits[(int(r["step"]), r["kind"])]
                   for r in rows)
        check(f"{tag}: CSV bits = independent count every step", berr < 1e-9, f"max rel diff {berr:.1e}")
    if record is not None:
        record.append(rows)
    tot = defaultdict(float)
    for r in rows:
        for k in ("values", "bits", "eA2", "A2", "eG2", "G2", "eO2", "O2", "eps2", "acc2"):
            tot[k] += float(r.get(k, 0.0))
    flags = [float(r[k]) for r in rows for k in ("mom_mismatch", "basis_mismatch") if r[k] not in ("", "nan")]
    check(f"{tag}: no momentum / basis mismatch flags", all(f == 0 for f in flags) and len(flags) > 0, f"{len(flags)} flags")
    res = dict(
        bits=tot["bits"] / max(tot["values"], 1),
        eA=math.sqrt(tot["eA2"] / tot["A2"]) if tot["A2"] else float("nan"),
        eG=math.sqrt(tot["eG2"] / tot["G2"]) if tot["G2"] else float("nan"),
        eO=math.sqrt(tot["eO2"] / tot["O2"]) if tot["O2"] else float("nan"),
        eps=math.sqrt(tot["eps2"] / tot["A2"]) if tot["A2"] else float("nan"),
        acc=math.sqrt(tot["acc2"] / tot["A2"]) if tot["A2"] else float("nan"),
        lam=tot["eA2"] / tot["A2"] if tot["A2"] else float("nan"),
        dec_exact=1.0 if dec_exact else 0.0,
    )
    print(f"[r{RANK}] {tag}: " + ", ".join(f"{k} {v:.4f}" for k, v in res.items()), flush=True)
    return res


def test_glue():
    for s, a in (("B", 0.35), ("E", 0.71)):
        res = run_glue(s, a, 8, f"{s}{a}")
        check(f"{s}{a}: plausible rate and errors", 0.5 < res["bits"] < 8 and 0.01 < res["eG"] < 2 and res["eO"] == res["eO"],
              str(res))
    for s in ("B", "E"):
        res = run_glue(s, 1e-4, 4, f"{s}fine")
        check(f"{s} at alpha 1e-4: message exact", res["eA"] < 1e-3, f"e_A {res['eA']:.1e}")
        check(f"{s} at alpha 1e-4: decoded sum exact up to bf16", res["eG"] < 2e-2, f"e_G {res['eG']:.1e}")
        check(f"{s} at alpha 1e-4: update = shadow update", res["eO"] < 5e-2, f"e_O {res['eO']:.1e}")
        check(f"{s} without error feedback: no residual logged", res["eps"] == 0, f"eps {res['eps']}")
    # error feedback
    for s in ("B", "E"):
        res = run_glue(s, 1e-4, 4, f"{s}fine-ef", ef=True)
        # the message also carries the previous step's bf16 rounding residual
        check(f"{s} EF at alpha 1e-4: message = own gradient up to bf16", res["eA"] < 5e-3, f"e_A {res['eA']:.1e}")
        check(f"{s} EF at alpha 1e-4: residual at the bf16 level", 0 < res["eps"] < 5e-3, f"|eps|/|A| {res['eps']:.1e}")
        check(f"{s} EF at alpha 1e-4: decoded sum exact up to bf16", res["eG"] < 2e-2, f"e_G {res['eG']:.1e}")
        check(f"{s} EF at alpha 1e-4: update = shadow update", res["eO"] < 5e-2, f"e_O {res['eO']:.1e}")
    no_ef = run_glue("B", 1.4, 8, "B1.4")
    ef = run_glue("B", 1.4, 8, "B1.4ef", ef=True)
    check("B1.4ef: plausible rate and residual", 0.3 < ef["bits"] < 8 and 0.01 < ef["eps"] < 2, str(ef))
    # the dither correction of the caps keeps the rate of the capped B near the rate without EF
    check("B1.4ef: rate within 0.3 bits of B1.4 without EF", abs(ef["bits"] - no_ef["bits"]) < 0.3,
          f"{ef['bits']:.3f} vs {no_ef['bits']:.3f} bits/value")


# ------------------------------------------------------------------------------------------------
# 6. Two clocks in the glue
# ------------------------------------------------------------------------------------------------


def same_run(ra, rb):
    """Two run_glue records (without the rows): decoded sums, momenta and weights bitwise equal at every step."""
    return len(ra) == len(rb) and len(ra) > 0 and all(
        torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
        and all(torch.equal(x, y) for x, y in zip(a[2], b[2])) for a, b in zip(ra, rb))


def same_rows(ra, rb, fields):
    skip = ("sec_hook", "sec_opt")  # timings
    return len(ra) == len(rb) and len(ra) > 0 and all(r[c] == q[c] for r, q in zip(ra, rb) for c in fields if c not in skip)


def load_old_module():
    import hashlib

    if not os.path.exists(OLD_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(OLD_MODULE, "rb").read()).hexdigest()
    if sha != OLD_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_old", OLD_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_clock():
    # clock off = the module before the two clocks, bitwise (both code paths: B + EF, B, E)
    old, info = load_old_module()
    check("previous module loaded (clock-off comparison)", old is not None, f"{OLD_MODULE}: {info}")
    ref = None
    for s, a, ef in (("B", 1.4, True), ("B", 0.35, False), ("E", 0.71, False)):
        tag = f"{s}{a}{'ef' if ef else ''}"
        rn = []
        run_glue(s, a, 8, f"off-{tag}", ef=ef, record=rn)
        rows_n = rn.pop()
        if s == "B" and ef:
            ref = (rn, rows_n)
        ok_new = all(float(r["acc2"]) == 0.0 and float(r["send"]) == 1.0 for r in rows_n) and len(rows_n) > 0
        check(f"clock off {tag}: new columns acc2 = 0, send = 1", ok_new)
        if old is None:
            continue
        ro = []
        run_glue(s, a, 8, f"old-{tag}", ef=ef, mod=old, record=ro)
        rows_o = ro.pop()
        check(f"clock off {tag}: decoded sums, momenta, weights bitwise = previous module", same_run(rn, ro))
        check(f"clock off {tag}: CSV columns of the previous module identical (but timings)",
              same_rows(rows_n, rows_o, old.LOG_FIELDS) and tuple(X.LOG_FIELDS[:len(old.LOG_FIELDS)]) == tuple(old.LOG_FIELDS),
              f"{len(rows_n)} rows")
    # (a) k = 1 burst = B + EF bitwise
    for clock in ("1:1:burst", "1:5:burst"):
        rc = []
        run_glue("B", 1.4, 8, f"ck-{clock.replace(':', '')}", ef=True, clock=clock, record=rc)
        rows_c = rc.pop()
        check(f"clock {clock}: decoded sums, momenta, weights bitwise = B1.4 + EF", same_run(rc, ref[0]))
        check(f"clock {clock}: logged bits = B1.4 + EF", [r["bits"] for r in rows_c] == [r["bits"] for r in ref[1]] and len(rows_c) > 0)
        check(f"clock {clock}: every CSV column = B1.4 + EF (but timings)", same_rows(rows_c, ref[1], X.LOG_FIELDS))
    # (b), (d) slower clocks: 11 steps = 10 coded, so k = 8 sends once and hold ends with a pending held bulk
    for clock in ("2:1:burst", "4:1:hold", "2:5:hold", "8:1:burst"):
        res = run_glue("B", 1.4, 11, f"ck-{clock.replace(':', '')}", ef=True, clock=clock)
        # k = 8: one send in 10 coded steps, the other steps code the head only (rank 0 / ranks 0-4 here)
        check(f"clock {clock}: plausible rate and errors", 0.005 < res["bits"] < 8 and 0.01 < res["eG"] < 3 and res["eO"] == res["eO"],
              str(res))


# ------------------------------------------------------------------------------------------------
# 7. Two clocks against the replay (twoclock.py)
# ------------------------------------------------------------------------------------------------


def test_twoclock_replay():
    import warnings

    if TWOCLOCK not in sys.path:
        sys.path.insert(0, TWOCLOCK)
    import twoclock as tc  # noqa: E402  (it puts the 2026-12-15 scripts on sys.path and imports codec_detail)

    cd = tc.cd
    A14 = tc.A14
    NB = X.NB
    prev = torch.are_deterministic_algorithms_enabled()
    # noise_caps sums per bin with index_add_ (float64 atomics): deterministic mode so that nu^2 of two calls on the
    # same inputs is bitwise equal (the in-loop codec only needs the float32 caps / steps)
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for (m, n), seed in (((256, 512), 11), ((200, 448), 12)):
                for h in (1, 2, 5, 10, 25, 50):
                    hb = X.CLOCK_HEAD_BINS[h]
                    tag = f"{m}x{n} h{h}"
                    pm = X._Part(0, (m, n), "t", "B", DEV)
                    pr = X._Part(0, (m, n), "t", "B", DEV)
                    bmap = pm.bmap()
                    H = bmap <= hb
                    hbm = torch.arange(NB, device=DEV) <= hb
                    hd = dict(H=H, Hf=H.float(), nHf=(~H).float(), hbm=hbm)
                    ones = torch.ones(NB, dtype=torch.float64, device=DEV)
                    Nb = spectral_matrix(m, n, seed)
                    Np = spectral_matrix(m, n, seed + 1)
                    D = 0.05 * spectral_matrix(m, n, seed + 2, decay=1.0)
                    Ds = 0.1 * spectral_matrix(m, n, seed + 3, decay=1.0)
                    lvl = float(X.s64(D)) / (m * n)
                    dvar = torch.linspace(0.2, 1.5, NB, dtype=torch.float64, device=DEV) * lvl
                    dvs = torch.linspace(1.5, 0.2, NB, dtype=torch.float64, device=DEV) * 4 * lvl
                    zeros = torch.zeros(NB, dtype=torch.float64, device=DEV)
                    # warm-up (D_send None, no dither, fac = k), non-send (bulk from D_send, fac 1 and 4), send
                    cases = (("warm-up", zeros, None, None, 4.0, True), ("non-send", dvar, Ds, dvs, 1.0, True),
                             ("non-send fac 4", dvar, Ds, dvs, 4.0, False),
                             ("send", torch.where(hbm, dvar, dvs), None, None, 1.0, False),
                             ("non-send last", dvar, Ds, dvs, 1.0, True))
                    for ci, (lab, dv, dS, dvS, fac, meas) in enumerate(cases):
                        tc.update_two(X, pr, Nb, D, dv, dS, dvS, fac, hbm, Np, 0.0975, X.make_gen(DEV, "gain", seed, h, ci), meas)
                        X.two_clock_state(pm, Nb, D, dv, dS, dvS, fac, hbm, Np, 0.0975, X.make_gen(DEV, "gain", seed, h, ci), meas)
                        ok = all(torch.equal(getattr(pm, a), getattr(pr, a)) for a in ("cap", "nu2", "gains", "gbar"))
                        ok &= all(torch.equal(getattr(pm.basis, a), getattr(pr.basis, a)) for a in ("U", "hh", "tau", "d"))
                        check(f"state = update_two ({tag}, {lab}): cap, nu2, gains, gbar, basis bitwise", ok and float(pm.cap.max()) > 0,
                              f"cap {pm.cap.tolist()[:4]} gains {pm.gains.tolist()[:4]}")
                    if not float(pm.gains.max()) > 0:
                        check(f"state ({tag}): gains measured", False)
                    Xm = spectral_matrix(m, n, seed + 4, decay=2.0) + 0.02 * torch.randn(m, n, device=DEV)
                    acc = 0.5 * spectral_matrix(m, n, seed + 5, decay=1.5)
                    for mode in ("burst", "hold"):
                        for send, ac in ((False, None), (True, None), (True, acc)):
                            lab = f"{tag} {mode} {'send' if send else 'non-send'}{' +acc' if ac is not None else ''}"
                            key = (300, "t", 0, RANK)
                            r = tc.enc_t(X, pr, Xm, ac, send, "T", mode, X.make_gen(DEV, "xdc", *key), bmap, hd, hb, ones, True, True)
                            o = X.encode_two_clock(Xm, pm.basis, bmap, pm.gains, pm.gbar, pm.cap, A14, X.make_gen(DEV, "xdc", *key),
                                                   hb, send, ac, mode, torch.bfloat16)
                            qi = tc._qint(o["q"])
                            ok = torch.equal(o["msg"], r["Ah"]) and torch.equal(o["inp"], r["inp"]) and torch.equal(o["st"], r["st"])
                            ok_q = torch.equal(qi, r["q"])
                            if not send:
                                ok &= torch.equal(o["bulk"], r["bulk"]) and torch.equal(o["msg"], r["head"])
                            elif mode == "hold":
                                ok &= torch.equal(o["head"], r["head"]) and torch.equal(o["bulkm"], r["bulkm"])
                            bits = X.two_clock_bits(qi, bmap, hb, send)
                            per_bin = X.entropy_per_bin(qi, bmap) == cd.entropy_per_bin(qi, bmap)
                            # through _Part (what _Codec calls)
                            o2 = pm.encode_clock(Xm, Xm, A14, X.make_gen(DEV, "xdc", *key), hb, send, ac, mode, torch.bfloat16)
                            ok_part = torch.equal(o2["msg"], r["Ah"]) and pm.bits_clock(hb, send) == r["bits"]
                            ok_part &= torch.equal(pm.steps, r["st"]) and torch.equal(pm.q, r["q"])
                            check(f"encode = enc_t ({lab}): message, inp, steps{', bulk' if not send else ''}"
                                  f"{', head, bulkm' if send and mode == 'hold' else ''} bitwise", ok)
                            check(f"encode = enc_t ({lab}): symbols, bits, per-bin entropy", ok_q and bits == r["bits"] and per_bin,
                                  f"bits {bits:.1f} / {r['bits']:.1f}")
                            check(f"_Part.encode_clock / bits_clock = enc_t ({lab})", ok_part)
                            if send and ac is None and mode == "burst":  # k = 1: scheme B
                                Ah = pm.encode(Xm, "B", A14, X.make_gen(DEV, "xdc", *key))
                                okb = torch.equal(Ah.bfloat16().float(), o["msg"]) and torch.equal(pm.steps, o["st"])
                                okb &= torch.equal(pm.q, qi) and pm.bits("B") == bits
                                check(f"send without accumulator = _Part.encode B ({tag})", okb)
    finally:
        torch.use_deterministic_algorithms(prev)


# ------------------------------------------------------------------------------------------------
# 8. Brief B, stage 1: new options off = the two-clock module; scheme N; clock heads 2, 10, 25, 50
# ------------------------------------------------------------------------------------------------


def load_prev_module():
    import hashlib

    if not os.path.exists(PREV_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(PREV_MODULE, "rb").read()).hexdigest()
    if sha != PREV_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_p = importlib.util.spec_from_file_location("xdc_codec_prev", PREV_MODULE)
    mod = importlib.util.module_from_spec(spec_p)
    spec_p.loader.exec_module(mod)
    return mod, sha[:16]


def test_brief_b_off():
    """(a) every new option off = the two-clock module, bitwise."""
    prev, info = load_prev_module()
    check("two-clock module loaded (new options off comparison)", prev is not None, f"{PREV_MODULE}: {info}")
    if prev is None:
        return
    check("LOG_FIELDS = the two-clock module's + drop2, held, gapn, gapO2, gapP2, catchup (2026-12-25)",
          tuple(X.LOG_FIELDS) == tuple(prev.LOG_FIELDS) + ("drop2", "held", "gapn", "gapO2", "gapP2", "catchup"))
    for s, a, ef, clock, steps in (("B", 1.4, True, None, 8), ("B", 0.35, False, None, 8), ("E", 0.71, False, None, 8),
                                   ("B", 1.4, True, "2:1:hold", 11), ("B", 1.4, True, "2:5:burst", 11),
                                   ("B", 1.4, True, "4:5:hold", 11)):
        tag = f"{s}{a}{'ef' if ef else ''}{'-ck' + clock.replace(':', '') if clock else ''}"
        rn, rp = [], []
        run_glue(s, a, steps, f"bb-new-{tag}", ef=ef, clock=clock, record=rn)
        run_glue(s, a, steps, f"bb-prev-{tag}", ef=ef, clock=clock, mod=prev, record=rp)
        rows_n, rows_p = rn.pop(), rp.pop()
        check(f"new options off, {tag}: decoded sums, momenta, weights bitwise = two-clock module (every step)",
              same_run(rn, rp), f"{len(rn)} steps")
        check(f"new options off, {tag}: every CSV column = two-clock module (but timings)",
              same_rows(rows_n, rows_p, prev.LOG_FIELDS), f"{len(rows_n)} rows")


def test_noise_pure():
    """(b) encode_n on a 2048 x 8192 part: energy, support, mean; lambda = 0."""
    m, n, lam = 2048, 8192, 0.05
    A = spectral_matrix(m, n, 21, decay=2.0) + 0.05 * torch.randn(m, n, device=DEV, generator=torch.Generator(device=DEV).manual_seed(22))
    Nb = spectral_matrix(m, n, 23, decay=2.5)
    A2 = float(X.s64(A))
    for G, (lo, hi) in X.NOISE_GROUPS.items():
        p = X._Part(0, (m, n), "t", "N", DEV, group=G)
        p.basis.copy_(X.Basis.build(Nb))
        bm = p.bmap()
        gm = (bm >= lo) & (bm <= hi)
        key = (500, "t", 0, RANK)
        Ah, Z = X.encode_n(A, p.basis, gm.float(), p.n_g, lam, X.make_gen(DEV, "xdc", *key))
        Ah2 = p.encode(A, "N", lam, X.make_gen(DEV, "xdc", *key))
        z2 = float(X.s64(Z))
        e2 = float(p.err[0])
        out_z = float(Z[~gm].abs().max()) if bool((~gm).any()) else 0.0
        C = p.basis.fwd(Ah - A)
        leak = float(X.s64(C[~gm])) / max(float(X.s64(C[gm])), 1e-300) if bool((~gm).any()) else 0.0
        sd = math.sqrt(lam * A2 / p.n_g)  # rms of one coefficient's noise
        zmean = float(Z[gm].double().sum()) / (sd * math.sqrt(p.n_g))
        tag = f"N:{G} (bins {lo}-{hi}, {p.n_g} coefficients)"
        check(f"encode_n {tag}: |Z|^2 = lambda |A|^2 within 1%", abs(z2 / (lam * A2) - 1) < 0.01, f"ratio {z2 / (lam * A2):.4f}")
        check(f"encode_n {tag}: injected energy |A_hat - A|^2 (_Part.encode, err[0]) = lambda |A|^2 within 1%",
              abs(e2 / (lam * A2) - 1) < 0.01 and torch.equal(Ah, Ah2), f"ratio {e2 / (lam * A2):.4f}")
        check(f"encode_n {tag}: noise exactly 0 outside the group; fwd(A_hat - A) outside / inside < 1e-9",
              out_z == 0.0 and leak < 1e-9 and int(gm.sum()) == p.n_g, f"max |Z| outside {out_z}, leak {leak:.1e}")
        check(f"encode_n {tag}: zero mean (|sum Z| < 5 sd sqrt(n_G))", abs(zmean) < 5, f"sum / (sd sqrt n) {zmean:.2f}")
        check(f"encode_n {tag}: bits 0, steps untouched", p.bits("N") == 0.0 and float(p.steps.abs().max()) == 0.0)
        A0, _ = X.encode_n(A, p.basis, gm.float(), p.n_g, 0.0, X.make_gen(DEV, "xdc", *key))
        check(f"encode_n {tag}: lambda 0 -> A_hat = A bitwise", torch.equal(A0, A))
        del p, bm, gm, Ah, Ah2, Z, C, A0
    torch.cuda.empty_cache()


def test_noise_glue():
    """(c) scheme N in the glue."""
    for G in ("W", "T"):
        res = run_glue("N", 0.0, 6, f"N{G}0", group=G)
        # e_O: the shadow momentum takes the exact sum times the clip factor recomputed in float64 (step 104 clips by 0.8),
        # so it can differ from the run's momentum in the last bit even with an exact exchange
        check(f"N:{G}:0 = exact exchange: decoded sum = exact sum bitwise at every step, e_G = 0, e_O < 1e-5, bits 0",
              res["dec_exact"] == 1.0 and res["eG"] == 0.0 and res["eO"] < 1e-5 and res["bits"] == 0.0, str(res))
    for G, lam in (("T", 0.05), ("U", 0.05), ("M", 0.05), ("L", 0.05), ("W", 0.05), ("T", 0.2)):
        res = run_glue("N", lam, 8, f"N{G}{lam}", group=G)
        # tiny matrices (96 x 256 ...): a group may hold a few hundred coefficients, so the per-run ratio scatters by ~10%
        check(f"N:{G}:{lam}: injected lambda (sum eA2 / sum A2) within 25% of lambda, bits 0, no residual",
              abs(res["lam"] / lam - 1) < 0.25 and res["bits"] == 0.0 and res["eps"] == 0.0 and res["dec_exact"] == 0.0,
              str(res))


def test_clock_heads():
    """(d) clock heads 2, 10, 25, 50; (e) configure refusals."""
    ok = all(X.parse_clock(f"3:{h}:hold") == (3, h, "hold") for h in (1, 2, 5, 10, 25, 50))
    ok &= [X.CLOCK_HEAD_BINS[h] for h in (1, 2, 5, 10, 25, 50)] == [1, 2, 3, 4, 5, 6]
    try:
        X.parse_clock("2:3:hold")
        ok = False
    except ValueError:
        pass
    check("parse_clock: h 1, 2, 5, 10, 25, 50 -> last head bin 1, 2, 3, 4, 5, 6; h 3 refused", ok)
    for clock in ("2:2:hold", "4:10:hold", "4:25:burst", "8:50:hold"):
        res = run_glue("B", 1.4, 11, f"ck-{clock.replace(':', '')}", ef=True, clock=clock)
        check(f"clock {clock}: plausible rate and errors", 0.005 < res["bits"] < 8 and 0.01 < res["eG"] < 3 and res["eO"] == res["eO"],
              str(res))
    for kw, what in ((dict(scheme="N", alpha=0.05, group="T", ef=True), "N with error feedback"),
                     (dict(scheme="N", alpha=0.05, group="T", clock="2:5:hold"), "N with a clock"),
                     (dict(scheme="N", alpha=0.05, group="X"), "N with group X"),
                     (dict(scheme="N", alpha=0.05), "N without a group"),
                     (dict(scheme="N", alpha=-0.1, group="T"), "N with lambda < 0"),
                     (dict(scheme="B", alpha=1.4, group="T"), "a group with scheme B"),
                     (dict(scheme="Q", alpha=1.0), "scheme Q")):
        try:
            X.configure(**kw)
            check(f"configure refuses {what}", False)
        except ValueError:
            check(f"configure refuses {what}", True)
    X._codec = None


# ------------------------------------------------------------------------------------------------
# 9. Brief B, stage 2: baselines S, K, R
# ------------------------------------------------------------------------------------------------


def indep_bits(q):
    """Empirical entropy of integer symbols + TABLE per used symbol, counted with torch.unique on the CPU in float64
    (independent of X.entropy_bits)."""
    _, c = torch.unique(q.detach().cpu().long().flatten(), return_counts=True)
    c = c.double()
    return float(-(c * torch.log2(c / c.sum())).sum()) + X.TABLE * c.numel()


def h2(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def test_baselines_pure():
    g = torch.Generator(device=DEV).manual_seed(31)
    m, n = 256, 1024
    # S: scaled sign; a part with exactly 25 % negative entries has sign entropy h(0.25) per value
    A = torch.randn(m, n, device=DEV, generator=g)
    Ah, q, sc = X.encode_s(A)
    ok = torch.equal(Ah, torch.sign(A) * (A.double().abs().sum() / A.numel()).float()) and torch.equal(q, torch.sign(A))
    check("S: message = mean|X| sign(X)", ok, f"scale {float(sc):.4f}")
    B = A.abs() + 0.1
    B.view(-1)[: (m * n) // 4] *= -1
    p = X._Part(0, (m, n), "t", "S", DEV)
    Bh = p.encode(B, "S", 1.0, X.make_gen(DEV, "xdc", 1, "t", 0, RANK))
    want = m * n * h2(0.25) + 2 * X.TABLE + X.SIDE
    check("S: bits of a part with 25 % negative signs = N h(0.25) + 2 TABLE + SIDE", abs(p.bits("S") - want) < 1e-6 * want
          and abs(p.bits("S") - (indep_bits(p.q) + X.SIDE)) < 1e-6 * want, f"{p.bits('S'):.1f} vs {want:.1f}")
    check("S: err[0] = |A_hat - A|^2", abs(float(p.err[0]) - float(X.s64(Bh - B))) <= 1e-9 * float(X.s64(B)))
    # K: top-k with natural compression
    for frac in (0.05, 0.15):
        A = torch.randn(m, n, device=DEV, generator=g) * torch.logspace(0, -2, n, device=DEV)
        Ah, qk, emin, k = X.encode_k(A, frac, X.make_gen(DEV, "xdc", 2, "t", 0, RANK))
        nzm = Ah != 0
        thr = A.abs().flatten().kthvalue(m * n - k + 1).values
        okk = int(nzm.sum()) == k and k == round(frac * m * n) and bool((A.abs()[nzm] >= thr).all())
        a, v = A[nzm].abs().double(), Ah[nzm].abs().double()
        e = torch.log2(v)
        okp = bool((e == e.round()).all()) and bool((torch.sign(Ah[nzm]) == torch.sign(A[nzm])).all())
        okp &= bool(((v >= a / 2 * (1 - 1e-6)) & (v <= 2 * a * (1 + 1e-6))).all())
        check(f"K:{frac}: exactly k = {k} entries sent, the largest in magnitude", okk)
        check(f"K:{frac}: sent values are signed powers of two within a factor 2 of the entry", okp)
        # unbiased: mean of 400 independent roundings of the kept values
        acc = torch.zeros(k, dtype=torch.float64, device=DEV)
        idx = nzm.flatten().nonzero().squeeze(1)
        for s in range(400):
            Ahs, _, _, _ = X.encode_k(A, frac, X.make_gen(DEV, "unb", s))
            acc += Ahs.flatten()[idx].double()
        acc /= 400
        bias = float((acc - A.flatten()[idx].double()).norm() / A.flatten()[idx].double().norm())
        # each rounding has relative sd <= ~0.35, so the mean of 400 has ~0.02; a biased rounding would show ~0.1-0.3
        check(f"K:{frac}: natural rounding unbiased (|mean of 400 - X| / |X| over the kept entries < 0.03)", bias < 0.03, f"{bias:.4f}")
        p = X._Part(0, (m, n), "t", "K", DEV)
        p.encode(A, "K", frac, X.make_gen(DEV, "xdc", 2, "t", 0, RANK))
        bits = p.bits("K")
        ib = indep_bits(p.q) + X.SIDE
        # chain rule: H(symbols) = N h(k/N) + k H(sign, exponent | kept); tables and side counted separately
        _, cc = torch.unique(p.q[p.q != 0].cpu(), return_counts=True)
        cc = cc.double()
        hk = float(-(cc * torch.log2(cc / cc.sum())).sum())
        chain = (m * n) * h2(k / (m * n)) + hk + X.TABLE * (cc.numel() + 1) + X.SIDE
        check(f"K:{frac}: bits = independent joint count = positions N h(k/N) + values (chain rule)",
              abs(bits - ib) < 1e-6 * bits and abs(bits - chain) < 1e-6 * bits,
              f"{bits / (m * n):.4f} bits/value (positions {h2(k / (m * n)):.4f}, values {hk / (m * n):.4f})")
    # R: rank r with warm start
    m, n, frac = 128, 384, 0.07
    rr = round(frac * m)  # a clear spectral gap after rank rr, so that the power iteration converges in 30 steps
    Uq, _ = torch.linalg.qr(torch.randn(m, m, device=DEV, generator=g))
    Vq, _ = torch.linalg.qr(torch.randn(n, m, device=DEV, generator=g))
    sv = torch.cat([torch.linspace(1.0, 0.5, rr, device=DEV), 0.05 * torch.logspace(0, -2, m - rr, device=DEV)])
    A = (Uq * sv) @ Vq.T
    p = X._Part(0, (m, n), "t", "R", DEV)
    Ah = p.encode(A, "R", frac, X.make_gen(DEV, "xdc", 3, "t", 0, RANK))
    r = p.r
    Q0 = None
    okr = r == round(frac * m) and p.Qr.shape == (n, r) and p.bits("R") == 16.0 * r * (m + n)
    check("R: r = round(frac m), warm start n x r, bits = 16 r (m + n)", okr, f"r {r}, {p.bits('R') / (m * n):.3f} bits/value")
    for _ in range(30):  # repeated steps on the same X: the warm-started power iteration converges to the top-r subspace
        Q0 = p.Qr.clone()
        Ah = p.encode(A, "R", frac, X.make_gen(DEV, "xdc", 3, "t", 0, RANK))
    P = torch.linalg.qr(A @ Q0).Q
    proj = P @ (P.T @ A)
    U, S, Vh = torch.linalg.svd(A.double(), full_matrices=False)
    best = (U[:, :r] * S[:r]) @ Vh[:r]
    check("R: message = P P^T X up to the bf16 factors", rel(Ah, proj) < 1e-2, f"rel {rel(Ah, proj):.1e}")
    check("R: after 30 warm-started steps on a fixed X = its best rank-r approximation (to bf16)", rel(Ah.double(), best) < 1e-2,
          f"rel {rel(Ah.double(), best):.1e}")
    for kw, what in ((dict(scheme="K", alpha=0.0), "K with frac 0"), (dict(scheme="K", alpha=1.5), "K with frac 1.5"),
                     (dict(scheme="R", alpha=2.0), "R with frac 2")):
        try:
            X.configure(**kw)
            check(f"configure refuses {what}", False)
        except ValueError:
            check(f"configure refuses {what}", True)
    X._codec = None


def test_baselines_glue():
    for s, a in (("S", 1.0), ("K", 0.05), ("K", 0.15), ("R", 0.07)):
        res = run_glue(s, a, 8, f"{s}{a}ef", ef=True)
        check(f"{s}:{a} + EF: plausible rate and residual", 0.05 < res["bits"] < 20 and 0 < res["eps"] < 3 and res["eO"] == res["eO"],
              str(res))


# ------------------------------------------------------------------------------------------------
# 10. Brief B, B3: accounting additions
# ------------------------------------------------------------------------------------------------


def test_accounting_pure():
    g = torch.Generator(device=DEV).manual_seed(41)
    m, n = 256, 1024
    p = X._Part(0, (m, n), "t", "B", DEV)
    Nb = spectral_matrix(m, n, 42, decay=2.5)
    p.basis.copy_(X.Basis.build(Nb))
    A = spectral_matrix(m, n, 43, decay=2.0) + 0.02 * torch.randn(m, n, device=DEV, generator=g)
    p.encode(A, "B", 1.4, X.make_gen(DEV, "xdc", 7, "t", 0, RANK))
    bm = p.bmap()
    u = torch.rand((m, n), generator=X.make_gen(DEV, "xdc", 7, "t", 0, RANK), device=DEV, dtype=torch.float32) - 0.5
    ent, used, entc, usedc = X.bin_entropies(p.q, bm, u)
    epb = X.entropy_per_bin(p.q, bm)
    ok = all(abs(ent[b] + X.TABLE * used[b] - epb[b]) <= 1e-9 * max(epb[b], 1) for b in range(X.NB))
    check("bin_entropies: ent + TABLE used = entropy_per_bin (every bin)", ok)
    check("bin_entropies: conditional on the dither <= marginal (every bin)", all(entc[b] <= ent[b] + 1e-6 for b in range(X.NB)),
          f"bits/value marginal {sum(ent) / (m * n):.4f}, conditional {sum(entc) / (m * n):.4f}")
    bk = ((u.double() + 0.5) * X.DITHER_BUCKETS).floor().clamp(0, X.DITHER_BUCKETS - 1).long()
    _, _, entd, _ = X.bin_entropies(bk.to(torch.int32) - 3, bm, u)
    check("bin_entropies: symbols = function of the dither bucket -> conditional entropy 0", max(entd) == 0.0, f"{max(entd)}")
    # lean's low-memory count: the same number as entropy_bits (row chunks; dense and unique paths; with and without bins)
    qw = p.q.clone()
    qw[0, 0], qw[1, 1] = 2**25, -(2**25)  # symbol range > 2**26: the unique path
    pairs = ((X.entropy_bits(p.q, bm, X.NB), X.entropy_bits_lowmem(p.q, p.rb, X.NB, rows=7)),
             (X.entropy_bits(p.q), X.entropy_bits_lowmem(p.q, rows=13)),
             (X.entropy_bits(qw, bm, X.NB), X.entropy_bits_lowmem(qw, p.rb, X.NB, rows=50)),
             (X.entropy_bits(qw), X.entropy_bits_lowmem(qw, rows=33)))
    check("entropy_bits_lowmem = entropy_bits exactly (B with bins, E, both on the dense and the unique path)",
          all(a == b for a, b in pairs), str([(round(a, 3), round(b, 3)) for a, b in pairs]))
    check("_Part.bits_lowmem = _Part.bits (B)", p.bits_lowmem("B") == p.bits("B"))
    lw = X.bin_entropies_lowmem(p.q, p.rb, u, rows=9)
    check("bin_entropies_lowmem = bin_entropies exactly (marginal, used, conditional, used pairs)",
          lw == (ent, used, entc, usedc))
    # arithmetic coder on B's symbols with per-bin contexts
    sym, ctx = p.q.long().flatten().tolist(), bm.flatten().tolist()
    tables = X.rc_tables(sym, ctx)
    t0 = time.time()
    bits = X.range_encode(sym, ctx, tables)
    t_enc = time.time() - t0
    back = X.range_decode(bits, ctx, tables)
    over = len(bits) - sum(ent)
    check("arithmetic coder: decode(encode(symbols)) = symbols (per-bin contexts)", back == sym, f"{len(sym)} symbols")
    check("arithmetic coder: stream = entropy term + < 0.1 % + 64 bits", 0 <= over <= 1e-3 * sum(ent) + 64,
          f"stream {len(bits)} bits, entropy {sum(ent):.1f}, over {over:.1f}; encode {t_enc:.2f} s for {len(sym)} symbols")
    ws = [0, 0, 5, -7, 0, 0, 0, 3] * 50
    wt = X.rc_tables(ws, [0] * len(ws))
    check("arithmetic coder: round trip on a small skewed stream", X.range_decode(X.range_encode(ws, [0] * len(ws), wt), [0] * len(ws), wt) == ws)
    for kw, what in ((dict(scheme="E", alpha=0.7, bins_every=2), "bins_every with scheme E"),
                     (dict(scheme="B", alpha=1.4, rc_every=-1), "rc_every < 0")):
        try:
            X.configure(**kw)
            check(f"configure refuses {what}", False)
        except ValueError:
            check(f"configure refuses {what}", True)
    X._codec = None


def read_csv(tag, name):
    path = os.path.join(OUT, tag, f"{name}_r{RANK:03d}.csv")
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def test_accounting_glue():
    # (c) bins and coder rows against the main CSV
    for tag, clock, be, re_, steps in (("acc-B1.4ef", None, 2, 3, 9), ("acc-ck25h", "2:5:hold", 1, 2, 9)):
        res = run_glue("B", 1.4, steps, tag, ef=True, clock=clock, extra=dict(bins_every=be, rc_every=re_))
        main = {(int(r["step"]), r["kind"]): float(r["bits"]) for r in read_csv(tag, "xdc")}
        sends = {int(r["step"]): float(r["send"]) for r in read_csv(tag, "xdc")}
        brows = read_csv(tag, "xdc_bins")
        bsum = defaultdict(float)
        okf, ok_sent = True, True
        for r in brows:
            bsum[(int(r["step"]), r["kind"])] += float(r["bits"])
            v = float(r["values"])
            if v > 0:
                okf &= math.isfinite(float(r["nu2n"]) / max(float(r["sig2"]), 1e-300)) and 0 <= float(r["capped"]) <= v
                okf &= float(r["entc"]) <= float(r["ent"]) + 1e-6
            if clock is not None and sends.get(int(r["step"])) == 0.0:
                ok_sent &= float(r["sent"]) == (1.0 if int(r["bin"]) <= 3 else 0.0)
        want_steps = {100 + t for t in range(1, steps) if (t - 1) % be == 0}
        got_steps = {int(r["step"]) for r in brows}
        err = max((abs(bsum[k] - main[k]) / main[k] for k in bsum), default=1.0)
        check(f"{tag}: bins CSV on coded steps n_coded % {be} == 0", got_steps == want_steps, f"{sorted(got_steps)}")
        check(f"{tag}: bins CSV bits summed over the bins = main CSV bits (every step, kind)", err < 1e-9 and len(bsum) > 0,
              f"max rel diff {err:.1e}, {len(bsum)} (step, kind)")
        check(f"{tag}: noise share finite, capped <= values, conditional <= marginal", okf)
        if clock is not None:
            check(f"{tag}: head-only steps: bins 0-3 sent, the rest not", ok_sent)
        rc = read_csv(tag, "xdc_rc")
        okr = len(rc) > 0 and all(float(r["ent_bits"]) <= float(r["rc_bits"]) <= 1.001 * float(r["ent_bits"]) + 64 for r in rc)
        check(f"{tag}: arithmetic coder rows every {re_} coded steps, stream within entropy + 0.1 % + 64 bits", okr,
              "; ".join(f"step {r['step']}: {float(r['rc_bits']):.0f} / {float(r['ent_bits']):.0f} bits, {float(r['sec']):.2f} s" for r in rc[:3]))
    # (d) the accounting does not touch training; lean frees the shadow and the bias sums
    ref, r_b, r_l = [], [], []
    run_glue("B", 1.4, 8, "acc-ref", ef=True, record=ref)
    run_glue("B", 1.4, 8, "acc-on", ef=True, record=r_b, extra=dict(bins_every=1, rc_every=2))
    run_glue("B", 1.4, 8, "acc-lean", ef=True, record=r_l, extra=dict(lean=True))
    rows_ref, rows_b, rows_l = ref.pop(), r_b.pop(), r_l.pop()
    check("bins + coder on: decoded sums, momenta, weights bitwise as without", same_run(ref, r_b))
    check("bins + coder on: main CSV identical (but timings)", same_rows(rows_ref, rows_b, X.LOG_FIELDS))
    check("lean: decoded sums, momenta, weights bitwise as without", same_run(ref, r_l))
    nanc = ("eO2", "O2", "dM2", "M2", "bS2", "b1_2")
    keep = [c for c in X.LOG_FIELDS if c not in nanc]
    ok_nan = all(r[c] == "nan" for r in rows_l for c in nanc if c != "b1_2") and all(r["b1_2"] == "nan" for r in rows_l)
    check("lean: main CSV identical but eO2, O2, dM2, M2, bS2, b1_2 (nan)", same_rows(rows_ref, rows_l, keep) and ok_nan)
    cdc = X._codec
    freed = all(e.mstar is None and all(p.bias_s is None and p.bias_1 is None for p in e.parts) for e in cdc.entries)
    check("lean: no shadow momentum, no bias sums allocated", freed)
    host = all(e.resid.device.type == "cpu" and e.resid.is_pinned() and e.ghat.device.type == "cpu" and e.ghat.is_pinned()
               and all(p.q is None for p in e.parts)
               for e in cdc.entries) and all(r.own is None and r.msg is None and r.exact is None for r in cdc.recs.values())
    check("lean: residual and previous gradient in pinned host memory; symbols, shard copies freed after the step", host,
          f"residual transfers {cdc.t_host:.3f} s")
    # lean with the two clocks (hold): same as non-lean, bitwise
    rc_, rl_ = [], []
    run_glue("B", 1.4, 9, "acc-ck25h-ref", ef=True, clock="2:5:hold", record=rc_)
    run_glue("B", 1.4, 9, "acc-ck25h-lean", ef=True, clock="2:5:hold", record=rl_, extra=dict(lean=True))
    rows_c, rows_l2 = rc_.pop(), rl_.pop()
    check("lean with clock 2:5:hold: decoded sums, momenta, weights bitwise as without", same_run(rc_, rl_))
    check("lean with clock 2:5:hold: main CSV identical but the six lean columns (bits included)", same_rows(rows_c, rows_l2, keep))
    X._codec = None


# ------------------------------------------------------------------------------------------------
# 4. Bits per value against the bench on the same tensors
# ------------------------------------------------------------------------------------------------


def tload(path):
    try:
        return torch.load(path, map_location="cpu", mmap=True)
    except Exception:
        return torch.load(path, map_location="cpu")


def test_bench():
    if not os.path.isdir(TRACE):
        check("trace available", False, TRACE)
        return
    mu = bench.MU
    L, e0 = list(range(492, 498)), 494
    f0 = tload(f"{TRACE}/g_s000492_i0_r000.pt")
    f1 = tload(f"{TRACE}/g_s000492_i1_r004.pt")
    names = list(f0["names"])
    check("trace ranks 0 / 4 hold the same matrices", names == list(f1["names"]))
    qkv = dict(zip(names, f0.get("is_qkv", [False] * len(names))))
    want = "linear_fc2" if RANK == 0 else "out_proj"
    pick = next((nme for nme in names if want in nme and not qkv[nme]), names[RANK])
    clip = bench.load_clip(STATS)
    gs = {}
    for t in L:
        a = tload(f"{TRACE}/g_s{t:06d}_i0_r000.pt")["own"][pick]
        b = tload(f"{TRACE}/g_s{t:06d}_i1_r004.pt")["own"][pick]
        gs[t] = [a.to(DEV).float(), b.to(DEV).float()]
    cs = {t: clip.get((t, pick), 1.0) for t in L}
    Mt = tload(f"{TRACE}/m_s000498_r000.pt")["momentum"][pick].to(DEV).float()
    Mfull = {}
    for t in reversed(L):
        Mt = (Mt - (1 - mu) * cs[t] * (gs[t][0] + gs[t][1]) / 2) / mu
        Mfull[t] = Mt
    data = {}
    for t in L:
        tr = [gs[t][0], gs[t][1], Mfull[t]]
        if tr[0].shape[0] > tr[0].shape[1]:
            tr = [x.T for x in tr]
        data[t] = tuple(x.contiguous() for x in tr) + (cs[t],)
    m, n = data[L[0]][0].shape
    kind = bench.kind_of(pick)
    acc = defaultdict(lambda: [0.0] * 9)
    t0 = time.time()
    bench.run_part(data, L, max(m, n), kind, pick, e0, DEV, acc, [], [], alphas=(0.35, 0.71), schemes=("B", "E"),
                   medium_floor=False)
    evals = L[2:]

    def bench_rate(scheme, alpha):
        v = [acc[(e0, t, kind, scheme, f"{alpha:.6g}")] for t in evals]
        return sum(x[2] for x in v) / sum(x[1] for x in v), math.sqrt(sum(x[3] for x in v) / sum(x[5] for x in v))

    print(f"[r{RANK}] bench on {pick} ({m}x{n}): {time.time() - t0:.1f} s", flush=True)
    G = {t: (data[t][0] + data[t][1]) / 2 for t in L}
    N = {t: bench.nest(data[t][2], data[t][3], G[t]) for t in L}
    O = {t: X.ns(N[t]) for t in L}
    nvals = X.bin_counts(m, n)
    rb = X.rank_bins(m, DEV)
    bmap = X.coef_bins(m, n, rb)

    def d_noise2(t):
        A, B, M, c = data[t]
        return (X.s64(X.ns(bench.nest(M, c, A)) - O[t]) + X.s64(X.ns(bench.nest(M, c, B)) - O[t])) / 2

    def code_both(p, t, scheme, alpha, tag):
        A, B, M, c = data[t]
        out, bits = [], 0.0
        for dc, Y in (("A", A), ("B", B)):
            Yh = p.encode(Y, scheme, alpha, X.make_gen(DEV, tag, t, dc))
            bits += p.bits(scheme) / 2
            out.append((Yh, p.steps.clone()))
        Gh = (out[0][0] + out[1][0]) / 2
        eO2 = X.s64(X.ns(bench.nest(M, c, Gh)) - O[t])
        return Gh, out, bits, eO2

    # E: no state
    p = X._Part(0, (m, n), kind, "E", DEV)
    bits = vals = 0.0
    for t in evals:
        _, _, b, _ = code_both(p, t, "E", 0.71, "E")
        bits += b
        vals += m * n
    ours, ref = bits / vals, bench_rate("E", 0.71)[0]
    check(f"E 0.71 bits/value = bench ({pick})", abs(ours / ref - 1) < 0.05, f"ours {ours:.4f}, bench {ref:.4f}")

    # B with the bench's state: basis from the exact previous gradient, gains of the previous
    # step from exact data, caps from the exact previous (A - B) / 2
    p = X._Part(0, (m, n), kind, "B", DEV)
    basis = {}
    for t in L[1:]:
        A, B, M, c = data[t]
        basis[t] = X.Basis.build(bench.nest(M, c, G[t - 1]))
    gains = {}
    for t in L[1:-1]:
        A, B, M, c = data[t]
        nu2 = X.bin_mean_squares(basis[t].fwd(A - G[t]), bmap, nvals)
        gains[t] = X.measure_gains(N[t], (1 - mu * mu) * c, basis[t], bmap, nvals, nu2, X.make_gen(DEV, "g", t))
    bits = vals = eO2 = dn2 = 0.0
    for t in evals:
        p.basis.copy_(basis[t])
        g, gbar = gains[t - 1]
        p.gains.copy_(g)
        p.gbar.copy_(gbar)
        capnu2 = X.bin_mean_squares(basis[t].fwd((data[t - 1][0] - data[t - 1][1]) / 2), bmap, nvals)
        p.cap.copy_((12 * capnu2).sqrt().float())
        _, _, b, e = code_both(p, t, "B", 0.35, "Bb")
        bits += b
        vals += m * n
        eO2 += float(e)
        dn2 += float(d_noise2(t))
    ours, (ref, ref_q) = bits / vals, bench_rate("B", 0.35)
    q_ours = math.sqrt(eO2 / dn2)
    check(f"B 0.35 bits/value with the bench's state = bench ({pick})", abs(ours / ref - 1) < 0.05,
          f"ours {ours:.4f}, bench {ref:.4f}; e_O/d_noise ours {q_ours:.3f}, bench {ref_q:.3f}")

    # B with the in-loop state (decoded data only): step 492 exchanged exactly, 493 coded (warm-up of
    # the bench's closed loop), 494-497 evaluated; the run's momenta as in the bench
    for gain_every in (1, 10):
        p = X._Part(0, (m, n), kind, "B", DEV)
        t = L[0]
        A, B, M, c = data[t]
        p.update_state(data[t + 1][2], c * G[t], (A - B) / 2, torch.zeros(X.NB, dtype=torch.float64, device=DEV),
                       (1 - mu * mu) * c, mu, True, X.make_gen(DEV, "gain", t), True)
        bits = vals = eO2 = dn2 = 0.0
        k = 0
        for t in L[1:]:
            A, B, M, c = data[t]
            Gh, out, b, e = code_both(p, t, "B", 0.35, "Bl")
            if t in evals:
                bits += b
                vals += m * n
                eO2 += float(e)
                dn2 += float(d_noise2(t))
            if t + 1 in data:
                dvar = (out[0][1].double() ** 2 + out[1][1].double() ** 2) / 48
                p.update_state(data[t + 1][2], c * Gh, (out[0][0] - out[1][0]) / 2, dvar, (1 - mu * mu) * c, mu, True,
                               X.make_gen(DEV, "gain", t), k % gain_every == 0)
            k += 1
        ours = bits / vals
        q_ours = math.sqrt(eO2 / dn2)
        dev_ = abs(ours / ref - 1)
        print(f"[r{RANK}] {'WARN' if dev_ > 0.10 else 'INFO'} B 0.35 in-loop state (gains every {gain_every}) on {pick}: "
              f"bits/value {ours:.4f} vs bench {ref:.4f} ({100 * (ours / ref - 1):+.1f}%); e_O/d_noise {q_ours:.3f} vs bench "
              f"{ref_q:.3f}", flush=True)


# ------------------------------------------------------------------------------------------------
# 5. Timing
# ------------------------------------------------------------------------------------------------


def timed(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / reps


def test_timing():
    if RANK != 0:
        return
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for m, n in ((1024, 3584), (1024, 8224)):
            N = spectral_matrix(m, n, 3)
            A = spectral_matrix(m, n, 4, decay=2)
            p = X._Part(0, (m, n), "t", "B", DEV)
            nu2 = torch.full((X.NB,), 1e-6, dtype=torch.float64, device=DEV)
            ms = dict(
                basis=timed(lambda: X.Basis.build(N)),
                state=timed(lambda: p.update_state(N, A, A, torch.zeros(X.NB, dtype=torch.float64, device=DEV), 0.1, 0.95,
                                                   True, X.make_gen(DEV, 1), False)),
                gains=timed(lambda: X.measure_gains(N, 0.1, p.basis, p.bmap(), p.nvals, nu2, X.make_gen(DEV, 2)), 1),
                encode_B=timed(lambda: p.encode(A, "B", 0.35, X.make_gen(DEV, 3))),
                bits_B=timed(lambda: p.bits("B")),
                encode_E=timed(lambda: p.encode(A, "E", 0.71, X.make_gen(DEV, 4))),
                ns=timed(lambda: X.ns(N)),
            )
            print(f"[r0] TIMING {m}x{n} tf32={tf32}: " + ", ".join(f"{k} {v:.1f} ms" for k, v in ms.items()), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False


# ------------------------------------------------------------------------------------------------
# 11. Link impairments (brief L1, 2026-12-25)
# ------------------------------------------------------------------------------------------------

LINK_PK = 512  # packet size in the glue tests (the parts here hold 1,024 to 24,576 coefficients; the run's is 32,768)
LINK_KIND_ID = {"send": 0, "head": 1, "lost": 2, "pkt": 3}
BRIEF_LINKS = {  # the brief's runs and smokes -> launch.sh's run-name tag (without "-lk")
    "5:acc:per:2": "5aper2", "5:acc:pkt:0.1": "5apkt0.1", "5:acc:pkt:0.3": "5apkt0.3", "5:drop:pkt:0.3": "5dpkt0.3",
    "5:acc:pkt:0.1+h": "5apkt0.1h", "5:acc:rand:0.5": "5arand0.5", "5:acc:out:50:5": "5aout50x5",
    "5:drop:out:50:5": "5dout50x5", "5:acc:out:50:5+h": "5aout50x5h", "5:acc:out:100:20": "5aout100x20",
    "5:acc:out:6:3+h": "5aout6x3h",
}


def test_link_pure():
    # parse_link, run-name tags, refusals
    ok = all(X.link_tag(X.parse_link(s)) == t for s, t in BRIEF_LINKS.items())
    lk = X.parse_link("10:drop:out:50:5+h")
    ok &= (lk["h"], lk["hb"], lk["mode"], lk["kind"], lk["P"], lk["L"], lk["head"]) == (10, 4, "drop", "out", 50, 5, True)
    ok &= X.parse_link(None) is None and X.parse_link("") is None
    check("parse_link: the brief's ten runs and two smokes parse, tags = launch.sh's", ok)
    bad = []
    for s in ("5:acc:per:2+h", "3:acc:per:2", "5:keep:per:2", "5:acc:pkt:1", "5:acc:pkt:-0.1", "5:acc:out:5:5", "5:acc:out:0:0",
              "5:acc:per:0", "5:acc:rand", "5:acc:foo:1", "5:acc:out:6", "5:acc:rand:0.5:1", "5:acc:pkt:x"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    check("parse_link refuses malformed specs", not bad, f"accepted {bad}")
    bad = []
    for kw, what in ((dict(scheme="B", ef=True, clock="2:5:burst"), "with a clock"), (dict(scheme="B", ef=False), "without EF"),
                     (dict(scheme="E", ef=True), "scheme E"), (dict(scheme="B", ef=True, lean=True), "lean"),
                     (dict(scheme="B", ef=True, rc_every=2), "rc_every")):
        s = kw.pop("scheme")
        try:
            X.configure(s, 1.4, None, link="5:acc:pkt:0.1", **kw)
            bad.append(what)
        except ValueError:
            pass
    X._codec = X._cfg = None
    check("configure refuses the link with a clock, without EF, with E, lean, rc_every", not bad, f"accepted {bad}")
    # step patterns
    seq = [X.link_step(X.parse_link("5:acc:out:6:3"), n) for n in range(1, 25)]
    ok = seq == (["send"] * 3 + ["head"] * 3) * 4
    seq = [X.link_step(X.parse_link("5:acc:out:6:3+h"), n) for n in range(1, 13)]
    ok &= seq == (["send"] * 3 + ["lost"] * 3) * 2
    lk = X.parse_link("5:acc:out:50:5")
    ok &= [n for n in range(1, 201) if X.link_step(lk, n) != "send"] == [n for n in range(1, 201) if (n - 1) % 50 >= 45]
    ok &= [X.link_step(X.parse_link("5:acc:per:2"), n) for n in range(1, 7)] == ["head", "send"] * 3
    ok &= [X.link_step(X.parse_link("5:drop:per:3"), n) for n in range(1, 7)] == ["head", "head", "send"] * 2
    check("link_step: out:P:L exact (6:3, 6:3+h, 50:5), per:k sends when n % k == 0 (= the clock)", ok)
    p, N = 0.3, 20000
    lost = sum(X.link_step(X.parse_link("5:acc:rand:0.3"), n) == "head" for n in range(1, N + 1))
    se = math.sqrt(p * (1 - p) / N)
    check("link_step rand:0.3: lost share within 3 binomial s.e.", abs(lost / N - p) < 3 * se, f"{lost / N:.4f} (s.e. {se:.4f})")
    kinds = {X.link_step(X.parse_link("5:acc:rand:0.5+h"), n) for n in range(1, 200)}
    check("link_step rand:0.5+h: kinds send and lost only", kinds == {"send", "lost"}, str(kinds))
    lk = X.parse_link("5:acc:pkt:0.3")
    a0, a1 = X.link_packets(lk, 7, "w", 0, 0, N), X.link_packets(lk, 7, "w", 0, 1, N)
    sh = 1 - float(a0.double().mean())
    check("link_packets pkt:0.3: lost share within 3 binomial s.e.", abs(sh - p) < 3 * se, f"{sh:.4f} (s.e. {se:.4f})")
    ok = (torch.equal(a0, X.link_packets(lk, 7, "w", 0, 0, N)) and not torch.equal(a0, a1)
          and not torch.equal(a0, X.link_packets(lk, 8, "w", 0, 0, N)) and not torch.equal(a0, X.link_packets(lk, 7, "w", 1, 0, N)))
    check("link_packets: deterministic; differ between datacenters, steps and parts", ok)
    # packets of a part: counts per (packet, bin), mask (head kept unless +h)
    m, n, P = 200, 448, 1000
    pt = X._Part(0, (m, n), "t", "B", DEV)
    bm = pt.bmap()
    cnt = X.packet_counts(bm, P)
    npk = -(-m * n // P)
    sizes = [min(P, m * n - i * P) for i in range(npk)]
    ok = cnt.shape == (npk, X.NB) and cnt.sum(0).tolist() == [float(v) for v in pt.nvals] and cnt.sum(1).tolist() == [float(s) for s in sizes]
    okp = X.link_packets(lk, 3, "t", 0, 0, npk)
    H = bm <= 3
    S = X.packet_mask(okp.to(DEV), P, m, n, H)
    S0 = X.packet_mask(okp.to(DEV), P, m, n, None)
    ok &= bool(S[H].all()) and int(S0.sum()) == sum(s for s, o in zip(sizes, okp.tolist()) if o) and torch.equal(S, S0 | H)
    ok &= [float(v) for v in cnt[okp].sum(0).tolist()] == [float(((bm == b) & S0).sum()) for b in range(X.NB)]
    check("packet_counts / packet_mask: counts per (packet, bin) = the mask's, head always in S without +h", ok)
    # encode_link on a spectral part against encode_two_clock
    N_ = spectral_matrix(m, n, 21)
    pt.basis.copy_(X.Basis.build(N_))
    pt.cap.copy_(torch.linspace(0.05, 0.2, X.NB, device=DEV))
    Xm, acc = spectral_matrix(m, n, 22, decay=2), 0.3 * spectral_matrix(m, n, 23, decay=1)
    args = (pt.basis, bm, pt.gains, pt.gbar, pt.cap, 1.4)
    ok = True
    for kind, send, ac in (("send", True, acc), ("send", True, None), ("head", False, None), ("pkt", True, acc), ("pkt", True, None)):
        o = X.encode_link(Xm, *args, X.make_gen(DEV, "t", kind), 3, kind, ac, None)
        r = X.encode_two_clock(Xm, *args, X.make_gen(DEV, "t", kind), 3, send, ac)
        ok &= torch.equal(o["msg"], r["msg"]) and torch.equal(o["q"], r["q"]) and torch.equal(o["st"], r["st"]) and torch.equal(o["inp"], r["inp"])
        ok &= (o["und"] is None) == send and (send or torch.equal(o["und"], r["bulk"]))
    check("encode_link send / head / pkt without losses = encode_two_clock bitwise", ok)
    o = X.encode_link(Xm, *args, X.make_gen(DEV, "t", "lost"), 3, "lost", acc)
    ok = int(torch.count_nonzero(o["msg"])) == 0 and torch.equal(o["und"], Xm) and int(torch.count_nonzero(o["inp"])) == 0
    check("encode_link lost: message exactly 0, everything undelivered, eps input 0", ok)
    for head in (False, True):
        Sm = S if not head else S0
        o = X.encode_link(Xm, *args, X.make_gen(DEV, "t", "p"), 3, "pkt", acc, Sm)
        Y = Xm + acc
        Cu, Cm, Cy = pt.basis.fwd(o["und"]), pt.basis.fwd(o["pre"]), pt.basis.fwd(Y)
        hbm = torch.arange(X.NB, device=DEV) <= 3
        stY = torch.where(hbm, X.b_steps(1.4, X.s64(Xm).div(Xm.numel()).sqrt().float(), pt.gains, pt.gbar, pt.cap),
                          X.b_steps(1.4, X.s64(Y).div(Y.numel()).sqrt().float(), pt.gains, pt.gbar, pt.cap))
        Ch, q = X.quantize(Cy, stY[bm], X.make_gen(DEV, "t", "p"))
        e1 = float(Cu[Sm].double().norm() / Cy.double().norm())  # undelivered has no coefficient on S
        e2 = rel(Cu[~Sm], Cy[~Sm])  # = C on the lost coefficients
        e3 = float(Cm[~Sm].double().norm() / Cy.double().norm())  # the message has none on ~S
        e4 = rel(Cm[Sm], Ch[Sm])  # = C_hat on S
        e5 = rel(o["inp"] + o["und"], Y)
        ok = max(e1, e3) < 1e-5 and max(e2, e4, e5) < 1e-5 and float((o["q"] != q).double().mean()) < 1e-3
        check(f"encode_link pkt{'+h' if head else ''} with losses: message = inv(C_hat S), undelivered = inv(C ~S), inp + und = Y",
              ok, f"{e1:.1e} {e2:.1e} {e3:.1e} {e4:.1e} {e5:.1e}")


def run_link(tag, steps, link=None, clock=None, packet=LINK_PK, extra=None, mod=None, adam=False, spy=False, adam_avg=False,
             applied=False, micro=None, state=False, poison=False, scheme=("B", 1.4), probe=None, zero_eps=False,
             ngroups=1):
    """B1.4 + EF in the glue with link impairments (or a clock, or neither). Per coded step and matrix (float64 copies):
    message as sent (own view before the all-reduce, units of A), A, eps and acc after the exchange, what was dropped;
    fp32 copies for bitwise checks (A32, eps32, the full message msg32, the view in fp32 view32 and as sent view16, lag's
    head / bulk pieces and the late bulk applied); the step kind; decoded sums, momenta, weights per step (same_run
    record); bits and delivered bulk per (step, kind) counted here from the masks; the CSV rows. mod: the codec module
    (default: the snapshot's); adam: one more parameter trained by AdamW (same gradient on both datacenters), stepped like
    Muon only when the codec does not hold the step (brief L2: hold_step() is what the optimizer hooks ask). spy (brief
    L3): per step and matrix Muon's update O before the codec's orthogonalize wrapper and the update U it returns (what
    the optimizer adds to the weights), the encode basis' factors per part at the time of the step, the gap decision.
    Brief L8: adam_avg (with adam): the Adam parameter's gradient depends on this rank's own Muon weights and is averaged
    over both ranks by an all-reduce before the step (R["adam_gdiff"]: it differed between the ranks on some step);
    applied: Muon's input per step and matrix (main.grad after before_step); R["wrows"]: the rows of xdc_w_r<rank>.csv;
    R["models"], R["mains"]: the glue's model and main params after the run.
    Brief S5: micro = K (or a function of the step index giving K): K microbatch gradients (gradient_mb / (2 K), each
    rounded to bf16) added into the zeroed bf16 buffer, plus uncoded values in its first 8 entries, with on_forward(True,
    K) before every microbatch (if the module has it) and two validation calls on_forward(False, K) after the step; with
    snap in extra the buffer after k = phi K microbatches is copied (info kbuf). state: the part state before each
    exchange (basis factors, gains, gbar, cap; info st). info snapd / sq: the module's snapshot record and head symbols;
    R["srows"]: the rows of xdc_s_r<rank>.csv; R["ok_w"]: the Muon weights identical on both datacenters every step.
    2026-12-27 (section 25): poison = acc and D_send set to NaN before every exchange and every before_step (proof that
    nothing reads them); R["acc0"]: acc all zero after every exchange; lean runs skip the independent bit count here
    (lean frees the symbols at the encode; section 25 compares the CSV bits with the non-lean run's).
    2026-12-28 (sections 27, 28): scheme = (scheme, alpha) to configure (default B 1.4; parts without a basis skip the
    basis and cap checks); probe(t, codec, "pre" / "post") right before / after before_step; R["nbrows"]: xdc_nb rows."""
    M = X if mod is None else mod
    out = os.path.join(OUT, tag)
    kw = dict(extra or {})
    if link is not None:
        kw["link"] = link
    if clock is not None:
        kw["clock"] = clock
    old_pk = M.LINK_PACKET
    M.LINK_PACKET = packet
    try:
        M.configure(scheme[0], scheme[1], out, diag_every=2, gain_every=3, ef=True, **kw)
    finally:
        M.LINK_PACKET = old_pk
    cdc = M._codec
    cdc.debug = {}
    lk = cdc.link
    hold_step = getattr(M, "hold_step", lambda: False)
    names, models, mains, muon, opt, group, grad_data = fake_model(ngroups)
    sp, sp_t = None, [0]
    if spy:  # inner spy: Muon's own update O (the codec wraps it at registration)
        sp = dict(O=defaultdict(dict), U=defaultdict(dict), B=defaultdict(dict), G={})
        byid = {id(m): n for n, m in zip(names, mains)}
        inner = muon.orthogonalize

        def ospy(p, g, **kw):
            o = inner(p, g, **kw)
            sp["O"][sp_t[0]][byid[id(p)]] = o.detach().clone()
            return o

        muon.orthogonalize = ospy
    wa = aopt = None
    if adam:
        ga = torch.Generator(device=DEV)
        ga.manual_seed(11)
        wa = torch.nn.Parameter(0.02 * torch.randn(64, 48, generator=ga, device=DEV))
        aopt = torch.optim.AdamW([wa], lr=1e-3, weight_decay=0.1)
    R = dict(rec=[], info=[], ok_sum=True, ok_mom=True, ok_basis=True, ok_kinds=True, zero_lost=True, n_lost=0, held=[],
             adam=[], exp_bits=defaultdict(float), dlv=defaultdict(float), blk=defaultdict(float), npk=defaultdict(float),
             cdc=cdc, applied=[], adam_gdiff=False, ok_w=True, acc0=True)
    on_fwd = getattr(M, "on_forward", None)  # brief S5 (older modules have none)
    sphi = float(str(kw["snap"]).split(":")[0]) if kw.get("snap") else None
    for t in range(steps):
        sp_t[0] = t
        M.set_step(100 + t)
        kbuf, Kt = None, None
        if micro is None:
            for name, mp in zip(names, models):
                mp.main_grad.copy_((gradient(name, t, mp.shape) / 2).to(torch.bfloat16))
        else:  # brief S5: K microbatches accumulated in the bf16 buffer, the codec told before every forward
            Kt = micro(t) if callable(micro) else int(micro)
            kt = int(round(sphi * Kt)) if sphi else None
            grad_data.zero_()
            for i in range(Kt):
                if i == kt:
                    kbuf = grad_data.clone()  # the test's own copy after k microbatches
                if on_fwd is not None:
                    on_fwd(True, Kt)
                grad_data[:8].add_(torch.full((8,), 0.01 * (i + 1) * (RANK + 1), device=DEV).to(torch.bfloat16))
                for name, mp in zip(names, models):
                    mp.main_grad.add_((gradient_mb(name, t, i, mp.shape) / (2 * Kt)).to(torch.bfloat16))
        st_rec = {}
        if zero_eps and t >= 1:  # section 33: no error feedback (the clocks need EF in configure): residual zeroed
            for e in cdc.entries:
                e.resid.zero_()
        if poison and t >= 1:  # section 25: whatever acc / D_send hold must not reach any number
            for e in cdc.entries:
                for b in (e.acc, e.dsend):
                    if b is not None:
                        b.fill_(float("nan"))
        if state and t >= 1:  # brief S5: the part state the exchange encodes with
            st_rec = {e.name: [(p.basis.U.clone(), p.basis.hh.clone(), p.basis.tau.clone(), p.basis.d.clone(), p.gains.clone(),
                                p.gbar.clone(), p.cap.clone()) for p in e.parts] for e in cdc.entries}
        if isinstance(group, list):  # brief T2: every group's hook and all-reduce in turn; the last all-reduce below
            for gq in group[:-1]:
                M.on_grad_sync(gq, dist.ReduceOp.SUM)
                dist.all_reduce(gq.buckets[0].grad_data)
            M.on_grad_sync(group[-1], dist.ReduceOp.SUM)
        else:
            M.on_grad_sync(group, dist.ReduceOp.SUM)
        if t >= 1:  # section 25: acc after the exchange
            R["acc0"] &= all(e.acc is None or int(torch.count_nonzero(e.acc)) == 0 for e in cdc.entries)
        info = {}
        if t >= 1:
            for e in cdc.entries:
                d = cdc.debug.get(e.name, {})
                info[e.name] = dict(msg=e.slice(e.rec.view).double() * 2, A=e.slice(e.rec.own).double() * 2,
                                    eps=e.resid.double().clone(), acc=e.acc.double().clone() if e.acc is not None else None,
                                    drop=d["drop"].double() if d.get("drop") is not None else None, kind=d.get("kind"),
                                    A32=e.slice(e.rec.own).float() * 2, eps32=e.resid.to(DEV).clone(),
                                    msg32=d["msg"].clone() if "msg" in d else None,
                                    view32=d["view"].clone() if d.get("view") is not None else None,
                                    view16=e.slice(e.rec.view).clone(), head=d.get("head"), bulk=d.get("bulk"),
                                    late=d.get("late"),
                                    psum32=(e.slice(e.rec.psum).float().clone() if getattr(e.rec, "psum", None) is not None
                                            else None),  # brief L9: the pure messages' mean
                                    ms=d.get("ms"),  # brief L14: (S before, S after) of the momentum-slope extrapolation
                                    snapd=d.get("snap"), st=st_rec.get(e.name), K=Kt,  # brief S5
                                    kbuf=e.slice(kbuf).clone() if kbuf is not None else None,
                                    sq=[p.sq.clone() if getattr(p, "sq", None) is not None else None for p in e.parts])
            if lk is not None:
                kind = cdc._link_now()
                R["ok_kinds"] &= same_on_both(torch.tensor([LINK_KIND_ID[kind]], device=DEV))
                if kind == "lost":
                    R["n_lost"] += 1
                    R["zero_lost"] &= all(int(torch.count_nonzero(v["msg"])) == 0 for v in info.values())
        dist.all_reduce(group[-1].buckets[0].grad_data if isinstance(group, list) else grad_data)
        if lk is not None and t >= 1 and cdc._link_now() == "lost":
            R["zero_lost"] &= all(int(torch.count_nonzero(mp.main_grad)) == 0 for mp in models)
        clip = 0.8 if t == 4 else 1.0
        for mp, main in zip(models, mains):
            main.grad = mp.main_grad.float() * clip
        if poison and t >= 1:  # section 25
            for e in cdc.entries:
                for b in (e.acc, e.dsend):
                    if b is not None:
                        b.fill_(float("nan"))
        if probe is not None:  # sections 27, 28
            probe(t, cdc, "pre")
        M.before_step(opt)
        if probe is not None:
            probe(t, cdc, "post")
        if applied:  # brief L8: what Muon steps on
            R["applied"].append({name: main.grad.clone() for name, main in zip(names, mains)})
        if spy and t == 0:  # outer spy: the update the (wrapped) orthogonalize returns
            mid = muon.orthogonalize

            def uspy(p, g, **kw):
                u = mid(p, g, **kw)
                sp["U"][sp_t[0]][byid[id(p)]] = u.detach().clone()
                return u

            muon.orthogonalize = uspy
        held = bool(hold_step())  # what LayerWise / DistributedOptimizer.step_with_ready_grads ask
        R["held"].append(held)
        if lk is not None and t >= 1 and not getattr(cdc, "lean", False):  # bits and delivered bulk counted here from the masks (pkt) or the kind
            hb, kind = cdc.hb, cdc._link_now()
            for e in cdc.entries:
                for p in e.parts:
                    bm = p.bmap()
                    allb = X.entropy_bits(p.q, bm, X.NB) + X.SIDE * X.NB
                    bulk = bm > hb
                    if kind == "pkt":
                        npk = -(-p.m * p.n // packet)
                        okp = X.link_packets(lk, t, e.name, p.idx, RANK, npk)
                        S = X.packet_mask(okp.to(DEV), packet, p.m, p.n, None if lk["head"] else bm <= hb)
                        if bool(S.all()):
                            b = allb
                        else:  # delivered share per bin; head bins whole without +h (also an empty one: SIDE as B)
                            ent = X.entropy_per_bin(p.q, bm)
                            sh = [1.0 if (not lk["head"] and i <= hb) else float((S & (bm == i)).sum()) / max(p.nvals[i], 1)
                                  for i in range(X.NB)]
                            b = sum(sh[i] * (ent[i] + X.SIDE) for i in range(X.NB))
                        b += npk
                        R["npk"][(100 + t, p.kind)] += npk
                        R["dlv"][(100 + t, p.kind)] += float((S & bulk).sum())
                    elif kind == "send":
                        b = allb
                        if getattr(cdc, "snap", None) is not None:  # brief S5: rest of today's message + snapshot head
                            ent = X.entropy_per_bin(p.q, bm)
                            b = X.two_clock_bits(p.sq, bm, hb, False) + sum(ent[i] + X.SIDE for i in range(hb + 1, X.NB))
                        R["dlv"][(100 + t, p.kind)] += float(bulk.sum())
                    elif kind == "head":
                        H = bm <= hb
                        b = X.entropy_bits(p.q[H], bm[H], X.NB) + X.SIDE * (hb + 1)
                    else:
                        b = 0.0
                    R["blk"][(100 + t, p.kind)] += float(bulk.sum())
                    R["exp_bits"][(100 + t, p.kind)] += b
        if not held:
            muon.step()
        if spy:  # the encode basis of this step (replaced in after_step) and the gap decision
            sp["G"][t] = bool(getattr(cdc, "gap_now", lambda: False)())
            for e in cdc.entries:
                sp["B"][t][e.name] = [(p.basis.U.clone(), p.basis.hh.clone(), p.basis.tau.clone(), p.basis.d.clone(), p.transpose,
                                       X.cuts_of(p.m)[cdc.hb + 1]) for p in e.parts]
        if adam:
            ga.manual_seed(1000 + t)  # the Adam part's (exact) gradient, the same on both datacenters
            wa.grad = 0.01 * torch.randn(64, 48, generator=ga, device=DEV)
            if adam_avg:  # brief L8: computed at this rank's own weights, then exchanged exactly (mean of both)
                wa.grad.add_(0.01 * mains[0].detach()[:64, :48])
                R["adam_gdiff"] |= not same_on_both(wa.grad)
                dist.all_reduce(wa.grad)
                wa.grad.div_(2)
            if not held:
                aopt.step()
            st = aopt.state.get(wa, {})
            R["adam"].append((wa.detach().clone(), st["exp_avg"].clone() if "exp_avg" in st else None,
                              st["exp_avg_sq"].clone() if "exp_avg_sq" in st else None,
                              float(st["step"]) if "step" in st else 0.0))
        M.after_step(opt)
        if micro is not None and on_fwd is not None:  # brief S5: validation microbatches between steps (ignored)
            on_fwd(False, Kt)
            on_fwd(False, Kt)
        if micro is not None:  # brief S5: the Muon weights on both datacenters
            R["ok_w"] &= all(same_on_both(m.detach()) for m in mains)
        R["ok_sum"] &= same_on_both(grad_data)
        R["ok_mom"] &= all(same_on_both(muon.state[p]["momentum_buffer"]) for p in mains if "momentum_buffer" in muon.state[p])
        if adam and R["adam"][-1][1] is not None:
            R["ok_mom"] &= same_on_both(R["adam"][-1][0]) and same_on_both(R["adam"][-1][1]) and same_on_both(R["adam"][-1][2])
        bases = [x for e in cdc.entries for p in e.parts if p.basis is not None for x in (p.basis.U, p.basis.hh)]
        if bases:  # section 28: scheme S has no basis
            R["ok_basis"] &= same_on_both(X.int_checksum(bases, DEV))
        R["rec"].append((grad_data.clone(), [muon.state[p]["momentum_buffer"].clone() for p in mains],
                         [p.detach().clone() for p in mains]))
        R["info"].append(info)
    M.finish()
    path = os.path.join(out, f"xdc_r{RANK:03d}.csv")
    R["rows"] = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    path = os.path.join(out, f"xdc_bins_r{RANK:03d}.csv")
    R["bins"] = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    path = os.path.join(out, f"xdc_w_r{RANK:03d}.csv")
    R["wrows"] = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    path = os.path.join(out, f"xdc_h_r{RANK:03d}.csv")  # brief L9: ownhead / ownhead2 head-agreement rows
    R["hrows"] = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    path = os.path.join(out, f"xdc_nb_r{RANK:03d}.csv")  # brief G2.3: per-bin N error rows
    R["nbrows"] = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    path = os.path.join(out, f"xdc_g_r{RANK:03d}.csv")  # brief G0: lag terms
    R["grows"] = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    path = os.path.join(out, f"xdc_s_r{RANK:03d}.csv")  # brief S5: head snapshot rows
    R["srows"] = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    R["models"], R["mains"] = models, mains
    flags = [float(r[k]) for r in R["rows"] for k in ("mom_mismatch", "basis_mismatch") if r[k] not in ("", "nan")]
    R["flags_ok"] = all(f == 0 for f in flags) and len(flags) > 0
    v = sum(float(r["values"]) for r in R["rows"])
    R["bits"] = sum(float(r["bits"]) for r in R["rows"]) / max(v, 1)
    R["caps_ok"] = all(bool(torch.isfinite(p.cap).all()) and bool(torch.isfinite(p.nu2).all()) for e in cdc.entries for p in e.parts
                       if hasattr(p, "cap"))
    R["spy"] = sp
    return R


def link_common_checks(tag, R, steps):
    check(f"{tag}: decoded sums bitwise identical on both datacenters (every step)", R["ok_sum"])
    check(f"{tag}: momenta bitwise identical on both datacenters (every step)", R["ok_mom"])
    check(f"{tag}: bases bitwise identical on both datacenters (every step)", R["ok_basis"])
    check(f"{tag}: CSV mom_mismatch / basis_mismatch flags present and 0", R["flags_ok"])
    check(f"{tag}: log rows for every coded step", {int(r["step"]) for r in R["rows"]} == set(range(101, 100 + steps)))
    check(f"{tag}: caps and noise estimates finite", R["caps_ok"])


def test_link_glue():
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    # (1) per:2 with acc = the clock 2:5:burst, bitwise over 6 coded steps
    a, b = run_link("lk-5aper2", 7, link="5:acc:per:2"), run_link("lk-ck25b", 7, clock="2:5:burst")
    ok = all(torch.equal(x[k], y[k]) for ia, ib in zip(a["info"], b["info"]) for n in ia for x, y in [(ia[n], ib[n])]
             for k in ("msg", "eps", "acc"))
    check("link 5:acc:per:2 = clock 2:5:burst: messages, eps, acc bitwise (6 coded steps)", ok and len(a["info"]) == 7)
    check("link 5:acc:per:2 = clock 2:5:burst: decoded sums, momenta, weights bitwise", same_run(a["rec"], b["rec"]))
    check("link 5:acc:per:2 = clock 2:5:burst: every CSV column (bits, eps2, acc2, send, drop2, ...) but timings",
          same_rows(a["rows"], b["rows"], keep), f"{len(a['rows'])} rows")
    link_common_checks("link 5:acc:per:2", a, 7)
    # (1b) pkt:0 = plain B + EF (bits: + 1 bit per packet)
    a, b = run_link("lk-5apkt0", 7, link="5:acc:pkt:0"), run_link("lk-ref-B1.4ef", 7)
    ok = all(torch.equal(ia[n]["msg"], ib[n]["msg"]) and torch.equal(ia[n]["eps"], ib[n]["eps"])
             and int(torch.count_nonzero(ia[n]["acc"])) == 0 for ia, ib in zip(a["info"], b["info"]) for n in ia)
    check("link 5:acc:pkt:0 = B1.4 + EF: messages and eps bitwise, acc 0 (6 coded steps)", ok and len(a["info"]) == 7)
    check("link 5:acc:pkt:0 = B1.4 + EF: decoded sums, momenta, weights bitwise", same_run(a["rec"], b["rec"]))
    check("link 5:acc:pkt:0 = B1.4 + EF: every CSV column but bits and timings",
          same_rows(a["rows"], b["rows"], [f for f in keep if f != "bits"]))
    berr = max(abs(float(r["bits"]) - a["npk"][(int(r["step"]), r["kind"])] - float(q["bits"])) / float(q["bits"])
               for r, q in zip(a["rows"], b["rows"]))
    check("link 5:acc:pkt:0: bits = B1.4 + EF's + 1 bit per packet", berr < 1e-12 and len(a["rows"]) > 0, f"max rel diff {berr:.1e}")
    link_common_checks("link 5:acc:pkt:0", a, 7)
    # (2) - (5) every pattern in both modes, 12 coded steps (two windows of out:6:3)
    steps = 13
    for spec in ("5:acc:rand:0.5", "5:acc:out:6:3", "5:acc:pkt:0.3", "5:acc:pkt:0.3+h", "5:acc:out:6:3+h", "1:acc:rand:0.5+h",
                 "5:drop:pkt:0.3", "5:drop:out:6:3", "5:drop:rand:0.5", "5:drop:out:6:3+h", "2:drop:pkt:0.3+h"):
        tag = "lk-" + X.link_tag(X.parse_link(spec))
        R = run_link(tag, steps, link=spec, extra=dict(bins_every=1) if spec in ("5:acc:pkt:0.3", "5:acc:out:6:3+h") else None)
        lk, cdc = X.parse_link(spec), R["cdc"]
        link_common_checks(spec, R, steps)
        if lk["kind"] != "pkt":
            check(f"{spec}: step kinds identical on both datacenters (every step)", R["ok_kinds"])
        if lk["head"] and lk["kind"] != "pkt":
            check(f"{spec}: a lost step's messages and decoded Muon sums are exactly 0", R["zero_lost"] and R["n_lost"] > 0,
                  f"{R['n_lost']} lost steps")
        tmax = dmax = 0.0
        drops = defaultdict(float)  # step -> sum over matrices of |dropped|^2
        for e in cdc.entries:
            s = sum(st[e.name]["msg"] - st[e.name]["A"] for st in R["info"][1:])
            D = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
            for t, st in enumerate(R["info"]):
                if t >= 1 and st[e.name]["drop"] is not None:
                    D += st[e.name]["drop"]
                    drops[100 + t] += float(st[e.name]["drop"].pow(2).sum())
            eps = R["info"][-1][e.name]["eps"]
            if lk["mode"] == "acc":
                tmax = max(tmax, rel(s, -(eps + R["info"][-1][e.name]["acc"])))
            else:
                tmax = max(tmax, rel(s, -(eps + D)))
                dmax = max(dmax, float(R["info"][-1][e.name]["acc"].abs().max()))
        if lk["mode"] == "acc":
            check(f"{spec}: telescoping, sum of (message - A) = -(eps_T + acc_T)", tmax < 1e-4, f"max rel diff {tmax:.1e}")
            check(f"{spec}: drop2 = 0 in mode acc", all(float(r["drop2"]) == 0.0 for r in R["rows"]))
        else:
            check(f"{spec}: telescoping, sum of (message - A) = -(eps_T + sum of dropped)", tmax < 1e-4, f"max rel diff {tmax:.1e}")
            per = defaultdict(float)
            for r in R["rows"]:
                per[int(r["step"])] += float(r["drop2"])
            derr = max(abs(per[s] - drops[s]) / max(drops[s], 1e-30) if drops[s] > 0 else abs(per[s]) for s in per)
            check(f"{spec}: CSV drop2 = |dropped|^2 (summed over kinds, every step)", derr < 1e-9 and sum(drops.values()) > 0,
                  f"max rel diff {derr:.1e}")
            check(f"{spec}: acc stays 0 in mode drop", dmax == 0.0)
        berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / max(R["exp_bits"][(int(r["step"]), r["kind"])], 1.0)
                   for r in R["rows"])
        serr = max(abs(float(r["send"]) - R["dlv"][(int(r["step"]), r["kind"])] / R["blk"][(int(r["step"]), r["kind"])]) for r in R["rows"])
        check(f"{spec}: CSV bits = own count from the masks / kinds (delivered only, + mask bits)", berr < 1e-9, f"max rel diff {berr:.1e}")
        if berr >= 1e-9:
            for r in R["rows"]:
                print(f"[r{RANK}]   {spec} step {r['step']} {r['kind']}: CSV {float(r['bits']):.3f} own "
                      f"{R['exp_bits'][(int(r['step']), r['kind'])]:.3f} send {r['send']}", flush=True)
        check(f"{spec}: CSV send = delivered share of the bulk coefficients", serr < 1e-12, f"max diff {serr:.1e}")
        sends = [float(r["send"]) for r in R["rows"]]
        if lk["kind"] == "pkt":
            ok = 0.4 < sum(sends) / len(sends) < 0.95
        else:
            ok = set(sends) == {0.0, 1.0}
        check(f"{spec}: delivered shares plausible", ok, f"mean send {sum(sends) / len(sends):.3f}")
        check(f"{spec}: plausible rate", 0.01 < R["bits"] < 8, f"{R['bits']:.3f} bits/value")
        if R["bins"]:  # per-bin CSV: bits summed over the bins = the main CSV's bits without the mask bits
            bsum = defaultdict(float)
            for r in R["bins"]:
                bsum[(int(r["step"]), r["kind"])] += float(r["bits"])
            berr = max(abs(bsum[(int(r["step"]), r["kind"])] + R["npk"][(int(r["step"]), r["kind"])] - float(r["bits"]))
                       / max(float(r["bits"]), 1.0) for r in R["rows"])
            check(f"{spec}: per-bin CSV bits + mask bits = main CSV bits (every step)", berr < 1e-9, f"max rel diff {berr:.1e}")
        print(f"[r{RANK}] {spec}: bits/value {R['bits']:.4f}, mean send {sum(sends) / len(sends):.3f}, "
              f"lost steps {R['n_lost']}", flush=True)


# ------------------------------------------------------------------------------------------------
# 12. Late bulk (lag) and dark-step hold (brief L2, 2026-12-25)
# ------------------------------------------------------------------------------------------------

# the L1 module (patch sha256 30739e5b...; code snapshot p-3f57c5239cc3 of the L1 jobs): reference for "new options off"
L1_MODULE = os.environ.get("XDC_L1_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-3f57c5239cc3/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L1_SHA256 = "b1c1b0243681c6bd6cff1bacf926fb029d5f5db517d14a1a21ac3725d8a0c6ce"
L2_LINKS = {"5:acc:lag:1": "5alag1", "5:acc:lag:2": "5alag2", "5:acc:lag:1+pkt:0.1": "5alag1pkt0.1",
            "5:drop:lag:3+pkt:0.3+h": "5dlag3pkt0.3h"}


def load_l1_module():
    import hashlib

    if not os.path.exists(L1_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L1_MODULE, "rb").read()).hexdigest()
    if sha != L1_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l1", L1_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_lag_pure():
    ok = all(X.link_tag(X.parse_link(s)) == t for s, t in L2_LINKS.items())
    lk = X.parse_link("5:acc:lag:2")
    ok &= (lk["kind"], lk["lag"], lk["p"], lk["head"]) == ("lag", 2, 0.0, False) and X.link_jbar(lk) == 1.0
    lk = X.parse_link("5:acc:lag:1+pkt:0.1")
    ok &= (lk["kind"], lk["lag"], lk["p"], lk["head"]) == ("pkt", 1, 0.1, False) and abs(X.link_jbar(lk) - 1 / 0.9) < 1e-12
    ok &= X.parse_link("5:acc:out:50:5")["lag"] == 0
    ok &= all(X.link_step(X.parse_link("5:acc:lag:1"), n) == "send" for n in range(1, 9))
    check("parse_link / link_tag (= launch.sh's) / link_step for lag:d and lag:d+pkt:p", ok)
    bad = []
    for s in ("5:acc:lag:0", "5:acc:lag:1+h", "5:acc:lag:x", "5:acc:lag:1+pkt:1", "5:acc:lag:1+rand:0.1", "5:acc:lag",
              "5:acc:lag:1:2", "5:acc:lag:1+pkt"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    for kw in (dict(link="5:acc:pkt:0.1", dark="hold"), dict(link="5:acc:out:50:5", dark="hold"), dict(dark="hold"),
               dict(link="5:acc:out:50:5+h", dark="wait"), dict(link="5:acc:lag:1", dark="hold")):
        try:
            X.configure("B", 1.4, None, ef=True, **kw)
            bad.append(str(kw))
        except ValueError:
            pass
    X._codec = X._cfg = None
    check("lag specs and dark='hold' without lost steps are refused", not bad, f"accepted {bad}")
    # encode_link split (lag): the same message, symbols, steps, eps input, undelivered; head piece = inv(C_hat (S) H)
    m, n, P = 200, 448, 1000
    pt = X._Part(0, (m, n), "t", "B", DEV)
    bm = pt.bmap()
    pt.basis.copy_(X.Basis.build(spectral_matrix(m, n, 31)))
    pt.cap.copy_(torch.linspace(0.05, 0.2, X.NB, device=DEV))
    Xm, acc = spectral_matrix(m, n, 32, decay=2), 0.3 * spectral_matrix(m, n, 33, decay=1)
    H = bm <= 3
    okp = X.link_packets(X.parse_link("5:acc:pkt:0.3"), 3, "t", 0, 0, -(-m * n // P))
    S = X.packet_mask(okp.to(DEV), P, m, n, H)
    args = (pt.basis, bm, pt.gains, pt.gbar, pt.cap, 1.4)
    ok_same, errs = True, []
    for kind, ac, mk in (("send", None, None), ("send", acc, None), ("pkt", None, None), ("pkt", acc, S), ("pkt", None, S)):
        o0 = X.encode_link(Xm, *args, X.make_gen(DEV, "t", kind), 3, kind, ac, mk)
        o1 = X.encode_link(Xm, *args, X.make_gen(DEV, "t", kind), 3, kind, ac, mk, split=True)
        ok_same &= all(torch.equal(o0[k], o1[k]) for k in ("msg", "q", "st", "inp"))
        ok_same &= (o0["und"] is None and o1["und"] is None) or (o0["und"] is not None and torch.equal(o0["und"], o1["und"]))
        Y = Xm + ac if ac is not None else Xm
        hbm = torch.arange(X.NB, device=DEV) <= 3
        stY = torch.where(hbm, X.b_steps(1.4, X.s64(Xm).div(Xm.numel()).sqrt().float(), pt.gains, pt.gbar, pt.cap),
                          X.b_steps(1.4, X.s64(Y).div(Y.numel()).sqrt().float(), pt.gains, pt.gbar, pt.cap)) if ac is not None else \
            X.b_steps(1.4, X.s64(Xm).div(Xm.numel()).sqrt().float(), pt.gains, pt.gbar, pt.cap)
        Ch, _ = X.quantize(pt.basis.fwd(Y), stY[bm], X.make_gen(DEV, "t", kind))
        Sm = torch.ones_like(H) if mk is None else mk
        ref_n = (Ch * Sm).double().norm()  # errors against the whole delivered message (the bulk alone may be small)
        errs.append(max(float((pt.basis.fwd(o1["head"]) - Ch * (Sm & H)).double().norm() / ref_n),
                        float((pt.basis.fwd(o1["bulkm"]) - Ch * (Sm & ~H)).double().norm() / ref_n),
                        rel(o1["head"] + o1["bulkm"], o1["msg"])))
    check("encode_link split: message, symbols, steps, eps input, undelivered = without split bitwise", ok_same)
    check("encode_link split: head piece = inv(C_hat S H), bulk piece = inv(C_hat S ~H) up to the bf16 pieces, head + bulk = msg",
          max(errs) < 1e-2, f"max rel {max(errs):.1e}")


def lag_checks(tag, R, d, steps):
    """Lag d: late bulk = the bulk piece of step n - d (bitwise; none for n <= d), view as sent = (head_n + late) / 2 in
    bf16 bitwise, residual = A + eps_(n-1) - the message as the run without lag sends it (bitwise), head + bulk = message,
    applied views (fp32) + bulk in flight = sum of messages."""
    cdc = R["cdc"]
    ok_late = ok_view = ok_res = True
    split = 0.0
    tel = 0.0
    for e in cdc.entries:
        for t in range(1, steps):
            st = R["info"][t][e.name]
            want = R["info"][t - d][e.name]["bulk"] if t - d >= 1 else None
            late = st["late"]
            ok_late &= (late is None) == (want is None) and (want is None or torch.equal(late, want))
            v = st["head"] + late if late is not None else st["head"]
            ok_view &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], st["inp32"] - ref) if "inp32" in st else torch.equal(st["eps32"], (st["A32"] + prev) - ref)
            split = max(split, rel(st["head"] + st["bulk"], st["msg32"]))
        sv = sum(R["info"][t][e.name]["view32"].double() for t in range(1, steps))
        sm = sum(R["info"][t][e.name]["msg32"].double() for t in range(1, steps))
        fl = sum(R["info"][t][e.name]["bulk"].double() for t in range(max(1, steps - d), steps))
        tel = max(tel, rel(sv + fl, sm))
    check(f"{tag}: the bulk applied at n is the bulk piece of n - {d} bitwise, none before step 1 + {d}", ok_late)
    check(f"{tag}: view = head_n + bulk_(n-{d}) (fp32), as sent = its bf16 / 2, bitwise", ok_view)
    check(f"{tag}: head piece + bulk piece = message", split < 1e-6, f"max rel {split:.1e}")
    check(f"{tag}: applied views + bulks in flight = sum of the messages", tel < 1e-5, f"max rel {tel:.1e}")
    return ok_res


def test_lag_glue():
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    steps = 9
    ref = run_link("l2-ref-B1.4ef", steps)
    p1 = run_link("l2-5aper1", steps, link="5:acc:per:1")
    ok = all(torch.equal(a[n]["msg"], b[n]["msg"]) and torch.equal(a[n]["eps"], b[n]["eps"]) for a, b in zip(p1["info"], ref["info"]) for n in a)
    check("5:acc:per:1 = B1.4 + EF: messages and eps bitwise every step (8 coded steps)", ok and len(p1["info"]) == steps)
    check("5:acc:per:1 = B1.4 + EF: decoded sums, momenta, weights bitwise", same_run(p1["rec"], ref["rec"]))
    check("5:acc:per:1 = B1.4 + EF: every CSV column (bits included) but timings", same_rows(p1["rows"], ref["rows"], keep),
          f"{len(p1['rows'])} rows")
    link_common_checks("5:acc:per:1", p1, steps)
    for d in (1, 2):
        spec = f"5:acc:lag:{d}"
        R = run_link(f"l2-5alag{d}", steps, link=spec)
        link_common_checks(spec, R, steps)
        ok_res = lag_checks(spec, R, d, steps)
        check(f"{spec}: residual = A + eps_(n-1) - message as sent without lag (bitwise, every step)", ok_res)
        first = all(torch.equal(R["info"][1][n]["msg32"], p1["info"][1][n]["msg"].float())
                    and torch.equal(R["info"][1][n]["eps"], p1["info"][1][n]["eps"]) for n in R["info"][1])
        rows1 = [r for r in R["rows"] if r["step"] == "101"]
        rowsp = [r for r in p1["rows"] if r["step"] == "101"]
        first &= [r["bits"] for r in rows1] == [r["bits"] for r in rowsp] and len(rows1) > 0
        check(f"{spec}: first coded step (same state) = 5:acc:per:1 bitwise: message, eps, bits", first)
        berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / R["exp_bits"][(int(r["step"]), r["kind"])]
                   for r in R["rows"])
        check(f"{spec}: CSV bits = all bins every step (the message is sent in full)", berr < 1e-9, f"max rel diff {berr:.1e}")
        check(f"{spec}: CSV send 1, acc2 0, drop2 0, held 0", all(float(r["send"]) == 1.0 and float(r["acc2"]) == 0.0
                                                                 and float(r["drop2"]) == 0.0 and float(r["held"]) == 0.0 for r in R["rows"]))
        print(f"[r{RANK}] {spec}: bits/value {R['bits']:.4f}", flush=True)
    # lag + packet loss: delivered packets d steps later, lost ones in the accumulator
    spec, steps = "5:acc:lag:1+pkt:0.3", 13
    R = run_link("l2-5alag1pkt0.3", steps, link=spec)
    link_common_checks(spec, R, steps)
    lag_checks(spec, R, 1, steps)
    ok_res, tmax = True, 0.0
    for e in R["cdc"].entries:
        for t in range(1, steps):
            st = R["info"][t][e.name]
            prev = R["info"][t - 1][e.name] if t >= 2 else None
            acc_prev = prev["acc"].float() if prev is not None else torch.zeros_like(st["eps32"])
            eps_prev = prev["eps32"] if prev is not None else torch.zeros_like(st["eps32"])
            # pkt + acc: eps_t = Y - und_t - message (as sent), Y = A + eps_(t-1) + acc_(t-1), acc_t = und_t
            ok_res &= rel(st["eps32"], (st["A32"] + eps_prev + acc_prev) - st["acc"].float() - st["msg32"]) < 1e-5
        s = sum(R["info"][t][e.name]["msg32"].double() - R["info"][t][e.name]["A"] for t in range(1, steps))
        tmax = max(tmax, rel(s, -(R["info"][-1][e.name]["eps"] + R["info"][-1][e.name]["acc"])))
    check(f"{spec}: sender as pkt + acc: eps = A + eps_prev + acc_prev - acc - message", ok_res)
    check(f"{spec}: telescoping, sum of (message - A) = -(eps_T + acc_T)", tmax < 1e-4, f"max rel diff {tmax:.1e}")
    berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / max(R["exp_bits"][(int(r["step"]), r["kind"])], 1.0)
               for r in R["rows"])
    serr = max(abs(float(r["send"]) - R["dlv"][(int(r["step"]), r["kind"])] / R["blk"][(int(r["step"]), r["kind"])]) for r in R["rows"])
    check(f"{spec}: CSV bits = own count from the masks (delivered + mask bits), send = delivered bulk share",
          berr < 1e-9 and serr < 1e-12, f"{berr:.1e} {serr:.1e}")
    print(f"[r{RANK}] {spec}: bits/value {R['bits']:.4f}", flush=True)


def test_hold_glue():
    # the new options off: dark unset / 'step' = the L1 module bitwise
    l1, info = load_l1_module()
    check("L1 module loaded (options-off comparison)", l1 is not None, f"{L1_MODULE}: {info}")
    steps = 13
    for spec in ("5:acc:out:6:3+h", "5:acc:pkt:0.3", "5:drop:rand:0.5+h"):
        tag = X.link_tag(X.parse_link(spec))
        a = run_link(f"l2-off-{tag}", steps, link=spec)
        b = run_link(f"l2-step-{tag}", steps, link=spec, extra=dict(dark="step"))
        check(f"{spec}: dark 'step' = dark unset bitwise (sums, momenta, weights)", same_run(a["rec"], b["rec"]))
        check(f"{spec}: held column 0, hold_step never true without hold", all(float(r["held"]) == 0.0 for r in a["rows"])
              and not any(a["held"]) and not any(b["held"]))
        if l1 is not None:
            c = run_link(f"l2-l1-{tag}", steps, link=spec, mod=l1)
            check(f"{spec}: new options off = the L1 module bitwise (sums, momenta, weights every step)", same_run(a["rec"], c["rec"]))
            check(f"{spec}: every CSV column of the L1 module identical (but timings)", same_rows(a["rows"], c["rows"], l1.LOG_FIELDS)
                  and tuple(X.LOG_FIELDS) == tuple(l1.LOG_FIELDS) + ("held", "gapn", "gapO2", "gapP2", "catchup"), f"{len(a['rows'])} rows")
    # hold: total outages 3 of every 6 coded steps (n = 4-6, 10-12 = training steps 104-106, 110-112)
    spec = "5:acc:out:6:3+h"
    R = run_link("l2-hold-5aout6x3h", steps, link=spec, extra=dict(dark="hold"), adam=True)
    link_common_checks(f"{spec} hold", R, steps)
    lost = [t >= 1 and (t - 1) % 6 >= 3 for t in range(steps)]
    check(f"{spec} hold: hold_step true exactly on the lost steps, the same on both datacenters",
          R["held"] == lost and R["ok_kinds"] and same_on_both(torch.tensor([float(h) for h in R["held"]], device=DEV)),
          f"held {[t for t, h in enumerate(R['held']) if h]}")
    ok_same = ok_change = True
    for t in range(1, steps):
        g0, m0, w0 = R["rec"][t - 1]
        g1, m1, w1 = R["rec"][t]
        a0, a1 = R["adam"][t - 1], R["adam"][t]
        same = (all(torch.equal(x, y) for x, y in zip(m0, m1)) and all(torch.equal(x, y) for x, y in zip(w0, w1))
                and torch.equal(a0[0], a1[0]) and torch.equal(a0[1], a1[1]) and torch.equal(a0[2], a1[2]) and a0[3] == a1[3])
        if lost[t]:
            ok_same &= same
        else:
            ok_change &= not same and a1[3] == a0[3] + 1
    check(f"{spec} hold: over a held step weights, Muon momenta, Adam param / m / v / step count bitwise unchanged", ok_same)
    check(f"{spec} hold: every other step changes them (Adam step count + 1)", ok_change)
    held_rows = {int(r["step"]) for r in R["rows"] if float(r["held"]) == 1.0}
    check(f"{spec} hold: CSV held = 1 exactly on the held steps, {R['cdc'].n_held} held-step lines",
          held_rows == {100 + t for t in range(steps) if lost[t]} and R["cdc"].n_held == sum(lost))
    # after an outage: the accumulated message goes out and is applied (acc emptied, telescoping)
    ok_acc, tmax = True, 0.0
    for e in R["cdc"].entries:
        for t in (7,):
            ok_acc &= float(R["info"][t - 1][e.name]["acc"].norm()) > 0 and float(R["info"][t][e.name]["acc"].norm()) == 0.0
        s = sum(R["info"][t][e.name]["msg"] - R["info"][t][e.name]["A"] for t in range(1, steps))
        tmax = max(tmax, rel(s, -(R["info"][-1][e.name]["eps"] + R["info"][-1][e.name]["acc"])))
    check(f"{spec} hold: the step after the outage sends the accumulated message (acc full before, empty after)", ok_acc)
    check(f"{spec} hold: telescoping, sum of (message - A) = -(eps_T + acc_T)", tmax < 1e-4, f"max rel diff {tmax:.1e}")


def test_hold_wiring():
    """The optimizer hooks of the patch set: LayerWiseDistributedOptimizer and DistributedOptimizer.step_with_ready_grads
    skip their inner step (and return success) exactly when xdc_codec.hold_step() is true; the codec hooks run either way.
    Objects built without __init__, with the attributes the two methods read."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer

    class Counter:
        def __init__(self):
            self.n = 0

        def step_with_ready_grads(self):
            self.n += 1
            return True

        def step(self):
            self.n += 1

    class Stub:  # stands in for the configured codec
        def __init__(self, flag):
            self.flag, self.b, self.a = flag, 0, 0

        def before_step(self, o):
            self.b += 1

        def after_step(self, o):
            self.a += 1

        def fill_checks(self):
            pass

        def hold_now(self):
            return self.flag

    saved = X._codec
    try:
        for flag in (False, True):
            stub = Stub(flag)
            X._codec = stub
            lw = object.__new__(LayerWiseDistributedOptimizer)
            child = Counter()
            lw.chained_optimizers = [child]
            lw.config = SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=False, overlap_param_gather_with_optimizer_step=False)
            lw.overlap_param_gather = True
            r1 = LayerWiseDistributedOptimizer.step_with_ready_grads(lw)
            do = object.__new__(DistributedOptimizer)
            inner, copies = Counter(), Counter()
            do.optimizer, do.is_stub_optimizer = inner, False
            do.config = SimpleNamespace(timers=None, reuse_grad_buf_for_mxfp8_param_ag=False, overlap_param_gather=True)
            do.ddp_config = SimpleNamespace(overlap_param_gather=True, use_megatron_fsdp=False)
            do._copy_main_params_to_model_params = copies.step
            r2 = DistributedOptimizer.step_with_ready_grads(do)
            n = 0 if flag else 1
            ok = r1 is True and r2 is True and child.n == n and inner.n == n and copies.n == n and stub.b == 1 and stub.a == 1
            check(f"optimizer hooks with hold_step() {flag}: LayerWise child steps {child.n}, DistributedOptimizer inner steps "
                  f"{inner.n}, both return success, codec hooks ran", ok)
    finally:
        X._codec = saved


# ------------------------------------------------------------------------------------------------
# 13. Gap steps restricted to the head directions (brief L3, 2026-12-25)
# ------------------------------------------------------------------------------------------------

# the L2 module (code snapshot p-3eac97ee0b62 of the L2 screens): reference for "gap unset / full"
L2_MODULE = os.environ.get("XDC_L2_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-3eac97ee0b62/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L2_SHA256 = "0a6af66c6dfccd53d58fdd5771a650dd0d05148d0392cca09b73483c557a8cea"
GAP_COLS = ("gapn", "gapO2", "gapP2")


def load_l2_module():
    import hashlib

    if not os.path.exists(L2_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L2_MODULE, "rb").read()).hexdigest()
    if sha != L2_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l2", L2_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def head_projection(Ow, U, hh, tau, d, ch):
    """P_U O P_V from the basis' raw factors, without Basis.fwd / inv: U_h = U[:, :ch], V_full = Q D (Q = the Householder
    product of (hh, tau), D = the sign fix d on its first m columns), V_h = its first ch columns."""
    n = hh.shape[0]
    Q = torch.ormqr(hh, tau, torch.eye(n, device=hh.device, dtype=hh.dtype), left=True, transpose=False)
    Vh = Q[:, :ch] * d[:ch]
    Uh = U[:, :ch]
    return Uh @ (Uh.T @ Ow @ Vh) @ Vh.T, Uh, Vh


def test_gap_pure():
    bad, okd = [], []
    for kw in (dict(link="5:acc:pkt:0.1", gap="head"), dict(link="5:acc:per:1", gap="head"), dict(link="5:acc:out:50:5+h", gap="head"),
               dict(gap="head"), dict(link="5:acc:per:2", gap="half")):
        try:
            X.configure("B", 1.4, None, ef=True, **kw)
            bad.append(str(kw))
        except ValueError:
            pass
    for spec in ("5:acc:per:2", "5:acc:rand:0.5", "5:drop:out:50:5", "5:acc:lag:1", "5:acc:lag:1+pkt:0.1"):
        try:
            X.configure("B", 1.4, None, ef=True, link=spec, gap="head")
            okd.append(spec)
        except ValueError:
            pass
    check("gap='head' refused without steps without bulk (pkt, per:1, +h, no link) and gap='half'; accepted for per:2, rand, "
          "out, lag, lag+pkt", not bad and len(okd) == 5, f"accepted {bad}, refused {sorted(set(['5:acc:per:2', '5:acc:rand:0.5', '5:drop:out:50:5', '5:acc:lag:1', '5:acc:lag:1+pkt:0.1']) - set(okd))}")
    # the decision per coded step n, without a model
    ok = True
    for spec, want in (("5:acc:per:2", lambda n: n % 2 == 1), ("5:acc:lag:2", lambda n: n <= 2),
                       ("5:acc:out:6:3", lambda n: (n - 1) % 6 >= 3), ("5:acc:lag:1+pkt:0.3", lambda n: n <= 1)):
        X.configure("B", 1.4, None, ef=True, link=spec, gap="head")
        c = X._codec
        c.ready = True
        for n in range(1, 13):
            c.n_coded = n - 1
            X.set_step(200 + n)
            ok &= c.gap_now() == want(n)
        X.configure("B", 1.4, None, ef=True, link=spec)
        c = X._codec
        c.ready = True
        for n in range(1, 13):
            c.n_coded = n - 1
            X.set_step(300 + n)
            ok &= not c.gap_now()
    X._codec = X._cfg = None
    check("gap_now: per:2 odd n, lag:2 n <= 2, out:6:3 the outage steps, lag:1+pkt n = 1; never with gap full", ok)


def test_gap_glue():
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    l2, info = load_l2_module()
    check("L2 module loaded (gap-off comparison)", l2 is not None, f"{L2_MODULE}: {info}")
    # (a) gap unset / full = the L2 module bitwise
    for spec, steps in (("5:acc:per:2", 9), ("5:acc:rand:0.5", 13), ("5:acc:out:6:3", 13), ("5:acc:lag:1", 9)):
        tag = X.link_tag(X.parse_link(spec))
        a = run_link(f"l3-off-{tag}", steps, link=spec)
        b = run_link(f"l3-full-{tag}", steps, link=spec, extra=dict(gap="full"))
        check(f"{spec}: gap 'full' = gap unset bitwise (sums, momenta, weights; every CSV column)",
              same_run(a["rec"], b["rec"]) and same_rows(a["rows"], b["rows"], keep))
        check(f"{spec}: gap columns 0 without gap head", all(float(r[c]) == 0.0 for r in a["rows"] for c in GAP_COLS))
        if l2 is not None:
            c = run_link(f"l3-l2-{tag}", steps, link=spec, mod=l2)
            check(f"{spec}: gap unset = the L2 module bitwise (sums, momenta, weights every step)", same_run(a["rec"], c["rec"]))
            check(f"{spec}: every CSV column of the L2 module identical (but timings)", same_rows(a["rows"], c["rows"], l2.LOG_FIELDS)
                  and tuple(X.LOG_FIELDS) == tuple(l2.LOG_FIELDS) + GAP_COLS + ("catchup",), f"{len(a['rows'])} rows")
    # (b) gap head against the same run with gap full (the glue's gradients do not depend on the weights, so the codec's
    # state, the decoded sums and the momenta of the two runs stay bitwise equal; only the weight updates differ)
    for spec, steps in (("5:acc:per:2", 9), ("5:acc:out:6:3", 13), ("5:acc:rand:0.5", 13), ("5:acc:lag:2", 9), ("5:drop:out:6:3", 13)):
        tag = X.link_tag(X.parse_link(spec))
        F = run_link(f"l3-ref-{tag}", steps, link=spec, spy=True)
        H = run_link(f"l3-head-{tag}", steps, link=spec, extra=dict(gap="head"), spy=True)
        link_common_checks(f"{spec} gap head", H, steps)
        lk = X.parse_link(spec)
        want = [t >= 1 and (X.link_step(lk, t) == "head" or (lk["lag"] > 0 and t <= lk["lag"])) for t in range(steps)]
        got = [bool(H["spy"]["G"].get(t, False)) for t in range(steps)]
        check(f"{spec} gap head: restricted exactly on the steps without bulk, the same on both datacenters",
              got == want and any(want) and same_on_both(torch.tensor([float(g) for g in got], device=DEV)),
              f"steps {[t for t in range(steps) if got[t]]}")
        ok_sum = all(torch.equal(a[0], b[0]) for a, b in zip(H["rec"], F["rec"]))
        ok_mom = all(torch.equal(x, y) for a, b in zip(H["rec"], F["rec"]) for x, y in zip(a[1], b[1]))
        ok_o = all(torch.equal(H["spy"]["O"][t][n], F["spy"]["O"][t][n]) for t in range(steps) for n in H["spy"]["O"][t])
        check(f"{spec} gap head: decoded sums, momenta and Muon's own update O bitwise = the gap-full run (every step)",
              ok_sum and ok_mom and ok_o)
        check(f"{spec} gap head: weights differ from the gap-full run after the restricted steps",
              not all(torch.equal(x, y) for x, y in zip(H["rec"][-1][2], F["rec"][-1][2])))
        check(f"{spec} gap head: every CSV column = the gap-full run's but the gap columns (and timings)",
              same_rows(H["rows"], F["rows"], [f for f in keep if f not in GAP_COLS]))
        perr = oerr = 0.0
        ok_deliv = ok_both = True
        exp = defaultdict(lambda: [0.0, 0.0, 0.0])
        for t in range(1, steps):
            for e in H["cdc"].entries:
                O, Uf = H["spy"]["O"][t][e.name], H["spy"]["U"][t][e.name]
                ok_both &= same_on_both(Uf)
                if not want[t]:
                    ok_deliv &= torch.equal(Uf, O)
                    continue
                parts = []
                for p, Op, Fp, (Ub, hh, tau, d, T, ch) in zip(e.parts, X.split_parts(O.contiguous(), e.qkv),
                                                              X.split_parts(Uf.contiguous(), e.qkv), H["spy"]["B"][t][e.name]):
                    Ow = X.wide(Op, T).float()
                    Pw, Uh, Vh = head_projection(Ow, Ub, hh, tau, d, ch)
                    parts.append(X.wide(Pw, T))
                    Fw = X.wide(Fp, T).float()
                    oerr = max(oerr, float((Fw - Uh @ (Uh.T @ Fw @ Vh) @ Vh.T).norm() / Ow.norm()))
                    s = exp[(100 + t, p.kind)]
                    s[0] += 1
                    s[1] += float(X.s64(Ow))
                    s[2] += float(X.s64(Pw))
                perr = max(perr, rel(Uf, X.merge_parts(parts, e.qkv, e.shape)))
        check(f"{spec} gap head: applied update = P_U O P_V computed from the basis factors (restricted steps)", perr < 1e-5,
              f"max rel {perr:.1e}")
        check(f"{spec} gap head: applied update has no component outside the head subspace (to rounding)", oerr < 1e-5,
              f"max rel {oerr:.1e}")
        check(f"{spec} gap head: applied update identical on both datacenters (every step)", ok_both)
        check(f"{spec} gap head: steps with bulk apply Muon's update O bitwise", ok_deliv)
        cerr, ok_n = 0.0, True
        for r in H["rows"]:
            s = exp.get((int(r["step"]), r["kind"]), [0.0, 0.0, 0.0])
            ok_n &= float(r["gapn"]) == s[0]
            for j, c in ((1, "gapO2"), (2, "gapP2")):
                cerr = max(cerr, abs(float(r[c]) - s[j]) / max(s[j], 1e-30) if s[j] > 0 else abs(float(r[c])))
        check(f"{spec} gap head: CSV gapn = restricted parts, gapO2 / gapP2 = |O|^2 / |P O|^2 (own count)", ok_n and cerr < 1e-5,
              f"max rel {cerr:.1e}")
        check(f"{spec} gap head: one gap-step line per restricted step", H["cdc"].n_gap == sum(want), f"{H['cdc'].n_gap}")
        kept = [float(r["gapP2"]) / float(r["gapO2"]) for r in H["rows"] if float(r["gapO2"]) > 0]
        print(f"[r{RANK}] {spec} gap head: {sum(want)} restricted steps, kept energy share {min(kept):.3f} … {max(kept):.3f}", flush=True)


# ------------------------------------------------------------------------------------------------
# 14. Slow-link mode: per:k+lag:d (brief L4, 2026-12-25)
# ------------------------------------------------------------------------------------------------

# the L3 module (code snapshot p-dd72c4b0fde9 of the J screens): reference for "per:k without lag unchanged"
L3_MODULE = os.environ.get("XDC_L3_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-dd72c4b0fde9/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L3_SHA256 = "954d9a1f09b991cfb3ae84d615f1b1a8ebb64a1ac5de89e7bea8aeda8897e25a"
L4_LINKS = {"5:acc:per:2+lag:1": "5aper2lag1", "5:acc:per:2+lag:2": "5aper2lag2", "5:acc:per:4+lag:1": "5aper4lag1",
            "10:drop:per:3+lag:2": "10dper3lag2"}


def load_l3_module():
    import hashlib

    if not os.path.exists(L3_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L3_MODULE, "rb").read()).hexdigest()
    if sha != L3_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l3", L3_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def applied_bulk(k, d, n):
    """per:k+lag:d: coded step n applies the bulk sent at n - d (send steps: n % k == 0)."""
    return n > d and (n - d) % k == 0


def test_perlag_pure():
    lk = X.parse_link("5:acc:per:2+lag:1")
    ok = (lk["kind"], lk["k"], lk["lag"], lk["head"]) == ("per", 2, 1, False) and X.link_jbar(lk) == 2.0
    ok &= all(X.link_tag(X.parse_link(s)) == t for s, t in L4_LINKS.items())
    ok &= X.parse_link("5:acc:per:2")["lag"] == 0 and X.link_tag(X.parse_link("5:acc:per:2")) == "5aper2"
    ok &= [X.link_step(lk, n) for n in range(1, 7)] == ["head", "send"] * 3
    check("parse_link / link_tag (= launch.sh's) / link_step for per:k+lag:d; per:k unchanged", ok)
    bad = []
    for s in ("5:acc:per:2+lag:0", "5:acc:per:0+lag:1", "5:acc:per:2+lag:1+h", "5:acc:per:2+lag", "5:acc:per:2+lag:1:3",
              "5:acc:per:2+pkt:0.1"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    try:
        X.configure("B", 1.4, None, ef=True, link="5:acc:per:1+lag:1", gap="head")
    except ValueError:
        bad.append("per:1+lag:1 with gap head refused")
    check("malformed per:k+lag:d specs refused; per:1+lag:1 takes gap head (steps n <= d have no bulk)", not bad, f"{bad}")
    ok = True
    for k, d in ((2, 1), (2, 2), (4, 1), (3, 2)):
        X.configure("B", 1.4, None, ef=True, link=f"5:acc:per:{k}+lag:{d}", gap="head")
        c = X._codec
        c.ready = True
        for n in range(1, 17):
            c.n_coded = n - 1
            X.set_step(400 + 20 * k + 5 * d + n)
            ok &= c.gap_now() == (not applied_bulk(k, d, n))
    X._codec = X._cfg = None
    check("gap_now for per:k+lag:d: restricted iff no bulk applied (n <= d or step n - d sent none)", ok)


def perlag_checks(tag, R, k, d, steps):
    """The sender is per:k's (send iff n % k == 0, bulk piece only then, head piece = message on a head step); the view of
    step n = head_n + the bulk piece of n - d if that step sent one (bitwise), its bf16 as sent bitwise; head + bulk piece
    = message; applied views + bulks in flight = sum of messages; sender telescoping (acc)."""
    ok_kind = ok_late = ok_view = True
    split = tel = tels = 0.0
    for e in R["cdc"].entries:
        for t in range(1, steps):
            st = R["info"][t][e.name]
            send = t % k == 0
            ok_kind &= st["kind"] == ("send" if send else "head") and ((st["bulk"] is not None) == send)
            if not send:
                ok_kind &= torch.equal(st["head"], st["msg32"])
            else:
                split = max(split, rel(st["head"] + st["bulk"], st["msg32"]))
            want = R["info"][t - d][e.name]["bulk"] if applied_bulk(k, d, t) else None
            late = st["late"]
            ok_late &= (late is None) == (want is None) and (want is None or torch.equal(late, want))
            v = st["head"] + late if late is not None else st["head"]
            ok_view &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
        sv = sum(R["info"][t][e.name]["view32"].double() for t in range(1, steps))
        sm = sum(R["info"][t][e.name]["msg32"].double() for t in range(1, steps))
        fl = sum((R["info"][t][e.name]["bulk"].double() for t in range(max(1, steps - d), steps)
                  if R["info"][t][e.name]["bulk"] is not None), torch.zeros(e.shape, dtype=torch.float64, device=DEV))
        tel = max(tel, rel(sv + fl, sm))
        s = sum(R["info"][t][e.name]["msg32"].double() - R["info"][t][e.name]["A"] for t in range(1, steps))
        tels = max(tels, rel(s, -(R["info"][-1][e.name]["eps"] + R["info"][-1][e.name]["acc"])))
    check(f"{tag}: sender = per:{k} (send iff n % {k} == 0; bulk piece only then; head-only message = head piece)", ok_kind)
    check(f"{tag}: bulk applied at n = the bulk piece sent at n - {d} bitwise (none if that step sent none or n <= {d})", ok_late)
    check(f"{tag}: view = head_n + late bulk (fp32), as sent = its bf16 / 2, bitwise", ok_view)
    check(f"{tag}: head piece + bulk piece = message (send steps)", split < 1e-6, f"max rel {split:.1e}")
    check(f"{tag}: applied views + bulks in flight = sum of the messages", tel < 1e-5, f"max rel {tel:.1e}")
    check(f"{tag}: sender telescoping, sum of (message - A) = -(eps_T + acc_T)", tels < 1e-4, f"max rel {tels:.1e}")


def test_perlag_glue():
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    # per:k without lag (and lag alone with gap head, whose rule was rewritten) = the L3 module bitwise
    l3, info = load_l3_module()
    check("L3 module loaded (per:k-unchanged comparison)", l3 is not None, f"{L3_MODULE}: {info}")
    if l3 is not None:
        for spec, extra, steps in (("5:acc:per:2", None, 13), ("5:acc:per:4", dict(gap="head"), 13), ("5:acc:lag:2", dict(gap="head"), 9),
                                   ("5:acc:lag:1+pkt:0.3", dict(gap="head"), 9)):
            tag = X.link_tag(X.parse_link(spec)) + ("-gap" if extra else "")
            a = run_link(f"l4-new-{tag}", steps, link=spec, extra=extra)
            c = run_link(f"l4-l3-{tag}", steps, link=spec, extra=extra, mod=l3)
            check(f"{spec}{' gap head' if extra else ''}: = the L3 module bitwise (sums, momenta, weights every step; every CSV column)",
                  same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], [f for f in l3.LOG_FIELDS if f not in ("sec_hook", "sec_opt")])
                  and tuple(X.LOG_FIELDS) == tuple(l3.LOG_FIELDS) + ("catchup",),
                  f"{len(a['rows'])} rows")
    steps = 13
    refs = {k: run_link(f"l4-ref-per{k}", steps, link=f"5:acc:per:{k}") for k in (2, 4)}
    for k, d, gap in ((2, 1, False), (2, 1, True), (2, 2, True), (4, 1, True), (3, 2, False)):
        spec = f"5:acc:per:{k}+lag:{d}"
        tag = spec + (" gap head" if gap else "")
        R = run_link(f"l4-{X.link_tag(X.parse_link(spec))}{'-gap' if gap else ''}", steps, link=spec,
                     extra=dict(gap="head") if gap else None, spy=gap)
        link_common_checks(tag, R, steps)
        perlag_checks(tag, R, k, d, steps)
        berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / max(R["exp_bits"][(int(r["step"]), r["kind"])], 1.0)
                   for r in R["rows"])
        sends = {int(r["step"]): float(r["send"]) for r in R["rows"]}
        check(f"{tag}: CSV bits = per:{k}'s own count (send steps all bins, others the head bins), send = 1 exactly on send steps",
              berr < 1e-9 and all(v == (1.0 if (s - 100) % k == 0 else 0.0) for s, v in sends.items()), f"max rel {berr:.1e}")
        if k in refs:  # same state until the first send step: messages, eps, bits bitwise per:k's
            P = refs[k]
            ok = all(torch.equal(R["info"][t][n]["msg32"], P["info"][t][n]["msg"].float()) and torch.equal(R["info"][t][n]["eps"], P["info"][t][n]["eps"])
                     for t in range(1, k + 1) for n in R["info"][t])
            rows_r = [r["bits"] for r in R["rows"] if int(r["step"]) <= 100 + k]
            rows_p = [r["bits"] for r in P["rows"] if int(r["step"]) <= 100 + k]
            check(f"{tag}: coded steps 1-{k} (same state as per:{k} without lag) bitwise per:{k}'s: messages, eps, bits",
                  ok and rows_r == rows_p and len(rows_r) > 0)
        if gap:
            want = [t >= 1 and not applied_bulk(k, d, t) for t in range(steps)]
            got = [bool(R["spy"]["G"].get(t, False)) for t in range(steps)]
            check(f"{tag}: restricted exactly on the steps without an applied bulk, the same on both datacenters",
                  got == want and same_on_both(torch.tensor([float(g) for g in got], device=DEV)),
                  f"restricted {[t for t in range(steps) if got[t]]}")
            perr, ok_deliv = 0.0, True
            for t in range(1, steps):
                for e in R["cdc"].entries:
                    O, Uf = R["spy"]["O"][t][e.name], R["spy"]["U"][t][e.name]
                    if not want[t]:
                        ok_deliv &= torch.equal(Uf, O)
                        continue
                    parts = []
                    for p, Op, (Ub, hh, tau, dd, T, ch) in zip(e.parts, X.split_parts(O.contiguous(), e.qkv), R["spy"]["B"][t][e.name]):
                        parts.append(X.wide(head_projection(X.wide(Op, T).float(), Ub, hh, tau, dd, ch)[0], T))
                    perr = max(perr, rel(Uf, X.merge_parts(parts, e.qkv, e.shape)))
            check(f"{tag}: restricted steps apply P_U O P_V, steps with an applied bulk apply O bitwise", perr < 1e-5 and ok_deliv,
                  f"max rel {perr:.1e}")
        print(f"[r{RANK}] {tag}: bits/value {R['bits']:.4f}", flush=True)


# ------------------------------------------------------------------------------------------------
# 15. Catch-up on bulk steps (brief L5, 2026-12-25)
# ------------------------------------------------------------------------------------------------

# the L4 module (code snapshot p-42ff3364a411 of the M screens): reference for "no catch-up knob = today's path"
L4_MODULE = os.environ.get("XDC_L4_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-42ff3364a411/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L4_SHA256 = "801985afb4112678a804ea225d9f6f6b0cb8e78a8e6236d182c0286dac0a593c"


def load_l4_module():
    import hashlib

    if not os.path.exists(L4_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L4_MODULE, "rb").read()).hexdigest()
    if sha != L4_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l4", L4_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def bulk_applied(lk, n):
    """Whether coded step n applies a bulk (the complement of the gap-step rule)."""
    if lk["lag"]:
        return n > lk["lag"] and X.link_step(lk, n - lk["lag"]) in ("send", "pkt")
    return X.link_step(lk, n) in ("send", "pkt")


def expected_catchup(spec, cu, steps):
    """The catch-up factor per coded step t (index = t; 0 on gap steps): fixed c, or auto = steps since the previous bulk
    step (1 for the first), capped."""
    lk, out, last = X.parse_link(spec), [0.0], None
    for t in range(1, steps):
        if not bulk_applied(lk, t):
            out.append(0.0)
            continue
        if cu.startswith("auto"):
            cap = float(cu[5:]) if ":" in cu else float("inf")
            out.append(float(min(1 if last is None else t - last, cap)))
        else:
            out.append(float(cu))
        last = t
    return out


def test_catchup_pure():
    # brief L6 changed the rules: any c > 0, a link pattern instead of gap head (parse_catchup(spec, parsed link))
    lk = X.parse_link("5:acc:per:2")
    ok = (X.parse_catchup("2", lk) == ("fixed", 2.0) and X.parse_catchup("1.5", lk) == ("fixed", 1.5)
          and X.parse_catchup("0.5", lk) == ("fixed", 0.5)
          and X.parse_catchup("auto", lk) == ("auto", float("inf")) and X.parse_catchup("auto:4", lk) == ("auto", 4.0)
          and X.parse_catchup(None, None) is None and X.parse_catchup("", lk) is None)
    check("parse_catchup: numbers > 0 (0.5 since brief L6), auto, auto:<max>; off when unset", ok)
    bad = []
    for s, g in (("0", lk), ("-1", lk), ("auto:0", lk), ("foo", lk), ("auto:x", lk), ("inf", lk), ("2", None)):
        try:
            X.parse_catchup(s, g)
            bad.append((s, g))
        except ValueError:
            pass
    try:
        X.configure("B", 1.4, None, ef=True, catchup="2")
        bad.append("configure without a link")
    except ValueError:
        pass
    try:
        X.configure("B", 1.4, None, ef=True, link="5:acc:per:2", catchup="2")
    except ValueError:
        bad.append("configure with a link but no gap head refused")
    X._codec = X._cfg = None
    check("catchup refused at <= 0, with a bad cap, non-numeric, infinite, and without a link; accepted without gap head",
          not bad, f"{bad}")
    # the per-step factor without a model (after_step's bookkeeping mimicked: cu_last = n after a bulk step)
    ok = True
    for spec, cu in (("5:acc:per:2+lag:1", "auto"), ("5:acc:per:4", "auto:2"), ("5:acc:per:4+lag:1", "auto"),
                     ("5:acc:rand:0.5", "auto:4"), ("5:acc:per:2+lag:1", "2")):
        X.configure("B", 1.4, None, ef=True, link=spec, gap="head", catchup=cu)
        c = X._codec
        c.ready = True
        want = expected_catchup(spec, cu, 25)
        for n in range(1, 25):
            c.n_coded = n - 1
            X.set_step(700 + n)
            v = c.catchup_now()
            ok &= v == want[n]
            if v > 0:
                c.cu_last = n
    X._codec = X._cfg = None
    check("catchup_now: fixed c on bulk steps, auto = steps since the previous bulk step (k for per:k with and without lag, "
          "the run rule for rand), capped, 1 on the first bulk step, 0 on gap steps", ok)


def test_catchup_glue():
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    steps = 13
    base = "5:acc:per:2+lag:1"
    F = run_link("l5-ref-per2lag1", steps, link=base, extra=dict(gap="head"), spy=True)
    l4, info = load_l4_module()
    check("L4 module loaded (no-knob comparison)", l4 is not None, f"{L4_MODULE}: {info}")
    if l4 is not None:
        c = run_link("l5-l4-per2lag1", steps, link=base, extra=dict(gap="head"), mod=l4)
        check(f"{base} gap head, no catch-up knob = the L4 module bitwise (sums, momenta, weights; every L4 CSV column)",
              same_run(F["rec"], c["rec"]) and same_rows(F["rows"], c["rows"], [f for f in l4.LOG_FIELDS if f not in ("sec_hook", "sec_opt")])
              and tuple(X.LOG_FIELDS) == tuple(l4.LOG_FIELDS) + ("catchup",))
    one = run_link("l5-cu1-per2lag1", steps, link=base, extra=dict(gap="head", catchup="1"))
    check(f"{base} catch-up 1 = no knob bitwise (sums, momenta, weights; every CSV column but catchup)",
          same_run(one["rec"], F["rec"]) and same_rows(one["rows"], F["rows"], [f for f in keep if f != "catchup"]))
    for spec, cu, spy in ((base, "2", True), ("5:acc:per:2", "auto", False), ("5:acc:per:4+lag:1", "auto", True),
                          ("5:acc:per:4", "auto:2", False), ("5:acc:rand:0.5", "auto:4", True)):
        tag = f"{spec} catch-up {cu}"
        R = run_link(f"l5-{X.link_tag(X.parse_link(spec))}-cu{cu.replace(':', '')}", steps, link=spec,
                     extra=dict(gap="head", catchup=cu), spy=spy)
        link_common_checks(tag, R, steps)
        want = expected_catchup(spec, cu, steps)
        col = defaultdict(set)
        for r in R["rows"]:
            col[int(r["step"]) - 100].add(float(r["catchup"]))
        check(f"{tag}: CSV catchup = the expected factor every step (0 on gap steps)",
              all(col[t] == {want[t]} for t in range(1, steps)), f"{[want[t] for t in range(1, steps)]}")
        if not spy:
            continue
        lk = X.parse_link(spec)
        if spec == base:  # same codec state as the run without catch-up (the glue's gradients do not depend on weights)
            ok = all(torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1])) for a, b in zip(R["rec"], F["rec"]))
            ok &= all(torch.equal(R["spy"]["O"][t][n], F["spy"]["O"][t][n]) for t in range(steps) for n in R["spy"]["O"][t])
            check(f"{tag}: decoded sums, momenta and Muon's O bitwise = the run without catch-up; every CSV column but catchup",
                  ok and same_rows(R["rows"], F["rows"], [f for f in keep if f != "catchup"]))
        cerr = herr = 0.0
        ok_one = ok_both = True
        for t in range(1, steps):
            for e in R["cdc"].entries:
                O, Uf = R["spy"]["O"][t][e.name], R["spy"]["U"][t][e.name]
                ok_both &= same_on_both(Uf)
                if want[t] == 1.0:
                    ok_one &= torch.equal(Uf, O)
                    continue
                parts = []
                for p, Op, (Ub, hh, tau, dd, T, ch) in zip(e.parts, X.split_parts(O.contiguous(), e.qkv), R["spy"]["B"][t][e.name]):
                    Ow = X.wide(Op, T).float()
                    H = head_projection(Ow, Ub, hh, tau, dd, ch)[0]
                    parts.append(X.wide(H + want[t] * (Ow - H) if want[t] > 0 else H, T))
                err = rel(Uf, X.merge_parts(parts, e.qkv, e.shape))
                if want[t] > 0:
                    cerr = max(cerr, err)
                else:
                    herr = max(herr, err)
        check(f"{tag}: bulk steps apply H + c (O - H) (c from the rule), gap steps H, c = 1 steps O bitwise",
              cerr < 1e-5 and herr < 1e-5 and ok_one, f"max rel {cerr:.1e} / {herr:.1e}")
        check(f"{tag}: applied update identical on both datacenters (every step)", ok_both)
        print(f"[r{RANK}] {tag}: factors {[want[t] for t in range(1, steps)]}", flush=True)


# ------------------------------------------------------------------------------------------------
# 16. Delay tests: whole message late, head late, damped bulk step (brief L6, 2026-12-25)
# ------------------------------------------------------------------------------------------------

# the L5 module (code snapshot p-23adf5abf58c of the N screens): reference for "everything existing unchanged"
L5_MODULE = os.environ.get("XDC_L5_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-23adf5abf58c/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L5_SHA256 = "e204703b0e7cf41511118e6beba927916d41e881f02ea443fa7c2fc526e0dd06"
L6_LINKS = {"5:acc:alllag:1": "5aalllag1", "5:acc:alllag:2": "5aalllag2", "5:acc:headlag:1": "5aheadlag1",
            "10:drop:headlag:3": "10dheadlag3"}


def load_l5_module():
    import hashlib

    if not os.path.exists(L5_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L5_MODULE, "rb").read()).hexdigest()
    if sha != L5_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l5", L5_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_delay_pure():
    a, h, b = X.parse_link("5:acc:alllag:2"), X.parse_link("5:acc:headlag:1"), X.parse_link("5:acc:lag:1")
    ok = ((a["kind"], a["lag"], a.get("late"), a["head"]) == ("lag", 2, "all", False)
          and (h["kind"], h["lag"], h.get("late")) == ("lag", 1, "head") and b.get("late", "bulk") == "bulk")
    ok &= all(X.link_tag(X.parse_link(s)) == t for s, t in L6_LINKS.items()) and X.link_tag(b) == "5alag1"
    ok &= all(X.link_step(a, n) == "send" and X.link_step(h, n) == "send" for n in range(1, 6))
    check("parse_link / link_tag (= launch.sh's) / link_step for alllag:d and headlag:d; lag:d unchanged", ok)
    bad = []
    for s in ("5:acc:alllag:0", "5:acc:headlag:1+h", "5:acc:alllag:1+pkt:0.1", "5:acc:headlag", "5:acc:alllag:1:2"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    try:
        X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:1", gap="head")
        bad.append("gap head with headlag accepted")
    except ValueError:
        pass
    try:
        X.configure("B", 1.4, None, ef=True, link="5:acc:alllag:1", gap="head")
        X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:1", catchup="0.5")
    except ValueError as err:
        bad.append(f"refused: {err}")
    check("malformed alllag / headlag specs and gap head with headlag refused; gap head with alllag and catch-up with "
          "headlag accepted", not bad, f"{bad}")
    ok = True
    for spec, want in (("5:acc:alllag:2", lambda n: n <= 2), ("5:acc:headlag:2", lambda n: False), ("5:acc:lag:2", lambda n: n <= 2)):
        X.configure("B", 1.4, None, ef=True, link=spec, catchup="0.5")
        c = X._codec
        c.ready = True
        for n in range(1, 9):
            c.n_coded = n - 1
            X.set_step(900 + n)
            ok &= c._no_bulk_now() == want(n) and c.catchup_now() == (0.0 if want(n) else 0.5)
    X._codec = X._cfg = None
    check("bulk steps: alllag:2 and lag:2 from n = 3 on, headlag:2 every step; catch-up 0.5 exactly there", ok)


def delay_checks(tag, R, d, mode, steps, P):
    """alllag (mode all): view_n = message_(n-d) bitwise, 0 for n <= d (decoded sum 0, momentum only decays); headlag
    (mode head): view_n = head_(n-d) + bulk_n bitwise, bulk_n for n <= d. Sender = per:1's: residual formula bitwise,
    first coded step bitwise per:1, bits all bins; applied views + pieces in flight = sum of messages."""
    ok_late = ok_view = ok_res = ok_zero = True
    tel = mom = 0.0
    for e in R["cdc"].entries:
        for t in range(1, steps):
            st = R["info"][t][e.name]
            key = "msg32" if mode == "all" else "head"
            want = R["info"][t - d][e.name][key] if t > d else None
            late = st["late"]
            ok_late &= (late is None) == (want is None) and (want is None or torch.equal(late, want))
            if mode == "all":
                v = late if late is not None else torch.zeros_like(st["msg32"])
            else:
                v = late + st["bulk"] if late is not None else st["bulk"]
            ok_view &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], (st["A32"] + prev) - ref)
        key = "msg32" if mode == "all" else "head"
        sv = sum(R["info"][t][e.name]["view32"].double() for t in range(1, steps))
        sm = sum(R["info"][t][e.name]["msg32"].double() for t in range(1, steps))
        fl = sum(R["info"][t][e.name][key].double() for t in range(max(1, steps - d), steps))
        tel = max(tel, rel(sv + fl, sm))
    if mode == "all":  # the first d coded steps: nothing applied, Muon on its momentum alone
        for t in range(1, d + 1):
            ok_zero &= int(torch.count_nonzero(R["rec"][t][0])) == 0
            mom = max(mom, max(rel(m1, 0.95 * m0) for m0, m1 in zip(R["rec"][t - 1][1], R["rec"][t][1])))
        check(f"{tag}: coded steps 1-{d}: decoded sums exactly 0, momenta = 0.95 x the previous (Muon on momentum alone)",
              ok_zero and mom < 1e-6, f"max rel {mom:.1e}")
    what = "message" if mode == "all" else "head piece"
    check(f"{tag}: the {what} applied at n is that of n - {d} bitwise, none before step 1 + {d}", ok_late)
    check(f"{tag}: view = {'message_(n-d)' if mode == 'all' else 'head_(n-d) + bulk_n'} (fp32), as sent = its bf16 / 2, bitwise", ok_view)
    check(f"{tag}: residual = A + eps_(n-1) - message as sent without lag (bitwise, every step)", ok_res)
    check(f"{tag}: applied views + pieces in flight = sum of the messages", tel < 1e-5, f"max rel {tel:.1e}")
    first = all(torch.equal(R["info"][1][n]["msg32"], P["info"][1][n]["msg"].float()) and torch.equal(R["info"][1][n]["eps"], P["info"][1][n]["eps"])
                for n in R["info"][1])
    first &= [r["bits"] for r in R["rows"] if r["step"] == "101"] == [r["bits"] for r in P["rows"] if r["step"] == "101"]
    check(f"{tag}: first coded step (same state) = 5:acc:per:1 bitwise: message, eps, bits", first)
    berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / R["exp_bits"][(int(r["step"]), r["kind"])] for r in R["rows"])
    check(f"{tag}: CSV bits = all bins every step, send 1", berr < 1e-9 and all(float(r["send"]) == 1.0 for r in R["rows"]),
          f"max rel {berr:.1e}")


def catchup_spy_checks(tag, R, want):
    """With the spies: steps with want[t] = c > 0 apply H + c (O - H), steps with 0 apply O bitwise (no gap head here)."""
    cerr, ok_o, ok_both = 0.0, True, True
    for t in range(1, len(want)):
        for e in R["cdc"].entries:
            O, Uf = R["spy"]["O"][t][e.name], R["spy"]["U"][t][e.name]
            ok_both &= same_on_both(Uf)
            if want[t] == 0.0:
                ok_o &= torch.equal(Uf, O)
                continue
            parts = []
            for p, Op, (Ub, hh, tau, dd, T, ch) in zip(e.parts, X.split_parts(O.contiguous(), e.qkv), R["spy"]["B"][t][e.name]):
                Ow = X.wide(Op, T).float()
                H = head_projection(Ow, Ub, hh, tau, dd, ch)[0]
                parts.append(X.wide(H + want[t] * (Ow - H), T))
            cerr = max(cerr, rel(Uf, X.merge_parts(parts, e.qkv, e.shape)))
    col = defaultdict(set)
    for r in R["rows"]:
        col[int(r["step"]) - 100].add(float(r["catchup"]))
    check(f"{tag}: bulk steps apply H + c (O - H), steps without a bulk apply O bitwise", cerr < 1e-5 and ok_o, f"max rel {cerr:.1e}")
    check(f"{tag}: applied update identical on both datacenters; CSV catchup = c on bulk steps, 0 otherwise",
          ok_both and all(col[t] == {want[t]} for t in range(1, len(want))))


def test_delay_glue():
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    steps = 9
    P = run_link("l6-per1", steps, link="5:acc:per:1", spy=True)
    for spec, d, mode in (("5:acc:alllag:1", 1, "all"), ("5:acc:alllag:2", 2, "all"), ("5:acc:headlag:1", 1, "head"),
                          ("5:acc:headlag:2", 2, "head")):
        R = run_link(f"l6-{X.link_tag(X.parse_link(spec))}", steps, link=spec)
        link_common_checks(spec, R, steps)
        delay_checks(spec, R, d, mode, steps, P)
        print(f"[r{RANK}] {spec}: bits/value {R['bits']:.4f}", flush=True)
    # damped bulk step on a link without impairment (per:1 = plain B + EF) and with the bulk two steps late
    C = run_link("l6-per1-cu0.5", steps, link="5:acc:per:1", extra=dict(catchup="0.5"), spy=True)
    link_common_checks("5:acc:per:1 catch-up 0.5", C, steps)
    ok = all(torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1])) for a, b in zip(C["rec"], P["rec"]))
    ok &= all(torch.equal(C["spy"]["O"][t][n], P["spy"]["O"][t][n]) for t in range(steps) for n in C["spy"]["O"][t])
    check("5:acc:per:1 catch-up 0.5: decoded sums, momenta and Muon's O bitwise = per:1 without the knob; every CSV column "
          "but catchup", ok and same_rows(C["rows"], P["rows"], [f for f in keep if f != "catchup"]))
    catchup_spy_checks("5:acc:per:1 catch-up 0.5", C, [0.0] + [0.5] * (steps - 1))
    one = run_link("l6-per1-cu1", steps, link="5:acc:per:1", extra=dict(catchup="1"))
    check("5:acc:per:1 catch-up 1 = no knob bitwise (sums, momenta, weights; every CSV column but catchup)",
          same_run(one["rec"], P["rec"]) and same_rows(one["rows"], P["rows"], [f for f in keep if f != "catchup"]))
    G = run_link("l6-lag2-cu0.5", steps, link="5:acc:lag:2", extra=dict(catchup="0.5"), spy=True)
    link_common_checks("5:acc:lag:2 catch-up 0.5", G, steps)
    catchup_spy_checks("5:acc:lag:2 catch-up 0.5", G, [0.0, 0.0, 0.0] + [0.5] * (steps - 3))
    # everything that existed: the L5 module bitwise
    l5, info = load_l5_module()
    check("L5 module loaded (unchanged-paths comparison)", l5 is not None, f"{L5_MODULE}: {info}")
    if l5 is not None:
        check("LOG_FIELDS unchanged since L5", tuple(X.LOG_FIELDS) == tuple(l5.LOG_FIELDS))
        for spec, extra in (("5:acc:lag:1", None), ("5:acc:per:2+lag:1", dict(gap="head", catchup="2")),
                            ("5:acc:per:2", dict(gap="head", catchup="auto")), ("5:acc:lag:1+pkt:0.3+h", None)):
            tag = X.link_tag(X.parse_link(spec)) + ("-" + "-".join(f"{k}{v}" for k, v in extra.items()) if extra else "")
            a = run_link(f"l6-new-{tag}", steps, link=spec, extra=extra)
            c = run_link(f"l6-l5-{tag}", steps, link=spec, extra=extra, mod=l5)
            check(f"{spec} {extra or ''}: = the L5 module bitwise (sums, momenta, weights every step; every CSV column)",
                  same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep), f"{len(a['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 17. Own gradient now, the other datacenter's part late (brief L7, 2026-12-25)
# ------------------------------------------------------------------------------------------------

# the L6 module (code snapshot p-09fc15b2feeb of the Q screens, capstor build): reference for "everything existing unchanged"
L6_MODULE = os.environ.get("XDC_L6_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l6/mb-c0e164ed2a_mlm-a0f793dfa4_p-09fc15b2feeb/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L6_SHA256 = "11ac98554884dcbb8c93a6c32262ce6297fb99da6f5822dd7b6b5294a0471106"
L7_LINKS = {"5:acc:own:1": "5aown1", "5:acc:own:8": "5aown8", "5:acc:own:inf": "5aowninf", "10:drop:own:2": "10down2"}


def load_l6_module():
    import hashlib

    if not os.path.exists(L6_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L6_MODULE, "rb").read()).hexdigest()
    if sha != L6_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l6", L6_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def gather2(x):
    xs = [torch.empty_like(x) for _ in range(WORLD)]
    dist.all_gather(xs, x.contiguous())
    return xs


def test_own_pure():
    o, i = X.parse_link("5:acc:own:2"), X.parse_link("5:acc:own:inf")
    ok = ((o["kind"], o.get("late"), o["own"], o["lag"], o["head"]) == ("lag", "own", 2, 2, False)
          and (i["kind"], i.get("late"), i["own"], i["lag"]) == ("lag", "own", "inf", 0))
    ok &= all(X.link_tag(X.parse_link(s)) == t for s, t in L7_LINKS.items())
    ok &= all(X.link_step(o, n) == "send" and X.link_step(i, n) == "send" for n in range(1, 5))
    check("parse_link / link_tag (= launch.sh's) / link_step for own:d and own:inf", ok)
    bad = []
    for s in ("5:acc:own:0", "5:acc:own:x", "5:acc:own:1+h", "5:acc:own:1+pkt:0.1", "5:acc:own", "5:acc:own:1:2"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    for kw in (dict(gap="head"), dict(catchup="0.5"), dict(dark="hold")):
        try:
            X.configure("B", 1.4, None, ef=True, link="5:acc:own:1", **kw)
            bad.append(str(kw))
        except ValueError:
            pass
    X._codec = X._cfg = None
    check("malformed own specs refused; own with gap head, catch-up or dark hold refused", not bad, f"{bad}")


def own_checks(tag, R, d, steps, P):
    """own:d (d None = inf). Rank 0 = A puts a_n - a_(n-d)/2 (a_n for n <= d), rank 1 = B puts b_hat_(n-d)/2 (0): the views
    bitwise against independent copies (gathered from both ranks); the decoded sum = a_n + (b_hat_(n-d) - a_(n-d))/2 to
    the buffer's rounding; the total over the run = sum (a + b_hat)/2 up to the last d steps; the sender is per:1's."""
    ok_view = ok_res = ok_inf = True
    gerr = terr = 0.0
    for e in R["cdc"].entries:
        a, b, S = {}, {}, {}
        for t in range(1, steps):
            st = R["info"][t][e.name]
            a[t] = gather2(st["A32"])[0]
            b[t] = gather2(st["msg32"])[1]
            S[t] = e.slice(R["rec"][t][0]).float()
        for t in range(1, steps):
            st = R["info"][t][e.name]
            late = d is not None and t > d
            if RANK == 0:
                want = a[t] - 0.5 * a[t - d] if late else a[t]
            else:
                want = 0.5 * b[t - d] if late else torch.zeros_like(st["msg32"])
            ok_view &= torch.equal(st["view32"], want) and torch.equal(st["view16"], want.to(st["view16"].dtype))
            G = a[t].double() + (0.5 * (b[t - d].double() - a[t - d].double()) if late else 0.0)
            gerr = max(gerr, rel(S[t].double(), G))
            if d is None:
                ok_inf &= torch.equal(S[t], a[t])
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], (st["A32"] + prev) - ref)
        T = steps - 1
        tot = sum(S[t].double() for t in range(1, steps))
        if d is None:
            want_tot = sum(a[t].double() for t in range(1, steps))
        else:
            want_tot = sum(0.5 * (a[t].double() + b[t].double()) for t in range(1, steps))
            want_tot = want_tot + sum(0.5 * (a[t].double() - b[t].double()) for t in range(max(1, T - d + 1), steps))
        terr = max(terr, rel(tot, want_tot))
    dd = "inf" if d is None else d
    check(f"{tag}: views bitwise: A (rank 0) a_n - a_(n-{dd})/2, B (rank 1) b_hat_(n-{dd})/2; a_n alone and 0 before step 1 + d",
          ok_view)
    check(f"{tag}: decoded sum = a_n + (b_hat_(n-d) - a_(n-d))/2 (from independent copies, to the bf16 buffer's rounding)",
          gerr < 1e-2, f"max rel {gerr:.1e}")
    check(f"{tag}: total over the run = sum (a + b_hat)/2 up to the last d steps in flight (own:inf: sum a)", terr < 1e-2,
          f"max rel {terr:.1e}")
    if d is None:
        check(f"{tag}: never corrected: decoded sum = A's own gradient exactly, every step", ok_inf)
    check(f"{tag}: residual = A + eps_(n-1) - message as sent (per:1's formula, bitwise, every step)", ok_res)
    first = all(torch.equal(R["info"][1][n]["msg32"], P["info"][1][n]["msg"].float()) and torch.equal(R["info"][1][n]["eps"], P["info"][1][n]["eps"])
                for n in R["info"][1])
    first &= [r["bits"] for r in R["rows"] if r["step"] == "101"] == [r["bits"] for r in P["rows"] if r["step"] == "101"]
    check(f"{tag}: first coded step (same state) = 5:acc:per:1 bitwise: message, eps, bits", first)
    berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / R["exp_bits"][(int(r["step"]), r["kind"])] for r in R["rows"])
    check(f"{tag}: CSV bits = all bins every step (both instances' messages), send 1",
          berr < 1e-9 and all(float(r["send"]) == 1.0 for r in R["rows"]), f"max rel {berr:.1e}")


def test_own_glue():
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    P = run_link("l7-per1", 3, link="5:acc:per:1")
    for spec, d, steps in (("5:acc:own:1", 1, 13), ("5:acc:own:2", 2, 13), ("5:acc:own:8", 8, 13), ("5:acc:own:inf", None, 9)):
        R = run_link(f"l7-{X.link_tag(X.parse_link(spec))}", steps, link=spec)
        link_common_checks(spec, R, steps)
        own_checks(spec, R, d, steps, P)
        print(f"[r{RANK}] {spec}: bits/value {R['bits']:.4f}", flush=True)
    l6, info = load_l6_module()
    check("L6 module loaded (unchanged-paths comparison)", l6 is not None, f"{L6_MODULE}: {info}")
    if l6 is not None:
        check("LOG_FIELDS unchanged since L6", tuple(X.LOG_FIELDS) == tuple(l6.LOG_FIELDS))
        for spec, extra in (("5:acc:lag:1", None), ("5:acc:alllag:1", None), ("5:acc:per:1", dict(catchup="0.5"))):
            tag = X.link_tag(X.parse_link(spec)) + ("-cu0.5" if extra else "")
            a = run_link(f"l7-new-{tag}", 7, link=spec, extra=extra)
            c = run_link(f"l7-l6-{tag}", 7, link=spec, extra=extra, mod=l6)
            check(f"{spec} {extra or ''}: = the L6 module bitwise (sums, momenta, weights every step; every CSV column)",
                  same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep), f"{len(a['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 18. Two weight sets (brief L8)
# ------------------------------------------------------------------------------------------------

# the L7 module (capstor code snapshot of brief L7, p-c611ca2b34cb): reference for "everything else unchanged"
L7_MODULE = os.environ.get("XDC_L7_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l7/mb-c0e164ed2a_mlm-a0f793dfa4_p-c611ca2b34cb/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L7_SHA256 = "2c12925957ace428cc6caa95ba2f14f51d654f75851737e80305a9649c0c8220"
L8_LINKS = {"5:acc:own2:1": "5aown2d1", "5:acc:own2:8": "5aown2d8", "5:acc:own2:12": "5aown2d12", "10:drop:own2:2": "10down2d2"}
CLIP = {4: 0.8}  # run_link's clip factor per glue step (1 elsewhere)


def load_l7_module():
    import hashlib

    if not os.path.exists(L7_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L7_MODULE, "rb").read()).hexdigest()
    if sha != L7_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l7", L7_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_own2_pure():
    o = X.parse_link("5:acc:own2:2")
    ok = (o["kind"], o["k"], o.get("late"), o.get("own2"), o["lag"], o["head"]) == ("per", 1, "own2", 2, 0, False)
    ok &= all(X.link_tag(X.parse_link(s)) == t for s, t in L8_LINKS.items())
    ok &= all(X.link_step(o, n) == "send" for n in range(1, 5)) and X.link_jbar(o) == 1.0
    check("parse_link / link_tag (= launch.sh's) / link_step for own2:d (the exchange is per:1's)", ok, f"{o}")
    bad = []
    for s in ("5:acc:own2:0", "5:acc:own2:x", "5:acc:own2:1+h", "5:acc:own2:inf", "5:acc:own2", "5:acc:own2:1:2",
              "5:acc:own2:1+lag:1"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    for kw in (dict(link="5:acc:own2:1", gap="head"), dict(link="5:acc:own2:1", catchup="0.5"),
               dict(link="5:acc:own2:1", dark="hold"), dict(link="5:acc:per:1", avg=25), dict(avg=25),
               dict(link="5:acc:own:2", avg=25), dict(link="5:acc:own2:1", avg=-1), dict(link="5:acc:own2:1", avg=True),
               dict(link="5:acc:own2:1", avg=2.5)):
        try:
            X.configure("B", 1.4, None, ef=True, **kw)
            bad.append(str(kw))
        except ValueError:
            pass
    X.configure("B", 1.4, None, ef=True, link="5:acc:own2:4", avg=25)
    acc = X._codec.own2 == 4 and X._codec.avg == 25 and X._cfg.get("avg") == 25
    X.configure("B", 1.4, None, ef=True, link="5:acc:own2:4")
    acc &= X._codec.own2 == 4 and X._codec.avg == 0 and "avg" not in X._cfg
    X.configure("B", 1.4, None, ef=True, link="5:acc:per:1")
    acc &= X._codec.own2 == 0 and X._codec.avg == 0 and "avg" not in X._cfg
    X._codec = X._cfg = None
    check("malformed own2 specs refused; own2 with gap head, catch-up or dark hold refused; avg without own2 or not an "
          "integer >= 0 refused", not bad, f"{bad}")
    check("configure: own2:4 with avg 25 -> own2 4, avg 25; without avg 0 (no avg key in the config then)", acc)


def own2_weight_rows(R, t, avg_steps=()):
    """Expected xdc_w columns of glue step t (coded step t) per part kind from the recorded weights (fp32 as the module:
    W - W_other = 2 W - (W^A + W^B)); None on an averaging step (the recorded weights are after the averaging)."""
    if t in avg_steps:
        return None
    names = list(SHAPES)
    exp = defaultdict(lambda: [0.0, 0.0, 0.0])
    for e in R["cdc"].entries:
        i = names.index(e.name)
        W, Wp = R["rec"][t][2][i], R["rec"][t - 1][2][i]
        Wo = gather2(W)[1 - RANK]
        D = 2.0 * W - (W + Wo)
        for p, a, b, c in zip(e.parts, X.split_parts(W, e.qkv), X.split_parts(D, e.qkv), X.split_parts(W - Wp, e.qkv)):
            s = exp[p.kind]
            s[0] += float(X.s64(a))
            s[1] += float(X.s64(b))
            s[2] += float(X.s64(c))
    return exp


def own2_checks(tag, R, P, d, steps):
    """own2:d against per:1 (P, the same gradients; the glue's gradients do not depend on the weights)."""
    T = steps - 1
    names = list(SHAPES)
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    ex = all(torch.equal(R["rec"][t][0], P["rec"][t][0]) for t in range(steps))
    ex &= all(torch.equal(R["info"][t][n]["msg32"], P["info"][t][n]["msg32"]) and torch.equal(R["info"][t][n]["eps32"], P["info"][t][n]["eps32"])
              for t in range(1, steps) for n in R["info"][t])
    check(f"{tag}: exchange = 5:acc:per:1 bitwise (decoded sums every step, messages, residuals)", ex)
    check(f"{tag}: main CSV = 5:acc:per:1's bitwise, every column but timings (bits, errors, shadow diagnostics, flags 0)",
          same_rows(R["rows"], P["rows"], keep) and R["flags_ok"], f"{len(R['rows'])} rows")
    check(f"{tag}: bases bitwise identical on both datacenters, decoded sums and uncoded gradient values too (every step)",
          R["ok_basis"] and R["ok_sum"])
    prox = all(torch.equal(e.mprox, P["rec"][-1][1][names.index(e.name)]) for e in R["cdc"].entries)
    check(f"{tag}: shared proxy momentum = per:1's Muon momentum bitwise (end of run)", prox)
    ok_bit = ok_mom = True
    aerr = terr = derr = 0.0
    for e in R["cdc"].entries:
        i = names.index(e.name)
        x = {t: R["info"][t][e.name]["A32"] for t in range(1, steps)}  # own uncoded gradient (units of the mean)
        g = {t: e.slice(R["rec"][t][0]).float() for t in range(1, steps)}  # decoded mean
        for t in range(1, steps):
            app = R["applied"][t][e.name]
            late = t > d
            c = CLIP.get(t, 1.0)
            if c == 1.0:
                ok_bit &= torch.equal(app, x[t] + (g[t - d] - x[t - d]) if late else x[t])
            G64 = x[t].double() + ((g[t - d].double() - x[t - d].double()) if late else 0.0)
            aerr = max(aerr, rel(app.double(), c * G64))
            ok_mom &= torch.equal(R["rec"][t][1][i], torch.lerp(R["rec"][t - 1][1][i], app, 1 - 0.95))
        tot = sum(R["applied"][t][e.name].double() / CLIP.get(t, 1.0) for t in range(1, steps))
        last = sum(x[t].double() for t in range(max(1, T - d + 1), steps))
        want = sum(g[t].double() for t in range(1, T - d + 1)) + last if T > d else last
        terr = max(terr, rel(tot, want))
        ta, la = gather2(tot), gather2(last)
        derr = max(derr, rel(ta[0] - ta[1], la[0] - la[1]))
    check(f"{tag}: applied = x_n - x_(n-{d}) + g_hat_(n-{d}) (x_n for n <= {d}) bitwise from independent copies (fp32), "
          f"times the clip factor", ok_bit and aerr < 1e-6, f"max rel {aerr:.1e} against float64")
    check(f"{tag}: each datacenter's Muon momentum = lerp(M, applied, 1 - mu) bitwise (its own state, every step)", ok_mom)
    check(f"{tag}: applied total = sum g_hat up to n - {d} + the last {d} own gradients; the two datacenters' totals differ "
          f"by their last {d} own gradients (fp32 rounding)", terr < 1e-6 and derr < 1e-5, f"rel {terr:.1e}, {derr:.1e}")
    werr, wpos = 0.0, True
    for t in range(1, steps):
        exp = own2_weight_rows(R, t)
        rows = {r["kind"]: r for r in R["wrows"] if int(r["step"]) == 100 + t}
        wpos &= set(rows) == set(exp) and all(float(r["wd2"]) > 0 and float(r["avg"]) == 0.0 for r in rows.values())
        for k, (w2, wd2, wm2) in exp.items():
            r = rows.get(k)
            if r is None:
                werr = float("inf")
                continue
            for col, v in (("w2", w2), ("wd2", wd2), ("wm2", wm2)):
                werr = max(werr, abs(float(r[col]) - v) / max(abs(v), 1e-300))
            werr = max(werr, abs(float(r["wdist"]) - math.sqrt(wd2 / w2)) / math.sqrt(wd2 / w2),
                       abs(float(r["wmove"]) - math.sqrt(wm2 / w2)) / math.sqrt(wm2 / w2))
    check(f"{tag}: xdc_w rows every coded step and part kind: w2, wd2 = |W^A - W^B|^2, wm2 = |W_n - W_(n-1)|^2, wdist, wmove "
          f"= own count from the recorded weights", werr < 1e-6, f"max rel {werr:.1e}")
    differ = not all(same_on_both(w) for w in R["rec"][-1][2]) and not all(same_on_both(m) for m in R["rec"][-1][1])
    check(f"{tag}: weights differ between the datacenters (wd2 > 0 from the first coded step, avg 0), Muon momenta differ too",
          wpos and differ)
    adam = all(same_on_both(a[0]) and same_on_both(a[1]) and same_on_both(a[2]) for a in R["adam"])
    check(f"{tag}: Adam parameter and state bitwise equal on both datacenters every step (its gradient, computed at each "
          f"datacenter's own weights, differed and was averaged)", adam and R["adam_gdiff"])


def own2_avg_checks(tag, A, R2, P, avg, steps):
    """own2:2 with averaging every avg coded steps against own2:2 without (R2) and per:1 (P)."""
    names = list(SHAPES)
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    avg_steps = {t for t in range(1, steps) if t % avg == 0}
    ex = all(torch.equal(A["rec"][t][0], P["rec"][t][0]) for t in range(steps)) and same_rows(A["rows"], P["rows"], keep)
    check(f"{tag}: exchange and main CSV = 5:acc:per:1's bitwise (averaging touches the weights only)", ex and A["ok_basis"])
    eq = [all(same_on_both(w) for w in A["rec"][t][2]) == (t in avg_steps) for t in range(1, steps)]
    check(f"{tag}: weights bitwise equal on both datacenters exactly right after the averaging steps (n = "
          f"{sorted(avg_steps)}), different after every other coded step", all(eq), f"{eq}")
    t = avg
    pre = all(torch.equal(a, b) for s in range(t) for a, b in zip(A["rec"][s][2], R2["rec"][s][2]))
    mean = True
    for i in range(len(names)):
        ws = gather2(R2["rec"][t][2][i])
        mean &= torch.equal(A["rec"][t][2][i], (ws[0] + ws[1]) * 0.5)
    check(f"{tag}: before the first averaging the weights are those of the run without it; right after it they are the "
          f"mean of that run's two weight sets bitwise", pre and mean)
    mom = all(torch.equal(a, b) for s in range(steps) for a, b in zip(A["rec"][s][1], R2["rec"][s][1]))
    mom_diff = not all(same_on_both(m) for m in A["rec"][-1][1])
    check(f"{tag}: Muon momenta not averaged: bitwise those of the run without averaging every step, different on the two "
          f"datacenters", mom and mom_diff)
    av = {int(r["step"]) - 100 for r in A["wrows"] if float(r["avg"]) == 1.0}
    got = {int(r["step"]) - 100 for r in A["wrows"]}
    check(f"{tag}: xdc_w avg = 1 exactly on the averaging steps, rows every coded step, wd2 > 0 on every step (before the "
          f"averaging)", av == avg_steps and got == set(range(1, steps)) and all(float(r["wd2"]) > 0 for r in A["wrows"]))
    werr = 0.0
    for t in range(1, steps):
        exp = own2_weight_rows(A, t, avg_steps)
        if exp is None:
            continue
        rows = {r["kind"]: r for r in A["wrows"] if int(r["step"]) == 100 + t}
        for k, (w2, wd2, wm2) in exp.items():
            for col, v in (("w2", w2), ("wd2", wd2), ("wm2", wm2)):
                werr = max(werr, abs(float(rows[k][col]) - v) / max(abs(v), 1e-300))
    check(f"{tag}: on the other steps w2, wd2 and wm2 = own count (wm2 of the step after an averaging from the averaged "
          f"weights)", werr < 1e-6, f"max rel {werr:.1e}")
    if (steps - 1) in avg_steps:
        both = [same_on_both(m.detach()) for m in A["models"]]  # every collective on both ranks, no short cut
        mp = all(both) and all(torch.equal(m.detach(), w.detach().to(m.dtype)) for m, w in zip(A["models"], A["mains"]))
        check(f"{tag}: model params = the averaged main params (bf16) on both datacenters after an averaging step", mp)
    adam = all(same_on_both(a[0]) and same_on_both(a[1]) and same_on_both(a[2]) for a in A["adam"])
    check(f"{tag}: Adam parameter and state bitwise equal on both datacenters every step", adam and A["adam_gdiff"])


def test_own2_glue():
    steps = 13
    P = run_link("l8-per1", steps, link="5:acc:per:1", adam=True, adam_avg=True, applied=True)
    runs = {}
    for d in (1, 2, 8):
        spec = f"5:acc:own2:{d}"
        R = runs[d] = run_link(f"l8-{X.link_tag(X.parse_link(spec))}", steps, link=spec, adam=True, adam_avg=True, applied=True)
        own2_checks(spec, R, P, d, steps)
        if RANK == 0:
            w = [float(r["wdist"]) for r in R["wrows"]]
            print(f"[r{RANK}] {spec}: bits/value {R['bits']:.4f}, wdist first {w[0]:.2e} last {w[-1]:.2e}", flush=True)
    A = run_link("l8-own2d2-avg3", steps, link="5:acc:own2:2", extra=dict(avg=3), adam=True, adam_avg=True, applied=True)
    own2_avg_checks("5:acc:own2:2 avg 3", A, runs[2], P, 3, steps)
    l7, info = load_l7_module()
    check("L7 module loaded (unchanged-paths comparison)", l7 is not None, f"{L7_MODULE}: {info}")
    if l7 is not None:
        keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
        check("LOG_FIELDS unchanged since L7", tuple(X.LOG_FIELDS) == tuple(l7.LOG_FIELDS))
        for spec, extra in (("5:acc:per:1", None), ("5:acc:own:2", None), ("5:acc:per:2+lag:1", dict(gap="head", catchup="2"))):
            tag = X.link_tag(X.parse_link(spec)) + ("-gh-cu2" if extra else "")
            a = run_link(f"l8-new-{tag}", 7, link=spec, extra=extra, adam=True)
            c = run_link(f"l8-l7-{tag}", 7, link=spec, extra=extra, adam=True, mod=l7)
            same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(a["adam"], c["adam"]))
            check(f"{spec} {extra or ''}: = the L7 module bitwise (sums, momenta, weights, Adam every step; every CSV column; "
                  f"no xdc_w CSV)", same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep) and same_adam
                  and not a["wrows"], f"{len(a['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 19. Own head now (brief L9)
# ------------------------------------------------------------------------------------------------

# the L8 module (capstor code snapshot of brief L8, p-b26b3d14e72d): reference for "everything else unchanged"
L8_MODULE = os.environ.get("XDC_L8_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l8/mb-c0e164ed2a_mlm-a0f793dfa4_p-b26b3d14e72d/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L8_SHA256 = "7c60a5c4cc46924587b23c0f9d8ee13d6f998dc1d8a459118d1e8d7419581d5a"
L9_LINKS = {"5:acc:ownhead:1": "5aownhead1", "5:acc:ownhead:2": "5aownhead2", "5:acc:ownhead2:1": "5aownhead2d1",
            "25:acc:ownhead2:2": "25aownhead2d2", "10:drop:ownhead:3": "10downhead3"}
L9_STEPS = 10


def load_l8_module():
    import hashlib

    if not os.path.exists(L8_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L8_MODULE, "rb").read()).hexdigest()
    if sha != L8_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l8", L8_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def head_parts64(e, Xfull, factors):
    """The head piece of every part of a matrix in float64 from the basis' raw factors of one step (the spy's (U, hh, tau,
    d, transpose, ch)), not Basis.fwd / inv: V_full = Q D (Q = the Householder product of (hh, tau) applied to the
    identity, D = the sign fix on its first m columns), C = U^T X V_full, kept where min(i, j) < ch, back = U C V_full^T.
    Returns the wide head pieces (one per part)."""
    out = []
    for p, Xp, (U, hh, tau, d, T, ch) in zip(e.parts, X.split_parts(Xfull.double(), e.qkv), factors):
        Xw = Xp.T if T else Xp
        m, n = Xw.shape
        Q = torch.ormqr(hh.double(), tau.double(), torch.eye(n, dtype=torch.float64, device=DEV), left=True, transpose=False)
        V = Q.clone()
        V[:, :m] *= d.double()
        Ud = U.double()
        L = (torch.minimum(torch.arange(m, device=DEV)[:, None], torch.arange(n, device=DEV)[None, :]) < ch).double()
        out.append(Ud @ ((Ud.T @ Xw @ V) * L) @ V.T)
    return out


def head64(e, Xfull, factors):
    """H(X) of a whole matrix (entry space, float64), head_parts64 merged back."""
    return X.merge_parts([w.T if f[4] else w for w, f in zip(head_parts64(e, Xfull, factors), factors)], e.qkv, e.shape)


def head_count(m, n, ch):
    return m * n - (m - ch) * (n - ch)


def test_ownhead_pure():
    o, t = X.parse_link("5:acc:ownhead:2"), X.parse_link("25:acc:ownhead2:3")
    ok = ((o["kind"], o.get("late"), o.get("ownhead"), o["lag"], o["head"], o.get("own2", 0)) == ("lag", "ownhead", 2, 2, False, 0)
          and (t["kind"], t["k"], t.get("late"), t.get("ownhead"), t.get("own2"), t["lag"], t["hb"]) == ("per", 1, "ownhead2", 3, 3, 0, 5))
    ok &= all(X.link_tag(X.parse_link(s)) == g for s, g in L9_LINKS.items())
    ok &= all(X.link_step(o, n) == "send" and X.link_step(t, n) == "send" for n in range(1, 5))
    check("parse_link / link_tag (= launch.sh's) / link_step for ownhead:d (kind lag as own:d) and ownhead2:d (as own2:d)", ok,
          f"{o} {t}")
    bad = []
    for s in ("5:acc:ownhead:0", "5:acc:ownhead:x", "5:acc:ownhead:1+h", "5:acc:ownhead:inf", "5:acc:ownhead",
              "5:acc:ownhead:1:2", "5:acc:ownhead2:0", "5:acc:ownhead2:1+h", "5:acc:ownhead2:inf", "5:acc:ownhead2:1+lag:1"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    for lk in ("5:acc:ownhead:1", "5:acc:ownhead2:1"):
        for kw in (dict(gap="head"), dict(catchup="0.5"), dict(dark="hold")):
            try:
                X.configure("B", 1.4, None, ef=True, link=lk, **kw)
                bad.append(f"{lk} {kw}")
            except ValueError:
                pass
    try:
        X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead:1", avg=25)
        bad.append("ownhead avg 25")
    except ValueError:
        pass
    X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead2:2", avg=25)
    acc = X._codec.own2 == 2 and X._codec.oh2 and not X._codec.ownhead and X._codec.avg == 25 and X._codec.lag == 0
    X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead:2")
    acc &= X._codec.ownhead and not X._codec.oh2 and X._codec.own2 == 0 and X._codec.lag == 2 and not X._codec.own
    X.configure("B", 1.4, None, ef=True, link="5:acc:own2:2")
    acc &= not X._codec.ownhead and not X._codec.oh2
    X._codec = X._cfg = None
    check("malformed ownhead / ownhead2 specs refused; both with gap head, catch-up or dark hold refused; avg with ownhead "
          "(one weight set) refused", not bad, f"{bad}")
    check("configure: ownhead2:2 avg 25 -> own2 2 (two weight sets), lag 0; ownhead:2 -> lag 2 (as own:2), not own2", acc)


def head_rows_checks(tag, R, steps, gsrc):
    """xdc_h rows against an own count from the spy's basis factors (float64): head coefficients, |x|^2, |H(x)|^2,
    |H(a) - H(b)|^2, |H(g_hat)|^2, hdiff; g_hat = the pure messages' mean (gsrc 'psum') or the decoded sum ('sum')."""
    sp = R["spy"]
    err, cnt_ok = 0.0, True
    for t in range(1, steps):
        exp = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
        for e in R["cdc"].entries:
            st = R["info"][t][e.name]
            x = st["A32"]
            xs = gather2(x)
            g = st["psum32"] if gsrc == "psum" else e.slice(R["rec"][t][0]).float()
            f = sp["B"][t][e.name]
            hx, ha, hb, hg = (head_parts64(e, v, f) for v in (x, xs[0], xs[1], g))
            for p, a, b, c, dd, gg, fac in zip(e.parts, hx, ha, hb, X.split_parts(x.double(), e.qkv), hg, f):
                s = exp[p.kind]
                s[0] += head_count(p.m, p.n, fac[5])
                s[1] += float(X.s64(dd))
                s[2] += float(X.s64(a))
                s[3] += float(X.s64(b - c))
                s[4] += float(X.s64(gg))
        rows = {r["kind"]: r for r in R["hrows"] if int(r["step"]) == 100 + t}
        cnt_ok &= set(rows) == set(exp)
        for k, (nh, x2, hx2, hd2, hg2) in exp.items():
            r = rows.get(k)
            if r is None:
                continue
            cnt_ok &= int(r["head_values"]) == nh
            for col, v in (("x2", x2), ("hx2", hx2), ("hd2", hd2), ("hg2", hg2)):
                err = max(err, abs(float(r[col]) - v) / max(abs(v), 1e-300))
            err = max(err, abs(float(r["hdiff"]) - math.sqrt(hd2 / hg2)) / math.sqrt(hd2 / hg2))
    check(f"{tag}: xdc_h rows every coded step and part kind: head coefficients = the L-shaped count, |x|^2, |H(x)|^2, "
          f"|H(a) - H(b)|^2, |H(g_hat)|^2, hdiff = own count from the basis factors (float64)", cnt_ok and err < 1e-3,
          f"max rel {err:.1e}")


def ownhead_checks(tag, R, P, d, steps):
    """ownhead:d (one weight set). Rank 0 = A puts H_n(a_n) + a_hat_(n-d)/2 - H_(n-d)(a_(n-d)) (H_n(a_n) for n <= d), rank 1
    = B puts b_hat_(n-d)/2 (0); H from the spy's basis factors in float64, messages gathered from both ranks."""
    sp = R["spy"]
    ok_b = ok_16 = ok_res = True
    aerr = herr = gerr = terr = 0.0
    T = steps - 1
    for e in R["cdc"].entries:
        a, mA, mB, S, Ha = {}, {}, {}, {}, {}
        for t in range(1, steps):
            st = R["info"][t][e.name]
            a[t] = gather2(st["A32"])[0]
            ms = gather2(st["msg32"])
            mA[t], mB[t] = ms[0], ms[1]
            S[t] = e.slice(R["rec"][t][0]).double()
            Ha[t] = head64(e, a[t], sp["B"][t][e.name])
        for t in range(1, steps):
            st = R["info"][t][e.name]
            late = t > d
            if RANK == 0:
                want = Ha[t] + ((0.5 * mA[t - d].double() - Ha[t - d]) if late else 0.0)
                aerr = max(aerr, rel(st["view32"].double(), want))
                herr = max(herr, rel(st["head"].double(), Ha[t]))
            else:
                want = 0.5 * mB[t - d] if late else torch.zeros_like(st["msg32"])
                ok_b &= torch.equal(st["view32"], want)
            ok_16 &= torch.equal(st["view16"], st["view32"].to(st["view16"].dtype))
            G = Ha[t] + ((0.5 * (mA[t - d].double() + mB[t - d].double()) - Ha[t - d]) if late else 0.0)
            gerr = max(gerr, rel(S[t], G))
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], (st["A32"] + prev) - ref)
        tot = sum(S[t] for t in range(1, steps))
        want_tot = sum(0.5 * (mA[t].double() + mB[t].double()) for t in range(1, T - d + 1)) + sum(Ha[t] for t in range(T - d + 1, steps))
        terr = max(terr, rel(tot, want_tot))
    check(f"{tag}: A (rank 0) puts H_n(a_n) + a_hat_(n-{d})/2 - H_(n-{d})(a_(n-{d})) (H_n(a_n) for n <= {d}) against H from the "
          f"basis factors in float64; its head piece = H_n(a_n)", aerr < 1e-4 and herr < 1e-4, f"max rel {aerr:.1e}, {herr:.1e}")
    check(f"{tag}: B (rank 1) puts b_hat_(n-{d})/2 bitwise (0 for n <= {d}); both views go out as their bf16 bitwise", ok_b and ok_16)
    check(f"{tag}: decoded sum = H_n(a_n) - H_(n-{d})(a_(n-{d})) + g_hat_(n-{d}) (H_n(a_n) for n <= {d}) to the bf16 buffer's "
          f"rounding", gerr < 1e-2, f"max rel {gerr:.1e}")
    check(f"{tag}: total over the run = sum g_hat up to n - {d} + the last {d} own heads", terr < 1e-2, f"rel {terr:.1e}")
    check(f"{tag}: residual = A + eps_(n-1) - message as sent (per:1's formula, bitwise, every step)", ok_res)
    first = all(torch.equal(R["info"][1][n]["msg32"], P["info"][1][n]["msg32"]) and torch.equal(R["info"][1][n]["eps32"], P["info"][1][n]["eps32"])
                for n in R["info"][1])
    first &= [r["bits"] for r in R["rows"] if r["step"] == "101"] == [r["bits"] for r in P["rows"] if r["step"] == "101"]
    check(f"{tag}: first coded step (same state) = 5:acc:per:1 bitwise: message, eps, bits", first)
    berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / R["exp_bits"][(int(r["step"]), r["kind"])] for r in R["rows"])
    check(f"{tag}: CSV bits = all bins every step, send 1", berr < 1e-9 and all(float(r["send"]) == 1.0 for r in R["rows"]),
          f"max rel {berr:.1e}")
    head_rows_checks(tag, R, steps, "psum")


def ownhead2_checks(tag, R, P, d, steps):
    """ownhead2:d against per:1 (P): Muon's input = H_n(x_n) - H_(n-d)(x_(n-d)) + g_hat_(n-d) (H from the spy's factors)."""
    sp = R["spy"]
    T = steps - 1
    names = list(SHAPES)
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    ex = all(torch.equal(R["rec"][t][0], P["rec"][t][0]) for t in range(steps))
    ex &= all(torch.equal(R["info"][t][n]["msg32"], P["info"][t][n]["msg32"]) and torch.equal(R["info"][t][n]["eps32"], P["info"][t][n]["eps32"])
              for t in range(1, steps) for n in R["info"][t])
    check(f"{tag}: exchange = 5:acc:per:1 bitwise (decoded sums every step, messages, residuals)", ex)
    check(f"{tag}: main CSV = 5:acc:per:1's bitwise, every column but timings (flags 0)",
          same_rows(R["rows"], P["rows"], keep) and R["flags_ok"], f"{len(R['rows'])} rows")
    prox = all(torch.equal(e.mprox, P["rec"][-1][1][names.index(e.name)]) for e in R["cdc"].entries)
    check(f"{tag}: bases identical on both datacenters, decoded sums too; shared proxy = per:1's Muon momentum bitwise",
          R["ok_basis"] and R["ok_sum"] and prox)
    ok_mom = True
    aerr = terr = derr = 0.0
    for e in R["cdc"].entries:
        i = names.index(e.name)
        x = {t: R["info"][t][e.name]["A32"] for t in range(1, steps)}
        g = {t: e.slice(R["rec"][t][0]).double() for t in range(1, steps)}
        h = {t: head64(e, x[t], sp["B"][t][e.name]) for t in range(1, steps)}
        for t in range(1, steps):
            app = R["applied"][t][e.name]
            c = CLIP.get(t, 1.0)
            G = h[t] + ((g[t - d] - h[t - d]) if t > d else 0.0)
            aerr = max(aerr, rel(app.double(), c * G))
            ok_mom &= torch.equal(R["rec"][t][1][i], torch.lerp(R["rec"][t - 1][1][i], app, 1 - 0.95))
        tot = sum(R["applied"][t][e.name].double() / CLIP.get(t, 1.0) for t in range(1, steps))
        last = sum(h[t] for t in range(T - d + 1, steps))
        want = sum(g[t] for t in range(1, T - d + 1)) + last
        terr = max(terr, rel(tot, want))
        ta, la = gather2(tot), gather2(last)
        derr = max(derr, rel(ta[0] - ta[1], la[0] - la[1]))
    check(f"{tag}: Muon's input = H_n(x_n) - H_(n-{d})(x_(n-{d})) + g_hat_(n-{d}) (H_n(x_n) for n <= {d}) times the clip factor, "
          f"against independent copies (H from the basis factors in float64)", aerr < 1e-4, f"max rel {aerr:.1e}")
    check(f"{tag}: each datacenter's Muon momentum = lerp(M, its input, 1 - mu) bitwise", ok_mom)
    check(f"{tag}: total = sum g_hat up to n - {d} + the last {d} own heads; the datacenters' totals differ by their last {d} "
          f"own heads", terr < 1e-4 and derr < 1e-3, f"rel {terr:.1e}, {derr:.1e}")
    werr, wpos = 0.0, True
    for t in range(1, steps):
        exp = own2_weight_rows(R, t)
        rows = {r["kind"]: r for r in R["wrows"] if int(r["step"]) == 100 + t}
        wpos &= set(rows) == set(exp) and all(float(r["wd2"]) > 0 for r in rows.values())
        for k, (w2, wd2, wm2) in exp.items():
            for col, v in (("w2", w2), ("wd2", wd2), ("wm2", wm2)):
                werr = max(werr, abs(float(rows[k][col]) - v) / max(abs(v), 1e-300)) if k in rows else float("inf")
    differ = not all(same_on_both(w) for w in R["rec"][-1][2]) and not all(same_on_both(m) for m in R["rec"][-1][1])
    check(f"{tag}: xdc_w rows = own count, weights and momenta differ between the datacenters", wpos and differ and werr < 1e-6,
          f"max rel {werr:.1e}")
    adam = all(same_on_both(a[0]) and same_on_both(a[1]) and same_on_both(a[2]) for a in R["adam"])
    check(f"{tag}: Adam parameter and state bitwise equal on both datacenters every step (its gradient differed and was "
          f"averaged); uncoded gradient values identical", adam and R["adam_gdiff"] and R["ok_sum"])
    head_rows_checks(tag, R, steps, "sum")


def test_ownhead_glue():
    steps = L9_STEPS
    P = run_link("l9-per1", steps, link="5:acc:per:1", adam=True, adam_avg=True, applied=True)
    for d in (1, 2):
        spec = f"5:acc:ownhead:{d}"
        R = run_link(f"l9-{X.link_tag(X.parse_link(spec))}", steps, link=spec, spy=True)
        link_common_checks(spec, R, steps)
        ownhead_checks(spec, R, P, d, steps)
        if RANK == 0:
            print(f"[r{RANK}] {spec}: bits/value {R['bits']:.4f}, hdiff {[round(float(r['hdiff']), 3) for r in R['hrows']][:6]}", flush=True)
    runs = {}
    for d in (1, 2):
        spec = f"5:acc:ownhead2:{d}"
        R = runs[d] = run_link(f"l9-{X.link_tag(X.parse_link(spec))}", steps, link=spec, adam=True, adam_avg=True,
                               applied=True, spy=True)
        ownhead2_checks(spec, R, P, d, steps)
    A = run_link("l9-ownhead2d1-avg3", steps, link="5:acc:ownhead2:1", extra=dict(avg=3), adam=True, adam_avg=True,
                 applied=True)
    own2_avg_checks("5:acc:ownhead2:1 avg 3", A, runs[1], P, 3, steps)
    # head size: h = 50 against h = 5 (the head coefficients per part kind in the xdc_h rows)
    B50 = run_link("l9-50ownhead2d1", 4, link="50:acc:ownhead2:1", spy=True)
    n5, n50, ok = defaultdict(int), defaultdict(int), True
    for R, n, h in ((runs[1], n5, 5), (B50, n50, 50)):
        hb = X.CLOCK_HEAD_BINS[h]
        want = defaultdict(int)
        for e in R["cdc"].entries:
            for p in e.parts:
                want[p.kind] += head_count(p.m, p.n, X.cuts_of(p.m)[hb + 1])
        for r in R["hrows"]:
            if int(r["step"]) == 101:
                n[r["kind"]] = int(r["head_values"])
        ok &= dict(n) == dict(want)
    check("head set: h = 50 holds more coefficients than h = 5 for every part kind; both = the L-shaped counts (m n - (m - c)"
          " (n - c), c = the cut of h)", ok and all(n50[k] > n5[k] for k in n5) and set(n5) == set(n50), f"{dict(n5)} {dict(n50)}")
    l8, info = load_l8_module()
    check("L8 module loaded (unchanged-paths comparison)", l8 is not None, f"{L8_MODULE}: {info}")
    if l8 is not None:
        keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
        check("LOG_FIELDS and W_FIELDS unchanged since L8", tuple(X.LOG_FIELDS) == tuple(l8.LOG_FIELDS)
              and tuple(X.W_FIELDS) == tuple(l8.W_FIELDS))
        for spec in ("5:acc:own:1", "5:acc:own2:1", "5:acc:alllag:1"):
            tag = X.link_tag(X.parse_link(spec))
            a = run_link(f"l9-new-{tag}", 6, link=spec, adam=True)
            c = run_link(f"l9-l8-{tag}", 6, link=spec, adam=True, mod=l8)
            same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(a["adam"], c["adam"]))
            wsame = len(a["wrows"]) == len(c["wrows"]) and all(r == q for r, q in zip(a["wrows"], c["wrows"]))
            check(f"{spec}: = the L8 module bitwise (sums, momenta, weights, Adam every step; every CSV column; xdc_w rows; no "
                  f"xdc_h CSV)", same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep) and same_adam and wsame
                  and not a["hrows"], f"{len(a['rows'])} rows, {len(a['wrows'])} xdc_w rows")


# ------------------------------------------------------------------------------------------------
# 20. Later tail by rank (brief L10)
# ------------------------------------------------------------------------------------------------

# the L9 module (capstor code snapshot of brief L9, p-febaa92fa550): reference for "without +tail unchanged"
L9_MODULE = os.environ.get("XDC_L9_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l9/mb-c0e164ed2a_mlm-a0f793dfa4_p-febaa92fa550/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L9_SHA256 = "b99fbd77bee53e8367d142fcb78cb67ad9bf5c7acc2b3ed60cc307f9f48370bb"
L10_LINKS = {"5:acc:ownhead:1+tail:25:2": "5aownhead1tail25d2", "5:acc:ownhead2:1+tail:50:8": "5aownhead2d1tail50d8",
             "10:drop:ownhead:2+tail:25:3": "10downhead2tail25d3"}
L10_CASES = ((1, 25, 2, 8), (1, 25, 8, 12), (1, 50, 4, 9))  # (d1, t, d2, glue steps)


def load_l9_module():
    import hashlib

    if not os.path.exists(L9_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L9_MODULE, "rb").read()).hexdigest()
    if sha != L9_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l9", L9_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def tail64(e, Xfull, factors, t):
    """T(X) of a whole matrix (entry space, float64) from the spy's basis factors of one step (as head_parts64): the
    coefficients with min(i, j) >= cuts_of(m)[CLOCK_HEAD_BINS[t] + 1]."""
    tb = X.CLOCK_HEAD_BINS[t]
    out = []
    for p, Xp, (U, hh, tau, d, T, ch) in zip(e.parts, X.split_parts(Xfull.double(), e.qkv), factors):
        Xw = Xp.T if T else Xp
        m, n = Xw.shape
        Q = torch.ormqr(hh.double(), tau.double(), torch.eye(n, dtype=torch.float64, device=DEV), left=True, transpose=False)
        V = Q.clone()
        V[:, :m] *= d.double()
        Ud = U.double()
        ct = X.cuts_of(m)[tb + 1]
        L = (torch.minimum(torch.arange(m, device=DEV)[:, None], torch.arange(n, device=DEV)[None, :]) >= ct).double()
        w = Ud @ ((Ud.T @ Xw @ V) * L) @ V.T
        out.append(w.T if T else w)
    return X.merge_parts(out, e.qkv, e.shape)


def test_tail_pure():
    o, t = X.parse_link("5:acc:ownhead:1+tail:25:2"), X.parse_link("5:acc:ownhead2:2+tail:50:4")
    ok = ((o["kind"], o["lag"], o.get("late"), o.get("ownhead"), o.get("tail")) == ("lag", 1, "ownhead", 1, (25, 2))
          and (t["kind"], t["k"], t.get("own2"), t["lag"], t.get("late"), t.get("tail")) == ("per", 1, 2, 0, "ownhead2", (50, 4)))
    ok &= all(X.link_tag(X.parse_link(s)) == g for s, g in L10_LINKS.items())
    ok &= all(X.link_tag(X.parse_link(s)) == g for s, g in L9_LINKS.items()) and "tail" not in X.parse_link("5:acc:ownhead:1")
    check("parse_link / link_tag (= launch.sh's) for ownhead[2]:d1+tail:t:d2; without +tail as brief L9", ok, f"{o} {t}")
    l9, _ = load_l9_module()
    if l9 is not None:
        same = all(X.parse_link(s) == l9.parse_link(s) and X.link_tag(X.parse_link(s)) == l9.link_tag(l9.parse_link(s))
                   for s in list(L9_LINKS) + ["5:acc:own2:2", "5:acc:own:1", "5:acc:alllag:1", "5:acc:per:2+lag:1",
                                              "5:acc:lag:1+pkt:0.3+h", "5:acc:out:6:3+h"])
        check("parse_link / link_tag of the L9 patterns = the L9 module's", same)
    bad = []
    for s in ("5:acc:ownhead:1+tail:5:2", "25:acc:ownhead:1+tail:10:2", "5:acc:ownhead:2+tail:25:2", "5:acc:ownhead:2+tail:25:1",
              "5:acc:ownhead:1+tail:30:2", "5:acc:ownhead:1+tail:25", "5:acc:ownhead:1+tail:25:2:3", "5:acc:ownhead:1+tail::2",
              "5:acc:ownhead:1+tail:25:2+h", "5:acc:own2:1+tail:25:2", "5:acc:lag:1+tail:25:2", "5:acc:ownhead:0+tail:25:2",
              "5:acc:ownhead2:1+tail:5:3"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    for lk in ("5:acc:ownhead:1+tail:25:2", "5:acc:ownhead2:1+tail:25:2"):
        for kw in (dict(gap="head"), dict(catchup="0.5"), dict(dark="hold")):
            try:
                X.configure("B", 1.4, None, ef=True, link=lk, **kw)
                bad.append(f"{lk} {kw}")
            except ValueError:
                pass
    X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead2:1+tail:50:8", avg=25)
    acc = X._codec.tail == (50, 8) and X._codec.tb == 6 and X._codec.oh2 and X._codec.own2 == 1 and X._codec.avg == 25
    X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead:1")
    acc &= X._codec.tail is None and X._codec.tb is None
    X._codec = X._cfg = None
    check("malformed tails refused (t <= h, d2 <= d1, t not a head size, wrong fields, +h, on other modes); gap head, catch-up,"
          " dark hold refused with a tail", not bad, f"{bad}")
    check("configure: ownhead2:1+tail:50:8 avg 25 -> tail (50, 8), last tail-free bin 6; no tail without +tail", acc)


def tail_ownhead_checks(tag, R, P, d1, tt, d2, steps):
    """ownhead:d1+tail:t:d2 (one weight set): A puts H_n(a_n) + [a_hat/2 - T(a_hat)/2 - H(a)]_(n-d1) + [T(a_hat)/2]_(n-d2),
    B puts [b_hat/2 - T(b_hat)/2]_(n-d1) + [T(b_hat)/2]_(n-d2); H, T from the spy's basis factors in float64."""
    sp = R["spy"]
    T = steps - 1
    ok_16 = ok_res = True
    verr = gerr = terr = 0.0
    for e in R["cdc"].entries:
        a, mA, mB, S, Ha, TA, TB = {}, {}, {}, {}, {}, {}, {}
        for t in range(1, steps):
            st = R["info"][t][e.name]
            f = sp["B"][t][e.name]
            a[t] = gather2(st["A32"])[0]
            ms = gather2(st["msg32"])
            mA[t], mB[t] = ms[0].double(), ms[1].double()
            S[t] = e.slice(R["rec"][t][0]).double()
            Ha[t] = head64(e, a[t], f)
            TA[t], TB[t] = tail64(e, mA[t], f, tt), tail64(e, mB[t], f, tt)
        for t in range(1, steps):
            st = R["info"][t][e.name]
            want = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
            if RANK == 0:
                want = want + Ha[t]
                if t > d1:
                    want = want + 0.5 * mA[t - d1] - 0.5 * TA[t - d1] - Ha[t - d1]
                if t > d2:
                    want = want + 0.5 * TA[t - d2]
            else:
                if t > d1:
                    want = want + 0.5 * mB[t - d1] - 0.5 * TB[t - d1]
                if t > d2:
                    want = want + 0.5 * TB[t - d2]
            verr = max(verr, rel(st["view32"].double(), want) if float(want.norm()) > 0 else float(st["view32"].norm()))
            ok_16 &= torch.equal(st["view16"], st["view32"].to(st["view16"].dtype))
            G = Ha[t].clone()
            if t > d1:
                G = G - Ha[t - d1] + 0.5 * (mA[t - d1] + mB[t - d1]) - 0.5 * (TA[t - d1] + TB[t - d1])
            if t > d2:
                G = G + 0.5 * (TA[t - d2] + TB[t - d2])
            gerr = max(gerr, rel(S[t], G))
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], (st["A32"] + prev) - ref)
        g = {s: 0.5 * (mA[s] + mB[s]) for s in range(1, steps)}
        tg = {s: 0.5 * (TA[s] + TB[s]) for s in range(1, steps)}
        want = sum(g[s] for s in range(1, T - d2 + 1)) + sum(g[s] - tg[s] for s in range(max(1, T - d2 + 1), T - d1 + 1)) \
            + sum(Ha[s] for s in range(T - d1 + 1, steps))
        terr = max(terr, rel(sum(S[s] for s in range(1, steps)), want))
    check(f"{tag}: views: A = H_n(a_n) + [a_hat/2 - T(a_hat)/2 - H(a)]_(n-{d1}) + [T(a_hat)/2]_(n-{d2}), B = [b_hat/2 - "
          f"T(b_hat)/2]_(n-{d1}) + [T(b_hat)/2]_(n-{d2}) (pieces not yet arrived: nothing), against H and T from the basis "
          f"factors in float64; both go out as their bf16", verr < 1e-4 and ok_16, f"max rel {verr:.1e}")
    check(f"{tag}: decoded sum = H_n(a_n) - H_(n-{d1})(a) + [g_hat - T(g_hat)]_(n-{d1}) + T_(n-{d2})(g_hat) to the bf16 "
          f"buffer's rounding", gerr < 1e-2, f"max rel {gerr:.1e}")
    check(f"{tag}: total = sum g_hat up to the pieces in flight (the last {d2} tails, the last {d1} middle bands, the last {d1} "
          f"own heads)", terr < 1e-2, f"rel {terr:.1e}")
    check(f"{tag}: residual = A + eps_(n-1) - message as sent (per:1's formula, bitwise, every step)", ok_res)
    first = all(torch.equal(R["info"][1][n]["msg32"], P["info"][1][n]["msg32"]) and torch.equal(R["info"][1][n]["eps32"], P["info"][1][n]["eps32"])
                for n in R["info"][1])
    first &= [r["bits"] for r in R["rows"] if r["step"] == "101"] == [r["bits"] for r in P["rows"] if r["step"] == "101"]
    berr = max(abs(float(r["bits"]) - R["exp_bits"][(int(r["step"]), r["kind"])]) / R["exp_bits"][(int(r["step"]), r["kind"])] for r in R["rows"])
    check(f"{tag}: first coded step = 5:acc:per:1 bitwise (message, eps, bits); CSV bits = all bins every step", first and berr < 1e-9)


def tail_ownhead2_checks(tag, R, P, d1, tt, d2, steps):
    """ownhead2:d1+tail:t:d2 against per:1 (P, more steps: its first ones): Muon's input = H_n(x_n) + [g_hat - T(g_hat) -
    H(x)]_(n-d1) + [T(g_hat)]_(n-d2)."""
    sp = R["spy"]
    T = steps - 1
    names = list(SHAPES)
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    prow = [r for r in P["rows"] if int(r["step"]) < 100 + steps]
    ex = all(torch.equal(R["rec"][t][0], P["rec"][t][0]) for t in range(steps)) and same_rows(R["rows"], prow, keep)
    prox = all(torch.equal(e.mprox, P["rec"][steps - 1][1][names.index(e.name)]) for e in R["cdc"].entries)
    check(f"{tag}: exchange and main CSV = 5:acc:per:1's bitwise, bases identical on both, proxy = per:1's momentum, flags 0",
          ex and prox and R["ok_basis"] and R["flags_ok"])
    ok_mom = True
    aerr = terr = derr = 0.0
    for e in R["cdc"].entries:
        i = names.index(e.name)
        g, h, tg = {}, {}, {}
        for t in range(1, steps):
            f = sp["B"][t][e.name]
            g[t] = e.slice(R["rec"][t][0]).double()
            h[t] = head64(e, R["info"][t][e.name]["A32"], f)
            tg[t] = tail64(e, g[t], f, tt)
        for t in range(1, steps):
            app = R["applied"][t][e.name]
            G = h[t].clone()
            if t > d1:
                G = G + g[t - d1] - tg[t - d1] - h[t - d1]
            if t > d2:
                G = G + tg[t - d2]
            aerr = max(aerr, rel(app.double(), CLIP.get(t, 1.0) * G))
            ok_mom &= torch.equal(R["rec"][t][1][i], torch.lerp(R["rec"][t - 1][1][i], app, 1 - 0.95))
        tot = sum(R["applied"][t][e.name].double() / CLIP.get(t, 1.0) for t in range(1, steps))
        last = sum(h[s] for s in range(T - d1 + 1, steps))
        want = sum(g[s] for s in range(1, T - d2 + 1)) + sum(g[s] - tg[s] for s in range(max(1, T - d2 + 1), T - d1 + 1)) + last
        terr = max(terr, rel(tot, want))
        ta, la = gather2(tot), gather2(last)
        derr = max(derr, rel(ta[0] - ta[1], la[0] - la[1]))
    check(f"{tag}: Muon's input = H_n(x_n) + [g_hat - T(g_hat) - H(x)]_(n-{d1}) + [T(g_hat)]_(n-{d2}) times the clip factor, "
          f"against H and T from the basis factors in float64", aerr < 1e-4, f"max rel {aerr:.1e}")
    check(f"{tag}: each datacenter's momentum = lerp(M, its input, 1 - mu) bitwise", ok_mom)
    check(f"{tag}: total = sum g_hat up to the pieces in flight; the datacenters' totals differ by their last {d1} own heads",
          terr < 1e-4 and derr < 1e-3, f"rel {terr:.1e}, {derr:.1e}")
    adam = all(same_on_both(a[0]) and same_on_both(a[1]) and same_on_both(a[2]) for a in R["adam"])
    differ = not all(same_on_both(w) for w in R["rec"][-1][2])
    check(f"{tag}: weights differ, xdc_w rows every coded step, Adam parameter bitwise equal on both, uncoded values identical",
          differ and adam and R["adam_gdiff"] and R["ok_sum"] and {int(r["step"]) for r in R["wrows"]} == set(range(101, 100 + steps)))


def test_tail_glue():
    P = run_link("l10-per1", max(c[3] for c in L10_CASES), link="5:acc:per:1", adam=True, adam_avg=True, applied=True)
    for d1, tt, d2, steps in L10_CASES:
        spec = f"5:acc:ownhead:{d1}+tail:{tt}:{d2}"
        R = run_link(f"l10-{X.link_tag(X.parse_link(spec))}", steps, link=spec, spy=True)
        link_common_checks(spec, R, steps)
        tail_ownhead_checks(spec, R, P, d1, tt, d2, steps)
        spec = f"5:acc:ownhead2:{d1}+tail:{tt}:{d2}"
        R = run_link(f"l10-{X.link_tag(X.parse_link(spec))}", steps, link=spec, adam=True, adam_avg=True, applied=True, spy=True)
        tail_ownhead2_checks(spec, R, P, d1, tt, d2, steps)
    l9, info = load_l9_module()
    check("L9 module loaded (unchanged-paths comparison)", l9 is not None, f"{L9_MODULE}: {info}")
    if l9 is not None:
        keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
        check("LOG_FIELDS, W_FIELDS and H_FIELDS unchanged since L9", tuple(X.LOG_FIELDS) == tuple(l9.LOG_FIELDS)
              and tuple(X.W_FIELDS) == tuple(l9.W_FIELDS) and tuple(X.H_FIELDS) == tuple(l9.H_FIELDS))
        for spec in ("5:acc:ownhead:1", "5:acc:ownhead2:1"):
            tag = X.link_tag(X.parse_link(spec))
            a = run_link(f"l10-new-{tag}", 6, link=spec, adam=True)
            c = run_link(f"l10-l9-{tag}", 6, link=spec, adam=True, mod=l9)
            same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(a["adam"], c["adam"]))
            extra = a["wrows"] == c["wrows"] and a["hrows"] == c["hrows"] and len(a["hrows"]) > 0
            check(f"{spec}: = the L9 module bitwise (sums, momenta, weights, Adam every step; every CSV column; xdc_w and "
                  f"xdc_h rows)", same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep) and same_adam and extra,
                  f"{len(a['rows'])} rows, {len(a['hrows'])} xdc_h rows")


# ------------------------------------------------------------------------------------------------
# 21. Extrapolated late piece (brief L12)
# ------------------------------------------------------------------------------------------------

# the L10 module (capstor code snapshot of brief L10, p-d3d51f0ec7df; the L11 snapshot carries the same codec)
L10_MODULE = os.environ.get("XDC_L10_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l10/mb-c0e164ed2a_mlm-a0f793dfa4_p-d3d51f0ec7df/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L10_SHA256 = "145df124ddcb58d5e9fb76cc57698a78a61432139e7dbe4d572ac02f6497607d"
L12_STEPS = 8


def load_l10_module():
    import hashlib

    if not os.path.exists(L10_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L10_MODULE, "rb").read()).hexdigest()
    if sha != L10_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l10", L10_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def xtrap(late, prev, k):
    """The extrapolated late piece as the module forms it (the same operations): late + k (late - prev)."""
    if late is None or prev is None:
        return late
    return late + k * (late - prev)


def test_extrap_pure():
    bad = []
    for lk in (None, "5:acc:per:1", "5:acc:own:1", "5:acc:alllag:1", "5:acc:headlag:1", "5:acc:lag:1+pkt:0.3", "5:acc:per:2+lag:1",
               "5:acc:ownhead:1", "5:acc:own2:1", "5:acc:ownhead2:1"):
        try:
            X.configure("B", 1.4, None, ef=True, link=lk, extrap=1.0)
            bad.append(str(lk))
        except ValueError:
            pass
    for k in (-1.0, float("nan"), float("inf"), True, "1"):
        try:
            X.configure("B", 1.4, None, ef=True, link="5:acc:lag:2", extrap=k)
            bad.append(repr(k))
        except ValueError:
            pass
    for kw in (dict(link="5:acc:lag:1", gap="head"), dict(link="5:acc:lag:2", catchup="2"),
               dict(link="5:acc:ownhead:1+tail:25:2", catchup="0.5")):
        try:
            X.configure("B", 1.4, None, ef=True, extrap=1.0, **kw)
            bad.append(str(kw))
        except ValueError:
            pass
    X.configure("B", 1.4, None, ef=True, link="5:acc:lag:2", extrap=2)
    acc = X._codec.ex_lag and not X._codec.ex_tail and X._codec.extrap == 2.0 and X._cfg.get("extrap") == 2.0
    X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead:1+tail:25:2", extrap=1.0)
    acc &= X._codec.ex_tail and not X._codec.ex_lag
    X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead2:1+tail:50:4", extrap=0.5)
    acc &= X._codec.ex_tail and X._codec.extrap == 0.5
    X.configure("B", 1.4, None, ef=True, link="5:acc:lag:2", extrap=0.0)
    acc &= not X._codec.ex_lag and X._codec.extrap == 0.0 and "extrap" not in X._cfg
    X._codec = X._cfg = None
    check("extrap refused without lag:d / +tail (per, own, alllag, headlag, lag+pkt, per+lag, ownhead without tail, own2, no "
          "link), for negative / nan / inf / non-numbers, with gap head or catch-up", not bad, f"{bad}")
    check("configure: extrap on lag:d -> the bulk, on +tail -> the tail; extrap 0 = off (no key in the config)", acc)


def extrap_lag_checks(tag, R, d, k, steps):
    """lag:d with extrap k: view = head_n + x, x = B_(n-d) + k (B_(n-d) - B_(n-d-1)) (B_(n-d) alone for n = d + 1, nothing
    before), bitwise from the recorded bulk pieces; as sent its bf16 / 2; decoded sum to bf16 rounding; total = today's
    total + k (B_last - B_first) per instance; per:1's residual formula."""
    T = steps - 1
    ok_view = ok_res = True
    serr = terr = 0.0
    for e in R["cdc"].entries:
        hd = {t: R["info"][t][e.name]["head"] for t in range(1, steps)}
        bk = {t: R["info"][t][e.name]["bulk"] for t in range(1, steps)}
        hd2 = {t: gather2(hd[t]) for t in range(1, steps)}
        bk2 = {t: gather2(bk[t]) for t in range(1, steps)}
        for t in range(1, steps):
            st = R["info"][t][e.name]
            x = xtrap(bk[t - d] if t > d else None, bk[t - d - 1] if t > d + 1 else None, k)
            v = hd[t] + x if x is not None else hd[t]
            ok_view &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
            G = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
            for r in range(2):
                xr = xtrap(bk2[t - d][r].double() if t > d else None, bk2[t - d - 1][r].double() if t > d + 1 else None, k)
                G = G + 0.5 * (hd2[t][r].double() + (xr if xr is not None else 0.0))
            serr = max(serr, rel(e.slice(R["rec"][t][0]).double(), G))
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], (st["A32"] + prev) - ref)
        tot = sum(e.slice(R["rec"][t][0]).double() for t in range(1, steps))
        want = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
        for r in range(2):
            today = sum(hd2[t][r].double() for t in range(1, steps)) + sum(bk2[s][r].double() for s in range(1, T - d + 1))
            want = want + 0.5 * (today + (k * (bk2[T - d][r].double() - bk2[1][r].double()) if T - d >= 2 else 0.0))
        terr = max(terr, rel(tot, want))
    check(f"{tag}: view = head_n + B_(n-{d}) + {k:g} (B_(n-{d}) - B_(n-{d + 1})) (B_(n-{d}) alone at n = {d + 1}, head alone "
          f"before), bitwise from the recorded bulk pieces; as sent its bf16 / 2", ok_view)
    check(f"{tag}: decoded sum = the extrapolated formula of both datacenters to bf16 rounding; total = today's total + "
          f"{k:g} (B_last - B_first) (telescoped)", serr < 1e-2 and terr < 1e-2, f"max rel {serr:.1e}, total {terr:.1e}")
    check(f"{tag}: residual = A + eps_(n-1) - message as sent (the sender unchanged, bitwise)", ok_res)


def extrap_tail_checks(tag, R, d1, tt, d2, k, steps):
    """ownhead:d1+tail:t:d2 with extrap k (one weight set): A puts H_n(a_n) + [a_hat/2 - T(a_hat)/2 - H(a)]_(n-d1) + x_A, B
    puts [b_hat/2 - T(b_hat)/2]_(n-d1) + x_B, x = Th_(n-d2) + k (Th_(n-d2) - Th_(n-d2-1)), Th = T(own message)/2; H, T from
    the spy's basis factors in float64."""
    sp = R["spy"]
    T = steps - 1
    verr = gerr = terr = 0.0
    for e in R["cdc"].entries:
        a, m2, S, Ha, Th = {}, {}, {}, {}, {}
        for t in range(1, steps):
            st = R["info"][t][e.name]
            f = sp["B"][t][e.name]
            a[t] = gather2(st["A32"])[0]
            ms = gather2(st["msg32"])
            m2[t] = (ms[0].double(), ms[1].double())
            S[t] = e.slice(R["rec"][t][0]).double()
            Ha[t] = head64(e, a[t], f)
            Th[t] = (0.5 * tail64(e, m2[t][0], f, tt), 0.5 * tail64(e, m2[t][1], f, tt))
        for t in range(1, steps):
            st = R["info"][t][e.name]
            want = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
            G = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
            for r in range(2):
                c = Ha[t].clone() if r == 0 else torch.zeros_like(want)
                if t > d1:
                    c = c + 0.5 * m2[t - d1][r] - Th[t - d1][r] - (Ha[t - d1] if r == 0 else 0.0)
                x = xtrap(Th[t - d2][r] if t > d2 else None, Th[t - d2 - 1][r] if t > d2 + 1 else None, k)
                if x is not None:
                    c = c + x
                G = G + c
                if r == RANK:
                    want = c
            verr = max(verr, rel(st["view32"].double(), want) if float(want.norm()) > 0 else float(st["view32"].norm()))
            gerr = max(gerr, rel(S[t], G))
        today = sum(0.5 * (m2[s][0] + m2[s][1]) for s in range(1, T - d2 + 1)) \
            + sum(0.5 * (m2[s][0] + m2[s][1]) - (Th[s][0] + Th[s][1]) for s in range(T - d2 + 1, T - d1 + 1)) \
            + sum(Ha[s] for s in range(T - d1 + 1, steps))
        want = today + k * ((Th[T - d2][0] + Th[T - d2][1]) - (Th[1][0] + Th[1][1]))
        terr = max(terr, rel(sum(S[t] for t in range(1, steps)), want))
    check(f"{tag}: views = L10's with the late tail extrapolated, Th_(n-{d2}) + {k:g} (Th_(n-{d2}) - Th_(n-{d2 + 1})) (Th_(n-{d2}) "
          f"alone at n = {d2 + 1}), against H and T from the basis factors in float64", verr < 1e-4, f"max rel {verr:.1e}")
    check(f"{tag}: decoded sum = the formula to bf16 rounding; total = today's + {k:g} (T(g_hat)_last - T(g_hat)_first)",
          gerr < 1e-2 and terr < 1e-2, f"max rel {gerr:.1e}, total {terr:.1e}")


def extrap_tail2_checks(tag, R, P, d1, tt, d2, k, steps):
    """ownhead2:d1+tail:t:d2 with extrap k: Muon's input = H_n(x_n) + [g - T(g) - H(x)]_(n-d1) + T(g)_(n-d2) + k (T(g)_(n-d2)
    - T(g)_(n-d2-1)); exchange = per:1's."""
    sp = R["spy"]
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    prow = [r for r in P["rows"] if int(r["step"]) < 100 + steps]
    ex = all(torch.equal(R["rec"][t][0], P["rec"][t][0]) for t in range(steps)) and same_rows(R["rows"], prow, keep)
    check(f"{tag}: exchange and main CSV = 5:acc:per:1's bitwise, flags 0", ex and R["flags_ok"] and R["ok_basis"])
    aerr = 0.0
    for e in R["cdc"].entries:
        g, h, tg = {}, {}, {}
        for t in range(1, steps):
            f = sp["B"][t][e.name]
            g[t] = e.slice(R["rec"][t][0]).double()
            h[t] = head64(e, R["info"][t][e.name]["A32"], f)
            tg[t] = tail64(e, g[t], f, tt)
        for t in range(1, steps):
            G = h[t].clone()
            if t > d1:
                G = G + g[t - d1] - tg[t - d1] - h[t - d1]
            x = xtrap(tg[t - d2] if t > d2 else None, tg[t - d2 - 1] if t > d2 + 1 else None, k)
            if x is not None:
                G = G + x
            aerr = max(aerr, rel(R["applied"][t][e.name].double(), CLIP.get(t, 1.0) * G))
    check(f"{tag}: Muon's input = L10's with the late tail extrapolated by {k:g}, against H and T from the basis factors in "
          f"float64", aerr < 1e-4, f"max rel {aerr:.1e}")


def test_extrap_glue():
    steps = L12_STEPS
    for d in (1, 2, 3):
        for k in (1.0, 2.0):
            spec = f"5:acc:lag:{d}"
            R = run_link(f"l12-lag{d}-ex{k:g}", steps, link=spec, extra=dict(extrap=k))
            tag = f"{spec} extrap {k:g}"
            link_common_checks(tag, R, steps)
            extrap_lag_checks(tag, R, d, k, steps)
    spec = "5:acc:ownhead:1+tail:25:2"
    R = run_link("l12-ownhead1tail25d2-ex1", steps, link=spec, extra=dict(extrap=1.0), spy=True)
    link_common_checks(f"{spec} extrap 1", R, steps)
    extrap_tail_checks(f"{spec} extrap 1", R, 1, 25, 2, 1.0, steps)
    P = run_link("l12-per1", steps, link="5:acc:per:1", adam=True, adam_avg=True, applied=True)
    spec = "5:acc:ownhead2:1+tail:25:2"
    R = run_link("l12-ownhead2d1tail25d2-ex1", steps, link=spec, extra=dict(extrap=1.0), adam=True, adam_avg=True,
                 applied=True, spy=True)
    extrap_tail2_checks(f"{spec} extrap 1", R, P, 1, 25, 2, 1.0, steps)
    l10, info = load_l10_module()
    check("L10 module loaded (unchanged-paths comparison)", l10 is not None, f"{L10_MODULE}: {info}")
    if l10 is not None:
        keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
        for spec, extra in (("5:acc:lag:2", dict(extrap=0.0)), ("5:acc:ownhead:1+tail:25:2", None),
                            ("5:acc:ownhead2:1+tail:25:2", dict(extrap=0.0))):
            tag = X.link_tag(X.parse_link(spec)) + ("-ex0" if extra else "")
            a = run_link(f"l12-new-{tag}", 6, link=spec, extra=extra, adam=True)
            c = run_link(f"l12-l10-{tag}", 6, link=spec, adam=True, mod=l10)
            same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(a["adam"], c["adam"]))
            extra_rows = a["wrows"] == c["wrows"] and a["hrows"] == c["hrows"]
            check(f"{spec}{' extrap 0' if extra else ''}: = the L10 module bitwise (sums, momenta, weights, Adam every step; "
                  f"every CSV column; xdc_w / xdc_h rows)", same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep)
                  and same_adam and extra_rows, f"{len(a['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 22. Head and bulk late by different amounts (brief L13)
# ------------------------------------------------------------------------------------------------

# the L12 module (capstor code snapshot of brief L12, p-b025a4ba8f50): reference for "existing patterns unchanged"
L12_MODULE = os.environ.get("XDC_L12_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l12/mb-c0e164ed2a_mlm-a0f793dfa4_p-b025a4ba8f50/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L12_SHA256 = "a1a3c5f72e550f487f3cff3bec0860acd8c7c5125c9fff85e9274bb95b7da149"
L13_STEPS = 9
L13_LINKS = {"5:acc:headlag:2+lag:1": "5aheadlag2lag1", "25:acc:headlag:4+lag:2": "25aheadlag4lag2",
             "2:drop:headlag:3+lag:1": "2dheadlag3lag1"}


def load_l12_module():
    import hashlib

    if not os.path.exists(L12_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L12_MODULE, "rb").read()).hexdigest()
    if sha != L12_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l12", L12_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_headdelay_pure():
    o = X.parse_link("5:acc:headlag:2+lag:1")
    ok = (o["kind"], o.get("late"), o.get("hlag"), o.get("blag"), o["lag"], o["head"]) == ("lag", "split", 2, 1, 2, False)
    ok &= all(X.link_tag(X.parse_link(s)) == g for s, g in L13_LINKS.items())
    ok &= all(X.link_step(o, n) == "send" for n in range(1, 5))
    l12, _ = load_l12_module()
    if l12 is not None:
        ok &= all(X.parse_link(s) == l12.parse_link(s) and X.link_tag(X.parse_link(s)) == l12.link_tag(l12.parse_link(s))
                  for s in ("5:acc:headlag:2", "5:acc:lag:1", "5:acc:alllag:2", "5:acc:per:2+lag:1", "5:acc:lag:1+pkt:0.3",
                            "5:acc:ownhead:1+tail:25:2", "5:acc:own2:1"))
    check("parse_link / link_tag (= launch.sh's) / link_step for headlag:dh+lag:db; the other patterns parse as in L12", ok,
          f"{o}")
    bad = []
    for s in ("5:acc:headlag:0+lag:1", "5:acc:headlag:2+lag:0", "5:acc:headlag:2+lag:1+h", "5:acc:headlag:2+lag",
              "5:acc:headlag:2+lag:1:3", "5:acc:headlag:2+pkt:0.1", "5:acc:alllag:2+lag:1", "5:acc:headlag:x+lag:1"):
        try:
            X.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    for kw in (dict(link="5:acc:headlag:2+lag:1", gap="head"), dict(link="5:acc:headlag:2+lag:1", catchup="2"),
               dict(link="5:acc:lag:1", hextrap=1.0), dict(link="5:acc:alllag:2", hextrap=1.0), dict(link="5:acc:per:1", hextrap=1.0),
               dict(link=None, hextrap=1.0), dict(link="5:acc:ownhead:1+tail:25:2", hextrap=1.0),
               dict(link="5:acc:headlag:2+lag:1", hextrap=-1.0), dict(link="5:acc:headlag:2+lag:1", hextrap=float("nan")),
               dict(link="5:acc:headlag:2", hextrap=1.0, catchup="2"), dict(link="5:acc:headlag:2", extrap=1.0)):
        try:
            X.configure("B", 1.4, None, ef=True, **kw)
            bad.append(str(kw))
        except ValueError:
            pass
    X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:2+lag:1", hextrap=1.0, extrap=1.0)
    c = X._codec
    acc = c.split and (c.dh, c.db, c.hextrap, c.extrap) == (2, 1, 1.0, 1.0) and not c.ex_lag and X._cfg.get("hextrap") == 1.0
    X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:2", hextrap=0.5)
    c = X._codec
    acc &= c.split and (c.dh, c.db) == (2, 0)
    X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:2+lag:2")
    c = X._codec
    acc &= not c.split and c.late_mode == "all" and c.lag == 2
    X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:2+lag:2", extrap=1.0)
    acc &= X._codec.split
    X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:2")
    acc &= not X._codec.split and X._codec.late_mode == "head" and "hextrap" not in X._cfg
    X._codec = X._cfg = None
    check("malformed headlag:dh+lag:db refused; with gap head / catch-up refused; hextrap only with headlag:d or "
          "headlag:dh+lag:db, a number >= 0, not with catch-up; extrap not on headlag:d (its bulk is on time)", not bad, f"{bad}")
    check("configure: split path for headlag:2+lag:1 (and headlag:2 with kappa_h, bulk on time); headlag:2+lag:2 without "
          "extrapolation takes alllag's path; headlag:2 without the knob as before", acc)


def headdelay_checks(tag, R, dh, db, kh, kb, steps, A=None):
    """headlag:dh+lag:db (db 0: headlag:dh, bulk on time) with kappa_h kh and kappa kb: view = Hx + Bx, Hx = H_(n-dh) + kh
    (H_(n-dh) - H_(n-dh-2)), Bx = B_(n-db) + kb (B_(n-db) - B_(n-db-1)) (pieces not yet arrived: nothing; no older piece:
    kappa 0), bitwise from the recorded head / bulk pieces (dh = db without extrapolation: the message of n - d, alllag);
    as sent its bf16 / 2; decoded sum and telescoped total to bf16 rounding; per:1's residual formula. A: an alllag run of
    the same lateness that must be bitwise this one."""
    T = steps - 1
    all_path = dh == db and kh == 0 and kb == 0
    ok_view = ok_res = True
    serr = terr = 0.0
    for e in R["cdc"].entries:
        hd = {t: R["info"][t][e.name]["head"] for t in range(1, steps)}
        bk = {t: R["info"][t][e.name]["bulk"] for t in range(1, steps)}
        ms = {t: R["info"][t][e.name]["msg32"] for t in range(1, steps)}
        hd2 = {t: gather2(hd[t]) for t in range(1, steps)}
        bk2 = {t: gather2(bk[t]) for t in range(1, steps)}

        def pieces(t, H, B, cast=lambda x: x):
            hx = xtrap(cast(H[t - dh]) if t > dh else None, cast(H[t - dh - 2]) if (kh and t > dh + 2) else None, kh)
            if db:
                bx = xtrap(cast(B[t - db]) if t > db else None, cast(B[t - db - 1]) if (kb and t > db + 1) else None, kb)
            else:
                bx = cast(B[t])
            return hx, bx

        for t in range(1, steps):
            st = R["info"][t][e.name]
            if all_path:
                v = ms[t - dh] if t > dh else torch.zeros_like(st["view32"])
            else:
                hx, bx = pieces(t, hd, bk)
                v = hx + bx if (hx is not None and bx is not None) else (hx if hx is not None else (bx if bx is not None else
                                                                                                torch.zeros_like(st["view32"])))
            ok_view &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
            G = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
            for r in range(2):
                hx, bx = pieces(t, {s: hd2[s][r] for s in hd2}, {s: bk2[s][r] for s in bk2}, cast=lambda x: x.double())
                G = G + 0.5 * ((hx if hx is not None else 0.0) + (bx if bx is not None else 0.0))
            serr = max(serr, rel(e.slice(R["rec"][t][0]).double(), G) if float(G.norm()) > 0
                       else float(e.slice(R["rec"][t][0]).double().norm()))
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], (st["A32"] + prev) - ref)
        tot = sum(e.slice(R["rec"][t][0]).double() for t in range(1, steps))
        want = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
        Sh, Sb = T - dh, (T - db if db else T)
        for r in range(2):
            H = {s: hd2[s][r].double() for s in hd2}
            B = {s: bk2[s][r].double() for s in bk2}
            w = sum(H[s] for s in range(1, Sh + 1)) + sum(B[s] for s in range(1, Sb + 1))
            if kh and Sh >= 3:  # sum over s = 3..Sh of (H_s - H_(s-2)) = H_Sh + H_(Sh-1) - H_2 - H_1
                w = w + kh * (H[Sh] + H[Sh - 1] - H[2] - H[1])
            if kb and db and Sb >= 2:
                w = w + kb * (B[Sb] - B[1])
            want = want + 0.5 * w
        terr = max(terr, rel(tot, want))
    what = ("the message of step n - d bitwise (alllag's path)" if all_path else
            f"H_(n-{dh})" + (f" + {kh:g} (H_(n-{dh}) - H_(n-{dh + 2}))" if kh else "") + " + "
            + (f"B_(n-{db})" + (f" + {kb:g} (B_(n-{db}) - B_(n-{db + 1}))" if kb else "") if db else "B_n (on time)"))
    check(f"{tag}: view = {what}, pieces not yet arrived nothing, bitwise from the recorded pieces; as sent its bf16 / 2",
          ok_view)
    check(f"{tag}: decoded sum = the formula of both datacenters to bf16 rounding; total = the applied pieces telescoped",
          serr < 1e-2 and terr < 1e-2, f"max rel {serr:.1e}, total {terr:.1e}")
    check(f"{tag}: residual = A + eps_(n-1) - message as sent (the sender unchanged, bitwise)", ok_res)
    if A is not None:
        keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
        check(f"{tag}: = alllag:{dh} bitwise (sums, momenta, weights every step; every CSV column)",
              same_run(R["rec"], A["rec"]) and same_rows(R["rows"], A["rows"], keep))


def test_headdelay_glue():
    steps = L13_STEPS
    A = run_link("l13-alllag2", steps, link="5:acc:alllag:2")
    for dh, db in ((2, 1), (2, 2), (4, 1), (3, 1)):
        for kh in (0.0, 1.0):
            spec = f"5:acc:headlag:{dh}+lag:{db}"
            extra = dict(hextrap=kh) if kh else None
            R = run_link(f"l13-headlag{dh}lag{db}-hx{kh:g}", steps, link=spec, extra=extra)
            tag = f"{spec}" + (f" hextrap {kh:g}" if kh else "")
            link_common_checks(tag, R, steps)
            headdelay_checks(tag, R, dh, db, kh, 0.0, steps, A if (dh, db, kh) == (2, 2, 0.0) else None)
    spec = "5:acc:headlag:2+lag:1"
    R = run_link("l13-headlag2lag1-hx1-ex1", steps, link=spec, extra=dict(hextrap=1.0, extrap=1.0))
    link_common_checks(f"{spec} hextrap 1 extrap 1", R, steps)
    headdelay_checks(f"{spec} hextrap 1 extrap 1", R, 2, 1, 1.0, 1.0, steps)
    R = run_link("l13-headlag2-hx1", steps, link="5:acc:headlag:2", extra=dict(hextrap=1.0))
    link_common_checks("5:acc:headlag:2 hextrap 1", R, steps)
    headdelay_checks("5:acc:headlag:2 hextrap 1", R, 2, 0, 1.0, 0.0, steps)
    l12, info = load_l12_module()
    check("L12 module loaded (unchanged-paths comparison)", l12 is not None, f"{L12_MODULE}: {info}")
    if l12 is not None:
        keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
        for spec in ("5:acc:headlag:2", "5:acc:lag:1", "5:acc:alllag:2"):
            tag = X.link_tag(X.parse_link(spec))
            a = run_link(f"l13-new-{tag}", 6, link=spec, adam=True)
            c = run_link(f"l13-l12-{tag}", 6, link=spec, adam=True, mod=l12)
            same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(a["adam"], c["adam"]))
            check(f"{spec}: = the L12 module bitwise (sums, momenta, weights, Adam every step; every CSV column)",
                  same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep) and same_adam, f"{len(a['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 23. Momentum-slope extrapolation and the raw difference over two steps (brief L14)
# ------------------------------------------------------------------------------------------------

# the L13 module (capstor code snapshot of brief L13, p-a7c74e4388c8): reference for "without the knobs unchanged"
L13_MODULE = os.environ.get("XDC_L13_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l13/mb-c0e164ed2a_mlm-a0f793dfa4_p-a7c74e4388c8/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L13_SHA256 = "fa7137db194528d7e28d6b3c7c083125ee43053ced3d5c4d0e9431eab2019c28"
L14_STEPS = 9
MU = 0.95  # make_muon's momentum


def load_l13_module():
    import hashlib

    if not os.path.exists(L13_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L13_MODULE, "rb").read()).hexdigest()
    if sha != L13_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l13", L13_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def mx_step(S, P, k):
    """The module's momentum-slope step: S_new = lerp(S, P, 1 - mu), x = P + k (S_new - S) (the same operations)."""
    S_new = torch.lerp(S, P, 1 - MU)
    return P + k * (S_new - S), S_new


def test_mextrap_pure():
    bad = []
    for lk in (None, "5:acc:per:1", "5:acc:own:1", "5:acc:alllag:2", "5:acc:headlag:2", "5:acc:ownhead:1", "5:acc:own2:1",
               "5:acc:lag:1+pkt:0.3", "5:acc:per:2+lag:1"):
        try:
            X.configure("B", 1.4, None, ef=True, link=lk, mextrap=1.0)
            bad.append(str(lk))
        except ValueError:
            pass
    for kw in (dict(mextrap=1.0, extrap=1.0), dict(mextrap=-1.0), dict(mextrap=float("nan")), dict(mextrap=True),
               dict(mextrap=1.0, gap="head"), dict(mextrap=1.0, catchup="2"), dict(extrap_gap=2), dict(extrap=1.0, extrap_gap=3),
               dict(extrap=1.0, extrap_gap=True)):
        try:
            X.configure("B", 1.4, None, ef=True, link="5:acc:lag:2", **kw)
            bad.append(str(kw))
        except ValueError:
            pass
    X.configure("B", 1.4, None, ef=True, link="5:acc:lag:2", mextrap=3)
    c = X._codec
    acc = c.mx_lag and not c.mx_tail and c.mextrap == 3.0 and not c.ex_lag and X._cfg.get("mextrap") == 3.0
    X.configure("B", 1.4, None, ef=True, link="5:acc:ownhead:1+tail:25:4", mextrap=3.0)
    acc &= X._codec.mx_tail and not X._codec.mx_lag
    X.configure("B", 1.4, None, ef=True, link="5:acc:headlag:2+lag:2", mextrap=1.0)
    acc &= X._codec.split and (X._codec.dh, X._codec.db) == (2, 2)
    X.configure("B", 1.4, None, ef=True, link="5:acc:lag:2", extrap=0.5, extrap_gap=2)
    acc &= X._codec.ex_lag and X._codec.ex_gap == 2 and X._cfg.get("extrap_gap") == 2
    X.configure("B", 1.4, None, ef=True, link="5:acc:lag:2", extrap=0.5, mextrap=0.0)
    acc &= X._codec.ex_gap == 1 and X._codec.mextrap == 0.0 and "mextrap" not in X._cfg and "extrap_gap" not in X._cfg
    X._codec = X._cfg = None
    check("mextrap refused without lag:d / headlag:dh+lag:db / +tail, with extrap, negative / nan / non-numbers, with gap head "
          "or catch-up; extrap_gap only 1 or 2 and only with extrap", not bad, f"{bad}")
    check("configure: mextrap on lag -> the bulk, on +tail -> the tail, on headlag:2+lag:2 -> the split path; extrap 0.5 gap 2; "
          "mextrap 0 = off (no key in the config)", acc)


def mx_bulk_checks(tag, R, dh, db, k, steps, gap2=None):
    """The late bulk with the momentum slope (k > 0) or the raw difference over two steps (gap2 = kappa): lag:db (dh None,
    head on time) or headlag:dh+lag:db. View bitwise from the recorded pieces and an EMA computed here from the module's
    starting S; S's start = the bulk of Muon's momentum after the warm-up step in the basis of step 1 (float64, from the
    spy's factors); S bitwise the independent EMA; decoded sum to bf16 rounding; per:1's residual formula."""
    sp = R["spy"]
    names = list(SHAPES)
    ok_view = ok_S = ok_res = True
    s0err = serr = 0.0
    for e in R["cdc"].entries:
        i = names.index(e.name)
        hd = {t: R["info"][t][e.name]["head"] for t in range(1, steps)}
        bk = {t: R["info"][t][e.name]["bulk"] for t in range(1, steps)}
        if not gap2:
            M0 = R["rec"][0][1][i]
            S0 = R["info"][1][e.name]["ms"][0]  # the module's start (before the first update)
            s0err = max(s0err, rel(S0.double(), M0.double() - head64(e, M0, sp["B"][1][e.name])))
            S = S0.clone()
        Sd = {}
        for t in range(1, steps):
            st = R["info"][t][e.name]
            P = bk[t - db] if t > db else None
            if gap2:
                x = xtrap(P, bk[t - db - 2] if t > db + 2 else None, gap2)
            elif P is not None:
                x, S_new = mx_step(S, P, k)
                ms = st["ms"]
                ok_S &= ms is not None and torch.equal(ms[0], S) and torch.equal(ms[1], S_new)
                S = S_new
            else:
                x = None
                ok_S &= st["ms"] is not None and torch.equal(st["ms"][0], S) and st["ms"][1] is None
            Sd[t] = x
            if dh is None:  # lag: head on time
                v = hd[t] + x if x is not None else hd[t]
            else:
                hx = hd[t - dh] if t > dh else None
                v = hx + x if (hx is not None and x is not None) else (hx if hx is not None else (x if x is not None else
                                                                                               torch.zeros_like(st["view32"])))
            ok_view &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
            prev = R["info"][t - 1][e.name]["eps32"] if t >= 2 else torch.zeros_like(st["eps32"])
            ref = (st["msg32"] / 2).to(st["view16"].dtype).float() * 2
            ok_res &= torch.equal(st["eps32"], (st["A32"] + prev) - ref)
        for t in range(1, steps):  # decoded sum: the two instances' views summed / 2
            vs = gather2(R["info"][t][e.name]["view32"])
            G = 0.5 * (vs[0].double() + vs[1].double())
            serr = max(serr, rel(e.slice(R["rec"][t][0]).double(), G) if float(G.norm()) > 0
                       else float(e.slice(R["rec"][t][0]).double().norm()))
    if gap2:
        what = f"B_(n-{db}) + {gap2:g} (B_(n-{db}) - B_(n-{db + 2})) (kappa as 0 before B_(n-{db + 2}) exists)"
    else:
        what = f"B_(n-{db}) + {k:g} (S_n - S_(n-1)), S_n = lerp(S_(n-1), B_(n-{db}), 1 - mu)"
    head = "head on time" if dh is None else f"H_(n-{dh})"
    check(f"{tag}: view = {head} + {what}, bitwise from the recorded pieces; as sent its bf16 / 2", ok_view)
    if not gap2:
        check(f"{tag}: S starts at the bulk of Muon's momentum after the warm-up step (basis of step 1, float64 from the basis "
              f"factors) and is bitwise the EMA of the raw late bulks computed here (unchanged on steps without a piece)",
              ok_S and s0err < 1e-5, f"start rel {s0err:.1e}")
    check(f"{tag}: decoded sum = the mean of both views to bf16 rounding; residual = per:1's formula bitwise",
          serr < 1e-2 and ok_res, f"max rel {serr:.1e}")


def mx_tail_checks(tag, R, k, steps):
    """ownhead:1+tail:25:2 with the momentum slope k: A puts H_n(a_n) + [a_hat/2 - Th_A - H(a)]_(n-1) + x_A, B puts [b_hat/2
    - Th_B]_(n-1) + x_B, x = Th_(n-2) + k (S_n - S_(n-1)), S the EMA of the half tails Th = T(own message)/2 started at
    T(M_0)/2; H, T and the EMA in float64 from the basis factors."""
    sp = R["spy"]
    names = list(SHAPES)
    verr = s0err = gerr = 0.0
    for e in R["cdc"].entries:
        i = names.index(e.name)
        M0 = R["rec"][0][1][i].double()
        f1 = sp["B"][1][e.name]
        S0e = 0.5 * tail64(e, M0, f1, 25)
        s0err = max(s0err, rel(R["info"][1][e.name]["ms"][0].double(), S0e))
        a, m2, Ha, Th = {}, {}, {}, {}
        for t in range(1, steps):
            st = R["info"][t][e.name]
            f = sp["B"][t][e.name]
            a[t] = gather2(st["A32"])[0]
            ms = gather2(st["msg32"])
            m2[t] = (ms[0].double(), ms[1].double())
            Ha[t] = head64(e, a[t], f)
            Th[t] = (0.5 * tail64(e, m2[t][0], f, 25), 0.5 * tail64(e, m2[t][1], f, 25))
        S = [S0e.clone(), S0e.clone()]
        for t in range(1, steps):
            st = R["info"][t][e.name]
            G = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
            want = None
            for r in range(2):
                c = Ha[t].clone() if r == 0 else torch.zeros_like(G)
                if t > 1:
                    c = c + 0.5 * m2[t - 1][r] - Th[t - 1][r] - (Ha[t - 1] if r == 0 else 0.0)
                if t > 2:
                    S_new = torch.lerp(S[r], Th[t - 2][r], 1 - MU)
                    c = c + Th[t - 2][r] + k * (S_new - S[r])
                    S[r] = S_new
                G = G + c
                if r == RANK:
                    want = c
            verr = max(verr, rel(st["view32"].double(), want))
            gerr = max(gerr, rel(e.slice(R["rec"][t][0]).double(), G))
    check(f"{tag}: S starts at half the tail of Muon's momentum after the warm-up step (basis of step 1)", s0err < 1e-5,
          f"rel {s0err:.1e}")
    check(f"{tag}: views = L10's with the late half tail + {k:g} (S_n - S_(n-1)), against H, T and the EMA in float64",
          verr < 1e-4, f"max rel {verr:.1e}")
    check(f"{tag}: decoded sum = the formula to bf16 rounding", gerr < 1e-2, f"max rel {gerr:.1e}")


def mx_tail2_checks(tag, R, P, k, steps):
    """ownhead2:1+tail:25:2 with the momentum slope k: Muon's input = H_n(x_n) + [g - T(g) - H(x)]_(n-1) + T(g)_(n-2) + k
    (S_n - S_(n-1)), S the EMA of T(g) started at the tail of the shared proxy (= Muon's momentum after the warm-up step)."""
    sp = R["spy"]
    names = list(SHAPES)
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    prow = [r for r in P["rows"] if int(r["step"]) < 100 + steps]
    ex = all(torch.equal(R["rec"][t][0], P["rec"][t][0]) for t in range(steps)) and same_rows(R["rows"], prow, keep)
    check(f"{tag}: exchange and main CSV = 5:acc:per:1's bitwise, flags 0", ex and R["flags_ok"])
    aerr = 0.0
    for e in R["cdc"].entries:
        i = names.index(e.name)
        g, h, tg = {}, {}, {}
        for t in range(1, steps):
            f = sp["B"][t][e.name]
            g[t] = e.slice(R["rec"][t][0]).double()
            h[t] = head64(e, R["info"][t][e.name]["A32"], f)
            tg[t] = tail64(e, g[t], f, 25)
        S = tail64(e, R["rec"][0][1][i].double(), sp["B"][1][e.name], 25)
        for t in range(1, steps):
            G = h[t].clone()
            if t > 1:
                G = G + g[t - 1] - tg[t - 1] - h[t - 1]
            if t > 2:
                S_new = torch.lerp(S, tg[t - 2], 1 - MU)
                G = G + tg[t - 2] + k * (S_new - S)
                S = S_new
            aerr = max(aerr, rel(R["applied"][t][e.name].double(), CLIP.get(t, 1.0) * G))
    check(f"{tag}: Muon's input = L10's with the late tail + {k:g} (S_n - S_(n-1)), S started at the proxy's tail, against "
          f"H, T and the EMA in float64", aerr < 1e-4, f"max rel {aerr:.1e}")


def test_mextrap_glue():
    steps = L14_STEPS
    for d in (2, 4):
        for k in (1.0, 3.0):
            spec = f"5:acc:lag:{d}"
            R = run_link(f"l14-lag{d}-mx{k:g}", steps, link=spec, extra=dict(mextrap=k), spy=True)
            tag = f"{spec} mextrap {k:g}"
            link_common_checks(tag, R, steps)
            mx_bulk_checks(tag, R, None, d, k, steps)
    R = run_link("l14-lag2-ex0.5g2", steps, link="5:acc:lag:2", extra=dict(extrap=0.5, extrap_gap=2))
    link_common_checks("5:acc:lag:2 extrap 0.5:2", R, steps)
    mx_bulk_checks("5:acc:lag:2 extrap 0.5:2", R, None, 2, 0.0, steps, gap2=0.5)
    R = run_link("l14-headlag2lag2-mx1", steps, link="5:acc:headlag:2+lag:2", extra=dict(mextrap=1.0), spy=True)
    link_common_checks("5:acc:headlag:2+lag:2 mextrap 1", R, steps)
    mx_bulk_checks("5:acc:headlag:2+lag:2 mextrap 1", R, 2, 2, 1.0, steps)
    R = run_link("l14-headlag2lag1-ex0.5g2", steps, link="5:acc:headlag:2+lag:1", extra=dict(extrap=0.5, extrap_gap=2))
    link_common_checks("5:acc:headlag:2+lag:1 extrap 0.5:2", R, steps)
    mx_bulk_checks("5:acc:headlag:2+lag:1 extrap 0.5:2", R, 2, 1, 0.0, steps, gap2=0.5)
    R = run_link("l14-ownhead1tail25d2-mx1", steps, link="5:acc:ownhead:1+tail:25:2", extra=dict(mextrap=1.0), spy=True)
    link_common_checks("5:acc:ownhead:1+tail:25:2 mextrap 1", R, steps)
    mx_tail_checks("5:acc:ownhead:1+tail:25:2 mextrap 1", R, 1.0, steps)
    P = run_link("l14-per1", steps, link="5:acc:per:1", adam=True, adam_avg=True, applied=True)
    R = run_link("l14-ownhead2d1tail25d2-mx1", steps, link="5:acc:ownhead2:1+tail:25:2", extra=dict(mextrap=1.0), adam=True,
                 adam_avg=True, applied=True, spy=True)
    mx_tail2_checks("5:acc:ownhead2:1+tail:25:2 mextrap 1", R, P, 1.0, steps)
    l13, info = load_l13_module()
    check("L13 module loaded (unchanged-paths comparison)", l13 is not None, f"{L13_MODULE}: {info}")
    if l13 is not None:
        keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
        for spec, extra in (("5:acc:lag:2", None), ("5:acc:lag:2", dict(extrap=1.0)), ("5:acc:headlag:2+lag:1", dict(extrap=1.0)),
                            ("5:acc:ownhead:1+tail:25:2", dict(extrap=1.0))):
            tag = X.link_tag(X.parse_link(spec)) + ("-ex1" if extra else "")
            a = run_link(f"l14-new-{tag}", 6, link=spec, extra=extra, adam=True)
            c = run_link(f"l14-l13-{tag}", 6, link=spec, extra=extra, adam=True, mod=l13)
            same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(a["adam"], c["adam"]))
            check(f"{spec}{' extrap 1' if extra else ''}: = the L13 module bitwise (sums, momenta, weights, Adam every step; "
                  f"every CSV column; xdc_h rows)", same_run(a["rec"], c["rec"]) and same_rows(a["rows"], c["rows"], keep)
                  and same_adam and a["hrows"] == c["hrows"], f"{len(a['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 24. Head from a snapshot of the first k microbatches (brief S5)
# ------------------------------------------------------------------------------------------------

# the L14 module (capstor code snapshot of brief L14, p-3cf1f31759dd): reference for "without the knob unchanged"
L14_MODULE = os.environ.get("XDC_L14_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-l14/mb-c0e164ed2a_mlm-a0f793dfa4_p-3cf1f31759dd/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
L14_SHA256 = "caa4c7f97a6a48785bdbce4568c9859209886953188728ba279809f10f2a28e3"
S5_STEPS = 7
S5_K = 4


def load_l14_module():
    import hashlib

    if not os.path.exists(L14_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(L14_MODULE, "rb").read()).hexdigest()
    if sha != L14_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_l14", L14_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def gradient_mb(name, t, i, shape):
    """Brief S5: microbatch i's gradient at step t: the step's shared signal (as gradient) plus this datacenter's own noise
    of the microbatch (rms 1)."""
    r, c = shape
    seed = zlib.crc32(f"{name}:{t}".encode()) % (2**31)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    U = torch.randn(r, 4, generator=g, device=DEV)
    V = torch.randn(4, c, generator=g, device=DEV)
    sig = U @ V / 4 + 0.3 * torch.randn(r, c, generator=g, device=DEV)
    g.manual_seed(seed + 7919 * (i + 1) + 1000 * (RANK + 1))
    return sig + torch.randn(r, c, generator=g, device=DEV)


def test_snap_pure():
    ok = (X.parse_snap(None) is None and X.parse_snap("") is None and X.parse_snap("0.875:0.5") == (0.875, 0.5)
          and X.parse_snap("1:1") == (1.0, 1.0))
    check("parse_snap: off for None / '', phi:r as floats", ok)
    bad = []
    for s in ("0:0.5", "1.5:0.5", "0.5:0", "0.5:-1", "0.5", "a:b", "0.5:0.5:1", "nan:1", "0.5:inf", "0.5:nan", "-0.5:1"):
        try:
            X.parse_snap(s)
            bad.append(s)
        except ValueError:
            pass
    check("parse_snap refuses phi outside (0, 1], r <= 0 or not finite, malformed specs", not bad, f"accepted: {bad}")
    bad = []
    for lk, extra in ((None, {}), ("5:acc:per:2", {}), ("5:acc:own:1", {}), ("5:acc:own:inf", {}), ("5:acc:ownhead:1", {}),
                      ("5:acc:own2:1", {}), ("5:acc:ownhead2:1", {}), ("5:acc:alllag:2", {}), ("5:acc:headlag:2", {}),
                      ("5:acc:headlag:2+lag:1", {}), ("5:acc:lag:1+pkt:0.3", {}), ("5:acc:per:2+lag:1", {}),
                      ("5:acc:rand:0.5", {}), ("5:acc:out:50:5", {}), ("5:acc:pkt:0.1", {}), ("5:acc:ownhead:1+tail:25:2", {}),
                      ("5:acc:per:2", dict(gap="head")), ("5:acc:lag:1", dict(gap="head")), ("5:acc:lag:1", dict(catchup="2")),
                      ("5:acc:per:1", dict(catchup="0.5")), ("5:acc:lag:1", dict(extrap=1.0)), ("5:acc:lag:1", dict(mextrap=1.0))):
        try:
            X.configure("B", 1.4, None, ef=True, link=lk, snap="0.875:0.5", **extra)
            bad.append((lk, extra))
        except ValueError:
            pass
    check("configure refuses snap without per:1 / lag:d, and with gap head, catch-up or an extrapolation", not bad,
          f"accepted: {bad}")
    ok = True
    for lk, s in (("5:acc:per:1", "0.875:0.5"), ("5:acc:lag:1", "0.75:1"), ("5:drop:lag:3", "1:1"), ("25:acc:per:1", "0.5:0.5")):
        try:
            X.configure("B", 1.4, None, ef=True, link=lk, snap=s)
            ok &= X._codec.snap == X.parse_snap(s) and X._cfg.get("snap") == X.parse_snap(s)
        except ValueError:
            ok = False
    check("configure accepts snap with per:1 and lag:d (acc / drop, any head size)", ok)
    X.configure("B", 1.4, None, ef=True, link="5:acc:lag:1")
    check("without snap: no snapshot in the configuration, snap None", X._codec.snap is None and "snap" not in X._cfg)
    # the step's k: an integer, validation ignored, K followed, a K changing within a step refused
    X.configure("B", 1.4, None, ef=True, link="5:acc:per:1", snap="0.75:0.5")
    X.set_step(1)
    X.on_forward(False, 2)
    ok_val = X._codec.sn_mb == 0
    msg = ""
    try:
        X.on_forward(True, 2)
        ok_raise = False
    except RuntimeError as e:
        ok_raise, msg = True, str(e)
    check("snap 0.75 with K = 2 (k = 1.5): on_forward stops the run with a clear message; a validation call is ignored",
          ok_val and ok_raise and "integer" in msg and "K = 2" in msg, msg)
    X.set_step(2)
    for _ in range(4):
        X.on_forward(True, 4)
    a = (X._codec.sn_k, X._codec.sn_K, X._codec.sn_mb)
    X.set_step(3)
    for _ in range(8):
        X.on_forward(True, 8)
    b = (X._codec.sn_k, X._codec.sn_K, X._codec.sn_mb)
    check("k = phi K follows K from step to step (K 4 -> k 3, K 8 -> k 6), set_step restarts the count",
          a == (3, 4, 4) and b == (6, 8, 8), f"{a} {b}")
    X.set_step(4)
    X.on_forward(True, 4)
    try:
        X.on_forward(True, 8)
        ok = False
    except RuntimeError:
        ok = True
    check("a K that changes within a step stops the run", ok)
    # the snapshot's reduce-scatter inside an instance of two ranks (both processes as one instance)
    cdc = X._codec
    g = torch.Generator(device=DEV)
    g.manual_seed(31 + RANK)
    n = 1000
    gd = torch.randn(n, generator=g, device=DEV).to(torch.bfloat16)
    before = gd.clone()
    bucket = SimpleNamespace(grad_data=gd, gradient_scaling_factor=0.5, params_with_extra_main_grads=[])
    grp = SimpleNamespace(buckets=[bucket], intra_distributed_optimizer_instance_size=WORLD,
                          intra_distributed_optimizer_instance_rank=RANK, intra_distributed_optimizer_instance_group=dist.group.WORLD,
                          ddp_config=SimpleNamespace(reduce_scatter_with_fp32_accumulation=False), grad_reduce_handle=None,
                          grad_reduce_dispatched=False)
    alls = [torch.empty_like(gd) for _ in range(WORLD)]
    dist.all_gather(alls, gd)
    tot = sum((a * 0.5).float() for a in alls)
    half = n // WORLD
    for op, div, nm in ((dist.ReduceOp.SUM, 1.0, "SUM"), (dist.ReduceOp.AVG, float(WORLD), "AVG")):
        cdc.reduce_op = op
        sh = cdc._snap_bucket(grp, bucket).clone()
        want = (tot / div)[RANK * half : (RANK + 1) * half]
        err = rel(sh.float(), want)
        check(f"snapshot reduce-scatter ({nm}) in an instance of {WORLD} ranks: this rank's shard of the sum of the scaled "
              f"copies, to bf16 rounding", err < 4e-3 and sh.numel() == half,
              f"rel {err:.1e}, = round(sum) bitwise: {torch.equal(sh, want.to(torch.bfloat16))}")
    check("snapshot reduce-scatter: the gradient buffer itself unchanged (bitwise)", torch.equal(gd, before))
    refused = []
    cdc.sn_k, cdc.sn_K = 3, 4
    cdc.sn_groups = {1: SimpleNamespace(buckets=[bucket], grad_reduce_handle=None, grad_reduce_dispatched=True)}
    for what, fn in (
        ("a reduction under way", lambda: cdc._take_snapshot()),
        ("main_grad outside the buffer", lambda: cdc._snap_bucket(grp, SimpleNamespace(
            grad_data=gd, params_with_extra_main_grads=[SimpleNamespace(main_grad_copy_in_grad_buffer=torch.zeros(1))]))),
        ("fp32 accumulation", lambda: cdc._snap_bucket(SimpleNamespace(
            ddp_config=SimpleNamespace(reduce_scatter_with_fp32_accumulation=True)), bucket)),
    ):
        try:
            fn()
        except RuntimeError:
            refused.append(what)
    check("the snapshot stops the run with a reduction under way, a main_grad outside the buffer or fp32 accumulation",
          len(refused) == 3, f"refused: {refused}")
    msg = ""
    try:
        run_link("s5-nohook", 3, link="5:acc:per:1", extra=dict(snap="0.75:0.5"))
        ok = False
    except RuntimeError as e:
        ok, msg = "on_forward" in str(e), str(e)
    check("snap without the forward_step hook: the first coded exchange stops the run", ok, msg)


def snap_checks(tag, R, phi, r, d, steps, Kf):
    """Brief S5: every coded step and matrix against copies kept here: E, today's message and head piece re-encoded from the
    recorded state, the snapshot head re-quantized, message as sent, eps, view, telescoped total, xdc_s rows."""
    cdc = R["cdc"]
    hb = cdc.hb
    okE = okmsg = okhead = oksq = okms = okeps = okview = oklate = True
    eE = tel = ehs = edk = 0.0
    hs2 = defaultdict(float)
    dk2 = defaultdict(float)
    for e in cdc.entries:
        prev = None
        for t in range(1, steps):
            st = R["info"][t][e.name]
            sd = st["snapd"]
            K = Kf(t)
            k = int(round(phi * K))
            eps0 = prev if prev is not None else torch.zeros_like(st["eps32"])
            Ew = st["A32"] if k == K else st["kbuf"].float() * (2 * K / k)
            okE &= sd is not None and st["K"] == K and torch.equal(sd["E"], Ew)
            ex = sum(gradient_mb(e.name, t, i, e.shape).double() for i in range(k)) / k
            eE = max(eE, rel(Ew.double(), ex))
            Xin = st["A32"] + eps0
            Xk = Ew + eps0
            for p, fac, Xp, Kp, M0, H0, Hs, sq in zip(e.parts, st["st"], X.split_parts(Xin, e.qkv), X.split_parts(Xk, e.qkv),
                                                     X.split_parts(sd["msg0"], e.qkv), X.split_parts(sd["head0"], e.qkv),
                                                     X.split_parts(st["head"], e.qkv), st["sq"]):
                T = p.transpose
                U, hh, tau, dd, gains, gbar, cap = fac
                B = X.Basis(U, hh, tau, dd)
                bm = p.bmap()
                Hf = (bm <= hb).float()
                Xw = X.wide(Xp, T).contiguous()
                gen = X.make_gen(DEV, "xdc", 100 + t, e.name, p.idx, RANK)
                o = X.encode_link(Xw, B, bm, gains, gbar, cap, 1.4, gen, hb, "send", None, None, torch.bfloat16, True)
                okmsg &= torch.equal(o["msg"], X.wide(M0, T)) and torch.equal(o["head"], X.wide(H0, T))
                Kw = X.wide(Kp, T).contiguous()
                stk = X.b_steps(1.4, X.s64(Kw).div(Kw.numel()).sqrt().float(), gains, gbar, cap) * r
                gen2 = X.make_gen(DEV, "xdc" if (phi == 1 and r == 1) else "xdcsnap", 100 + t, e.name, p.idx, RANK)
                Ck = B.fwd(Kw)
                Chk, qk = X.quantize(Ck, stk[bm], gen2)
                rh = B.inv(Chk * Hf)
                hs = torch.where(torch.isfinite(rh), rh, torch.zeros_like(rh)).to(torch.bfloat16).float()
                okhead &= torch.equal(hs, X.wide(Hs, T))
                oksq &= sq is not None and torch.equal((qk * Hf).to(torch.int32), sq)
                C = B.fwd(Xw)
                hs2[(100 + t, p.kind)] += float(X.s64(hs - B.inv(C * Hf)))
                dk2[(100 + t, p.kind)] += float(X.s64((Ck - C) * Hf))
            ms = (sd["msg0"] + (st["head"] - sd["head0"])).to(torch.bfloat16).float()
            okms &= torch.equal(st["msg32"], ms) and torch.equal(st["bulk"], sd["msg0"] - sd["head0"])
            okeps &= torch.equal(st["eps32"], Xin - ms)
            if d == 0:
                okview &= torch.equal(st["view16"], (ms / 2).to(st["view16"].dtype))
            else:
                want = R["info"][t - d][e.name]["bulk"] if t - d >= 1 else None
                oklate &= (st["late"] is None) == (want is None) and (want is None or torch.equal(st["late"], want))
                v = st["head"] + want if want is not None else st["head"]
                okview &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
            prev = st["eps32"]
        sm = sum(R["info"][t][e.name]["msg32"].double() for t in range(1, steps)) + prev.double()
        sa = sum(R["info"][t][e.name]["A32"].double() for t in range(1, steps))
        tel = max(tel, rel(sm, sa))
    check(f"{tag}: E = K / k x the copy of the buffer after k microbatches kept here, bitwise (k = K: A)", okE)
    check(f"{tag}: E = the mean of the first k microbatch gradients to the bf16 buffer's rounding", eE < 1e-2, f"max rel {eE:.1e}")
    check(f"{tag}: today's message and its head piece = re-encoded here from the recorded state, bitwise", okmsg)
    check(f"{tag}: the snapshot's head piece = re-quantized here (r x the step rule on X_k, its dither stream), bitwise; "
          f"head symbols bitwise", okhead and oksq)
    check(f"{tag}: message as sent = today's message + (snapshot head - its head piece) in bf16, bulk = message - head piece, "
          f"bitwise", okms)
    check(f"{tag}: eps = A + eps_prev - message as sent, bitwise", okeps)
    if d == 0:
        check(f"{tag}: view as sent = message as sent / 2 in bf16, bitwise", okview)
    else:
        check(f"{tag}: view = snapshot head of n + bulk of n - {d} (fp32, as sent its bf16 / 2), the late bulk = the bulk piece "
              f"of n - {d}, none before step 1 + {d}, bitwise", okview and oklate)
    check(f"{tag}: telescoped total: sum of the messages as sent + final eps = sum of A", tel < 1e-5, f"max rel {tel:.1e}")
    csv_bits = {(int(x["step"]), x["kind"]): float(x["bits"]) for x in R["rows"]}
    ok_rows = len(R["srows"]) == len(R["rows"]) and len(R["srows"]) > 0
    for x in R["srows"]:
        key = (int(x["step"]), x["kind"])
        K = Kf(key[0] - 100)
        ok_rows &= int(x["K"]) == K and int(x["k"]) == int(round(phi * K))
        ok_rows &= abs(float(x["bits_snap"]) + float(x["bits_rest"]) - csv_bits[key]) <= 1e-12 * csv_bits[key]
        ok_rows &= all(math.isfinite(float(x[c])) and float(x[c]) > 0 for c in ("bits_snap", "bits_rest", "hs2", "hx2", "cap2"))
        ehs = max(ehs, abs(float(x["hs2"]) - hs2[key]) / hs2[key])
        edk = max(edk, abs(float(x["dk2"]) - dk2[key]) / max(dk2[key], 1e-30))
    check(f"{tag}: xdc_s rows for every coded step and kind: k, K, bits_snap + bits_rest = the main CSV's bits",
          ok_rows, f"{len(R['srows'])} rows")
    check(f"{tag}: xdc_s hs2 = |head_s - H(X)|^2 and dk2 = |H(X_k) - H(X)|^2 recomputed here", ehs < 1e-6 and edk < 1e-6,
          f"rel {ehs:.1e} / {edk:.1e}")
    berr = max(abs(float(x["bits"]) - R["exp_bits"][(int(x["step"]), x["kind"])]) / R["exp_bits"][(int(x["step"]), x["kind"])]
               for x in R["rows"])
    check(f"{tag}: CSV bits = today's message outside the head + the snapshot's head symbols (own count)", berr < 1e-9,
          f"max rel {berr:.1e}")
    rat = [float(x["hs2"]) / float(x["cap2"]) for x in R["srows"]]
    print(f"[r{RANK}] {tag}: bits/value {R['bits']:.4f}, hs2/cap2 mean {sum(rat) / len(rat):.3f} (desk law "
          f"{2 * (1 / phi - 1) + r * r:.3f} at the cap)", flush=True)


def snap_same_as(tag, R, P, steps):
    """Brief S5: training's own gradient, the uncoded values and the Adam parameter bitwise as in the run without the knob P;
    the first coded step's message = P's; weights identical on both datacenters."""
    okA = all(torch.equal(R["info"][t][n]["A32"], P["info"][t][n]["A32"]) for t in range(1, steps) for n in R["info"][t])
    okU = all(torch.equal(a[0][:8], b[0][:8]) for a, b in zip(R["rec"], P["rec"])) and len(R["rec"]) == steps
    okD = all(torch.equal(x[0], y[0]) for x, y in zip(R["adam"], P["adam"])) and len(R["adam"]) == steps
    ok1 = all(torch.equal(R["info"][1][n]["snapd"]["msg0"], P["info"][1][n]["msg32"]) for n in R["info"][1])
    check(f"{tag}: training's own gradient (the reduced buffer at the exchange) bitwise as without the knob, every step", okA)
    check(f"{tag}: uncoded values exchanged exactly and Adam parameter bitwise as without the knob, every step", okU and okD)
    check(f"{tag}: first coded step (same state): today's message = per:1's bitwise", ok1)
    check(f"{tag}: Muon weights identical on both datacenters every step", R["ok_w"])


def test_snap_glue():
    steps, K = S5_STEPS, S5_K
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    keep_nb = [f for f in keep if f != "bits"]
    P1 = run_link("s5-per1-mb", steps, link="5:acc:per:1", micro=K, adam=True)
    G1 = run_link("s5-lag1-mb", steps, link="5:acc:lag:1", micro=K, adam=True)
    # phi = 1, r = 1 (the message's own dither stream): per:1 / lag:1 bitwise
    for spec, ref in (("5:acc:per:1", P1), ("5:acc:lag:1", G1)):
        R = run_link(f"s5-{X.link_tag(X.parse_link(spec))}-snap1x1", steps, link=spec, micro=K, extra=dict(snap="1:1"), adam=True)
        tag = f"{spec} snap 1:1"
        link_common_checks(tag, R, steps)
        ok = all(torch.equal(a[n]["msg32"], b[n]["msg32"]) and torch.equal(a[n]["eps32"], b[n]["eps32"])
                 and torch.equal(a[n]["view16"], b[n]["view16"]) for a, b in zip(R["info"][1:], ref["info"][1:]) for n in a)
        berr = max(abs(float(x["bits"]) - float(y["bits"])) / float(y["bits"]) for x, y in zip(R["rows"], ref["rows"]))
        same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(R["adam"], ref["adam"]))
        nbad = sum(int((a[n]["msg32"] != b[n]["msg32"]).sum()) for a, b in zip(R["info"][1:], ref["info"][1:]) for n in a)
        check(f"{tag} = {spec} bitwise: messages, eps, views every step", ok, f"message values that differ: {nbad}")
        check(f"{tag} = {spec} bitwise: decoded sums, momenta, weights, Adam every step", same_run(R["rec"], ref["rec"])
              and same_adam)
        check(f"{tag} = {spec}: every CSV column but bits bitwise, bits to 1e-12",
              same_rows(R["rows"], ref["rows"], keep_nb) and berr < 1e-12, f"bits rel {berr:.1e}")
        ok = all(int(x["k"]) == K and int(x["K"]) == K for x in R["srows"]) and len(R["srows"]) == len(R["rows"])
        check(f"{tag}: xdc_s rows with k = K = {K}", ok)
    # 0 < phi < 1 on per:1
    for s, phi, r in (("0.75:0.5", 0.75, 0.5), ("0.5:1", 0.5, 1.0)):
        tag = f"5:acc:per:1 snap {s}"
        R = run_link(f"s5-per1-snap{s.replace(':', 'x')}", steps, link="5:acc:per:1", micro=K, extra=dict(snap=s), adam=True,
                     state=True)
        link_common_checks(tag, R, steps)
        snap_checks(tag, R, phi, r, 0, steps, lambda t: K)
        snap_same_as(tag, R, P1, steps)
    # lag:1, lag:2: the snapshot head on time, today's bulk d late
    for dl in (1, 2):
        spec = f"5:acc:lag:{dl}"
        tag = f"{spec} snap 0.75:0.5"
        R = run_link(f"s5-lag{dl}-snap0.75x0.5", steps, link=spec, micro=K, extra=dict(snap="0.75:0.5"), adam=True, state=True)
        link_common_checks(tag, R, steps)
        snap_checks(tag, R, 0.75, 0.5, dl, steps, lambda t: K)
        snap_same_as(tag, R, P1, steps)
    # K changing between steps (4 -> 8): k 3 -> 6
    Kf = lambda t: 4 if t < 3 else 8  # noqa: E731
    R = run_link("s5-per1-snap0.75x0.5-K4to8", steps, link="5:acc:per:1", micro=Kf, extra=dict(snap="0.75:0.5"), state=True)
    link_common_checks("5:acc:per:1 snap 0.75:0.5, K 4 -> 8", R, steps)
    snap_checks("5:acc:per:1 snap 0.75:0.5, K 4 -> 8", R, 0.75, 0.5, 0, steps, Kf)
    # without the knob: the L14 module bitwise (with and without microbatches)
    l14, info = load_l14_module()
    check("L14 module loaded (unchanged-paths comparison)", l14 is not None, f"{L14_MODULE}: {info}")
    if l14 is not None:
        for spec, mb in (("5:acc:per:1", None), ("5:acc:lag:1", None), ("5:acc:per:1", K), ("5:acc:lag:1", K)):
            tg = X.link_tag(X.parse_link(spec)) + ("-mb" if mb else "")
            a = run_link(f"s5-new-{tg}", 6, link=spec, adam=True, micro=mb)
            c = run_link(f"s5-l14-{tg}", 6, link=spec, adam=True, micro=mb, mod=l14)
            same_adam = all(torch.equal(x[0], y[0]) for x, y in zip(a["adam"], c["adam"]))
            check(f"{spec}{' with ' + str(mb) + ' microbatches' if mb else ''}: = the L14 module bitwise (sums, momenta, weights, "
                  f"Adam every step; every CSV column; no xdc_s rows)", same_run(a["rec"], c["rec"])
                  and same_rows(a["rows"], c["rows"], keep) and same_adam and not a["srows"], f"{len(a['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 25. Lean mode with lag:d (2026-12-27, 9B G1 / D2 on 4 nodes, WORKLOG 62)
# ------------------------------------------------------------------------------------------------

LEAN_REFUSED_LINKS = ("5:drop:lag:1", "5:acc:per:2", "5:acc:per:1", "5:acc:rand:0.1", "5:acc:rand:0.1+h", "5:acc:out:5:1",
                      "5:acc:pkt:0.1", "5:acc:lag:1+pkt:0.1", "5:acc:per:2+lag:1", "5:acc:alllag:1", "5:acc:headlag:1",
                      "5:acc:headlag:1+lag:2", "5:acc:own:1", "5:acc:own:inf", "5:acc:own2:1", "5:acc:ownhead:1",
                      "5:acc:ownhead2:1", "5:acc:ownhead:1+tail:10:2")
LEAN_REFUSED_KW = ((dict(gap="head"), "gap head"), (dict(catchup="0.5"), "catch-up"), (dict(extrap=0.5), "extrap"),
                   (dict(mextrap=0.5), "mextrap"), (dict(snap="1:1"), "snap"))


def test_leanlag_pure():
    def accepted(**kw):
        try:
            X.configure("B", 1.4, None, ef=True, **kw)
            return True
        except ValueError:
            return False
        finally:
            X._codec = X._cfg = None

    ok_acc = all(accepted(link=s, lean=True) for s in ("5:acc:lag:1", "5:acc:lag:2", "1:acc:lag:3"))
    check("lean: configure takes h:acc:lag:d (5:acc:lag:1, 5:acc:lag:2, 1:acc:lag:3)", ok_acc)
    bad_nl = [s for s in LEAN_REFUSED_LINKS if not accepted(link=s)]
    bad_l = [s for s in LEAN_REFUSED_LINKS if accepted(link=s, lean=True)]
    check(f"lean: every other link pattern / mode refused ({len(LEAN_REFUSED_LINKS)}), each accepted without lean",
          not bad_nl and not bad_l, f"refused without lean {bad_nl}, accepted with lean {bad_l}")
    bad_nl = [w for kw, w in LEAN_REFUSED_KW if not accepted(link="5:acc:lag:1", **kw)]
    bad_l = [w for kw, w in LEAN_REFUSED_KW if accepted(link="5:acc:lag:1", lean=True, **kw)]
    check("lean: lag:1 with gap head, catch-up, extrap, mextrap or snap refused, each accepted without lean",
          not bad_nl and not bad_l, f"refused without lean {bad_nl}, accepted with lean {bad_l}")
    check("lean_link_ok: lag:d with mode acc only", X.lean_link_ok(X.parse_link("5:acc:lag:2"))
          and not X.lean_link_ok(X.parse_link("5:drop:lag:2")) and not X.lean_link_ok(None))


# The bins CSV columns sig2 and nu2n are float64 per-bin sums made with CUDA index_add_ (bin_mean_squares; lean's
# chunked sig2 in Part.bin_stats), whose order of atomic adds varies from run to run: two non-lean runs of the same
# configuration differ there at ~1e-14 relative (unit test 5726736). nu2 also feeds noise_caps, so in principle this
# variation could change a cap; in these tests caps and messages were identical in every run (checked bitwise above
# through the messages, sums and the main CSV). These two columns are compared within BINS_VAR_REL; every other bins
# column bitwise. The sums are left as they are (lead, 2026-12-27).
BINS_VAR_COLS = ("sig2", "nu2n")
BINS_VAR_REL = 1e-12


def bins_same(A, B):
    """Two bins CSVs (lists of rows): every column but BINS_VAR_COLS identical, those within BINS_VAR_REL relative.
    Returns (ok, max relative difference in BINS_VAR_COLS, rows where they differ)."""
    ok = len(A) == len(B) and len(A) > 0 and all(a.keys() == b.keys() for a, b in zip(A, B))
    worst, nd = 0.0, 0
    for a, b in zip(A, B):
        ok &= all(a[k] == b[k] for k in a if k not in BINS_VAR_COLS)
        d = [abs(float(a[k]) - float(b[k])) / max(abs(float(a[k])), abs(float(b[k])), 1e-300) for k in BINS_VAR_COLS]
        worst = max([worst] + d)
        nd += any(a[k] != b[k] for k in BINS_VAR_COLS)
    return ok and worst <= BINS_VAR_REL, worst, nd


def leanlag_same(tag, Ra, Rb, steps, nan_cols=()):
    """Everything training sees and every logged number of two run_link records, bitwise (rows but nan_cols and
    timings)."""
    check(f"{tag}: decoded sums, momenta, weights bitwise (every step)", same_run(Ra["rec"], Rb["rec"]))
    ok = len(Ra["applied"]) == len(Rb["applied"]) == steps and all(
        a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a) for a, b in zip(Ra["applied"], Rb["applied"]))
    check(f"{tag}: Muon's input (main.grad after before_step) bitwise (every step)", ok)
    keys = ("view16", "A32", "eps32", "msg32", "view32", "head", "bulk", "late", "psum32")
    diff = []
    for t, (a, b) in enumerate(zip(Ra["info"], Rb["info"])):
        for name in a:
            for k in keys:
                x, y = a[name][k], b[name][k]
                if (x is None) != (y is None) or (x is not None and not torch.equal(x.to(DEV), y.to(DEV))):
                    diff.append((t, name, k))
    n_t = sum(1 for a in Ra["info"] if a)
    check(f"{tag}: view as sent, A, residual, message, view, head / bulk / late pieces, pure messages' sum bitwise "
          f"({n_t} coded steps)", not diff and len(Ra["info"]) == len(Rb["info"]) == steps and n_t == steps - 1, f"{diff[:5]}")
    psum_ok = all(v["psum32"] is not None for a in Ra["info"][1:] for v in a.values())
    check(f"{tag}: the pure messages' sum exists on every coded step", psum_ok)
    keep = [c for c in X.LOG_FIELDS if c not in nan_cols]
    check(f"{tag}: main CSV identical (every column but timings{' and ' + ', '.join(nan_cols) if nan_cols else ''}; "
          f"bits, acc2, eps2 included)", same_rows(Ra["rows"], Rb["rows"], keep), f"{len(Ra['rows'])} rows")
    ok, worst, nd = bins_same(Ra["bins"], Rb["bins"])
    check(f"{tag}: bins CSV identical but sig2 / nu2n (within {BINS_VAR_REL:g} relative, index_add_ order)", ok,
          f"{len(Ra['bins'])} rows, sig2 / nu2n differ in {nd}, max rel {worst:.1e}")


def test_leanlag_glue():
    steps = 9
    nanc = ("eO2", "O2", "dM2", "M2", "bS2", "b1_2")
    for spec, d in (("5:acc:lag:1", 1), ("5:acc:lag:2", 2), ("1:acc:lag:3", 3)):
        tg = spec.replace(":", "")
        kw = dict(link=spec, applied=True, extra=dict(bins_every=2))
        Rn = run_link(f"lnl-{tg}-ref", steps, **kw)
        check(f"{spec} non-lean: acc all zero after every exchange", Rn["acc0"])
        # the cause of the bins tolerance: the same non-lean configuration twice (no lean, no poison)
        R2 = run_link(f"lnl-{tg}-ref2", steps, **kw)
        check(f"{spec} non-lean twice: decoded sums, momenta, weights and main CSV bitwise (the reference for the bins "
              f"tolerance)", same_run(Rn["rec"], R2["rec"]) and same_rows(Rn["rows"], R2["rows"], X.LOG_FIELDS))
        ok, worst, nd = bins_same(Rn["bins"], R2["bins"])
        check(f"{spec} non-lean twice: bins CSV identical but sig2 / nu2n, which vary from run to run without lean "
              f"(CUDA index_add_ order; within {BINS_VAR_REL:g})", ok,
              f"{len(Rn['bins'])} rows, sig2 / nu2n differ in {nd}, max rel {worst:.1e}")
        Rp = run_link(f"lnl-{tg}-poison", steps, poison=True, **kw)
        leanlag_same(f"{spec} non-lean with acc and D_send NaN before every exchange and step = clean", Rn, Rp, steps)
        Rl = run_link(f"lnl-{tg}-lean", steps, link=spec, applied=True, extra=dict(bins_every=2, lean=True))
        link_common_checks(f"{spec} lean", Rl, steps)
        lag_checks(f"{spec} lean", Rl, d, steps)
        leanlag_same(f"{spec} lean = non-lean", Rn, Rl, steps, nanc)
        rows_l = Rl["rows"]
        check(f"{spec} lean: the six lean columns nan, send 1, acc2 0", len(rows_l) > 0 and all(
            r[c] == "nan" for r in rows_l for c in nanc) and all(float(r["send"]) == 1.0 and float(r["acc2"]) == 0.0
                                                                for r in rows_l))
        cdc = Rl["cdc"]
        ring = [b for e in cdc.entries for b in e.lag_bulk if b is not None]
        place = (all(e.acc is None and e.dsend is None and e.mstar is None for e in cdc.entries)
                 and len(ring) == d * len(cdc.entries) and all(b.device.type == "cpu" and b.is_pinned() for b in ring)
                 and all(e.resid.device.type == "cpu" and e.resid.is_pinned() and e.ghat.device.type == "cpu"
                         and e.ghat.is_pinned() and all(p.q is None and p.bias_s is None for p in e.parts) for e in cdc.entries)
                 and all(r.own is None and r.msg is None and r.exact is None and r.psum is None for r in cdc.recs.values()))
        check(f"{spec} lean: no acc / D_send / shadow; late-bulk ring ({d} slots per matrix), residual, previous gradient "
              f"in pinned host memory; symbols and shard copies (psum included) freed after the step", place,
              f"host transfers {cdc.t_host:.3f} s")
        rn = Rn["cdc"]
        check(f"{spec} non-lean: acc / D_send on the GPU, ring on the GPU (as before)",
              all(e.acc is not None and e.acc.is_cuda and e.dsend is not None and e.dsend.is_cuda for e in rn.entries)
              and all(b.is_cuda for e in rn.entries for b in e.lag_bulk if b is not None))
        print(f"[r{RANK}] {spec}: bits/value lean {Rl['bits']:.4f}, non-lean {Rn['bits']:.4f}", flush=True)
    X._codec = None


# ------------------------------------------------------------------------------------------------
# 26. Scheme SB: scaled sign per rank bin in B's shared basis (brief F2, 2026-12-27)
# ------------------------------------------------------------------------------------------------


def identity_basis(m, n):
    """Basis with U = I and Householder factors tau = 0 (V_full = I), d = 1: fwd and inv return X."""
    return X.Basis(torch.eye(m, device=DEV), torch.zeros(n, m, device=DEV), torch.zeros(m, device=DEV),
                   torch.ones(m, device=DEV))


def test_sb_pure():
    g = torch.Generator(device=DEV).manual_seed(41)
    m, n = 256, 1024
    A = torch.randn(m, n, device=DEV, generator=g) * torch.logspace(0, -1, n, device=DEV)
    gen = lambda: X.make_gen(DEV, "xdc", 1, "t", 0, RANK)  # noqa: E731
    # (a) one bin and the identity basis: SB = S bitwise
    eye = identity_basis(m, n)
    check("SB: the identity basis returns X bitwise (fwd and inv)", torch.equal(eye.fwd(A), A) and torch.equal(eye.inv(A), A))
    one = torch.zeros(m, n, dtype=torch.long, device=DEV)
    Ah0, q0, s0 = X.encode_s(A)
    ident = SimpleNamespace(fwd=lambda x: x.clone(), inv=lambda c: c.clone())  # the arithmetic alone, without ormqr
    Aha, qa, sa = X.encode_sb(A, ident, one, [m * n])
    check("SB with one bin and an identity map = S bitwise (message, symbols, scale)",
          torch.equal(Aha, Ah0) and torch.equal(qa, q0) and torch.equal(sa, s0))
    Ah1, q1, s1 = X.encode_sb(A, eye, one, [m * n])
    check("SB with one bin and the identity basis = S bitwise (message, symbols, scale)",
          torch.equal(Ah1, Ah0) and torch.equal(q1, q0) and torch.equal(s1, s0), f"scale {float(s1[0]):.8f} vs {float(s0[0]):.8f}")
    pS = X._Part(0, (m, n), "t", "S", DEV)
    p1 = X._Part(0, (m, n), "t", "SB", DEV)
    p1.basis, p1.rb, p1.nvals = eye, torch.zeros(m, dtype=torch.long, device=DEV), [m * n]
    hS = pS.encode(A, "S", 1.0, gen())
    h1 = p1.encode(A, "SB", 1.0, gen())
    check("SB part with one bin and the identity basis = S part bitwise (message, symbols, bits, |A_hat - A|^2, |A|^2)",
          torch.equal(hS, h1) and torch.equal(pS.q, p1.q) and pS.bits("S") == p1.bits("SB") and torch.equal(pS.err, p1.err),
          f"bits {p1.bits('SB'):.1f} vs {pS.bits('S'):.1f}")
    # (b) a real basis, 8 bins
    basis = X.Basis.build(spectral_matrix(m, n, 5))
    p = X._Part(0, (m, n), "t", "SB", DEV)
    p.basis.copy_(basis)
    Ah = p.encode(A, "SB", 1.0, gen())
    C = basis.fwd(A)
    bm = p.bmap()
    Cd = C.double().abs()
    cnt = [int((bm == b).sum()) for b in range(X.NB)]
    want = torch.tensor([float(Cd[bm == b].mean()) for b in range(X.NB)], dtype=torch.float64, device=DEV)
    srel = float(((p.steps.double() - want).abs() / want).max())
    check("SB: bins as B's (counts = nvals, none empty for 256 x 1024)", cnt == list(p.nvals) and min(cnt) > 0, str(cnt))
    check("SB: scale of each bin = mean |C_b| (float64 by boolean masks)", srel < 1e-6, f"max rel {srel:.1e}, scales "
          + " ".join(f"{v:.4f}" for v in p.steps.tolist()))
    check("SB: symbols = sign(C) in the shared basis", torch.equal(p.q, torch.sign(C).to(torch.int32)))
    msg = p.steps[bm] * torch.sign(C)
    check("SB: message in the basis = s_b sign(C)", rel(basis.fwd(Ah), msg) < 1e-5, f"rel {rel(basis.fwd(Ah), msg):.1e}")
    e_coef = float(X.s64(C - msg))
    check("SB: |A_hat - A|^2 = the coefficient error (orthonormal basis)", abs(float(p.err[0]) - e_coef) < 1e-4 * e_coef,
          f"{float(p.err[0]):.4f} vs {e_coef:.4f}")
    msg1 = torch.sign(C) * (Cd.sum() / C.numel()).float()
    e_one = float(X.s64(C - msg1))
    check("SB: error not above one-scale sign in the same basis (per-bin least squares)", e_coef <= e_one * (1 + 1e-6),
          f"|e|^2/|A|^2 {e_coef / float(X.s64(A)):.4f} vs {e_one / float(X.s64(A)):.4f}; S in the standard basis "
          f"{float(X.s64(Ah0 - A)) / float(X.s64(A)):.4f}")
    # (c) bits of a synthetic part with exactly 25 % negative coefficients in the basis
    Cs = torch.rand(m, n, device=DEV, generator=g) + 0.1
    Cs.view(-1)[: (m * n) // 4] *= -1
    p2 = X._Part(0, (m, n), "t", "SB", DEV)
    p2.basis.copy_(basis)
    p2.encode(basis.inv(Cs), "SB", 1.0, gen())
    neg = int((p2.q < 0).sum())
    want_b = m * n * h2(0.25) + 2 * X.TABLE + X.NB * X.SIDE
    b2 = p2.bits("SB")
    check("SB: synthetic part's signs survive the basis round trip (25 % negative, none 0)",
          neg == (m * n) // 4 and int((p2.q == 0).sum()) == 0, f"{neg} negative of {m * n}")
    check("SB: bits of the synthetic part = N h(0.25) + 2 TABLE + 8 SIDE = independent count + 8 SIDE",
          abs(b2 - want_b) < 1e-6 * want_b and abs(b2 - (indep_bits(p2.q) + X.NB * X.SIDE)) < 1e-6 * want_b,
          f"{b2:.1f} vs {want_b:.1f} ({b2 / (m * n):.5f} bits/value)")
    bg = p.bits("SB") / (m * n)
    check("SB: Gaussian part about 1 bit per value", 0.99 < bg < 1.01, f"{bg:.5f}")
    # (d) configure
    try:
        X.configure("SB", 1.0, ef=True)
        check("configure accepts SB with error feedback", X._codec is not None and X._codec.scheme == "SB")
    except ValueError as ex:
        check("configure accepts SB with error feedback", False, repr(ex))
    for kw, what in ((dict(ef=True, link="5:acc:per:2"), "SB with a link"),  # SB with a clock: accepted since G2.5 (section 32)
                     (dict(group="T"), "SB with a noise group"),
                     (dict(alpha=0.0), "SB with alpha 0")):
        try:
            X.configure(**dict(dict(scheme="SB", alpha=1.0), **kw))
            check(f"configure refuses {what}", False)
        except ValueError:
            check(f"configure refuses {what}", True)
    X._codec = None


def test_sb_glue():
    res = run_glue("SB", 1.0, 8, "SB1.0ef", ef=True)
    check("SB + EF: plausible rate and residual", 0.9 < res["bits"] < 2.0 and 0 < res["eps"] < 3 and res["eO"] == res["eO"],
          str(res))
    res = run_glue("SB", 1.0, 5, "SB1.0")
    check("SB without EF: plausible rate, no residual logged", 0.9 < res["bits"] < 2.0 and res["eps"] == 0, str(res))


# ------------------------------------------------------------------------------------------------
# 27. Scheme X: the exact-gradient frame for the delay runs (brief G1.1, 2026-12-28)
# ------------------------------------------------------------------------------------------------


def run_plain(steps):
    """The glue's training loop without the codec (configure never called): the same gradients in the bf16 buffer, the
    plain all-reduce, clip 0.8 at step 4, Muon. Returns run_glue's record format (decoded sum, momenta, weights)."""
    names, models, mains, muon, opt, group, grad_data = fake_model()
    rec = []
    for t in range(steps):
        for name, mp in zip(names, models):
            mp.main_grad.copy_((gradient(name, t, mp.shape) / 2).to(torch.bfloat16))
        dist.all_reduce(grad_data)
        clip = 0.8 if t == 4 else 1.0
        for mp, main in zip(models, mains):
            main.grad = mp.main_grad.float() * clip
        muon.step()
        rec.append((grad_data.clone(), [muon.state[p]["momentum_buffer"].clone() for p in mains],
                    [p.detach().clone() for p in mains]))
    return rec


def ident_quantize(x, step, gen):
    """The identity in place of the dithered quantizer (B's link path 'with its quantizer replaced by the identity')."""
    return x.clone(), torch.zeros_like(x)


def test_x_pure():
    # (a) configure
    good = [dict(), dict(ef=True), dict(ef=True, link="5:acc:per:1"), dict(ef=True, link="5:acc:lag:1"),
            dict(ef=True, link="5:acc:lag:2"), dict(ef=True, link="5:acc:headlag:1"), dict(ef=True, link="5:acc:headlag:2"),
            dict(ef=True, link="5:acc:alllag:1"), dict(ef=True, link="1:acc:headlag:2+lag:1"), dict(ef=True, bins_every=5),
            dict(ef=True, link="5:acc:lag:1", bins_every=5)]
    for kw in good:
        try:
            X.configure("X", 1.0, **kw)
            check(f"configure accepts X with {kw}", X._codec is not None and X._codec.scheme == "X")
        except ValueError as ex:
            check(f"configure accepts X with {kw}", False, repr(ex))
    bad = [dict(link="5:acc:lag:1"), dict(ef=True, link="5:drop:lag:1"), dict(ef=True, link="5:acc:per:2"),
           dict(ef=True, link="5:acc:rand:0.1"), dict(ef=True, link="5:acc:pkt:0.1"), dict(ef=True, link="5:acc:own:1"),
           dict(ef=True, link="5:acc:own:inf"), dict(ef=True, link="5:acc:ownhead:1"), dict(ef=True, link="5:acc:own2:1"),
           dict(ef=True, link="5:acc:ownhead2:1"), dict(ef=True, link="5:acc:per:2+lag:1"), dict(ef=True, link="5:acc:out:10:2+h"),
           dict(ef=True, link="5:acc:lag:1+pkt:0.1"), dict(ef=True, link="5:acc:ownhead:1+tail:25:2"),
           dict(ef=True, link="5:acc:lag:1", lean=True), dict(ef=True, link="5:acc:lag:1", gap="head"),
           dict(ef=True, link="5:acc:lag:1", catchup="2"), dict(ef=True, link="5:acc:lag:1", extrap=0.5),
           dict(ef=True, link="5:acc:lag:1", mextrap=0.5), dict(ef=True, link="5:acc:headlag:1", hextrap=0.5),
           dict(ef=True, link="5:acc:per:1", snap="0.5:1"), dict(ef=True, clock="2:1:burst"), dict(group="T"),
           dict(alpha=0.0), dict(ef=True, rc_every=2)]
    for kw in bad:
        try:
            X.configure(**dict(dict(scheme="X", alpha=1.0), **kw))
            check(f"configure refuses X with {kw}", False)
        except ValueError:
            check(f"configure refuses X with {kw}", True)
    for args, kw, want, what in ((("N", 0.0), dict(group="T", link="5:acc:per:1"), False, "N:T:0 with a link (as before)"),
                                 (("S", 1.0), dict(ef=True, link="5:acc:lag:1"), False, "S with a link (as before)"),
                                 (("B", 1.4), dict(ef=True, link="5:acc:headlag:1"), True, "B with headlag:1 (as before)"),
                                 (("S", 1.0), dict(ef=True, bins_every=5), True, "S with bins_every (brief G2.3)"),
                                 (("SB", 1.0), dict(ef=True, bins_every=5), True, "SB with bins_every (brief G2.3)"),
                                 (("S", 1.0), dict(ef=True, rc_every=5), False, "S with rc_every (as before)"),
                                 (("N", 0.05), dict(group="T", bins_every=5), False, "N with bins_every (as before)"),
                                 (("K", 0.05), dict(ef=True, bins_every=5), False, "K with bins_every (as before)")):
        try:
            X.configure(*args, **kw)
            check(f"configure {'accepts' if want else 'refuses'} {what}", want)
        except ValueError as ex:
            check(f"configure {'accepts' if want else 'refuses'} {what}", not want, repr(ex))
    X._codec = None
    lk = X.parse_link
    check("x_link_ok: per:1, lag:d, headlag:d, alllag:d, headlag:dh+lag:db (acc) only",
          all(X.x_link_ok(lk(s)) for s in ("5:acc:per:1", "5:acc:lag:3", "5:acc:headlag:2", "2:acc:alllag:1",
                                            "5:acc:headlag:1+lag:2"))
          and not any(X.x_link_ok(lk(s)) for s in ("5:drop:lag:1", "5:acc:per:3", "5:acc:own:1", "5:acc:own2:1",
                                                   "5:acc:ownhead:1", "5:acc:rand:0.2", "5:acc:rand:0.2+h"))
          and not X.x_link_ok(None))
    # (b) the pass-through against B's link path with the identity quantizer (same input, basis, head size)
    g = torch.Generator(device=DEV).manual_seed(43)
    m, n = 96, 256
    basis = X.Basis.build(spectral_matrix(m, n, 7))
    A = (torch.randn(m, n, device=DEV, generator=g) * torch.logspace(0, -1, n, device=DEV)).to(torch.bfloat16).float()
    bm = X.coef_bins(m, n, X.rank_bins(m, DEV))
    hb = X.CLOCK_HEAD_BINS[5]
    o = X.encode_link_x(A, basis, bm, hb, "send", torch.bfloat16, True)
    o0 = X.encode_link_x(A, basis, bm, hb, "send", torch.bfloat16, False)
    check("X link: message = the coded input bitwise (a bf16 value), eps = inp - message = 0, no head without split",
          torch.equal(o["msg"], A) and torch.equal(o0["msg"], A) and int(torch.count_nonzero(o["inp"] - o["msg"])) == 0
          and o0["head"] is None and o["und"] is None and int(torch.count_nonzero(o["st"])) == 0)
    want_h = X._as_sent(basis.inv(basis.fwd(A) * (bm <= hb).float()), torch.bfloat16)
    check("X link: head = inv(fwd(X) H) rounded to bf16 bitwise, bulk = message - head bitwise",
          torch.equal(o["head"], want_h) and torch.equal(o["bulkm"], A - want_h))
    q0 = X.quantize
    X.quantize = ident_quantize
    try:
        z = torch.zeros(X.NB, device=DEV)
        ob = X.encode_link(A, basis, bm, z, torch.ones(1, device=DEV), z, 1.4, X.make_gen(DEV, "t"), hb, "send", None, None,
                           torch.bfloat16, True)
    finally:
        X.quantize = q0
    nd = int((ob["msg"] != A).sum())
    check("X link = B's link path with the identity quantizer: head piece bitwise", torch.equal(ob["head"], o["head"]))
    check("X link = B's link path with the identity quantizer: message, up to B's basis round trip inv(fwd(X)) in bf16",
          rel(ob["msg"], o["msg"]) < 1e-3 and rel(ob["bulkm"], o["bulkm"]) < 1e-3,
          f"rel {rel(ob['msg'], o['msg']):.1e} ({nd} of {m * n} entries differ by bf16 ulps)")
    for kind in ("head", "lost", "pkt"):
        try:
            X.encode_link_x(A, basis, bm, hb, kind)
            check(f"encode_link_x refuses kind {kind}", False)
        except ValueError:
            check(f"encode_link_x refuses kind {kind}", True)
    # (c) the part: encode = A bitwise, no error, bits 0 (encode and link)
    p = X._Part(0, (m, n), "t", "X", DEV)
    p.basis.copy_(basis)
    Ah = p.encode(A, "X", 1.0, X.make_gen(DEV, "t"))
    ol = p.encode_link(A, A, 1.0, X.make_gen(DEV, "t"), hb, "send", None, None, torch.bfloat16, p.cap, True)
    p.lk_kind = "send"
    check("X part: encode returns A bitwise, |A_hat - A|^2 = 0, |A|^2 = s64(A); bits, bits_lowmem, bits_link 0",
          torch.equal(Ah, A) and torch.equal(ol["msg"], A) and float(p.err[0]) == 0.0 and torch.equal(p.err[1], X.s64(A))
          and p.bits("X") == 0.0 and p.bits_lowmem("X") == 0.0 and p.bits_link(hb) == 0.0 and p.basis is not None)


def x_head(e, Xfull, factors, hb):
    """The head piece of the module's link path from the spy's encode-basis factors, with the module's Basis (bitwise
    reproduction): per part inv(fwd(X_w) * [bin <= hb]) rounded to bf16, merged back (entry space)."""
    parts = []
    for p, Xp, (U, hh, tau, dd, T, ch) in zip(e.parts, X.split_parts(Xfull, e.qkv), factors):
        Xw = X.wide(Xp, T).contiguous()
        Bs = X.Basis(U, hh, tau, dd)
        rh = Bs.inv(Bs.fwd(Xw) * (p.bmap() <= hb).to(Xw.dtype))
        parts.append(X.wide(X._as_sent(torch.where(torch.isfinite(rh), rh, torch.zeros_like(rh)), torch.bfloat16), T))
    return X.merge_parts(parts, e.qkv, e.shape)


def x_link_checks(tag, R, mode, d, steps):
    """Scheme X under the link emulator (from the run's own records): message = the coded input = 2 x own (eps 0)
    bitwise; head = inv(fwd(X) H) in the step's encode basis (spy factors) rounded to bf16 bitwise and within bf16
    rounding of an independent float64 projection (head64); bulk = message - head; view (fp32) = head_n + bulk_(n-d)
    (lag), head_(n-d) + bulk_n (headlag), message_(n-d) (alllag), message (per:1), as sent = view / 2 in bf16, bitwise;
    applied views + pieces in flight = sum of the exact gradients; the encode basis = Basis.build(mu^2 M + (1 - mu^2) g_hat)
    of the previous step (as scheme N) bitwise; CSV bits 0, e_A 0, eps 0, send 1, mismatch flags 0."""
    cdc, sp = R["cdc"], R["spy"]
    hb = cdc.hb
    ok_msg = ok_head = ok_view = ok_basis = True
    h64 = tel = 0.0
    for e in cdc.entries:
        sv = torch.zeros(e.shape, dtype=torch.float64, device=DEV)
        sm = torch.zeros_like(sv)
        for t in range(1, steps):
            st = R["info"][t][e.name]
            ok_msg &= torch.equal(st["msg32"], st["A32"]) and int(torch.count_nonzero(st["eps32"])) == 0
            fac = sp["B"][t][e.name]
            if mode != "per":
                hh_ = x_head(e, st["A32"], fac, hb)
                ok_head &= torch.equal(st["head"], hh_) and torch.equal(st["bulk"], st["msg32"] - st["head"])
                h64 = max(h64, rel(st["head"], head64(e, st["A32"], fac)))
            prev = R["info"][t - d][e.name] if (d and t - d >= 1) else None
            if mode == "per":
                v = st["msg32"]
            elif mode == "lag":
                v = st["head"] + prev["bulk"] if prev is not None else st["head"]
            elif mode == "head":
                v = prev["head"] + st["bulk"] if prev is not None else st["bulk"]
            else:
                v = prev["msg32"].clone() if prev is not None else torch.zeros_like(st["msg32"])
            ok_view &= torch.equal(st["view32"], v) and torch.equal(st["view16"], (v / 2).to(st["view16"].dtype))
            sv += st["view32"].double()
            sm += st["A32"].double()
            if t >= 2:  # encode basis of step t from the momentum and g_hat after step t - 1 (Muon's mu)
                Mp_, gp_ = R["rec"][t - 1][1][list(SHAPES).index(e.name)], R["applied"][t - 1][e.name]
                for p, Mq, gq, f in zip(e.parts, X.split_parts(Mp_, e.qkv), X.split_parts(gp_, e.qkv), fac):
                    Bq = X.Basis.build((MU * MU) * X.wide(Mq, p.transpose) + (1 - MU * MU) * X.wide(gq, p.transpose))
                    ok_basis &= torch.equal(Bq.U, f[0]) and torch.equal(Bq.hh, f[1]) and torch.equal(Bq.tau, f[2])
        key = {"lag": "bulk", "head": "head", "all": "msg32"}.get(mode)
        fl = sum(R["info"][t][e.name][key].double() for t in range(max(1, steps - d), steps)) if key else 0.0
        tel = max(tel, rel(sv + fl, sm))
    check(f"{tag}: message = the coded input = 2 x own bitwise, eps 0 (every coded step)", ok_msg)
    if mode != "per":
        check(f"{tag}: head = inv(fwd(X) H) in the encode basis, bf16, bitwise; bulk = message - head", ok_head)
        check(f"{tag}: head within bf16 rounding of a float64 projection", h64 < 4e-3, f"max rel {h64:.1e}")
    want = {"per": "message", "lag": f"head_n + bulk_(n-{d})", "head": f"head_(n-{d}) + bulk_n", "all": f"message_(n-{d})"}[mode]
    check(f"{tag}: view = {want} (fp32), as sent = its bf16 / 2, bitwise", ok_view)
    check(f"{tag}: applied views + pieces in flight = sum of the exact gradients", tel < 1e-6, f"max rel {tel:.1e}")
    check(f"{tag}: encode basis = Basis.build(mu^2 M + (1 - mu^2) g_hat) of the previous step bitwise (as N)", ok_basis)
    rows = R["rows"]
    check(f"{tag}: CSV bits 0, eA2 0, eps2 0, send 1 (every row)",
          len(rows) > 0 and all(float(r["bits"]) == 0.0 and float(r["eA2"]) == 0.0 and float(r["eps2"]) == 0.0
                                and float(r["send"]) == 1.0 for r in rows), f"{len(rows)} rows")
    link_common_checks(tag, R, steps)


def test_x_glue():
    steps = 8
    P = run_plain(steps)
    for ef in (False, True):  # nothing late without a link: the plain exchange bitwise
        rec = []
        res = run_glue("X", 1.0, steps, f"X{'ef' if ef else ''}", ef=ef, record=rec)
        check(f"X{' + EF' if ef else ''}: decoded sums, momenta, weights = the run without the codec bitwise (every step)",
              same_run(rec[:-1], P), f"bits {res['bits']:.4f} e_A {res['eA']:.1e}")
        check(f"X{' + EF' if ef else ''}: decoded sum = exact sum every step, bits 0, e_A 0, e_G 0, eps 0",
              res["dec_exact"] == 1.0 and res["bits"] == 0.0 and res["eA"] == 0.0 and res["eG"] == 0.0
              and (res["eps"] == 0.0 or not ef))
    R = run_link("X-per1", steps, link="5:acc:per:1", scheme=("X", 1.0), spy=True, applied=True)
    check("X + EF + 5:acc:per:1 (link active, nothing late): decoded sums, momenta, weights = the run without the codec "
          "bitwise (every step)", same_run(R["rec"], P))
    x_link_checks("X per:1", R, "per", 0, steps)
    for link, mode, d in (("5:acc:lag:1", "lag", 1), ("5:acc:lag:2", "lag", 2), ("5:acc:headlag:1", "head", 1),
                          ("5:acc:headlag:2", "head", 2), ("5:acc:alllag:1", "all", 1)):
        R = run_link(f"X-{link.replace(':', '')}", steps, link=link, scheme=("X", 1.0), spy=True, applied=True)
        x_link_checks(f"X {link}", R, mode, d, steps)
        if link in ("5:acc:lag:1", "5:acc:headlag:1"):  # B's link path with the identity quantizer, same state at step 1
            q0 = X.quantize
            X.quantize = ident_quantize
            try:
                Rb = run_link(f"Bid-{link.replace(':', '')}", 3, link=link)
            finally:
                X.quantize = q0
            ok_h = all(torch.equal(Rb["info"][1][nm]["head"], R["info"][1][nm]["head"]) for nm in SHAPES)
            dv = max(rel(Rb["info"][1][nm]["view32"], R["info"][1][nm]["view32"]) for nm in SHAPES)
            dm = max(rel(Rb["info"][1][nm]["msg32"], R["info"][1][nm]["msg32"]) for nm in SHAPES)
            check(f"X {link} = B:1.4 + EF {link} with the identity quantizer at the first coded step (same basis): head "
                  f"pieces bitwise, message and view up to B's basis round trip in bf16", ok_h and dv < 1e-3 and dm < 1e-3,
                  f"rel view {dv:.1e}, message {dm:.1e}")


# ------------------------------------------------------------------------------------------------
# 28. Per-bin error of the Muon input in the shadow N's basis (brief G2.3, 2026-12-28)
# ------------------------------------------------------------------------------------------------


def nb_probe():
    """run_link probe: before before_step the shadow momentum and Muon's momentum per matrix; after it g_hat (Muon's
    input), the clip factor c and the exact sum G (units of S). Returns (probe, records {t: (pre, post)})."""
    rec = defaultdict(dict)

    def probe(t, cdc, where):
        if t < 1:
            return
        if where == "pre":
            rec[t]["pre"] = {e.name: (e.momentum().clone(), e.mstar.clone()) for e in cdc.entries}
        else:
            rec[t]["post"] = {e.name: (e.main_param.grad.clone(), e.c, e.slice(e.rec.exact).float().clone())
                              for e in cdc.entries}

    return probe, rec


def nb_expected(cdc, pre, post):
    """Per kind (4, NB) float64 sums of (U*^T Y V*)^2 by the rank bin min(i, j), (U*, V*) = full float64 SVD of N*
    (torch.linalg.svd, not the module's Basis), Y = N_hat - N*, N*, g_hat - c G, c G; N_hat = Muon's Nesterov input from
    its momentum and g_hat, N* the shadow's from its momentum and c G (all in float64)."""
    out = {}
    for e in cdc.entries:
        M0, Ms0 = pre[e.name]
        g, c, G = post[e.name]
        for p, Mp, gp, Msp, Gp in zip(e.parts, *(X.split_parts(x.double(), e.qkv) for x in (M0, g, Ms0, G))):
            Mp, gp, Msp, gsp = (X.wide(x, p.transpose) for x in (Mp, gp, Msp, c * Gp))
            Mn = Mp + (1 - MU) * (gp - Mp)
            Nh = gp + MU * (Mn - gp)
            Msn = Msp + (1 - MU) * (gsp - Msp)
            Ns = gsp + MU * (Msn - gsp)
            U, _, Vh = torch.linalg.svd(Ns, full_matrices=True)
            bm = X.coef_bins(p.m, p.n, p.rb)
            v = torch.stack([torch.stack([((U.T @ Y @ Vh.T) ** 2)[bm == b].sum() for b in range(X.NB)])
                             for Y in (Nh - Ns, Ns, gp - gsp, gsp)])
            out[p.kind] = out[p.kind] + v if p.kind in out else v
    return out


def test_nbins_glue():
    steps, K = 7, 2
    for scheme, link, tag in ((("S", 1.0), None, "S"), (("SB", 1.0), None, "SB"), (("B", 1.4), None, "B1.4"),
                              (("X", 1.0), "5:acc:lag:1", "X lag:1"), (("X", 1.0), None, "X")):
        probe, rec = nb_probe()
        R = run_link(f"nb-{tag.replace(' ', '').replace(':', '')}", steps, link=link, scheme=scheme,
                     extra=dict(bins_every=K), probe=probe)
        rows = R["nbrows"]
        want_steps = [100 + t for t in range(1, steps) if (t - 1) % K == 0]
        kinds = sorted({p.kind for e in R["cdc"].entries for p in e.parts})
        got_steps = sorted({int(r["step"]) for r in rows})
        check(f"{tag} bins every {K}: xdc_nb rows on coded steps 0, {K}, ... (one per kind and bin)",
              got_steps == want_steps and len(rows) == len(want_steps) * len(kinds) * X.NB, f"steps {got_steps}, {len(rows)} rows")
        err, ratio = 0.0, {}
        vals_ok = True
        for s in want_steps:
            t = s - 100
            exp = nb_expected(R["cdc"], rec[t]["pre"], rec[t]["post"])
            for r in rows:
                if int(r["step"]) != s:
                    continue
                k, b = r["kind"], int(r["bin"])
                vals_ok &= float(r["values"]) == float(sum(p.nvals[b] for e in R["cdc"].entries for p in e.parts if p.kind == k))
                for i, f in enumerate(("dN2", "N2", "dG2", "G2")):
                    tot = float(exp[k][1 if i < 2 else 3].sum())  # errors relative to the kind's |N*|^2 / |cG|^2
                    err = max(err, abs(float(r[f]) - float(exp[k][i][b])) / max(tot, 1e-30))
                if s == want_steps[-1]:
                    ratio.setdefault(b, [0.0, 0.0])
                    ratio[b][0] += float(r["dN2"])
                    ratio[b][1] += float(r["N2"])
        check(f"{tag}: xdc_nb = an independent float64 count (SVD of N*, boolean bins) per kind and bin", err < 1e-4 and vals_ok,
              f"max |diff| / kind total of |N*|^2 (|cG|^2) {err:.1e}")
        rb = [math.sqrt(a / q) if q > 0 else float("nan") for a, q in (ratio[b] for b in range(X.NB))]
        print(f"[r{RANK}] {tag}: |dN_b|/|N_b| at step {want_steps[-1]} by bin: " + " ".join(f"{v:.4f}" for v in rb), flush=True)
        if tag == "X":
            check("X without a link: per-bin |dN_b|/|N_b| ~ 0 (rounding only)", max(rb) < 1e-4, f"{max(rb):.1e}")
        if tag == "B1.4":
            check("B: its xdc_bins CSV is still written (scheme B's per-bin CSV)", len(R["bins"]) > 0, f"{len(R['bins'])} rows")
        elif tag in ("S", "SB"):
            check(f"{tag}: no xdc_bins CSV (scheme B only)", len(R["bins"]) == 0)


# ------------------------------------------------------------------------------------------------
# 29. Round-2 options off = the stage-2 module (brief G, 2026-12-28)
# ------------------------------------------------------------------------------------------------

# the stage-2 module (code snapshot p-7b3e662224cd of src-24fb4ec5fecd): reference for "without the options unchanged"
R2_MODULE = os.environ.get("XDC_R2_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-7b3e662224cd/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
R2_SHA256 = "b9fd518cfe997ff7b8be7502aadb8073f39a61447afbcd52d1382ba97816fd6f"


def load_r2_module():
    import hashlib

    if not os.path.exists(R2_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(R2_MODULE, "rb").read()).hexdigest()
    if sha != R2_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_r2", R2_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_r2off_glue():
    old, sha = load_r2_module()
    check("stage-2 module (p-7b3e662224cd) loaded, sha256 checked", old is not None, sha)
    if old is None:
        return
    cases = (("B", 1.4, dict(ef=True), "B1.4ef"), ("SB", 1.0, dict(ef=True), "SBef"), ("S", 1.0, dict(ef=True), "Sef"),
             ("B", 1.4, dict(ef=True, clock="2:5:hold"), "B1.4ef-ck2h5h"), ("N", 0.05, dict(group="T"), "NT0.05"))
    for spec, alpha, kw, tag in cases:
        ra, rb, rc = [], [], []
        run_glue(spec, alpha, 6, f"r2off-new-{tag}", record=ra, **kw)
        run_glue(spec, alpha, 6, f"r2off-old-{tag}", record=rb, mod=old, **kw)
        run_glue(spec, alpha, 6, f"r2off-k1-{tag}", record=rc, extra=dict(basis_every=1), **kw)
        rows_a, rows_b, rows_c = ra.pop(), rb.pop(), rc.pop()
        check(f"round-2 options off = the stage-2 module bitwise: {tag} (sums, momenta, weights every step; CSV rows "
              f"but timings)", same_run(ra, rb) and same_rows(rows_a, rows_b, X.LOG_FIELDS), f"{len(rows_a)} rows")
        check(f"basis_every=1 = without the option bitwise: {tag}", same_run(ra, rc) and same_rows(rows_a, rows_c, X.LOG_FIELDS))
    Ra = run_link("r2off-new-Xlag1", 6, link="5:acc:lag:1", scheme=("X", 1.0))
    Rb = run_link("r2off-old-Xlag1", 6, link="5:acc:lag:1", scheme=("X", 1.0), mod=old)
    check("round-2 options off = the stage-2 module bitwise: X + EF + 5:acc:lag:1 (sums, momenta, weights; CSV rows)",
          same_run(Ra["rec"], Rb["rec"]) and same_rows(Ra["rows"], Rb["rows"], X.LOG_FIELDS), f"{len(Ra['rows'])} rows")


# ------------------------------------------------------------------------------------------------
# 30. basis_every: the shared basis rebuilt every K-th state update (brief G4, 2026-12-28)
# ------------------------------------------------------------------------------------------------


def test_basis_every():
    for args, kw, want, what in ((("SB", 1.0), dict(ef=True, basis_every=10), True, "SB + EF, K 10"),
                                 (("B", 1.4), dict(ef=True, basis_every=50), True, "B + EF, K 50"),
                                 (("N", 0.05), dict(group="T", basis_every=10), True, "N:T, K 10"),
                                 (("B", 1.4), dict(ef=True, basis_every=10, lean=True), True, "B + EF lean, K 10"),
                                 (("B", 1.4), dict(ef=True, basis_every=10, clock="2:5:hold"), False, "with a clock"),
                                 (("B", 1.4), dict(ef=True, basis_every=10, link="5:acc:lag:1"), False, "with a link"),
                                 (("S", 1.0), dict(ef=True, basis_every=10), False, "scheme S"),
                                 (("X", 1.0), dict(ef=True, basis_every=10), False, "scheme X"),
                                 (("E", 0.7), dict(basis_every=10), False, "scheme E"),
                                 (("SB", 1.0), dict(ef=True, basis_every=0), False, "K 0"),
                                 (("SB", 1.0), dict(ef=True, basis_every=2.0), False, "K 2.0"),
                                 (("SB", 1.0), dict(ef=True, basis_every=True), False, "K True")):
        try:
            X.configure(*args, **kw)
            check(f"basis_every: configure {'accepts' if want else 'refuses'} {what}", want)
        except ValueError as ex:
            check(f"basis_every: configure {'accepts' if want else 'refuses'} {what}", not want, repr(ex))
    X._codec = None
    K, steps = 3, 8
    for scheme, tag in ((("SB", 1.0), "SB"), (("B", 1.4), "B1.4")):
        R = run_link(f"bk{K}-{tag}", steps, scheme=scheme, extra=dict(basis_every=K), spy=True, applied=True)
        sp, names = R["spy"], list(SHAPES)
        ok_keep = ok_build = True
        changed = False
        for t in range(1, steps):
            r = K * ((t - 1) // K)  # the state update whose basis step t encodes with (0 = the warm-up's)
            for e in R["cdc"].entries:
                f = sp["B"][t][e.name]
                if t - 1 != r:  # kept: the same factors as the step right after the refresh
                    f0 = sp["B"][r + 1][e.name]
                    ok_keep &= all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
                                   for a, b in zip(f, f0))
                Mr, gr = R["rec"][r][1][names.index(e.name)], R["applied"][r][e.name]
                for p, Mq, gq, fq in zip(e.parts, X.split_parts(Mr, e.qkv), X.split_parts(gr, e.qkv), f):
                    Bq = X.Basis.build((MU * MU) * X.wide(Mq, p.transpose) + (1 - MU * MU) * X.wide(gq, p.transpose))
                    ok_build &= torch.equal(Bq.U, fq[0]) and torch.equal(Bq.hh, fq[1]) and torch.equal(Bq.tau, fq[2])
                if t == K + 1:
                    changed |= not torch.equal(f[0][0], sp["B"][1][e.name][0][0])
        check(f"{tag} + EF, K {K}: the basis of every coded step = the one of the last refresh (the warm-up's for steps "
              f"1-{K}), bitwise", ok_keep)
        check(f"{tag} + EF, K {K}: each refresh = Basis.build(mu^2 M + (1 - mu^2) g_hat) of that step bitwise (the first "
              f"coded step's from the warm-up)", ok_build)
        check(f"{tag} + EF, K {K}: the basis changes at the refresh (step {K + 1})", changed)
        check(f"{tag} + EF, K {K}: bases, sums and momenta identical on both datacenters every step, mismatch flags 0",
              R["ok_basis"] and R["ok_sum"] and R["ok_mom"] and R["flags_ok"])


# ------------------------------------------------------------------------------------------------
# 31. lags: <G_t, G_(t-1)>, <G_t, G_(t-2)> of the exact sum (brief G0, 2026-12-28)
# ------------------------------------------------------------------------------------------------


def test_lags_glue():
    try:
        X.configure("B", 1.4, ef=True, lags=True, lean=True)
        check("lags: configure refuses lean", False)
    except ValueError:
        check("lags: configure refuses lean", True)
    X._codec = None
    steps = 6
    for scheme, link, tag in ((("B", 1.4), None, "B1.4"), (("SB", 1.0), None, "SB"), (("X", 1.0), "5:acc:lag:1", "X lag:1")):
        G = {}

        def probe(t, cdc, where):
            if where != "post":
                return
            G[t] = {e.name: (e.model_param.main_grad.float().clone() if t == 0 else e.slice(e.rec.exact).float().clone())
                    for e in cdc.entries}

        R = run_link(f"lags-{tag.replace(' ', '').replace(':', '')}", steps, link=link, scheme=scheme,
                     extra=dict(lags=True), probe=probe)
        rows = R["grows"]
        exp = {}
        for t in range(1, steps):
            for e in R["cdc"].entries:
                for p, a, b, c in zip(e.parts, *(X.split_parts(G[s][e.name].double(), e.qkv) if s >= 0 else [None] * len(e.parts)
                                                  for s in (t, t - 1, t - 2))):
                    v = exp.setdefault((100 + t, p.kind), [0, 0, 0.0, 0.0, 0.0])
                    v[0] += 1
                    v[1] += p.m * p.n
                    v[2] += float((a * a).sum())
                    v[3] += float((a * b).sum())
                    v[4] += float((a * c).sum()) if c is not None else float("nan")
        err, ok_n = 0.0, True
        for r in rows:
            v = exp[(int(r["step"]), r["kind"])]
            ok_n &= int(r["parts"]) == v[0] and float(r["values"]) == v[1]
            for f, i in (("G2", 2), ("gg1", 3), ("gg2", 4)):
                a, b = float(r[f]), v[i]
                if b != b:
                    ok_n &= a != a
                else:
                    err = max(err, abs(a - b) / v[2])
        nrow = len({(r["step"], r["kind"]) for r in rows})
        check(f"{tag}: xdc_g rows every coded step and kind (this rank's instance)", nrow == len(exp) and len(rows) == len(exp),
              f"{len(rows)} rows")
        check(f"{tag}: xdc_g G2, gg1, gg2 = a direct float64 count from the probe's exact sums (gg2 nan at the first coded "
              f"step; gg1 there with the warm-up's sum)", err < 1e-9 and ok_n, f"max |diff| / |G_t|^2 {err:.1e}")
        g2main = defaultdict(float)
        for r in R["rows"]:
            g2main[(r["step"], r["kind"])] += float(r["G2"])
        dm = max(abs(float(r["G2"]) - g2main[(r["step"], r["kind"])]) / float(r["G2"]) for r in rows)
        check(f"{tag}: xdc_g G2 = the main CSV's G2", dm < 1e-12, f"max rel {dm:.1e}")
        cos1 = [float(r["gg1"]) / math.sqrt(float(r["G2"]) * exp[(int(r["step"]) - 1, r["kind"])][2])
                for r in rows if int(r["step"]) >= 102]
        check(f"{tag}: lag-1 cosines within [-1, 1]", all(-1 - 1e-9 <= c <= 1 + 1e-9 for c in cos1),
              f"{min(cos1):+.3f} .. {max(cos1):+.3f}")


# ------------------------------------------------------------------------------------------------
# 32. SB with two clocks (brief G2.5, 2026-12-28)
# ------------------------------------------------------------------------------------------------


def test_sbclock_pure():
    g = torch.Generator(device=DEV).manual_seed(47)
    m, n = 96, 256
    basis = X.Basis.build(spectral_matrix(m, n, 9))
    A = torch.randn(m, n, device=DEV, generator=g) * torch.logspace(0, -1, n, device=DEV)
    acc = 0.3 * torch.randn(m, n, device=DEV, generator=g)
    bm, nv = X.coef_bins(m, n, X.rank_bins(m, DEV)), X.bin_counts(m, n)
    hb = X.CLOCK_HEAD_BINS[5]
    H = bm <= hb
    # (a) send step without accumulator, burst = encode_sb
    o = X.encode_two_clock_sb(A, basis, bm, nv, hb, True, None, "burst", torch.bfloat16)
    Ah, q, s = X.encode_sb(A, basis, bm, nv)
    check("SB clock: send step without acc, burst = encode_sb bitwise (message before rounding, symbols, scales)",
          torch.equal(o["pre"], torch.where(torch.isfinite(Ah), Ah, A)) and torch.equal(o["q"], q) and torch.equal(o["st"], s)
          and torch.equal(o["msg"], X._as_sent(o["pre"], torch.bfloat16)) and torch.equal(o["inp"], A))
    # (b) non-send step: head bins coded, bulk to the accumulator
    o = X.encode_two_clock_sb(A, basis, bm, nv, hb, False, None, "hold", torch.bfloat16)
    C = basis.fwd(A)
    Cd = C.double().abs()
    ne = [b for b in range(hb + 1) if nv[b] > 0]  # head bins with coefficients (m = 96: bin "to 1%" is empty, scale 0)
    hs = max(abs(float(o["st"][b]) - float(Cd[bm == b].mean())) / float(Cd[bm == b].mean()) for b in ne)
    zero_ok = all(float(o["st"][b]) == 0.0 for b in range(X.NB) if b > hb or nv[b] == 0)
    check("SB clock: non-send step, head scales = mean |C_b| (float64, boolean masks), bulk and empty bins' scales 0",
          hs < 1e-6 and zero_ok, f"max rel {hs:.1e} over head bins {ne}")
    bulk = basis.inv(C * (~H).float())
    check("SB clock: non-send step, bulk = inv(C ~H) bitwise, inp = X - bulk bitwise",
          torch.equal(o["bulk"], bulk) and torch.equal(o["inp"], A - bulk))
    mh = o["st"][bm] * torch.sign(C) * H.float()
    check("SB clock: non-send step, message in the basis = s_b sign(C) on the head, 0 elsewhere",
          rel(basis.fwd(o["pre"]), mh) < 1e-5, f"rel {rel(basis.fwd(o['pre']), mh):.1e}")
    # (c) send step with accumulator, hold
    o = X.encode_two_clock_sb(A, basis, bm, nv, hb, True, acc, "hold", torch.bfloat16)
    Y = A + acc
    CY = basis.fwd(Y)
    CYa = CY.double().abs()
    sh = max(abs(float(o["st"][b]) - float(CYa[bm == b].mean())) / float(CYa[bm == b].mean()) for b in range(X.NB) if nv[b] > 0)
    sh = sh if all(float(o["st"][b]) == 0.0 for b in range(X.NB) if nv[b] == 0) else float("inf")
    ChY = o["st"][bm] * torch.sign(CY)
    check("SB clock: send step with acc, hold: inp = X + acc, scales of all bins of fwd(Y), message = head + bulk "
          "(bf16 pieces), in the basis = s_b sign(C_Y)",
          torch.equal(o["inp"], Y) and sh < 1e-6 and torch.equal(o["msg"], o["head"] + o["bulkm"])
          and rel(basis.fwd(o["pre"]), ChY) < 1e-5 and rel(basis.fwd(o["head"]), ChY * H.float()) < 1e-2,
          f"scales max rel {sh:.1e}")
    # (d) bits as sent
    p = X._Part(0, (m, n), "t", "SB", DEV)
    p.basis.copy_(basis)
    p.encode_clock(A, A, 1.0, X.make_gen(DEV, "t"), hb, False, None, "hold", torch.bfloat16)
    bh = p.bits_clock(hb, False)
    wh = indep_bits(p.q[H]) + X.SIDE * (hb + 1)
    p.encode_clock(A, A, 1.0, X.make_gen(DEV, "t"), hb, True, acc, "hold", torch.bfloat16)
    ba = p.bits_clock(hb, True)
    wa = indep_bits(p.q) + X.SIDE * X.NB
    check("SB clock: bits of a head-only step = one entropy of the head signs + TABLE per used symbol + SIDE per head bin; "
          "of a send step = SB's count (all signs, 8 scales), = independent counts",
          abs(bh - wh) < 1e-6 * wh and abs(ba - wa) < 1e-6 * wa and bh < ba, f"head {bh:.1f} vs {wh:.1f}, send {ba:.1f} vs {wa:.1f}")
    # (e) configure
    for args, kw, want_ok, what in ((("SB", 1.0), dict(ef=True, clock="2:5:hold"), True, "SB + EF with 2:5:hold"),
                                    (("SB", 1.0), dict(clock="2:5:hold"), False, "SB with a clock without EF"),
                                    (("SB", 1.0), dict(ef=True, clock="2:5:hold", lean=True), False, "SB with a clock and lean"),
                                    (("S", 1.0), dict(ef=True, clock="2:5:hold"), False, "S with a clock"),
                                    (("B", 1.4), dict(ef=True, clock="2:5:hold"), True, "B + EF with 2:5:hold (as before)")):
        try:
            X.configure(*args, **kw)
            check(f"SB clock: configure {'accepts' if want_ok else 'refuses'} {what}", want_ok)
        except ValueError as ex:
            check(f"SB clock: configure {'accepts' if want_ok else 'refuses'} {what}", not want_ok, repr(ex))
    X._codec = None


def test_sbclock_glue():
    ref = []
    run_glue("SB", 1.0, 8, "sbck-ref", ef=True, record=ref)
    rows_ref = ref.pop()
    rc = []
    run_glue("SB", 1.0, 8, "sbck-151burst", ef=True, clock="1:5:burst", record=rc)
    rows_c = rc.pop()
    check("SB clock 1:5:burst: decoded sums, momenta, weights bitwise = SB + EF", same_run(rc, ref))
    check("SB clock 1:5:burst: every CSV column = SB + EF (but timings)", same_rows(rows_c, rows_ref, X.LOG_FIELDS))
    for clock in ("2:5:hold", "2:5:burst", "4:5:hold"):
        res = run_glue("SB", 1.0, 11, f"sbck-{clock.replace(':', '')}", ef=True, clock=clock)
        check(f"SB clock {clock}: plausible rate and errors", 0.05 < res["bits"] < 2 and 0.01 < res["eG"] < 3 and res["eO"] == res["eO"],
              str(res))


# ------------------------------------------------------------------------------------------------
# 33. Accuracy of the decoded gradient over a two-clock send period (2:5:hold; SB and B; 2026-12-29)
# ------------------------------------------------------------------------------------------------


def sb_coded(C, bm, nv, nb_keep):
    """s_b sign(C) for bins b < nb_keep (0 elsewhere); s_b = mean |C_b| (float64 sum / count, as encode_sb)."""
    Ca = C.double().abs()
    z = torch.zeros((), dtype=torch.float32, device=C.device)
    s = torch.stack([(torch.where(bm == b, Ca, 0.0).sum() / max(nb, 1)).float() if b < nb_keep else z for b, nb in enumerate(nv)])
    return torch.sign(C) * s[bm]


def clock_period_checks(tag, R, steps, ef):
    """Periods (non-send n, send s, next step s+1) of k = 2 hold, from the run's records (messages / views before the
    buffer, own gradients A, residuals after each exchange, the accumulator after n, the encode basis of every step):
    (a) applied once in total: view_s + view_(s+1) = msg_s + msg_(s+1); SB: the bulk applied on s and s+1 = bulkm / 2
    each, bulkm = inv(s_b sign(C_Y) ~H) with C_Y = fwd(Y), Y = X_s + acc_n, s_b = mean |C_Y,b| (all bins), reproduced
    here; (b) SB: head on every step = that step's own SB head (n: of X_n with the head bins' scales; s: of Y), in full;
    (c) e_clock = |msg_n + msg_s - Z| / |Z| (Z = A_n + A_s + eps_(n-1), the exact two-step input) against e_one = |code(Z)
    - Z| / |Z|, Z coded in one go in the send step's basis (SB; B with its state and dither of step s), and for SB against
    e_ideal = the error of the arithmetic of the period reproduced here; (d) with EF: eps_s = Z - (msg_n + msg_s)."""
    cdc, sp = R["cdc"], R["spy"]
    sb, hb = cdc.scheme == "SB", cdc.hb
    ok_view = ok_head = ok_bulk = ok_eps = True
    num = one = ideal = den = 0.0
    for e in cdc.entries:
        mrg = lambda L: X.merge_parts(L, e.qkv, e.shape)  # noqa: E731
        for ts in range(2, steps - 1, 2):
            tn = ts - 1
            In, Is, Ia = (R["info"][t][e.name] for t in (tn, ts, ts + 1))
            eps_prev = R["info"][tn - 1][e.name]["eps32"] if (ef and tn >= 2) else torch.zeros_like(In["A32"])
            Xn = In["A32"] + eps_prev
            Y = Is["A32"] + (In["eps32"] if ef else 0.0) + In["acc"].float()
            Z = In["A32"] + Is["A32"] + eps_prev
            ok_view &= rel(Is["view32"] + Ia["view32"], Is["msg32"] + Ia["msg32"]) < 1e-6
            if ef:
                ok_eps &= rel(Is["eps32"], Z - (In["msg32"] + Is["msg32"])) < 1e-5
            hn, hs, bs, on = [], [], [], []
            for p, Xq, Yq, Zq, fn, fs in zip(e.parts, X.split_parts(Xn, e.qkv), X.split_parts(Y, e.qkv), X.split_parts(Z, e.qkv),
                                             sp["B"][tn][e.name], sp["B"][ts][e.name]):
                T = p.transpose
                bm = p.bmap()
                Hf = (bm <= hb).float()
                Bn, Bs = X.Basis(*fn[:4]), X.Basis(*fs[:4])
                Zw = X.wide(Zq, T).contiguous()
                if sb:
                    hn.append(X.wide(X._as_sent(Bn.inv(sb_coded(Bn.fwd(X.wide(Xq, T).contiguous()), bm, p.nvals, hb + 1) * Hf),
                                                torch.bfloat16), T))
                    Ch = sb_coded(Bs.fwd(X.wide(Yq, T).contiguous()), bm, p.nvals, X.NB)
                    hs.append(X.wide(X._as_sent(Bs.inv(Ch * Hf), torch.bfloat16), T))
                    bs.append(X.wide(X._as_sent(Bs.inv(Ch * (1.0 - Hf)), torch.bfloat16), T))
                    on.append(X.wide(Bs.inv(sb_coded(Bs.fwd(Zw), bm, p.nvals, X.NB)), T))
                else:
                    st = Is["st"][p.idx]  # (U, hh, tau, d, gains, gbar, cap) before the send step's exchange
                    gen = X.make_gen(DEV, "xdc", 100 + ts, e.name, p.idx, RANK)
                    on.append(X.wide(X.encode_b(Zw, Bs, bm, st[4], st[5], st[6], 1.4, gen)[0], T))
            if sb:
                hn, hs, bs = mrg(hn), mrg(hs), mrg(bs)
                ok_head &= (rel(In["msg32"], hn) < 1e-6 and rel(Is["view32"] - bs / 2, hs) < 1e-6
                            and rel(Ia["view32"] - bs / 2, Ia["msg32"]) < 1e-6)
                ok_bulk &= rel(Is["msg32"], hs + bs) < 1e-6
                ideal += float(X.s64(hn + hs + bs - Z))
            num += float(X.s64(In["msg32"] + Is["msg32"] - Z))
            one += float(X.s64(mrg(on) - Z))
            den += float(X.s64(Z))
    ec, eo = math.sqrt(num / den), math.sqrt(one / den)
    check(f"{tag}: (a) applied once in total: view_s + view_(s+1) = msg_s + msg_(s+1) (every period, every matrix)", ok_view)
    if sb:
        check(f"{tag}: (a) bulk applied on s and s+1 = bulkm / 2 each, bulkm = inv(s_b sign(C_Y) ~H) of the accumulated "
              f"two-step Y with s_b = mean |C_Y,b|, reproduced here; msg_s = head + bulkm", ok_bulk)
        check(f"{tag}: (b) head on every step = that step's own SB head, in full (n: X_n with head scales; s: Y)", ok_head)
        ei = math.sqrt(ideal / den)
        check(f"{tag}: (c) e_clock = the error of the period's arithmetic reproduced here", abs(ec - ei) < 1e-3 * ei,
              f"e_clock {ec:.4f}, e_ideal {ei:.4f}")
    if ef:
        check(f"{tag}: (d) residual after the period = exact two-step input - applied messages", ok_eps)
    check(f"{tag}: (c) two-step error e_clock vs coding the exact two-step sum in one go e_one (ratio <= 1.5)", ec <= 1.5 * eo,
          f"e_clock {ec:.4f}, e_one {eo:.4f}, ratio {ec / eo:.3f}")
    print(f"[r{RANK}] {tag}: e_clock {ec:.4f} e_one {eo:.4f} ratio {ec / eo:.3f}", flush=True)


def test_clock_accuracy():
    steps = 8
    for scheme, tag in ((("SB", 1.0), "SB"), (("B", 1.4), "B1.4")):
        for ef in (True, False):
            R = run_link(f"cacc-{tag}-{'ef' if ef else 'noef'}", steps, clock="2:5:hold", scheme=scheme, spy=True,
                         state=scheme[0] == "B", zero_eps=not ef)
            clock_period_checks(f"{tag} 2:5:hold {'with EF' if ef else 'without EF (residual zeroed before each exchange)'}",
                                R, steps, ef)


MAIN_MODULE = os.environ.get("XDC_MAIN_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-build/xdc_codec.orig.py")
MAIN_SHA256 = "b0d4a42f39e7847f78fdf86aaf62bd8642bbe9290af62011495a60afc136ceca"  # the module of main fa10766 (before brief T)


def load_main_module():
    import hashlib

    if not os.path.exists(MAIN_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(MAIN_MODULE, "rb").read()).hexdigest()
    if sha != MAIN_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_main", MAIN_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_wire_glue():
    """Brief T (analysis/2026-12-31-wan-transport): the exchange as packed bytes over TCP between the two processes.
    Option off = the module before brief T, bitwise. Wire on (B1.4 + EF; and 5:acc:lag:1): decoded sums, momenta, weights
    bitwise equal to the emulator's run at every step, every CSV column but the timings equal (the basis comparison of a
    lag run's last diagnostic step is not made: its state update waits for a bulk that the next step would fetch), and,
    with wire=2, zero elements differing from the emulator's all-reduces (view sum, pure messages' sum, steps)."""
    steps = 9
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    keep_lag = [f for f in keep if f != "basis_mismatch"]
    old, info = load_main_module()
    check("module of main fa10766 loaded (wire off comparison)", old is not None, f"{MAIN_MODULE}: {info}")
    for name, link in (("B1.4 + EF", None), ("5:acc:lag:1", "5:acc:lag:1")):
        tg = "lag1" if link else "plain"
        ref = run_link(f"t-{tg}-off", steps, link=link)
        if old is not None:
            P = run_link(f"t-{tg}-main", steps, link=link, mod=old)
            check(f"wire off, {name}: decoded sums, momenta, weights bitwise = main's module", same_run(ref["rec"], P["rec"]))
            check(f"wire off, {name}: every CSV column but timings = main's module", same_rows(ref["rows"], P["rows"], keep),
                  f"{len(ref['rows'])} rows")
            ok = all(torch.equal(a[n]["view16"], b[n]["view16"]) and torch.equal(a[n]["eps32"], b[n]["eps32"])
                     for a, b in zip(ref["info"], P["info"]) for n in a)
            check(f"wire off, {name}: buffer values as sent and eps bitwise = main's module", ok)
        for w in (2, 1):
            R = run_link(f"t-{tg}-wire{w}", steps, link=link, extra={"wire": w})
            check(f"wire {w}, {name}: decoded sums, momenta, weights bitwise = the emulator every step", same_run(R["rec"], ref["rec"]),
                  f"{len(R['rec'])} steps")
            check(f"wire {w}, {name}: every CSV column but timings = the emulator" + (" (basis comparison apart)" if link else ""),
                  same_rows(R["rows"], ref["rows"], keep_lag if link else keep), f"{len(R['rows'])} rows")
            ok = all(torch.equal(a[n]["A32"], b[n]["A32"]) and torch.equal(a[n]["eps32"], b[n]["eps32"])
                     for a, b in zip(R["info"], ref["info"]) for n in a)
            check(f"wire {w}, {name}: own gradients and eps (= input - own message as sent) bitwise = the emulator", ok)
            check(f"wire {w}, {name}: momentum / basis comparison flags all 0, sums / momenta / bases the same on both",
                  R["flags_ok"] and R["ok_sum"] and R["ok_mom"] and R["ok_basis"] and R["ok_w"])
            wr = read_csv(f"t-{tg}-wire{w}", "xdc_wire")
            vals = sum(r * c for r, c in SHAPES.values())
            ok = len(wr) == steps - 1 and all(int(r["bad"]) == 0 and int(r["values"]) == vals and int(r["tx_head"]) > 0
                                              and int(r["rx_head"]) > 0 for r in wr)
            if link:
                ok = ok and all(int(r["tx_bulk"]) > 0 for r in wr) and sum(int(r["rx_bulk"]) for r in wr) > 0 \
                    and all(0 < int(r["head_values"]) < vals for r in wr)
            else:
                ok = ok and all(int(r["tx_bulk"]) == 0 and int(r["rx_bulk"]) == 0 for r in wr)
            nb = sum(int(r["tx_head"]) + int(r["tx_bulk"]) for r in wr)
            check(f"wire {w}, {name}: wire CSV: one row per coded step, bytes in both classes as expected, no non-finite decode", ok,
                  f"{len(wr)} rows, {8 * nb / max(vals * len(wr), 1):.2f} wire bits/value against {R['bits']:.2f} entropy-counted")
            if w == 2:
                check(f"wire 2, {name}: 0 elements differ from the emulator's all-reduces (view sum"
                      + (", pure messages' sum" if link else "") + ", steps) in every step",
                      len(wr) > 0 and all(int(r["mism"]) == 0 for r in wr), f"mism {[int(r['mism']) for r in wr]}")
            else:
                check(f"wire 1, {name}: no comparison all-reduce (mism -1)", all(int(r["mism"]) == -1 for r in wr))
    for bad in (dict(wire=1, clock="2:5:burst"), dict(wire=1, link="5:acc:lag:2"), dict(wire=1, link="5:acc:per:2"),
                dict(wire=1, lean=True), dict(wire=3), dict(wire_schedule="/x")):
        try:
            X.configure("B", 1.4, None, ef=True, **bad)
            ok = False
        except ValueError:
            ok = True
        check(f"configure refuses {bad}", ok)
    X._codec = None


R1_MODULE = os.environ.get("XDC_R1_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-build/xdc_codec.r1.py")
R1_SHA256 = "87ffe3143eac11abb32725e56d5670ca970950953217c84e042754fc32e9428d"  # the module of brief T's round one


def test_wire2_glue():
    """Brief T2: the wire options demand, group, once, esc, in a harness of three bucket groups. No option = round one's
    module, bitwise (same harness, wire 1). Every option alone and all together (B1.4 + EF; and 5:acc:lag:1): decoded
    sums, momenta, weights bitwise equal to the emulator's run at every step, every CSV column but the timings, and with
    wire=2 zero elements differing from the emulator's all-reduces; once: one blocking wait for the head per step."""
    import hashlib

    steps, ng = 9, 3
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    keep_lag = [f for f in keep if f != "basis_mismatch"]
    wkeep = ("step", "instance", "frames", "values", "head_values", "tx_head", "tx_bulk", "rx_head", "rx_bulk", "mism", "bad")
    r1, info = None, "missing"
    if os.path.exists(R1_MODULE):
        info = hashlib.sha256(open(R1_MODULE, "rb").read()).hexdigest()
        if info == R1_SHA256:
            spec_o = importlib.util.spec_from_file_location("xdc_codec_r1", R1_MODULE)
            r1 = importlib.util.module_from_spec(spec_o)
            spec_o.loader.exec_module(r1)
    check("module of brief T round one loaded (no-option comparison)", r1 is not None, f"{R1_MODULE}: {info[:16]}")
    vals = sum(r * c for r, c in SHAPES.values())
    for name, link in (("B1.4 + EF", None), ("5:acc:lag:1", "5:acc:lag:1")):
        tg = "lag1" if link else "plain"
        ref = run_link(f"t2-{tg}-off", steps, link=link, ngroups=ng)
        one = run_link(f"t2-{tg}-off1", steps, link=link)
        check(f"emulator, {name}: three bucket groups = one group (decoded sums, momenta, weights, CSV)",
              same_run(ref["rec"], one["rec"]) and same_rows(ref["rows"], one["rows"], keep))
        N = run_link(f"t2-{tg}-w1", steps, link=link, extra={"wire": 1}, ngroups=ng)
        if r1 is not None:
            P = run_link(f"t2-{tg}-r1", steps, link=link, extra={"wire": 1}, mod=r1, ngroups=ng)
            check(f"no option, {name}: decoded sums, momenta, weights bitwise = round one's module", same_run(N["rec"], P["rec"]))
            check(f"no option, {name}: every CSV column but timings = round one's module", same_rows(N["rows"], P["rows"], keep),
                  f"{len(N['rows'])} rows")
            wa, wb = read_csv(f"t2-{tg}-w1", "xdc_wire"), read_csv(f"t2-{tg}-r1", "xdc_wire")
            check(f"no option, {name}: wire CSV (fields, bytes per class, frames) = round one's module",
                  len(wa) == len(wb) == steps - 1 and list(wa[0]) == list(X.WIRE_FIELDS) and same_rows(wa, wb, wkeep)
                  and not os.path.exists(os.path.join(OUT, f"t2-{tg}-w1", f"xdc_wire_frames_r{RANK:03d}.csv")),
                  f"{len(wa)} rows, frames per step {wa[0]['frames'] if wa else '-'}")
        check(f"no option, {name}: decoded sums, momenta, weights bitwise = the emulator", same_run(N["rec"], ref["rec"]))
        plain_bytes = sum(int(r["tx_head"]) + int(r["tx_bulk"]) for r in read_csv(f"t2-{tg}-w1", "xdc_wire"))
        for opts in ("demand", "group", "once", "esc", "demand,group,once,esc"):
            if opts == "group" and not link:
                continue
            for w in ((2, 1) if "," in opts else (2,)):
                tag = f"t2-{tg}-{opts.replace(',', '')}-wire{w}"
                R = run_link(tag, steps, link=link, extra={"wire": w, "wire_opts": opts}, ngroups=ng)
                lab = f"wire {w} [{opts}], {name}"
                check(f"{lab}: decoded sums, momenta, weights bitwise = the emulator every step", same_run(R["rec"], ref["rec"]),
                      f"{len(R['rec'])} steps")
                check(f"{lab}: every CSV column but timings = the emulator" + (" (basis comparison apart)" if link else ""),
                      same_rows(R["rows"], ref["rows"], keep_lag if link else keep), f"{len(R['rows'])} rows")
                ok = all(torch.equal(a[n]["A32"], b[n]["A32"]) and torch.equal(a[n]["eps32"], b[n]["eps32"])
                         for a, b in zip(R["info"], ref["info"]) for n in a)
                check(f"{lab}: own gradients and eps bitwise = the emulator", ok)
                check(f"{lab}: momentum / basis comparison flags all 0, sums / momenta / bases the same on both",
                      R["flags_ok"] and R["ok_sum"] and R["ok_mom"] and R["ok_basis"] and R["ok_w"])
                wr = read_csv(tag, "xdc_wire")
                ok = len(wr) == steps - 1 and list(wr[0]) == list(X.WIRE_FIELDS2) and all(
                    int(r["bad"]) == 0 and int(r["values"]) == vals and int(r["frames"]) == ng and int(r["tx_head"]) > 0
                    and int(r["q_head"]) > 0 and int(r["mism"]) == (0 if w == 2 else -1) for r in wr)
                if link:
                    ok = ok and all(int(r["tx_bulk"]) > 0 and int(r["q_bulk"]) > 0 for r in wr)
                nb = sum(int(r["tx_head"]) + int(r["tx_bulk"]) for r in wr)
                check(f"{lab}: wire CSV: a row per coded step, {ng} frames, bytes, no non-finite decode, mism "
                      f"{'0 in every step' if w == 2 else '-1 (not compared)'}", ok,
                      f"{8 * nb / max(vals * len(wr), 1):.2f} wire bits/value (one width per bin "
                      f"{8 * plain_bytes / max(vals * len(wr), 1):.2f}, entropy-counted {R['bits']:.2f}); mism {[r['mism'] for r in wr]}")
                waits = [int(r["waits"]) for r in wr]
                check(f"{lab}: blocking waits for the head per step = {1 if 'once' in opts else ng}",
                      all(x == (1 if "once" in opts else ng) for x in waits), f"{waits}")
                if "esc" in opts:
                    check(f"{lab}: escape packing is not longer than one width per bin", nb <= plain_bytes + 9 * 8 * len(wr) * 6 * 8,
                          f"{nb} against {plain_bytes} bytes")
                fr = read_csv(tag, "xdc_wire_frames")
                ncls = 2 if link else 1
                tx = [r for r in fr if r["dir"] == "tx"]
                rx = [r for r in fr if r["dir"] == "rx"]
                ok = len(tx) == ncls * ng * (steps - 1) and len(rx) == ng * (steps - 1) + (ng * (steps - 2) if link else 0) \
                    and all(float(r["t_b"]) >= float(r["t_a"]) - 1e-3 for r in tx if r["t_b"] != "nan") \
                    and sum(int(r["bytes"]) for r in tx) + 20 * len(tx) == sum(int(r["q_head"]) + int(r["q_bulk"]) for r in wr)
                check(f"{lab}: frame log: every frame sent and taken, bytes = the queued bytes of the wire CSV", ok,
                      f"{len(tx)} tx, {len(rx)} rx rows")
    for bad in (dict(wire_opts="once"), dict(wire=1, wire_opts="fast"), dict(wire=1, wire_opts="once,once")):
        try:
            X.configure("B", 1.4, None, ef=True, **bad)
            ok = False
        except ValueError:
            ok = True
        check(f"configure refuses {bad}", ok)
    X._codec = None


def main():
    global INTRA
    groups = [dist.new_group([r]) for r in range(WORLD)]
    INTRA = groups[RANK]
    assert WORLD == 2, "run with NPROC=2 (two datacenters)"
    t0 = time.time()
    for name, fn in (("blocks", test_blocks), ("muon", test_muon), ("glue", test_glue), ("clock", test_clock),
                     ("twoclock", test_twoclock_replay), ("bb-off", test_brief_b_off), ("noise-pure", test_noise_pure),
                     ("noise-glue", test_noise_glue), ("clock-heads", test_clock_heads),
                     ("baselines-pure", test_baselines_pure), ("baselines-glue", test_baselines_glue),
                     ("sb-pure", test_sb_pure), ("sb-glue", test_sb_glue),
                     ("x-pure", test_x_pure), ("x-glue", test_x_glue), ("nbins-glue", test_nbins_glue),
                     ("r2off-glue", test_r2off_glue), ("basis-every", test_basis_every), ("lags-glue", test_lags_glue),
                     ("sbclock-pure", test_sbclock_pure), ("sbclock-glue", test_sbclock_glue), ("clock-acc", test_clock_accuracy),
                     ("accounting-pure", test_accounting_pure), ("accounting-glue", test_accounting_glue),
                     ("link-pure", test_link_pure), ("link-glue", test_link_glue),
                     ("lag-pure", test_lag_pure), ("lag-glue", test_lag_glue), ("hold-glue", test_hold_glue),
                     ("hold-wiring", test_hold_wiring), ("gap-pure", test_gap_pure), ("gap-glue", test_gap_glue),
                     ("perlag-pure", test_perlag_pure), ("perlag-glue", test_perlag_glue),
                     ("catchup-pure", test_catchup_pure), ("catchup-glue", test_catchup_glue),
                     ("delay-pure", test_delay_pure), ("delay-glue", test_delay_glue),
                     ("own-pure", test_own_pure), ("own-glue", test_own_glue),
                     ("own2-pure", test_own2_pure), ("own2-glue", test_own2_glue),
                     ("ownhead-pure", test_ownhead_pure), ("ownhead-glue", test_ownhead_glue),
                     ("tail-pure", test_tail_pure), ("tail-glue", test_tail_glue),
                     ("extrap-pure", test_extrap_pure), ("extrap-glue", test_extrap_glue),
                     ("headdelay-pure", test_headdelay_pure), ("headdelay-glue", test_headdelay_glue),
                     ("mextrap-pure", test_mextrap_pure), ("mextrap-glue", test_mextrap_glue),
                     ("snap-pure", test_snap_pure), ("snap-glue", test_snap_glue),
                     ("leanlag-pure", test_leanlag_pure), ("leanlag-glue", test_leanlag_glue),
                     ("wire-glue", test_wire_glue), ("wire2-glue", test_wire2_glue),
                     ("bench", test_bench), ("timing", test_timing)):
        if PART and (name in PART2) != (PART.split("/")[0] == "2"):  # brief L13: the other part's section
            continue
        if os.environ.get("XDC_TEST_ONLY") and name not in os.environ["XDC_TEST_ONLY"].split(","):  # brief T: named sections
            continue
        t1 = time.time()
        try:
            fn()
        except Exception as e:  # a crash is a failure, keep going with the other tests
            import traceback

            traceback.print_exc()
            check(f"{name} ran without exception", False, repr(e))
        print(f"[r{RANK}] section {name}: {time.time() - t1:.1f} s", flush=True)
    bad = torch.tensor([len(FAILS)], device=DEV)
    dist.all_reduce(bad)
    dist.barrier()
    if RANK == 0:
        print(("ALL PASSED" if int(bad) == 0 else f"FAILED: {int(bad)} checks") + f" ({time.time() - t0:.0f} s)"
              + (f" [sections of part {PART}]" if PART else ""), flush=True)
    if FAILS:
        print(f"[r{RANK}] FAILED: {FAILS}", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if int(bad) else 0)


if __name__ == "__main__":
    main()
