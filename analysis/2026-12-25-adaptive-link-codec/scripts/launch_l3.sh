#!/bin/bash
# Step 5 of analysis/2026-12-25-adaptive-link-codec (lead): partial delivery under a one-step-late bulk, and the two
# codecs with the late bulk. Same frame as launch_l1.sh / launch_l2.sh (0.8B, 2 nodes, two datacenters, from the control
# 5566130's step-500 checkpoint, B:1.4 + EF, XDC_CODEC_BINS_EVERY=5, requeue off, no resubmission). From the repo root:
#   [SUBMIT=0] SRC_SNAPSHOT=src-c3b548fd999c analysis/2026-12-25-adaptive-link-codec/scripts/launch_l3.sh <id>[-screen]
#   G1 5:acc:lag:1            (full-length version of launch_l2.sh's G1)
#   G4 5:acc:lag:1+pkt:0.3    one step late, 70% of the bulk packets delivered, the rest resent later
#   G5 5:acc:lag:1+pkt:0.5    one step late, 50% delivered
#   G6 5:acc:pkt:0.5          50% delivered, on time
#   C2 no link faults, XDC_ADAM=S + EF            (Muon B:1.4 + EF with the 1-bit Adam part)
#   C3 5:acc:lag:1, XDC_ADAM=Q:4:g128             (late bulk with the 4-bit Adam part: the conservative whole system)
#   C4 5:acc:lag:1, XDC_ADAM=S + EF               (late bulk with the 1-bit Adam part: the low-rate whole system)
#   Brief L3 (BRIEF_L3_head_step.md; ids added by the worker, the ones above unchanged): XDC_CODEC_LINK_GAP=head restricts
#   Muon's update of the coded matrices to the head directions in steps without bulk (snapshot with brief L3 or later)
#   J1 5:acc:out:100:20 + gap head   (against O4)       J2 5:acc:rand:0.5 + gap head   (against A1)
#   J3 5:acc:per:2 + gap head        (against R0)       J4 5:acc:per:4 + gap head      (against J5)
#   J5 5:acc:per:4                   (today's code: the control of J4 at 100 steps)
#   Brief L4 (BRIEF_L4_slow_link_mode.md; snapshot with brief L4 or later): per:k+lag:d = per:k's sender, the bulk of a send
#   step applied d coded steps later, head-only steps in between
#   M1 5:acc:per:2+lag:1 + gap head  (H11)              M2 5:acc:per:2+lag:2 + gap head  (H12)
#   M3 5:acc:per:4+lag:1 + gap head  (quarter rate)     M4 5:acc:per:2+lag:1, no gap head (the head-only step under lag)
#   M5 5:acc:lag:2 + gap head        (control for H12: restricted only at n <= 2, as G2 otherwise)
#   Brief L5 (BRIEF_L5_catch_up.md; snapshot with brief L5 or later): XDC_CODEC_LINK_CATCHUP=c scales the part of the Muon
#   update outside the head by c on steps with an applied bulk (H + c (O - H)); auto[:max] = steps since the last bulk step
#   N1 5:acc:per:2+lag:1 + gap head, catch-up 2     N2 the same, catch-up 1.5
#   N3 5:acc:per:4+lag:1 + gap head, catch-up 4     N4 the same, catch-up 2
#   N5 5:acc:rand:0.5 + gap head, catch-up auto:4
#   Brief L6 (BRIEF_L6_delay_theory_tests.md; snapshot with brief L6 or later): delay tests and a damped bulk step
#   Q1 5:acc:alllag:1 (whole message one step late)    Q2 5:acc:alllag:2 (two steps late)
#   Q3 5:acc:headlag:1 (head one step late, bulk on time)
#   Q4 5:acc:per:1 + catch-up 0.5 (no impairment, bulk step x 0.5)   Q5 5:acc:lag:2 + catch-up 0.5
#   Brief L7 (BRIEF_L7_own_gradient.md; snapshot with brief L7 or later): own gradient now, the other's message late (one
#   weight set, instance 0's view): R1 5:acc:own:1   R2 5:acc:own:2   R3 5:acc:own:4   R4 5:acc:own:8   R5 5:acc:own:inf
#   Brief L8 (BRIEF_L8_two_weight_sets.md; snapshot with brief L8 or later): own2:<d> = own:<d> with two weight sets (each
#   datacenter its own Muon weights and momenta), XDC_CODEC_LINK_AVG=R averages the weights every R coded steps; own2 refuses
#   saving, so only -screen and -fast8 run (the full mode stops in launch.sh)
#   S1 5:acc:own2:1   S2 5:acc:own2:2   S3 5:acc:own2:2, avg 25   S4 5:acc:own2:4, avg 25   S5 5:acc:own2:8, avg 25
#   Brief L9 (BRIEF_L9_own_head.md; snapshot with brief L9 or later): own head now, the decoded mean d steps late for the rest
#   and in its place (ownhead: one weight set, A's view; ownhead2: two weight sets as own2, saving refused, -screen / -fast8)
#   V1 5:acc:ownhead:1   V2 5:acc:ownhead2:1   V3 25:acc:ownhead2:1   V4 5:acc:ownhead2:2   V5 25:acc:ownhead2:2
#   Brief L10 (BRIEF_L10_rank_deadlines.md; snapshot with brief L10 or later): a later tail on top of the own head, h 5, d1 1:
#   +tail:t:d2 = the decoded mean's ranks below t% d2 steps late, the band 5-t% one step late
#   W1 ownhead tail 25% 2 late   W2 ownhead 25% 4   W3 ownhead 10% 2   W4 ownhead 50% 4   W5 ownhead 50% 8
#   X1 ownhead 25% 8   X2 ownhead 10% 4   X3 ownhead2 25% 2   X4 ownhead2 25% 4   X5 ownhead2 50% 8
#   Brief L11 (BRIEF_L11_adam_timing.md; snapshot with brief L11 or later): timing of the Adam part (XDC_ADAM_LINK); Adam
#   scheme X (the exact exchange) unless noted, Muon plain B:1.4 + EF unless noted
#   Y1 Adam lag:1   Y2 lag:2   Y3 own:1   Y4 own:4   Y5 own:inf   Z1 lag:4   Z2 Adam S + EF own:2   Z3 Adam S + EF lag:1
#   Z4 Adam own:1 + Muon 5:acc:ownhead:1   Z5 Adam lag:1 + Muon 5:acc:ownhead:1
#   Brief L12 (BRIEF_L12_extrapolated_late_part.md; snapshot with brief L12 or later): XDC_CODEC_LINK_EXTRAP=kappa applies the
#   late bulk (lag:d) / the late tail (+tail) as x_(n-d) + kappa (x_(n-d) - x_(n-d-1))
#   E1 lag:1 k 1   E2 lag:2 k 1   E3 lag:2 k 2   E4 lag:2 k 0.5   E5 lag:3 k 2
#   F1 ownhead:1+tail:25:2 k 1   F2 ownhead:1+tail:25:4 k 3   F3 ownhead:1+tail:50:4 k 3   F4 lag:4 k 3   F5 lag:3 k 3
#   Brief L13 (BRIEF_L13_head_and_bulk_delays.md; snapshot with brief L13 or later): headlag:<dh>+lag:<db> = the decoded mean's
#   head dh and bulk db steps late (one weight set); XDC_CODEC_LINK_HEXTRAP=kh = the late head as H_(n-dh) + kh (H_(n-dh) - H_(n-dh-2))
#   L1 head 2 bulk 1   L2 L1 + Adam S + EF lag:1   L3 head 4 bulk 1   L4 head 3 bulk 1   L5 head 2 bulk 2, bulk k 1
#   P1 L1 + head kh 1   P2 L1 with a 25% head   P3 L1 with a 2% head   P4 head 4 bulk 2, bulk k 1   P5 L1 + bulk k 1
#   Brief L14 (BRIEF_L14_momentum_slope.md; snapshot with brief L14 or later): XDC_CODEC_LINK_MEXTRAP=km applies the late piece as
#   P + km (S_n - S_(n-1)), S the EMA (Muon's mu) of the raw late pieces; XDC_CODEC_LINK_EXTRAP=k:2 = the raw difference over 2 steps
#   T1 lag:2 km 1   T2 lag:2 km 2   T3 lag:3 km 2   T4 lag:4 km 3   T5 lag:1 km 1   R6 lag:8 km 7   R7 lag:2 k 0.5:2
#   R8 headlag:2+lag:2 km 1   R9 headlag:2+lag:4 km 3   R10 ownhead:1+tail:25:4 km 3
#   Look-ahead in the bulk (2026-12-27, THEORY_link.md 14 point 3; snapshot with muon-spectral of 2026-12-27 or later):
#   MUON_SPECTRAL=nesthead:0.05:<k> = plain Nesterov in the top 5% of buf's directions, the k-step look-ahead
#   mu^k buf + (1 - mu^k) g in the bulk (k = 0: H4's heavy ball, k = 1: plain Muon)
#   D1 k 2, no lag (control)   D2 k 2 lag:1 (Nesterov timing)   D3 k 2 lag:2 (heavy-ball timing)
#   D4 k 3 lag:2 (Nesterov timing)   D5 k 3 lag:3 (heavy-ball timing)
#   Bulk one step late emulated in the optimizer (2026-12-27, MUON_SPECTRAL=nesthead:<frac>:<k>:1; snapshot with nesthead late),
#   perfect link (no XDC_CODEC_LINK): validation of the emulation used on 35B-A3B against the link emulator's runs
#   O1 nesthead:0.05:1:1 (emulates G1: plain Nesterov, bulk 1 late)   O2 nesthead:0.05:2:1 (emulates D2: k 2, bulk 1 late)
#   Basis of the emulation's head (2026-12-27, MUON_SPECTRAL=nesthead:<frac>:<k>:1:<basis>; snapshot with the late basis),
#   perfect link: B1 nesthead:0:1:1 (the whole input one late, no basis; vs Q1 alllag:1)
#   B2 nesthead:0.05:1:1:prev (head from mu^2 M_(n-1) + (1 - mu^2) G_(n-1), the link's rule; vs G1)   B3 ...:2:1:prev (vs D2)
#   B4 nesthead:0.05:1:1:nest (head from this step's N_std)   B5 nesthead:0.05:2:1:nest
#   <id>          501 -> 1000 on normal, 2 nodes x 2:30, checkpoint at 1000
#   <id>-screen   501-600 on debug, 2 x 0:26, no save (for scripts/pack_screens.sh)
#   <id>-fast8    501 -> as far as it gets (at most 1000) on debug, 8 nodes x 0:28, no save (lead, 2026-12-25 night: the
#                 same global batch on 32 ranks; whether its loss pairs with the 2-node runs is checked with REF-fast8)
#   REF           B:1.4 + EF without a link (the reference 5598743's configuration)
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=$1; mode=full
case $n in *-screen) mode=screen; n=${n%-screen} ;; *-fast8) mode=fast8; n=${n%-fast8} ;; esac
NODES=2
case $n in
    REF) ;;
    G1) export XDC_CODEC_LINK=5:acc:lag:1 ;;
    G4) export XDC_CODEC_LINK=5:acc:lag:1+pkt:0.3 ;;
    G5) export XDC_CODEC_LINK=5:acc:lag:1+pkt:0.5 ;;
    G6) export XDC_CODEC_LINK=5:acc:pkt:0.5 ;;
    C2) export XDC_ADAM=S XDC_ADAM_EF=1 ;;
    C3) export XDC_CODEC_LINK=5:acc:lag:1 XDC_ADAM=Q:4:g128 ;;
    C4) export XDC_CODEC_LINK=5:acc:lag:1 XDC_ADAM=S XDC_ADAM_EF=1 ;;
    J1) export XDC_CODEC_LINK=5:acc:out:100:20 XDC_CODEC_LINK_GAP=head ;;
    J2) export XDC_CODEC_LINK=5:acc:rand:0.5 XDC_CODEC_LINK_GAP=head ;;
    J3) export XDC_CODEC_LINK=5:acc:per:2 XDC_CODEC_LINK_GAP=head ;;
    J4) export XDC_CODEC_LINK=5:acc:per:4 XDC_CODEC_LINK_GAP=head ;;
    J5) export XDC_CODEC_LINK=5:acc:per:4 ;;
    M1) export XDC_CODEC_LINK=5:acc:per:2+lag:1 XDC_CODEC_LINK_GAP=head ;;
    M2) export XDC_CODEC_LINK=5:acc:per:2+lag:2 XDC_CODEC_LINK_GAP=head ;;
    M3) export XDC_CODEC_LINK=5:acc:per:4+lag:1 XDC_CODEC_LINK_GAP=head ;;
    M4) export XDC_CODEC_LINK=5:acc:per:2+lag:1 ;;
    M5) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_GAP=head ;;
    N1) export XDC_CODEC_LINK=5:acc:per:2+lag:1 XDC_CODEC_LINK_GAP=head XDC_CODEC_LINK_CATCHUP=2 ;;
    N2) export XDC_CODEC_LINK=5:acc:per:2+lag:1 XDC_CODEC_LINK_GAP=head XDC_CODEC_LINK_CATCHUP=1.5 ;;
    N3) export XDC_CODEC_LINK=5:acc:per:4+lag:1 XDC_CODEC_LINK_GAP=head XDC_CODEC_LINK_CATCHUP=4 ;;
    N4) export XDC_CODEC_LINK=5:acc:per:4+lag:1 XDC_CODEC_LINK_GAP=head XDC_CODEC_LINK_CATCHUP=2 ;;
    N5) export XDC_CODEC_LINK=5:acc:rand:0.5 XDC_CODEC_LINK_GAP=head XDC_CODEC_LINK_CATCHUP=auto:4 ;;
    Q1) export XDC_CODEC_LINK=5:acc:alllag:1 ;;
    Q2) export XDC_CODEC_LINK=5:acc:alllag:2 ;;
    Q3) export XDC_CODEC_LINK=5:acc:headlag:1 ;;
    Q4) export XDC_CODEC_LINK=5:acc:per:1 XDC_CODEC_LINK_CATCHUP=0.5 ;;
    Q5) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_CATCHUP=0.5 ;;
    R1) export XDC_CODEC_LINK=5:acc:own:1 ;;
    R2) export XDC_CODEC_LINK=5:acc:own:2 ;;
    R3) export XDC_CODEC_LINK=5:acc:own:4 ;;
    R4) export XDC_CODEC_LINK=5:acc:own:8 ;;
    R5) export XDC_CODEC_LINK=5:acc:own:inf ;;
    U1) export XDC_CODEC_LINK=5:acc:per:1 XDC_CODEC_LINK_CATCHUP=0.25 ;;   # lead, 2026-12-26: loop-margin tests (THEORY_link.md 9)
    U2) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_CATCHUP=0.25 ;;
    U3) export XDC_CODEC_LINK=5:acc:lag:3 XDC_CODEC_LINK_CATCHUP=0.25 ;;
    U4) export XDC_CODEC_LINK=5:acc:per:1 XDC_CODEC_LINK_CATCHUP=2 ;;
    U5) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_LINK_CATCHUP=2 ;;
    S1) export XDC_CODEC_LINK=5:acc:own2:1 ;;
    S2) export XDC_CODEC_LINK=5:acc:own2:2 ;;
    S3) export XDC_CODEC_LINK=5:acc:own2:2 XDC_CODEC_LINK_AVG=25 ;;
    S4) export XDC_CODEC_LINK=5:acc:own2:4 XDC_CODEC_LINK_AVG=25 ;;
    S5) export XDC_CODEC_LINK=5:acc:own2:8 XDC_CODEC_LINK_AVG=25 ;;
    H1) export XDC_CODEC_LINK=5:acc:ownhead:1 XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=lag:1 ;;   # lead, 2026-12-26: whole system, nothing before the step, one weight set
    H2) export XDC_CODEC_LINK=5:acc:ownhead2:1 XDC_CODEC_LINK_AVG=50 XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=lag:1 ;;   # the same, two weight sets, averaging every 50 as a probe
    H3) export XDC_CODEC_LINK=5:acc:lag:1 XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=lag:1 ;;       # whole-system baseline: head before the step, bulk and Adam part one late
    H4) export MUON_SPECTRAL=nesthead:0.05 ;;                                                   # test of THEORY_link.md 14: heavy ball for the bulk, codec on time
    H5) export MUON_SPECTRAL=nesthead:0.05 XDC_CODEC_LINK=5:acc:lag:1 ;;                        # ... and the bulk one step late: predicted a real delay
    H6) export MUON_SPECTRAL=nesthead:0.05 XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_LINK_EXTRAP=1 ;;   # ... repaired by extrapolating one step
    H7) export MUON_SPECTRAL=nesthead:0.05 XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_EXTRAP=2 ;;
    H8) export MUON_SPECTRAL=nesthead:0.05 XDC_CODEC_LINK=5:acc:lag:2 ;;
    K1) export XDC_CODEC_LINK=5:acc:headlag:2 ;;    # lead, 2026-12-26: parity test (THEORY_link.md 16): a period-2 head two steps late
    K2) export XDC_CODEC_LINK=5:acc:headlag:4 ;;
    K3) export XDC_CODEC_LINK=5:acc:headlag:3 ;;    # odd: the wrong phase (control; headlag:1 was Q3)
    K4) export XDC_CODEC_LINK=25:acc:headlag:2 ;;
    K5) export XDC_CODEC_LINK=1:acc:headlag:2 ;;
    V6) export XDC_CODEC_LINK=5:acc:ownhead2:1 XDC_CODEC_LINK_AVG=50 ;;    # lead, 2026-12-26: averaging every 50 steps as a probe of
    V7) export XDC_CODEC_LINK=25:acc:ownhead2:1 XDC_CODEC_LINK_AVG=50 ;;   # the averaged weights' loss (THEORY_link.md 13)
    V8) export XDC_CODEC_LINK=5:acc:own2:1 XDC_CODEC_LINK_AVG=50 ;;
    V1) export XDC_CODEC_LINK=5:acc:ownhead:1 ;;
    V2) export XDC_CODEC_LINK=5:acc:ownhead2:1 ;;
    V3) export XDC_CODEC_LINK=25:acc:ownhead2:1 ;;
    V4) export XDC_CODEC_LINK=5:acc:ownhead2:2 ;;
    V5) export XDC_CODEC_LINK=25:acc:ownhead2:2 ;;
    W1) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:25:2 ;;
    W2) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:25:4 ;;
    W3) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:10:2 ;;
    W4) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:50:4 ;;
    W5) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:50:8 ;;
    X1) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:25:8 ;;
    X2) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:10:4 ;;
    X3) export XDC_CODEC_LINK=5:acc:ownhead2:1+tail:25:2 ;;
    X4) export XDC_CODEC_LINK=5:acc:ownhead2:1+tail:25:4 ;;
    X5) export XDC_CODEC_LINK=5:acc:ownhead2:1+tail:50:8 ;;
    Y1) export XDC_ADAM=X XDC_ADAM_LINK=lag:1 ;;
    Y2) export XDC_ADAM=X XDC_ADAM_LINK=lag:2 ;;
    Y3) export XDC_ADAM=X XDC_ADAM_LINK=own:1 ;;
    Y4) export XDC_ADAM=X XDC_ADAM_LINK=own:4 ;;
    Y5) export XDC_ADAM=X XDC_ADAM_LINK=own:inf ;;
    Z1) export XDC_ADAM=X XDC_ADAM_LINK=lag:4 ;;
    Z2) export XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=own:2 ;;
    Z3) export XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=lag:1 ;;
    Z4) export XDC_ADAM=X XDC_ADAM_LINK=own:1 XDC_CODEC_LINK=5:acc:ownhead:1 ;;
    Z5) export XDC_ADAM=X XDC_ADAM_LINK=lag:1 XDC_CODEC_LINK=5:acc:ownhead:1 ;;
    E1) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_LINK_EXTRAP=1 ;;
    E2) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_EXTRAP=1 ;;
    E3) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_EXTRAP=2 ;;
    E4) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_EXTRAP=0.5 ;;
    E5) export XDC_CODEC_LINK=5:acc:lag:3 XDC_CODEC_LINK_EXTRAP=2 ;;
    F1) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:25:2 XDC_CODEC_LINK_EXTRAP=1 ;;
    F2) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:25:4 XDC_CODEC_LINK_EXTRAP=3 ;;
    F3) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:50:4 XDC_CODEC_LINK_EXTRAP=3 ;;
    F4) export XDC_CODEC_LINK=5:acc:lag:4 XDC_CODEC_LINK_EXTRAP=3 ;;
    F5) export XDC_CODEC_LINK=5:acc:lag:3 XDC_CODEC_LINK_EXTRAP=3 ;;
    L1) export XDC_CODEC_LINK=5:acc:headlag:2+lag:1 ;;
    L2) export XDC_CODEC_LINK=5:acc:headlag:2+lag:1 XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=lag:1 ;;
    L3) export XDC_CODEC_LINK=5:acc:headlag:4+lag:1 ;;
    L4) export XDC_CODEC_LINK=5:acc:headlag:3+lag:1 ;;
    L5) export XDC_CODEC_LINK=5:acc:headlag:2+lag:2 XDC_CODEC_LINK_EXTRAP=1 ;;
    P1) export XDC_CODEC_LINK=5:acc:headlag:2+lag:1 XDC_CODEC_LINK_HEXTRAP=1 ;;
    P2) export XDC_CODEC_LINK=25:acc:headlag:2+lag:1 ;;
    P3) export XDC_CODEC_LINK=2:acc:headlag:2+lag:1 ;;
    P4) export XDC_CODEC_LINK=5:acc:headlag:4+lag:2 XDC_CODEC_LINK_EXTRAP=1 ;;
    P5) export XDC_CODEC_LINK=5:acc:headlag:2+lag:1 XDC_CODEC_LINK_EXTRAP=1 ;;
    T1) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_MEXTRAP=1 ;;
    T2) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_MEXTRAP=2 ;;
    T3) export XDC_CODEC_LINK=5:acc:lag:3 XDC_CODEC_LINK_MEXTRAP=2 ;;
    T4) export XDC_CODEC_LINK=5:acc:lag:4 XDC_CODEC_LINK_MEXTRAP=3 ;;
    T5) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_LINK_MEXTRAP=1 ;;
    R6) export XDC_CODEC_LINK=5:acc:lag:8 XDC_CODEC_LINK_MEXTRAP=7 ;;
    R7) export XDC_CODEC_LINK=5:acc:lag:2 XDC_CODEC_LINK_EXTRAP=0.5:2 ;;
    R8) export XDC_CODEC_LINK=5:acc:headlag:2+lag:2 XDC_CODEC_LINK_MEXTRAP=1 ;;
    R9) export XDC_CODEC_LINK=5:acc:headlag:2+lag:4 XDC_CODEC_LINK_MEXTRAP=3 ;;
    R10) export XDC_CODEC_LINK=5:acc:ownhead:1+tail:25:4 XDC_CODEC_LINK_MEXTRAP=3 ;;
    D1) export MUON_SPECTRAL=nesthead:0.05:2 ;;                              # 2026-12-27: k-step look-ahead in the bulk, no lag
    D2) export MUON_SPECTRAL=nesthead:0.05:2 XDC_CODEC_LINK=5:acc:lag:1 ;;   # bulk 1 late: on-time Nesterov timing (vs G1, E1)
    D3) export MUON_SPECTRAL=nesthead:0.05:2 XDC_CODEC_LINK=5:acc:lag:2 ;;   # bulk 2 late: on-time heavy-ball timing (vs G2, E2)
    D4) export MUON_SPECTRAL=nesthead:0.05:3 XDC_CODEC_LINK=5:acc:lag:2 ;;   # bulk 2 late: on-time Nesterov timing (vs E3)
    D5) export MUON_SPECTRAL=nesthead:0.05:3 XDC_CODEC_LINK=5:acc:lag:3 ;;   # bulk 3 late: on-time heavy-ball timing (vs T3, E5)
    O1) export MUON_SPECTRAL=nesthead:0.05:1:1 ;;   # 2026-12-27: bulk 1 late emulated in the optimizer, k 1 (vs G1 +0.0041)
    O2) export MUON_SPECTRAL=nesthead:0.05:2:1 ;;   # ... k 2 (vs D2 -0.0020)
    B1) export MUON_SPECTRAL=nesthead:0:1:1 ;;   # 2026-12-27: the whole Nesterov input one step late (vs Q1 alllag:1 +0.2738)
    B2) export MUON_SPECTRAL=nesthead:0.05:1:1:prev ;;   # head basis from S_(n-1), the link's rule (vs G1 +0.0041)
    B3) export MUON_SPECTRAL=nesthead:0.05:2:1:prev ;;   # ... k 2 (vs D2 -0.0020)
    B4) export MUON_SPECTRAL=nesthead:0.05:1:1:nest ;;   # head basis from this step's N_std
    B5) export MUON_SPECTRAL=nesthead:0.05:2:1:nest ;;   # ... k 2
    *) echo "unknown run id $n (REF G1 G4 G5 G6 C2 C3 C4 J1 J2 J3 J4 J5 M1 M2 M3 M4 M5 N1 N2 N3 N4 N5 Q1 Q2 Q3 Q4 Q5 R1 R2 R3 R4 R5 S1 S2 S3 S4 S5 U1 U2 U3 U4 U5 V1 V2 V3 V4 V5 W1 W2 W3 W4 W5 X1 X2 X3 X4 X5 Y1 Y2 Y3 Y4 Y5 Z1 Z2 Z3 Z4 Z5 E1 E2 E3 E4 E5 F1 F2 F3 F4 F5 H1 H2 H3 H4 H5 H6 H7 H8 K1 K2 K3 K4 K5 L1 L2 L3 L4 L5 P1 P2 P3 P4 P5 T1 T2 T3 T4 T5 R6 R7 R8 R9 R10 D1 D2 D3 D4 D5 O1 O2 B1 B2 B3 B4 B5)"; exit 1 ;;
esac
case $mode in
    full) export EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00 ;;
    screen) export PARTITION=debug WALLTIME=00:26:00 EXP_SUFFIX=screen100-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
            X="$X checkpoint.save=null train.exit_interval=600 train.exit_duration_in_mins=0" ;;
    fast8) NODES=8; export PARTITION=debug WALLTIME=00:28:00 EXP_SUFFIX=fast8-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
           X="$X checkpoint.save=null train.exit_duration_in_mins=0" ;;
esac
EXTRA="$X" exec ./launch.sh train $NODES 1T
