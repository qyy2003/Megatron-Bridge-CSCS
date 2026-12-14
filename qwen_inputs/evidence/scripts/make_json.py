#!/usr/bin/env python3
"""Assemble qwen_inputs.json from the evidence files (run from qwen_inputs/)."""
import json

steps = {(d["job"], d["global_batch_seqs"]): d for d in json.load(open("evidence/step_times_summary.json"))}
power = json.load(open("evidence/gpu_power_wandb_3705060_summary.json"))
LOG = "logs/mbcscs-train-q35a3b-gbs512to2560-sl4096-3705060.log"   # relative to the project root


def st(job, gbs, config):
    d = steps[(job, gbs)]
    return {"global_batch_seqs": gbs, "median": d["median"], "p10": d["p10"], "p90": d["p90"],
            "n_steps": d["n_steps"], "job_ids": [int(job)], "skip_first": d["skip_first"],
            "iterations": d["iterations"], "config": config}


out = {
    "collected": "2026-11-19",
    "model": "Qwen3.5-35B-A3B",
    "params_total": 35_504_727_168,
    "params_expert": 33_017_561_088,
    "params_dense": 2_487_166_080,
    "grad_reduce_in_fp32": False,
    "use_distributed_optimizer": True,
    "overlap_grad_reduce": True,
    "overlap_param_gather": True,
    "mixed_precision": "bf16_mixed",
    "layout": {"nodes": 8, "gpus_per_node": 4, "gpu": "NVIDIA GH200 120GB", "tp": 1, "pp": 2, "cp": 1,
               "ep": 4, "etp": 1, "dp": 16, "expert_dp": 4},
    "seq_len": 4096,
    "global_batch_schedule": {
        "unit": "sequences of 4096 tokens; thresholds in consumed tokens",
        "steps": [
            {"global_batch_seqs": 512, "from_tokens": 0, "first_step": 1, "last_step": 3577},
            {"global_batch_seqs": 1024, "from_tokens": 7_500_000_000, "first_step": 3578, "last_step": 5365},
            {"global_batch_seqs": 1536, "from_tokens": 15_000_000_000, "first_step": 5366, "last_step": 6557},
            {"global_batch_seqs": 2048, "from_tokens": 22_500_000_000, "first_step": 6558, "last_step": 7452},
            {"global_batch_seqs": 2560, "from_tokens": 30_000_000_000, "first_step": 7453, "last_step": 99958},
        ],
        "train_iters": 99958,
        "total_tokens_planned": 1_000_000_000_000,
    },
    "step_time_s": [
        st("3705060", 512, "production run (train mode): real data, layout 21/19, Adam, NETLOG=2, "
                           "checkpoint every 100 steps; stopped at step 1008, so it never left GBS 512"),
        st("3704885", 1024, "throughput mode (no eval, no checkpoints): real data, layout 21/19, Adam, "
                            "45 steps from random init"),
        st("3704356", 2560, "throughput mode: MOCK data, layout 23/17 (not 21/19), 8 steps; first 5 "
                            "skipped because the 20-step rule would leave none"),
        st("3702547", 2560, "throughput mode: MOCK data, layout 20/20 (not 21/19), 8 steps; first 5 skipped"),
        st("3702071", 512, "throughput mode: MOCK data, layout 20/20, 30 steps; for the mock/real ratio "
                           "at GBS 512 against job 3705060"),
    ],
    "phase_split_s": {"forward_backward": None, "grad_sync_exposed": None,
                      "param_gather_exposed": None, "optimizer": None},
    "node_power_w": {"training_mean": None, "idle": None, "comm_only": None, "comm_only_1ch": None,
                     "compute_phase": None, "sync_phase": None},
    "gpu_power_w_nvml_wandb": {
        "what": "NVML gpu.<i>.powerWatts of the 4 GPUs of ONE node, as recorded by the W&B system "
                "monitor of the logging rank; sum of the 4 GPUs. Not node power (no CPU, memory, NIC, "
                "fans); whether NVML covers the Hopper GPU only or the whole GH200 module is not "
                "established from these files",
        "job_id": 3705060, "node": "nid006646 (pipeline stage 1, ranks 28-31)", "global_batch_seqs": 512,
        "sample_interval_s": power["sample_interval_s_median"],
        "training_window_iters": [power["first_iter"], power["last_iter"]],
        "sum4_mean_training_window": power["sum4_training_window"]["mean"],
        "sum4_median_training_window": power["sum4_training_window"]["median"],
        "sum4_mean_steady_steps": power["sum4_in_steady_steps"]["mean"],
        "sum4_median_steady_steps": power["sum4_in_steady_steps"]["median"],
        "sum4_median_slow_steps": power["sum4_in_slow_steps"]["median"],
        "sum4_mean_before_first_step": power["sum4_before_first_step"]["mean"],
        "per_gpu_mean_training_window": power["per_gpu_mean_training_window"],
        "enforced_power_limit_w_per_gpu": power["enforced_power_limit_w"],
        "n_samples": {"training_window": power["sum4_training_window"]["n"],
                      "steady_steps": power["sum4_in_steady_steps"]["n"],
                      "slow_steps": power["sum4_in_slow_steps"]["n"],
                      "before_first_step": power["sum4_before_first_step"]["n"]},
    },
    "datacenter_pue": None,
    "sources": {
        "params_total": f"arithmetic from the HF config (evidence/scripts/params_and_schedule.py), matching the "
                        f"per-rank counts in {LOG}:11125 (stage 0, 5,489,167,872) and :11054 (stage 1, "
                        f"5,760,685,696) and job 3702547 (20/20 layout) exactly; vocab 248,192 from {LOG}:4702",
        "params_expert": "41 MoE layers (40 decoder + 1 MTP) x 256 experts x 3 x 2048 x 512; same script",
        "params_dense": "params_total - params_expert; per-layer breakdown in evidence/params_and_schedule.txt",
        "grad_reduce_in_fp32": f"{LOG}:11753 (DistributedDataParallelConfig(grad_reduce_in_fp32=False ...)); "
                               f"{LOG}:52 (overrides mixed_precision.grad_reduce_in_fp32=false "
                               f"ddp.grad_reduce_in_fp32=false); launch.sh:374; recipe default True at "
                               f"Megatron-Bridge/src/megatron/bridge/recipes/common.py:82",
        "use_distributed_optimizer": f"{LOG}:1418, :1431, :16239; recipe qwen35.py:183",
        "overlap_grad_reduce": f"{LOG}:1428; conf/qwen35_35b_a3b_gh200.yaml:25,29 (recipe has False, qwen35.py:180)",
        "overlap_param_gather": f"{LOG}:1416, :1429; conf/qwen35_35b_a3b_gh200.yaml:26,30 (recipe has False, qwen35.py:181)",
        "mixed_precision": f"recipe Megatron-Bridge/src/megatron/bridge/recipes/common.py:130 (\"bf16_mixed\"); "
                           f"{LOG}:1412, :1417, :1440 (bf16 True, params_dtype bfloat16); fp8 not in the "
                           f"non-default list ({LOG}:1407-1496), i.e. off",
        "layout": f"{LOG}:1 (nodes=8), :6-13 (4 GPUs per node), :1787 (TP 1), :1492 (PP 2), :52 (CP 1), "
                  f":1449 (EP 4), :1450 (ETP 1), :1812 (DP 16), :1402-1404 (split 21/19); expert-DP = "
                  f"DP/EP = 4 (WORKLOG.md:145, expert-DP RS/AG over 4 ranks); GPU model from "
                  f"logs/mbcscs-infra-3701550.log:53-60 (same cluster and image) and HANDOVER.md:24",
        "seq_len": f"{LOG}:1684, :1810",
        "global_batch_schedule": f"{LOG}:1519, :1810 (thresholds in tokens); step ranges computed in "
                                 f"evidence/scripts/params_and_schedule.py; ramp end at step 7,453 agrees "
                                 f"with PRODUCTION_RUN.md",
        "step_time_s": "evidence/scripts/step_times.py on the Slurm logs of jobs 3705060, 3704885, 3704356, "
                       "3702547, 3702071 (rank-31 'elapsed time per iteration (ms)' lines); per-step rows in "
                       "evidence/step_times_per_step.csv, summary in evidence/step_times_summary.json",
        "phase_split_s": "not found: production ran with timing_log_level 0 "
                         f"({LOG}:1773); see notes",
        "node_power_w": "not found: no node power in any log; Clariden sacct not reachable from Daint; see notes",
        "gpu_power_w_nvml_wandb": "/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35a3b-gbs512to2560-sl4096/wandb/"
                                  "wandb/run-20261020_060508-train-q35a3b-gbs512to2560-sl4096-1792468915/"
                                  "run-train-q35a3b-gbs512to2560-sl4096-1792468915.wandb (local file, parsed by "
                                  "evidence/scripts/wandb_stats.py), aligned with netlogs/job_3705060/steps/"
                                  "nid006646.jsonl by evidence/scripts/gpu_power_wandb.py",
        "datacenter_pue": "not asked yet; needs a citable number from the user",
    },
    "notes": [
        "The training ran on CSCS Alps vCluster Clariden (GH200, Slingshot-11) under project prep23, which "
        "expired on 2026-11-01. This collection ran on login node daint-ln002 (vCluster Daint). Daint's sacct "
        "cannot see Clariden jobs (sacct -M clariden is empty) and the same job IDs on Daint belong to other "
        "users, so ConsumedEnergyRaw of the training jobs was not obtained.",
        "step_time_s: only GBS 512 comes from the production run itself (988 steps). GBS 1024 is a 45-step "
        "real-data throughput job with the production layout. GBS 2560 exists only as 8-step MOCK-data jobs "
        "with other pipeline splits; 3 steps each after skipping 5. Mock data routes tokens evenly and is "
        "faster: at GBS 512, 10.84 s (mock, 20/20) vs 11.73 s (real, 21/19); PRODUCTION_RUN.md reports real "
        "data at 1.1-1.3x the mock step time. No 1536 or 2048 measurement exists at 8 nodes.",
        "step_time_s for 3705060: the p90 (13.08 s) includes filesystem data stalls; 27 of the 988 steps took "
        "more than 20 s (max 254.6 s). Checkpoint saves do not fall inside step intervals: leaving out the "
        "steps after saves/evaluations gives the same median and p10 and a p90 of 13.05 s.",
        "phase_split_s: the production run (and the Muon runs) logged no Megatron phase timers; level-1 "
        "timers were enabled only from 2026-10-28 (WORKLOG.md:187-189). In this Megatron version all four "
        "timers (forward-backward, all-grads-sync, params-all-gather, optimizer) are log level 1, not 2 "
        "(evidence/config_sources.txt). With overlap_param_gather=True the params-all-gather timer is never "
        "started (distrib_optimizer.py:3165-3170): the exposed part of the parameter all-gather ends up "
        "inside forward-backward of the next step.",
        "phase_split_s, related data from other configurations (not used as values): (a) Dion r=1/4 + "
        "GLOBAL_DP=2, 8 nodes, GBS 512, job 3786160, max over ranks, median of steps 21-40: forward-backward "
        "10.45 s, all-grads-sync 0.23 s, optimizer 0.53 s (WORKLOG.md:197; per-step values in W&B and in that "
        "run's local TensorBoard files). (b) Adam production run 3705060, per-second NIC counters folded over "
        "50 steps: the NIC is nearly idle for ~80% of the step and all data-parallel traffic comes in one burst "
        "in the last ~20% (~2.5 s), plus the parameter all-gather burst at the start of the next step "
        "(analysis/2026-10-21-adam-muon-gdp2/REPORT.md:98-104). (c) The nsys capture of job 3702414 (8 nodes, "
        "GBS 512, mock data, layout 20/20; .nsys-rep and .sqlite still on capstor scratch) has kernel and NCCL "
        "ranges but no Megatron phase ranges, and nsys slowed the captured steps by 60-75% (WORKLOG.md:145), "
        "so no phase split was taken from it.",
        "node_power_w: no file holds node power. gpu_power_w_nvml_wandb gives NVML GPU power for one node of "
        "the production run. The samples are 15 s apart, far too coarse for the compute/sync phases of an "
        "11.7 s step. 'steady steps' = steps no longer than 1.5x the median step; 'slow steps' are mostly data "
        "stalls, where the GPUs drew ~140 W each, the same as before the first step (startup, not idle).",
        "/sys/cray/pm_counters/ exists on the Daint login node daint-ln002 (power, cpu*_power, accel0-3_power, "
        "energy, freshness, ...). Compute nodes were not checked because that needs a job.",
        "all_reduce_perf (nccl-tests 2.18.2) is in the training image "
        "/capstor/scratch/cscs/yqin/mbcscs/images/nemo-26.08.01-alps-mbcscs.sqsh at /usr/local/bin. Job "
        "3701550 (Clariden, 2 nodes x 4 GH200) measured 158 GB/s bus bandwidth for a 2 GiB fp32 all-reduce "
        "(evidence/logs/3701550_all_reduce_2node.txt).",
        "params_total counts every parameter once (35.50 B). With PP=2 the last stage holds a replica of the "
        "input embedding for the MTP layer (508,297,216 parameters, kept in sync by an all-reduce between the "
        "stages), so the parameters held across the two stages total 36,013,024,384 (dense 2,995,463,296). "
        "params_dense is everything outside the routed experts (attention, Gated DeltaNet, shared experts, "
        "routers, norms, embedding, output layer, MTP); its gradients are reduced over DP=16, the routed "
        "experts' over expert-DP=4, both within each pipeline stage.",
        "Log line 1662 of job 3705060 ('data_parallel_size: 1') is a field of the dataset config section, not "
        "the training DP size, which is 16 (line 1812).",
    ],
}
json.dump(out, open("qwen_inputs.json", "w"), indent=2)
print("ok")
