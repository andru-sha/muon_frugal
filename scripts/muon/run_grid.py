#!/usr/bin/env python
"""
Launch the FRUGAL-Muon grid:  p x B x {split, shared}  (+ p = 1 = plain Muon), at equal tokens.

  python scripts/muon/run_grid.py --gpus 0,1,2,3                 # run everything, 1 run per GPU, in parallel
  python scripts/muon/run_grid.py --dry_run                      # print the commands only
  python scripts/muon/run_grid.py --densities 0.25 --batch_sizes 512 --lmos split shared   # pilot subset
  python scripts/muon/run_grid.py --schedule wsd                 # cosine | constant | wsd
  python scripts/muon/run_grid.py --gpus 0,1 --wandb --wandb_project frugal-muon   # + Weights & Biases

Budget: --max_tokens (default 2000 steps at B=512 x 256 = 262,144,000 tokens) -> B=128: 8000 steps,
B=256: 4000, B=512: 2000, B=1024: 1000.  Eval every --eval_every_tokens (default 1/8 of the budget).
A run whose metrics file already has a "final" record is skipped, so the script can be re-launched.
Each run writes  results/<name>.jsonl  (metrics) and  results/logs/<name>.log  (stdout/stderr).
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_LR = {"split": 3e-5, "shared": 5e-5}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--densities", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[128, 256, 512, 1024])
    ap.add_argument("--lmos", nargs="+", default=["split", "shared"], choices=["split", "shared"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--lr_split", type=float, default=DEFAULT_LR["split"])
    ap.add_argument("--lr_shared", type=float, default=DEFAULT_LR["shared"])
    ap.add_argument("--p1_mode", default="per_lr", choices=["per_lr", "once"],
                    help="p=1 is plain Muon (split == shared). per_lr: one Muon run per distinct lr "
                         "(fair p=1 column for each lmo); once: a single run at --lr_split")
    ap.add_argument("--max_tokens", type=int, default=2000 * 512 * 256)
    ap.add_argument("--eval_every_tokens", type=int, default=None, help="default: max_tokens / 8")
    ap.add_argument("--eval_tokens", type=int, default=10_000_000)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "constant", "wsd"])
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--decay_ratio", type=float, default=0.2, help="wsd only")
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--update_gap", type=int, default=200)
    ap.add_argument("--muon_scale", default="moonlight")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--micro_batch_size", type=int, default=64,
                    help="sequences per forward; total batch B is reached by gradient accumulation (B / micro), "
                         "so B and lr are unchanged. 64 keeps the peak well under --reserve_gpu_gb 60")
    ap.add_argument("--gpus", default="any",
                    help="'any' (default): each run waits on its own for ANY torch-visible GPU with "
                         "--reserve_gpu_gb free, polling every --gpu_poll_s s, and grabs it at once; "
                         "or comma-separated torch GPU indices, one run per GPU at a time")
    ap.add_argument("--slots", type=int, default=1, help="with --gpus any: how many runs at the same time")
    ap.add_argument("--gpu_poll_s", type=float, default=2.0)
    ap.add_argument("--candidate_gpus", default=None, help="with --gpus any: restrict to these torch indices, e.g. 2,3")
    ap.add_argument("--need_mb", type=int, default=0,
                    help="before each run wait until the GPU has at least this much free memory (0 = no check)")
    ap.add_argument("--reserve_gpu_gb", type=float, default=60.0,
                    help="each run waits for and grabs this much GPU memory at startup so nobody takes it; 0 = off")
    ap.add_argument("--oom_retries", type=int, default=100,
                    help="a run that dies with CUDA OOM is re-queued (wait for memory, retry) this many times "
                         "before it counts as failed")
    ap.add_argument("--oom_wait_s", type=int, default=60)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--wandb", action="store_true", help="log every run to Weights & Biases")
    ap.add_argument("--wandb_project", default="frugal-muon")
    ap.add_argument("--wandb_entity", default=None, help="team/user (default: your wandb default entity)")
    ap.add_argument("--wandb_group", default=None, help="default: grid-<schedule>")
    ap.add_argument("--wandb_offline", action="store_true", help="no internet: log to ./wandb, later `wandb sync`")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--extra", default="", help="extra args appended to every torchrun_main.py call")
    return ap.parse_args()


def build_runs(a):
    runs = []
    lr_of = {"split": a.lr_split, "shared": a.lr_shared}
    for B, seed in itertools.product(a.batch_sizes, a.seeds):
        for p in a.densities:
            if p >= 1.0:
                lrs = sorted({lr_of[l] for l in a.lmos}) if a.p1_mode == "per_lr" else [a.lr_split]
                for lr in lrs:
                    runs.append(dict(lmo="muon", density=1.0, B=B, lr=lr, seed=seed))
            else:
                for lmo in a.lmos:
                    runs.append(dict(lmo=lmo, density=p, B=B, lr=lr_of[lmo], seed=seed))
    for r in runs:
        r["name"] = f"{r['lmo']}-p{r['density']}-B{r['B']}-lr{r['lr']:g}-{a.schedule}-s{r['seed']}"
    return runs


def command(a, r):
    eval_every = a.eval_every_tokens or a.max_tokens // 8
    micro = min(a.micro_batch_size, r["B"])
    cmd = [
        "torchrun", "--standalone", "--nproc_per_node", "1", "torchrun_main.py",
        "--model_name_or_path", a.model,
        "--optimizer", "muon" if r["lmo"] == "muon" else "frugal_muon",
        "--lmo", "split" if r["lmo"] == "muon" else r["lmo"],
        "--density", str(r["density"]),
        "--update_gap", str(a.update_gap), "--reset_statistics", "--proj_type", "svd",
        "--muon_momentum", "0.95", "--muon_scale", a.muon_scale,
        "--lr", str(r["lr"]), "--weight_decay", "0.0",
        "--total_batch_size", str(r["B"]), "--batch_size", str(micro), "--max_length", "256",
        "--max_train_tokens", str(a.max_tokens),
        "--scheduler", a.schedule, "--warmup_ratio", str(a.warmup_ratio),
        "--decay_ratio", str(a.decay_ratio), "--min_lr_ratio", str(a.min_lr_ratio),
        "--eval_every_tokens", str(eval_every), "--eval_tokens", str(a.eval_tokens),
        "--eval_at_start", "--run_final_eval", "--eval_batch_size", str(micro),
        "--save_every", str(10**9), "--no-save_final",
        "--save_dir_prefix", "muon_grid", "--wandb_name_prefix", r["name"],
        "--metrics_file", os.path.join(a.results_dir, r["name"] + ".jsonl"),
        "--seed", str(r["seed"]), "--dtype", "fp32", "--amp", "--single_gpu",
        "--reserve_gpu_gb", str(a.reserve_gpu_gb),
    ]
    if a.gpus == "any":
        cmd += ["--wait_for_gpu", "--gpu_poll_s", str(a.gpu_poll_s)]
        if a.candidate_gpus:
            cmd += ["--candidate_gpus", a.candidate_gpus]
    if not a.wandb:
        cmd.append("--no_wandb")
    else:
        tags = [r["lmo"], f"p{r['density']:g}", f"B{r['B']}", f"lr{r['lr']:g}", a.schedule, f"seed{r['seed']}"]
        cmd += ["--wandb_project", a.wandb_project, "--wandb_group", a.wandb_group or f"grid-{a.schedule}",
                "--wandb_run_name", r["name"], "--tags", ",".join(tags)]
        if a.wandb_entity:
            cmd += ["--wandb_entity", a.wandb_entity]
        if a.wandb_offline:
            cmd.append("--wandb_offline")
    if a.extra:
        cmd += a.extra.split()
    return cmd


def gpu_free_mb(gpu):
    """Free memory (MB) of a GPU by its torch index, via torch.cuda.mem_get_info in a short subprocess.
    (nvidia-smi is not used: it can list GPUs that CUDA in this environment cannot use.)"""
    try:
        out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "muon", "gpu_free.py"), "--gpu", str(gpu)],
                             capture_output=True, text=True, timeout=120)
        return int(out.stdout.split()[1])
    except Exception:
        return None


def wait_for_memory(gpu, need_mb, poll_s=60):
    if need_mb <= 0:
        return
    while True:
        free = gpu_free_mb(gpu)
        if free is None or free >= need_mb:
            return
        print(f"[wait] gpu {gpu}: {free} MB free < {need_mb} MB, re-check in {poll_s}s", flush=True)
        time.sleep(poll_s)


def is_oom(log_path):
    try:
        with open(log_path, errors="ignore") as f:
            txt = f.read()
        return "OutOfMemoryError" in txt or "CUDA out of memory" in txt
    except OSError:
        return False


def is_done(path):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return any('"final": true' in line for line in f)


def main():
    a = parse()
    os.chdir(ROOT)
    os.makedirs(os.path.join(a.results_dir, "logs"), exist_ok=True)
    runs = build_runs(a)
    todo = [r for r in runs if not is_done(os.path.join(a.results_dir, r["name"] + ".jsonl"))]
    print(f"{len(runs)} runs in grid, {len(runs) - len(todo)} already done, {len(todo)} to run")
    with open(os.path.join(a.results_dir, "grid.json"), "w") as f:
        json.dump({"args": vars(a), "runs": runs}, f, indent=2)
    if a.dry_run:
        for r in todo:
            print(" ".join(command(a, r)))
        return

    if a.gpus == "any":
        assert a.reserve_gpu_gb > 0, "--gpus any needs --reserve_gpu_gb > 0"
        gpus = [f"any{k}" for k in range(a.slots)]
    else:
        gpus = a.gpus.split(",")
    free, active, failed, ooms = list(gpus), {}, [], {}
    queue = list(todo)
    while queue or active:
        while queue and free:
            r, gpu = queue.pop(0), free.pop(0)
            if not gpu.startswith("any"):
                wait_for_memory(gpu, a.need_mb)
            log = open(os.path.join(a.results_dir, "logs", r["name"] + ".log"), "w")
            # gpu = torch index in this environment (same CUDA_DEVICE_ORDER is inherited by the child)
            env = dict(os.environ)
            if gpu.startswith("any"):
                env.pop("CUDA_VISIBLE_DEVICES", None)  # the run picks its GPU itself
            else:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            if "expandable_segments" in env.get("PYTORCH_CUDA_ALLOC_CONF", ""):
                env.pop("PYTORCH_CUDA_ALLOC_CONF")  # would let the memory reserve go back to the driver
            proc = subprocess.Popen(command(a, r), stdout=log, stderr=subprocess.STDOUT, env=env)
            active[proc] = (r, gpu, log, time.time())
            print(f"[start] {'slot ' + gpu[3:] + ' (waiting for a free GPU)' if gpu.startswith('any') else 'gpu ' + gpu}: "
                  f"{r['name']}", flush=True)
        time.sleep(10)
        for proc in [p for p in active if p.poll() is not None]:
            r, gpu, log, t0 = active.pop(proc)
            log.close()
            free.append(gpu)
            status = "ok" if proc.returncode == 0 else f"FAILED (code {proc.returncode})"
            if proc.returncode != 0 and is_oom(os.path.join(a.results_dir, "logs", r["name"] + ".log")):
                ooms[r["name"]] = ooms.get(r["name"], 0) + 1
                if ooms[r["name"]] <= a.oom_retries:
                    print(f"[oom] {r['name']} ran out of GPU memory on gpu {gpu} (other jobs?), re-queued "
                          f"({ooms[r['name']]}/{a.oom_retries}), waiting {a.oom_wait_s}s", flush=True)
                    os.replace(os.path.join(a.results_dir, "logs", r["name"] + ".log"),
                               os.path.join(a.results_dir, "logs", r["name"] + f".oom{ooms[r['name']]}.log"))
                    queue.insert(0, r)
                    time.sleep(a.oom_wait_s)
                    continue
            if proc.returncode != 0:
                failed.append(r["name"])
            print(f"[{status}] {r['name']} in {(time.time() - t0) / 60:.1f} min, "
                  f"{len(queue)} queued, {len(active)} running", flush=True)
    print("done." + (f" failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
