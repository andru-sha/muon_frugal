import os
import sys
import time
import json
import random
import argparse

import torch


def _cli_value(name, default=None, flag=False):
    argv = sys.argv[1:]
    for i, x in enumerate(argv):
        if x == name:
            return True if flag else (argv[i + 1] if i + 1 < len(argv) else default)
        if not flag and x.startswith(name + "="):
            return x.split("=", 1)[1]
    return default


def _free_bytes_fn(candidates):
    """Free memory per torch device index. Uses NVML by device UUID (no CUDA context, cheap to poll),
    falls back to torch.cuda.mem_get_info (creates a CUDA context on each polled device)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handles = {}
        for i in candidates:
            uuid = str(torch.cuda.get_device_properties(i).uuid)
            uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
            handles[i] = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        return lambda i: pynvml.nvmlDeviceGetMemoryInfo(handles[i]).free, "nvml"
    except Exception:
        return lambda i: torch.cuda.mem_get_info(i)[0], "torch"


def _reserve_gpu_memory_early():
    """Grab --reserve_gpu_gb of GPU memory right at startup (before slow imports, model and data loading):
    allocate one big tensor and free it. The memory stays in PyTorch's caching allocator, so other
    processes cannot take it, and our own later allocations are served from it (large blocks are split).

    --wait_for_gpu: poll every --gpu_poll_s seconds all torch-visible GPUs (or --candidate_gpus) and grab the
    first one that has the memory, the moment it frees up. Returns (reserved_gb, chosen torch device index).
    Without --wait_for_gpu: allocate on LOCAL_RANK right away (CUDA OOM if not free; run_grid re-queues)."""
    gb = float(_cli_value("--reserve_gpu_gb", 0.0))
    if gb <= 0 or not torch.cuda.is_available():
        return 0.0, None
    if "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        print("WARNING: expandable_segments is on, the reserved memory may be returned to the driver", flush=True)
    nbytes = int(gb * 2**30)
    wait = _cli_value("--wait_for_gpu", flag=True)
    if not wait:
        dev = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(dev)
        x = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{dev}")
        del x
        print(f"reserved {gb:.0f} GB on cuda:{dev}", flush=True)
        return gb, None

    poll_s = float(_cli_value("--gpu_poll_s", 2.0))
    cand = _cli_value("--candidate_gpus", None)
    candidates = [int(c) for c in cand.split(",")] if cand else list(range(torch.cuda.device_count()))
    free_of, how = _free_bytes_fn(candidates)
    need = nbytes + int(1.5 * 2**30)  # + CUDA context / workspace
    print(f"waiting for a GPU with {need / 2**30:.0f} GB free among torch devices {candidates} "
          f"(poll every {poll_s:g}s via {how})", flush=True)
    t0 = last = time.time()
    while True:
        frees = {}
        for i in candidates:
            try:
                frees[i] = free_of(i)
            except Exception:
                frees[i] = 0
            if frees[i] >= need:
                try:
                    torch.cuda.set_device(i)
                    x = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{i}")
                    del x
                except torch.cuda.OutOfMemoryError:  # somebody was faster
                    torch.cuda.empty_cache()
                    continue
                print(f"reserved {gb:.0f} GB on torch device {i} after {(time.time() - t0) / 60:.1f} min of waiting "
                      f"({torch.cuda.memory_reserved(i) / 2**30:.1f} GB in PyTorch cache)", flush=True)
                return gb, i
        if time.time() - last > 300:
            last = time.time()
            print(f"still waiting ({(last - t0) / 60:.0f} min); free GB per torch device: "
                  + ", ".join(f"{i}: {f / 2**30:.0f}" for i, f in frees.items()), flush=True)
        time.sleep(poll_s)


if __name__ == "__main__":
    _RESERVED_GB, _GPU_INDEX = _reserve_gpu_memory_early()
else:
    _RESERVED_GB, _GPU_INDEX = 0.0, None

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
import torch.distributed as dist

from torch import autocast

import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import LlamaForCausalLM as HF_LlamaForCausalLM

import datasets
import datasets.distributed
import wandb

from tqdm import tqdm
from loguru import logger

from typing import List

from utils import training_utils, args_utils
from utils.dataloader import PreprocessedIterableDataset
from utils.modeling_llama import LlamaForCausalLM

from frugal import prepare_proj_params

from safetensors.torch import load_model

transformers.logging.set_verbosity_error()

def _wandb_base_url():
    """Host from WANDB_BASE_URL or from `wandb login --host=...` (saved in the wandb settings file)."""
    if os.environ.get("WANDB_BASE_URL"):
        return os.environ["WANDB_BASE_URL"]
    import configparser
    cfg = os.path.join(os.environ.get("WANDB_CONFIG_DIR", os.path.expanduser("~/.config/wandb")), "settings")
    cp = configparser.ConfigParser()
    try:
        cp.read(cfg)
        return cp.get("default", "base_url", fallback="https://api.wandb.ai")
    except Exception:
        return "https://api.wandb.ai"


def _wandb_host_reachable(timeout=15):
    import urllib.request
    import urllib.error
    url = _wandb_base_url().rstrip("/")
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "frugal-muon"}), timeout=timeout)
        ok = True
    except urllib.error.HTTPError as ex:  # the server answered (e.g. 401/404 on the root): reachable,
        ok = ex.code != 403               # except a 403 block (wandb.ai from this region)
    except Exception:
        ok = False
    if not ok:
        logger.warning(f"wandb host {url} is not reachable: logging offline to ./wandb "
                       f"(upload later with `wandb sync wandb/offline-run-*`)")
    return ok


def parse_args(args):
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_config", type=str, default=None)
    parser.add_argument("--model_name_or_path", type=str, default=None,
                        help="HF model (e.g. Qwen/Qwen2.5-0.5B). Uses its config + tokenizer; see --from_scratch.")
    parser.add_argument("--from_scratch", default=False, action=argparse.BooleanOptionalAction,
                        help="With --model_name_or_path: random init from the config instead of pretrained weights.")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--use_hf_model", default=False, action="store_true")
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation", type=int, default=None)
    parser.add_argument("--total_batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["linear", "constant", "cosine", "cosine_restarts", "wsd"])
    parser.add_argument("--decay_ratio", type=float, default=0.2,
                        help="wsd: fraction of steps for the final linear decay to min_lr_ratio")
    parser.add_argument("--scheduler_cycle_length", type=int, default=None)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--activation_checkpointing", default=False, action="store_true")
    parser.add_argument("--eval_every", type=int, default=5_000)
    parser.add_argument("--eval_every_tokens", type=training_utils.max_train_tokens_to_number, default=None,
                        help="Eval every N train tokens (overrides eval_every; keeps evals aligned across batch sizes).")
    parser.add_argument("--eval_tokens", type=training_utils.max_train_tokens_to_number, default=10_000_000,
                        help="Number of non-pad validation tokens per evaluation.")
    parser.add_argument("--eval_at_start", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--val_cache_dir", type=str, default="cache",
                        help="tokenized validation docs are cached here once (same docs/batches as streaming); '' = stream")
    parser.add_argument("--metrics_file", type=str, default=None,
                        help="JSONL with val loss vs tokens, s/step, peak memory, optimizer state size.")
    parser.add_argument("--no_wandb", default=False, action="store_true")
    parser.add_argument("--reserve_gpu_gb", type=float, default=0.0,
                        help="grab this much GPU memory at startup and keep it in the PyTorch cache (0 = off)")
    parser.add_argument("--wait_for_gpu", default=False, action="store_true",
                        help="with --reserve_gpu_gb: poll all visible GPUs and grab the first with enough free memory")
    parser.add_argument("--gpu_poll_s", type=float, default=2.0)
    parser.add_argument("--candidate_gpus", type=str, default=None, help="torch indices to consider, e.g. 2,3")
    parser.add_argument("--wandb_project", type=str, default=None, help="default: $WANDB_PROJECT or 'frugal'")
    parser.add_argument("--wandb_entity", type=str, default=None, help="team / user; default: your wandb default")
    parser.add_argument("--wandb_group", type=str, default=None, help="group runs in the UI, e.g. the grid name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="short run name (overrides the long auto name)")
    parser.add_argument("--wandb_offline", default=False, action="store_true",
                        help="log locally to ./wandb, upload later with `wandb sync wandb/offline-run-*`")
    parser.add_argument("--warmup_ratio", type=float, default=None, help="Overrides warmup_steps.")
    parser.add_argument("--num_training_steps", type=int, default=10_000,
                        help="Number of **update steps** to train for. "
                             "Notice that gradient accumulation is taken into account.")
    parser.add_argument("--max_train_tokens", type=training_utils.max_train_tokens_to_number, default=None,
                        help="Number of tokens to train on. Overwrites num_training_steps. "
                             "You can use M and B suffixes, e.g. 100M or 1B.")
    parser.add_argument("--save_every", type=int, default=10_000)
    parser.add_argument("--save_final", default=True, action=argparse.BooleanOptionalAction,
                        help="save model + optimizer at the end (≈2 GB model + state per run for Qwen2.5-0.5B)")
    parser.add_argument("--general_save_dir", type=str, default="checkpoints")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--save_dir_prefix", type=str, default=None)
    parser.add_argument("--tags", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bf16" if torch.cuda.is_bf16_supported() else "fp32")
    parser.add_argument('--amp', default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="test")
    parser.add_argument("--grad_clipping", type=float, default=0.0)
    parser.add_argument("--wandb_tags", type=List, default=[])
    parser.add_argument("--wandb_name_prefix", type=str, default=None)
    parser.add_argument("--run_final_eval", default=False, action=argparse.BooleanOptionalAction)

    # Proj parameters
    parser.add_argument("--proj_params_lr_scale", type=float, default=1.0)
    parser.add_argument("--update_gap", type=int, default=50)
    parser.add_argument("--density", type=float, default=0.25)
    parser.add_argument('--reset_statistics', default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--inactive_update_rule", type=str, default="same", choices=["no", "sgd", "sign_sgd"])
    parser.add_argument("--inactive_lr_scale", type=float, default=1.0)
    parser.add_argument("--proj_norms", default=False, action=argparse.BooleanOptionalAction) 
    parser.add_argument("--proj_embeds", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--proj_logits", default=False, action=argparse.BooleanOptionalAction)

    # Galore parameters
    parser.add_argument("--proj_side", type=str, default="std", choices=["std", "reverse_std", "right", "left", "full"])
    parser.add_argument("--proj_type", type=str, default="svd", choices=["svd", "random", "randperm"])

    # Coord parameters
    parser.add_argument("--coord_choice", type=str, default="columns", choices=["columns", "rows", "randk"])

    # Muon parameters (optimizer muon / frugal_muon)
    parser.add_argument("--lmo", type=str, default="split", choices=["split", "shared"])
    parser.add_argument("--muon_momentum", type=float, default=0.95)
    parser.add_argument("--muon_scale", type=str, default="moonlight", choices=["moonlight", "keller", "none"])
    parser.add_argument("--ns_steps", type=int, default=5)
    parser.add_argument("--adamw_lr", type=float, default=None, help="lr for non-matrix params (default = --lr).")

    # Block parameters
    parser.add_argument("--block_order", type=str, default="random", choices=['random', 'ascending', 'descending', 'mirror'])

    # Metrics
    parser.add_argument("--measure_time", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--collect_grads", default=False, action="store_true")

    # Optimization parameters
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=1_000)

    # Adam parameters
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=None)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--nesterov", default=None, action=argparse.BooleanOptionalAction,
                        help="Default: True for muon/frugal_muon, False otherwise.")
    parser.add_argument("--dampening", type=float, default=0)
    parser.add_argument("--sgd_sign_update", default=False, action=argparse.BooleanOptionalAction)
    
    # disable ddp, single_gpu
    parser.add_argument("--single_gpu", default=False, action="store_true")
    
    args = parser.parse_args(args)
    if args.nesterov is None:
        args.nesterov = "muon" in args.optimizer.lower()
    assert args.model_config or args.model_name_or_path, "pass --model_config or --model_name_or_path"
    args = args_utils.check_args_torchrun_main(args)
    return args

@torch.no_grad()
def _val_cache_path():
    tok = (args.tokenizer or args.model_name_or_path or "t5-base").replace("/", "__")
    return os.path.join(args.val_cache_dir, f"c4val_seed42_{tok}_L{args.max_length}_T{args.eval_tokens}.pt")


def _build_val_cache(preprocess_batched, pad_idx, path):
    """Tokenize the same documents the streaming eval would use (shuffled C4 validation, seed 42, padded to
    max_length) once and save them. Enough documents are kept for any eval batch size up to 4096."""
    t0 = time.time()
    val_data = datasets.load_dataset("allenai/c4", "en", split="validation", streaming=True).shuffle(seed=42)
    mapped = val_data.map(preprocess_batched, batched=True, remove_columns=["text", "timestamp", "url"])
    ids, masks, tokens, extra = [], [], 0, None
    for ex in mapped:
        ids.append(torch.tensor(ex["input_ids"], dtype=torch.int32))
        masks.append(torch.tensor(ex["attention_mask"], dtype=torch.int8))
        tokens += int((ids[-1] != pad_idx).sum())
        if extra is None and tokens > args.eval_tokens:
            extra = 4096
        elif extra is not None:
            extra -= 1
            if extra <= 0:
                break
    cache = {"input_ids": torch.stack(ids), "attention_mask": torch.stack(masks)}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(cache, tmp)
    os.replace(tmp, path)
    logger.info(f"Built validation cache {path}: {len(ids)} docs in {time.time() - t0:.0f}s")
    return cache


_VAL_CACHE = None


@torch.no_grad()
def evaluate_model(model, preprocess_batched, pad_idx, global_rank, world_size, device, batch_size):
    """Same eval as before (same documents, same batches, fp32 forward, mean of per-batch losses), but the
    tokenized documents come from a local cache built once, instead of streaming + tokenizing every time."""
    global _VAL_CACHE
    _time = time.time()
    was_training = model.training
    model.eval()
    use_cache = args.val_cache_dir and world_size == 1
    if use_cache:
        if _VAL_CACHE is None:
            path = _val_cache_path()
            _VAL_CACHE = torch.load(path) if os.path.exists(path) else _build_val_cache(preprocess_batched, pad_idx, path)
        n = _VAL_CACHE["input_ids"].size(0)
        batches = ({"input_ids": _VAL_CACHE["input_ids"][i:i + batch_size].long(),
                    "attention_mask": _VAL_CACHE["attention_mask"][i:i + batch_size].long()}
                   for i in range(0, n, batch_size))
    else:
        val_data = datasets.load_dataset("allenai/c4", "en", split="validation", streaming=True)
        val_data = val_data.shuffle(seed=42)
        if not args.single_gpu:
            val_data = datasets.distributed.split_dataset_by_node(val_data, rank=global_rank, world_size=world_size)
        val_data_mapped = val_data.map(
            preprocess_batched,
            batched=True,
            remove_columns=["text", "timestamp", "url"],
        )
        batches = training_utils.batch_fn(val_data_mapped, batch_size)

    target_eval_tokens = args.eval_tokens
    evaluated_on_tokens = 0
    total_loss = torch.tensor(0.0).to(device)
    total_batches = 0
    t_model = 0.0
    logger.info(f"Eval set prepared in {time.time() - _time:.2f} seconds ({'cache' if use_cache else 'streaming'})")

    for batch in batches:
        if evaluated_on_tokens > target_eval_tokens:
            break
        total_batches += 1

        t_m = time.time()
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        loss = model(**batch, labels=labels).loss
        total_loss += loss.detach()

        evaluated_on_tokens += (batch["input_ids"] != pad_idx).sum().item() * world_size
        t_model += time.time() - t_m
    if use_cache and evaluated_on_tokens <= target_eval_tokens:
        logger.warning("validation cache ran out before eval_tokens; delete it to rebuild")
    logger.info(f"Eval: {total_batches} batches, {evaluated_on_tokens} tokens, {time.time() - _time:.0f}s total, "
                f"{t_model:.0f}s in forward")

    total_loss = total_loss / total_batches

    # Gather losses across all GPUs
    gathered_losses = [torch.zeros_like(total_loss) for _ in range(world_size)]
    dist.all_gather(gathered_losses, total_loss)
    total_loss = sum([t.item() for t in gathered_losses]) / world_size

    stable_rank_dict = None
    if was_training:
        model.train()

    return total_loss, evaluated_on_tokens, stable_rank_dict


def main(args):
    # seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # starting DDP enviroment
    assert "LOCAL_RANK" in os.environ, "torchrun should set LOCAL_RANK"
    global_rank = int(os.environ['RANK'])
    local_rank = int(os.environ["LOCAL_RANK"])
    if _GPU_INDEX is not None:  # --wait_for_gpu picked a device (single process)
        assert int(os.environ["WORLD_SIZE"]) == 1, "--wait_for_gpu is for single-GPU runs"
        local_rank = _GPU_INDEX
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    
    logger.info(f"Global rank {global_rank}, local rank {local_rank}, device: {torch.cuda.current_device()}")

    dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)

    logger.info("Process group initialized")
    device = f"cuda:{local_rank}"
    
    # calculating per device batch_size
    if args.total_batch_size is not None:
        if args.gradient_accumulation is None:
            assert args.total_batch_size % world_size == 0, "total_batch_size must be divisible by world_size"
            args.gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
            assert args.gradient_accumulation > 0, "gradient_accumulation must be greater than 0"

    assert args.gradient_accumulation * args.batch_size * world_size == args.total_batch_size, \
        "gradient_accumulation * batch_size * world_size must be equal to total_batch_size"
    # turn off logger
    if global_rank != 0: logger.remove()

    # args    
    logger.info(f"Using dist with rank {global_rank} (only rank 0 will log)")
    logger.info("*" * 40)
    logger.info(f"Starting training with the arguments")
    for k, v in vars(args).items():
        logger.info(f"{k:30} {v}")
    logger.info("*" * 40)

    # model
    if args.model_name_or_path is not None:
        if args.from_scratch:
            model_config = AutoConfig.from_pretrained(args.model_config or args.model_name_or_path)
            model = AutoModelForCausalLM.from_config(model_config, torch_dtype=torch.float32)
        else:
            model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=torch.float32)
            model_config = model.config
    else:
        model_config = AutoConfig.from_pretrained(args.model_config)
        model = LlamaForCausalLM(model_config)

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if args.activation_checkpointing:
        model.gradient_checkpointing_enable()
    
    global_step = 0
    update_step = 0
    beginning_step = 0
    tokens_seen = 0
    tokens_seen_before = 0
    seed_for_shuffle = 42
    
    # loading from checkpoint
    dist.barrier()
    resume_from_checkpoint = os.path.exists(os.path.join(args.general_save_dir, args.save_dir, "model.safetensors")) or os.path.exists(os.path.join(args.general_save_dir, args.save_dir, "pytorch_model.bin"))
    dist.barrier()

    if resume_from_checkpoint:
        logger.info("*" * 40)
        logger.info(f"Loading model from {os.path.join(args.general_save_dir, args.save_dir)}")
        if os.path.exists(os.path.join(args.general_save_dir, args.save_dir, "model.safetensors")):
            load_model(model, os.path.join(args.general_save_dir, args.save_dir, "model.safetensors"))
        else:
            checkpoint_path = os.path.join(args.general_save_dir, args.save_dir, "pytorch_model.bin")
            model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=True)
            
        optimizer_scheduler_state_dict = torch.load(os.path.join(args.general_save_dir, args.save_dir, "optimizer.pt"), map_location=device)
        logger.info(f"Model successfully loaded (strict=True policy)")
        with open(os.path.join(args.general_save_dir, args.save_dir, "wandb.json")) as f:
            wandb_id = json.load(f)["wandb_id"]
            wandb_resume = True
        if os.path.exists(os.path.join(args.general_save_dir, args.save_dir, "training_state.json")):
            logger.info(f"Loading training state like global_step, update_step, and tokens_seen from {os.path.join(args.general_save_dir, args.save_dir)}")
            with open(os.path.join(args.general_save_dir, args.save_dir, "training_state.json")) as f:
                _old_state = json.load(f)
            global_step = _old_state["global_step"]
            update_step = _old_state["update_step"]
            tokens_seen = _old_state["tokens_seen"]
            seed_for_shuffle = _old_state["seed_for_shuffle"]
            tokens_seen_before = _old_state["tokens_seen_before"]
            logger.info(f"global_step       : {global_step}")
            logger.info(f"update_step       : {update_step}")
            logger.info(f"tokens_seen       : {tokens_seen}")
            logger.info(f"tokens_seen_before: {tokens_seen_before}")
            logger.info(f"Will train for {args.num_training_steps - update_step} update steps")
        else:
            logger.warning(f"Did not find training state in {os.path.join(args.general_save_dir, args.save_dir)}, global step will start from zero")
        logger.info("*" * 40)
    else:
        os.makedirs(os.path.join(args.general_save_dir, args.save_dir), exist_ok=True)
        wandb_id = None
        wandb_resume = None
        optimizer_scheduler_state_dict = None

    # train data
    data = datasets.load_dataset("allenai/c4", "en", split="train", streaming=True)

    logger.info(f"Shuffling data with seed {seed_for_shuffle}")
    data: datasets.Dataset = data.shuffle(seed=seed_for_shuffle)
    if not args.single_gpu:
        data = datasets.distributed.split_dataset_by_node(
            data, rank=global_rank, world_size=world_size,
        )

    # it doesn't matter which tokenizer we use, because we train from scratch
    # T5 tokenizer was trained on C4 and we are also training on C4, so it's a good choice
    tokenizer_name = args.tokenizer or args.model_name_or_path or "t5-base"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, model_max_length=args.max_length)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def preprocess_batched(batch):
        batch = tokenizer(
            batch["text"],
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return batch

    dataset = PreprocessedIterableDataset(data, tokenizer, batch_size=args.batch_size, max_length=args.max_length)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=args.workers)

    # initialize wandb
    if args.no_wandb:
        os.environ["WANDB_MODE"] = "disabled"
    elif args.wandb_offline:
        os.environ["WANDB_MODE"] = "offline"
    elif global_rank == 0 and not _wandb_host_reachable():
        os.environ["WANDB_MODE"] = "offline"
    if global_rank == 0:
        init_kwargs = dict(
            project=args.wandb_project or os.environ.get("WANDB_PROJECT", "frugal"),
            entity=args.wandb_entity,
            group=args.wandb_group,
            name=args.wandb_run_name or args.wandb_name,
            tags=list(args.wandb_tags) + (args.tags or []),
            id=wandb_id,
            resume=wandb_resume,
        )
        try:
            run = wandb.init(**init_kwargs, settings=wandb.Settings(init_timeout=180))
        except Exception as ex:  # server down / auth problem: never kill the run because of logging
            logger.warning(f"wandb.init failed ({type(ex).__name__}: {ex}); falling back to offline mode")
            os.environ["WANDB_MODE"] = "offline"
            run = wandb.init(**init_kwargs)
        logger.info(f"wandb mode: {os.environ.get('WANDB_MODE', 'online')}, url: {getattr(run, 'url', None)}")
        # val / memory charts against tokens (equal-token comparison across batch sizes)
        wandb.define_metric("tokens_seen")
        for key in ("val/*", "train/*", "perf/*", "mem/*"):
            wandb.define_metric(key, step_metric="tokens_seen")

    # model dtype
    model = model.to(device=device, dtype=args.dtype)

    n_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # Initialize wandb
    run_config = dict(vars(args))
    run_config.update({
        "max_lr": run_config.pop("lr"),  # rename lr to max_lr to avoid conflicts with scheduler
        "total_params_M": n_total_params / 1_000_000,
        "dataset": 'c4',
        "model": model_config.to_dict(),
        "world_size": world_size,
        "device": str(device),
    })

    if global_rank == 0:
        wandb.config.update(run_config, allow_val_change=True)
        wandb.save(os.path.abspath(__file__), policy="now") # save current script
        # fix tqdm visual length to 80 so that the progress bar
        # doesn't jump around when changing from external display to laptop
        pbar = tqdm(total=args.num_training_steps - update_step, desc="Update steps", ncols=80)


    param_groups = prepare_proj_params(model, proj_norms=args.proj_norms, 
                                       proj_embeds=args.proj_embeds, proj_logits=args.proj_logits)

    # print params and trainable params
    logger.info(f"\n{model}\n")
    logger.info(f"Total params: {sum(p.numel() for p in model.parameters()) / 1_000_000:.2f}M")
    logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1_000_000:.2f}M")
    for group in param_groups:
        if group["is_proj_params"]:
            logger.info(f"Total params with GaLore enabled: {sum(p.numel() for p in group['params'] ) / 1_000_000:.2f}M")
    logger.info(f"Saving model to {os.path.join(args.general_save_dir, args.save_dir)} every {args.save_every} update steps")

    # creating optimizer
    optimizer = training_utils.get_optimizer(param_groups, args, model)
    print(optimizer)

    def optimizer_state_gb():
        if hasattr(optimizer, "state_bytes"):
            return {k: v / 2**30 for k, v in optimizer.state_bytes().items()}
        total = sum(v.numel() * v.element_size() for st in optimizer.state.values()
                    for v in st.values() if torch.is_tensor(v))
        return {"total": total / 2**30}

    metrics_path = args.metrics_file or os.path.join(args.general_save_dir, args.save_dir, "metrics.jsonl")
    step_times = []
    if global_rank == 0 and not resume_from_checkpoint and os.path.exists(metrics_path):
        os.remove(metrics_path)  # fresh run: do not append to a stale log

    def log_config():
        log_metrics({"config": {
            "optimizer": args.optimizer, "lmo": getattr(args, "lmo", None),
            "density": 1.0 if args.optimizer == "muon" else args.density,
            "total_batch_size": args.total_batch_size, "max_length": args.max_length, "lr": args.lr,
            "scheduler": args.scheduler, "warmup_steps": args.warmup_steps, "decay_ratio": args.decay_ratio,
            "update_gap": args.update_gap, "muon_scale": getattr(args, "muon_scale", None),
            "num_training_steps": args.num_training_steps, "seed": args.seed,
            "model": args.model_name_or_path or args.model_config, "name": args.wandb_name,
            "world_size": world_size,
        }})

    def log_metrics(record):
        if global_rank != 0:
            return
        if "val_loss" in record:  # mirror every eval record (incl. step 0 and final) to wandb
            st = record.get("state_gb") or {}
            w = {"tokens_seen": record.get("tokens_seen", 0), "val/loss": record["val_loss"]}
            for k_src, k_dst in (("s_per_step_mean", "perf/s_per_step_mean"), ("s_per_step_recent", "perf/s_per_step_recent"),
                                 ("peak_mem_gb", "mem/peak_gb")):
                if record.get(k_src) is not None:
                    w[k_dst] = record[k_src]
            for k, v in st.items():
                w[f"mem/state_{k}_gb"] = v
            wandb.log(w, step=record.get("update_step", 0))
            if record.get("final"):
                wandb.run.summary.update({"final_val_loss": record["val_loss"], **{f"final_{k}": v for k, v in w.items()}})
        os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    log_config()

    # creating scheduler
    scheduler = training_utils.get_scheduler(
        optimizer=optimizer,
        scheduler_type=args.scheduler,
        num_training_steps=args.num_training_steps,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        cycle_length=args.scheduler_cycle_length,
        decay_ratio=args.decay_ratio,
    )

    if not args.single_gpu:
        model: LlamaForCausalLM = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            # find_unused_parameters=True if args.optimizer == "badam" else False,
        )

    # global steps and others are defined above
    pad_idx = tokenizer.pad_token_id
    update_time = time.time()
    local_step = 0  # when save_dir is used, local_step != global_step

    # loading optimizer and scheduler states from checkpoint
    if resume_from_checkpoint:
        try:
            if args.optimizer == "badam":
                retries = 0
                assert len(optimizer_scheduler_state_dict["active_param_prefixs"]) ==  len(optimizer.active_param_prefixs)
                while not all(x == y for x, y in zip(optimizer_scheduler_state_dict["active_param_prefixs"], optimizer.active_param_prefixs)):
                    optimizer.switch_trainable_params()
                    retries += 1
                    if retries == 1000:
                        raise ValueError("Broken checkpoint.")
            optimizer.load_state_dict(optimizer_scheduler_state_dict["optimizer"])
            scheduler.load_state_dict(optimizer_scheduler_state_dict["scheduler"])
        except:
            import warnings
            warnings.warn('You are resuming training from checkpoint but reinitializing optimizer and scheduler.')

    start_dataloader_time = time.time()

    # # 
    # skip_mode is for "honest" loading from checkpoint
    # since we need to preserve data order.
    # unfortunately, there is no way to skip first N steps for
    # streaming dataset, so it is done in stupid loop.
    # however, it is take too much time, so for now it is disables
    skip_mode = False # if not global_step else True
    skip_cnt = 0
    stop_flag = False
    
    if args.collect_grads:
        for group in param_groups:
            if not group.get("is_proj_params", False):
                continue
            grad_dicts = [{} for param in group["params"]]

    if args.eval_at_start and update_step == 0:
        total_loss, evaluated_on_tokens, _ = evaluate_model(
            model, preprocess_batched, pad_idx, global_rank, world_size, device, args.eval_batch_size)
        log_metrics({"update_step": 0, "tokens_seen": 0, "val_loss": total_loss, "val_tokens": evaluated_on_tokens})
        logger.info(f"Eval loss at step 0: {total_loss}")

    torch.cuda.reset_peak_memory_stats(device)
    step_start_time = None

    # TRAINING LOOP
    while not stop_flag:
        for batch_idx, batch in enumerate(dataloader):
            # this code is for "honest" loading from checkpoint 
            # since we need to preserve data order.
            # unfortunately, there is no way to skip first N steps for
            # streaming dataset, so it is done in stupid loop.
            # however, it is take too much time, so for now it is disables
            if skip_mode:
                if not skip_cnt % 100:
                    print(skip_cnt)
                skip_cnt += 1
                skip_mode = skip_cnt < global_step
                if not skip_mode:
                    print(f"Skipping data total time: {time.time()-start_dataloader_time:.2f}")
                continue
            if update_step >= args.num_training_steps:
                logger.info(f"Reached max number of update steps (f{args.num_training_steps}). Stopping training.")
                print(f"Rank {global_rank} stopping training.")
                stop_flag = True
                break

            global_step += 1
            local_step += 1
            if step_start_time is None:
                torch.cuda.synchronize(device)
                step_start_time = time.time()

            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["input_ids"].clone()
            labels[labels == pad_idx] = -100
            tokens_seen += (batch["input_ids"] != pad_idx).sum().item() * world_size

            # forward-backward
            with autocast(device_type='cuda', dtype=torch.bfloat16 if not args.dtype == torch.float16 else torch.float16, enabled=args.amp):
                loss = model(**batch, labels=labels).loss
                scaled_loss = loss / args.gradient_accumulation

            scaled_loss.backward()
            if global_step % args.gradient_accumulation != 0:
                continue

            # The below code is only executed during the update step
            
            # add grad clipping
            if args.grad_clipping != 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clipping)

            if global_rank == 0: pbar.update(1)
            
            if args.collect_grads:
                if global_rank == 0:
                    if ((0 <= update_step <= 100) or 
                        (100 <= update_step <= 10000 and not update_step % 100) or 
                        (10000 <= update_step < 100000 and not update_step % 1000)):
                        for group in param_groups:
                            if not group.get("is_proj_params", False):
                                continue
                            for p, grad_dict in zip(group["params"], grad_dicts):
                                grad_dict[update_step] = p.grad.cpu()
                if update_step == 100:
                    if global_rank == 0:
                        current_model_directory = f"{os.path.join(args.general_save_dir, args.save_dir)}/"
                        torch.save(grad_dicts, f"{current_model_directory}/grad_dicts.pt")
                    return
                
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            torch.cuda.synchronize(device)
            step_times.append(time.time() - step_start_time)  # fwd+bwd (all micro-batches) + optimizer step
            step_start_time = None

            update_step += 1
            update_time = time.time() - update_time

            # evaluation
            if update_step % args.eval_every == 0:
                logger.info(f"Performing evaluation at step {update_step}")
                total_loss, evaluated_on_tokens, stable_rank_dict = evaluate_model(
                    model, preprocess_batched, pad_idx, global_rank, world_size, device, args.eval_batch_size
                )
                if not _RESERVED_GB:
                    torch.cuda.empty_cache()  # would hand the reserved memory back to other processes
                logger.info(f"Eval loss at step {update_step}: {total_loss}")
                recent = step_times[-args.eval_every:]
                skip = 1 if len(step_times) > 1 else 0  # first step includes warm-up / SVD init
                log_metrics({
                    "update_step": update_step,
                    "tokens_seen": tokens_seen,
                    "val_loss": total_loss,
                    "val_tokens": evaluated_on_tokens,
                    "train_loss": loss.item(),
                    "lr": optimizer.param_groups[0]["lr"],
                    "s_per_step_recent": sum(recent) / max(1, len(recent)),
                    "s_per_step_mean": sum(step_times[skip:]) / max(1, len(step_times) - skip),
                    "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30,
                    "state_gb": optimizer_state_gb(),
                })

            # save checkpoint by save_every
            if local_step > args.gradient_accumulation and update_step % args.save_every == 0 and global_rank == 0:
                current_model_directory = f"{os.path.join(args.general_save_dir, args.save_dir)}/"
                logger.info(f"Saving model and optimizer to {current_model_directory}, update step {update_step}")
                os.makedirs(os.path.join(args.general_save_dir, args.save_dir), exist_ok=True)
                if args.single_gpu:
                    model.save_pretrained(current_model_directory, max_shard_size='100GB')
                else:
                    model.module.save_pretrained(current_model_directory, max_shard_size='100GB')

                optimizer_checkpoint = {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "update_step": update_step,
                    "global_step": global_step,
                    "config": run_config,
                    "wandb": wandb.run.dir,
                    "dtype": args.dtype,
                }
                if args.optimizer == "badam":
                    optimizer_checkpoint["active_param_prefixs"] = optimizer.active_param_prefixs
                torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

                training_state_checkpoint = {
                    "global_step": global_step,
                    "update_step": update_step,
                    "tokens_seen": tokens_seen,
                    "tokens_seen_before": tokens_seen_before,
                    "update_time": update_time,
                    "seed_for_shuffle": seed_for_shuffle,
                }
                with open(f"{current_model_directory}/training_state.json", "w") as f:
                    json.dump(training_state_checkpoint, f, indent=4)
                    
                # save wandb related info
                wandb_info = {
                    "wandb_id": wandb.run.id,
                }
                with open(f"{os.path.join(args.general_save_dir, args.save_dir)}/wandb.json", "w") as f:
                    json.dump(wandb_info, f, indent=4)

            lr = optimizer.param_groups[0]["lr"]
            tokens_in_update = tokens_seen - tokens_seen_before
            tokens_seen_before = tokens_seen
            batches_in_update = args.gradient_accumulation * world_size
            
            if global_rank == 0:
                wandb.log({
                    "tokens_seen": tokens_seen,
                    "train/loss": loss.item(),  # last micro-batch of the step
                    "train/lr": lr,
                    "perf/s_per_step": step_times[-1],
                    "perf/tokens_per_s": tokens_in_update / step_times[-1],
                    "mem/peak_gb": torch.cuda.max_memory_allocated(device) / 2**30,
                    },
                    step=update_step,
                )
            update_time = time.time()

    # ##############################
    # END of training loop
    # ##############################
    logger.info("Training finished")
    if global_rank == 0: pbar.close()
    
    # Final evaluation
    if args.run_final_eval:
        logger.info("Running final evaluation")
        model.eval()
        total_loss, evaluated_on_tokens, stable_rank_dict = evaluate_model(
            model, preprocess_batched, pad_idx, global_rank, world_size, device, args.eval_batch_size
        )

        if global_rank == 0:
            logger.info(f"Final eval loss: {total_loss}")
        log_metrics({
            "final": True,
            "update_step": update_step,
            "tokens_seen": tokens_seen,
            "val_loss": total_loss,
            "val_tokens": evaluated_on_tokens,
            "s_per_step_mean": sum(step_times[1:]) / max(1, len(step_times) - 1),
            "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30,
            "state_gb": optimizer_state_gb(),
        })

    current_model_directory = f"{os.path.join(args.general_save_dir, args.save_dir)}/"
    if global_rank == 0 and args.save_final:
        logger.info(f"Saving model and optimizer to {current_model_directory}, update step {update_step}")
        os.makedirs(os.path.join(args.general_save_dir, args.save_dir), exist_ok=True)
        if args.single_gpu:
            model.save_pretrained(current_model_directory, max_shard_size='100GB')
        else:
            model.module.save_pretrained(current_model_directory, max_shard_size='100GB')

        optimizer_checkpoint = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "update_step": update_step,
            "global_step": global_step,
            "config": run_config,
            "wandb": wandb.run.dir,
            "dtype": args.dtype,
        }
        if args.optimizer == "badam":
            optimizer_checkpoint["active_param_prefixs"] = optimizer.active_param_prefixs
        torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

        training_state_checkpoint = {
            "global_step": global_step,
            "update_step": update_step,
            "tokens_seen": tokens_seen,
            "tokens_seen_before": tokens_seen_before,
            "update_time": update_time,
            "seed_for_shuffle": seed_for_shuffle,
        }

        with open(f"{current_model_directory}/training_state.json", "w") as f:
            json.dump(training_state_checkpoint, f, indent=4)
            
        # save wandb related info
        wandb_info = {
            "wandb_id": wandb.run.id,
        }
        with open(f"{os.path.join(args.general_save_dir, args.save_dir)}/wandb.json", "w") as f:
            json.dump(wandb_info, f, indent=4)

    if global_rank == 0:
        wandb.finish()
    logger.info("Script finished successfully")
    print(f"Rank {global_rank} finished successfully")


if __name__ == "__main__":
    print("Starting script")
    args = parse_args(None)
    main(args)
