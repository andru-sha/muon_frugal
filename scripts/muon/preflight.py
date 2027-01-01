#!/usr/bin/env python
"""
Preflight check of a training server before launching the FRUGAL-Muon grid.

  python scripts/muon/preflight.py                         # full check (downloads Qwen2.5-0.5B, ~1 GB)
  python scripts/muon/preflight.py --skip_train_step       # no GPU forward/backward
  python scripts/muon/preflight.py --micro_batch_size 64   # check that this micro batch fits in memory

Prints OK / WARN / FAIL per item and a summary; exit code 1 if anything FAILed.
"""
import argparse
import importlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

RESULTS = []
COLOR = {"OK": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m", "SKIP": "\033[90m"}


def report(name, status, detail=""):
    RESULTS.append((name, status, detail))
    c = COLOR.get(status, "") if sys.stdout.isatty() else ""
    e = "\033[0m" if c else ""
    print(f"{c}[{status:4}]{e} {name}: {detail}", flush=True)


def check(name):
    """Decorator: run a check, turn exceptions into FAIL with a short message."""
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            try:
                return fn(*a, **k)
            except Exception as ex:  # noqa
                msg = f"{type(ex).__name__}: {str(ex).splitlines()[0][:300] if str(ex) else ''}"
                report(name, "FAIL", f"{msg} ({time.time() - t0:.1f}s)")
                if os.environ.get("PREFLIGHT_DEBUG"):
                    traceback.print_exc()
                return None
        return run
    return deco


def human(nbytes):
    return f"{nbytes / 2**30:.1f} GB"


# ----------------------------------------------------------------------------- checks
@check("python / libraries")
def check_libs():
    need = {"torch": "2.1", "transformers": "4.37", "datasets": "2.14", "numpy": None, "pandas": None,
            "matplotlib": None, "loguru": None, "safetensors": None, "tqdm": None, "wandb": None}
    try:
        from packaging.version import Version
    except ImportError:
        Version = lambda v: tuple(int(x) for x in v.split(".")[:2] if x.isdigit())
    bad, vers = [], []
    for mod, minv in need.items():
        try:
            m = importlib.import_module(mod)
            v = getattr(m, "__version__", "?")
            vers.append(f"{mod} {v}")
            if minv and Version(v.split("+")[0]) < Version(minv):
                bad.append(f"{mod} {v} < {minv}")
        except ImportError:
            bad.append(f"{mod} missing")
    detail = f"python {sys.version.split()[0]}; " + ", ".join(vers)
    if not bad:
        try:
            from transformers import Qwen2ForCausalLM  # noqa: F401  (Qwen2 support)
        except ImportError:
            bad.append("transformers has no Qwen2 (upgrade transformers)")
    if bad:
        report("python / libraries", "FAIL", "; ".join(bad) + " | " + detail)
    else:
        report("python / libraries", "OK", detail)


@check("project code imports")
def check_code():
    from frugal import FrugalMuon, prepare_proj_params  # noqa: F401
    from utils import training_utils, args_utils  # noqa: F401
    report("project code imports", "OK", "frugal.FrugalMuon, utils.training_utils")


@check("GPU / CUDA")
def check_gpu():
    import torch
    if not torch.cuda.is_available():
        report("GPU / CUDA", "FAIL", f"torch {torch.__version__} sees no CUDA device "
               f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
        return False
    n = torch.cuda.device_count()
    parts = []
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        parts.append(f"{i}: {p.name}, {human(total)} total, {human(free)} free, sm{p.major}{p.minor}")
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        y = x @ x
    torch.cuda.synchronize()
    tflops = 20 * 2 * 4096**3 / (time.time() - t0) / 1e12
    status = "OK" if torch.cuda.is_bf16_supported() else "WARN"
    report("GPU / CUDA", status, f"{n} GPU(s), CUDA {torch.version.cuda}, bf16 "
           f"{'yes' if torch.cuda.is_bf16_supported() else 'NO'}, bf16 matmul ~{tflops:.0f} TFLOPS | " + " | ".join(parts))
    check_device_order()
    busy = [i for i in range(n) if torch.cuda.mem_get_info(i)[0] < 0.8 * torch.cuda.mem_get_info(i)[1]]
    if busy:
        report("GPU occupancy", "WARN", f"GPUs {busy} have >20% memory used by other processes (nvidia-smi)")
    return True


def check_device_order():
    """torch device i must be nvidia-smi GPU i, otherwise --gpus / NEED_MB pick the wrong card."""
    import torch
    order = os.environ.get("CUDA_DEVICE_ORDER", "FASTEST_FIRST (default)")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        smi = {int(l.split(",")[0]): l.split(",")[1].strip().lower() for l in out}
    except Exception as ex:
        report("GPU numbering vs nvidia-smi", "WARN", f"cannot run nvidia-smi: {ex}")
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        report("GPU numbering vs nvidia-smi", "WARN", f"CUDA_VISIBLE_DEVICES={visible} is set; unset it to compare")
        return
    mism = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        bus = getattr(p, "pci_bus_id", None)
        if bus is None:
            report("GPU numbering vs nvidia-smi", "WARN" if len(smi) == torch.cuda.device_count() else "FAIL",
                   f"torch sees {torch.cuda.device_count()} GPU(s), nvidia-smi lists {len(smi)}; torch gives no PCI ids. "
                   "Pick GPUs by torch index: python scripts/muon/gpu_free.py")
            return
        torch_bus = f"{getattr(p, 'pci_domain_id', 0):08x}:{bus:02x}:{getattr(p, 'pci_device_id', 0):02x}"
        if i in smi and not smi[i].startswith(torch_bus):
            mism.append(f"torch {i}={torch_bus} vs nvidia-smi {i}={smi[i]}")
    if mism:
        report("GPU numbering vs nvidia-smi", "FAIL", f"CUDA_DEVICE_ORDER={order}: " + "; ".join(mism) +
               " -> GPU choice uses torch indices (scripts/muon/gpu_free.py), not nvidia-smi")
    else:
        report("GPU numbering vs nvidia-smi", "OK",
               f"torch order matches nvidia-smi (CUDA_DEVICE_ORDER={order})")


@check("NCCL / torchrun")
def check_nccl():
    import torch
    import torch.distributed as dist
    if shutil.which("torchrun") is None:
        report("NCCL / torchrun", "FAIL", "torchrun not on PATH (activate the env that has torch)")
        return
    if not torch.cuda.is_available():
        report("NCCL / torchrun", "SKIP", "no GPU")
        return
    if not dist.is_nccl_available():
        report("NCCL / torchrun", "FAIL", "torch built without NCCL")
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1")
    dist.init_process_group("nccl", rank=0, world_size=1)
    t = torch.ones(1, device="cuda")
    dist.all_reduce(t)
    torch.cuda.synchronize()
    dist.destroy_process_group()
    for k in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        os.environ.pop(k, None)
    report("NCCL / torchrun", "OK", f"torchrun at {shutil.which('torchrun')}, NCCL {torch.cuda.nccl.version()}, "
           "single-process all_reduce works")


def check_dir(name, path, need_gb):
    try:
        os.makedirs(path, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".preflight_", delete=True) as f:
            f.write(b"x" * 1024)
            f.flush()
        free = shutil.disk_usage(path).free
        status = "OK" if free >= need_gb * 2**30 else "WARN"
        report(name, status, f"{path} writable, {human(free)} free" +
               ("" if status == "OK" else f" (want >= {need_gb} GB)"))
        return True
    except Exception as ex:
        report(name, "FAIL", f"{path}: {type(ex).__name__}: {ex}")
        return False


def hf_home():
    if os.environ.get("HF_HOME"):
        return os.environ["HF_HOME"]
    return os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "huggingface")


@check("network: huggingface hub")
def check_network():
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    proxy = {k: os.environ[k] for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy") if k in os.environ}
    t0 = time.time()
    req = urllib.request.Request(f"{endpoint}/api/models/Qwen/Qwen2.5-0.5B", headers={"User-Agent": "preflight"})
    with urllib.request.urlopen(req, timeout=20) as r:
        code = r.status
    extra = []
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("HF_DATASETS_OFFLINE") == "1":
        extra.append("HF_HUB_OFFLINE / HF_DATASETS_OFFLINE is set: downloads and C4 streaming will fail")
    tok = os.environ.get("HF_TOKEN") or os.path.exists(os.path.join(hf_home(), "token"))
    if not tok:
        extra.append("no HF token (fine for public Qwen/C4, but anonymous requests are rate-limited)")
    report("network: huggingface hub", "WARN" if extra else "OK",
           f"{endpoint} HTTP {code} in {time.time() - t0:.1f}s" + (f", proxy {list(proxy)}" if proxy else "") +
           ("; " + "; ".join(extra) if extra else ""))


@check("model + tokenizer download")
def check_model(model_name):
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
    import torch
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    cfg = AutoConfig.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    n = sum(p.numel() for p in model.parameters())
    report("model + tokenizer download", "OK",
           f"{model_name}: {cfg.model_type}, {cfg.num_hidden_layers} layers, hidden {cfg.hidden_size}, "
           f"{n / 1e6:.0f}M params, vocab {len(tok)}, pad={tok.pad_token!r}, eos={tok.eos_token!r} "
           f"({time.time() - t0:.0f}s, cache {hf_home()})")
    return tok, model


@check("C4 streaming")
def check_c4(tok, n_docs, seq_len):
    import datasets
    out = []
    for split in ("train", "validation"):
        t0 = time.time()
        ds = datasets.load_dataset("allenai/c4", "en", split=split, streaming=True).shuffle(seed=42)
        it = iter(ds)
        first = next(it)
        t_first = time.time() - t0
        texts = [first["text"]] + [next(it)["text"] for _ in range(n_docs - 1)]
        dt = time.time() - t0
        n_tok = sum(len(x) for x in tok(texts, max_length=seq_len, truncation=True)["input_ids"]) if tok else 0
        out.append(f"{split}: first doc {t_first:.1f}s, {n_docs} docs in {dt:.1f}s "
                   f"({n_docs / dt:.0f} docs/s, ~{n_tok / dt / 1e3:.0f}K tok/s at seq {seq_len})")
        rate = n_docs / dt
    # B=1024 at ~1 s/step needs ~1024 docs/s; the train dataloader uses several workers, so a single-stream
    # rate well below that is only a warning
    status = "OK" if rate > 200 else "WARN"
    report("C4 streaming", status, " | ".join(out) +
           ("" if status == "OK" else " | slow single stream: dataloader may bottleneck large B, use --workers 8+"))


@check("forward/backward + FrugalMuon step")
def check_train_step(model, micro_bs, seq_len, vocab):
    import torch
    from frugal import FrugalMuon, prepare_proj_params
    model = model.cuda().train()
    model.config.use_cache = False
    x = torch.randint(0, vocab, (micro_bs, seq_len), device="cuda")
    lines = []
    for lmo, density in (("split", 0.25), ("shared", 0.25), ("split", 1.0)):
        opt = FrugalMuon(prepare_proj_params(model), lr=1e-8, density=density, update_gap=200, lmo=lmo)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss {loss.item()} ({lmo}, p={density})")
        st = opt.state_bytes()["total"]
        lines.append(f"{lmo} p={density}: loss {loss.item():.3f}, step1 {times[0]:.2f}s (SVD), "
                     f"then {sum(times[1:]) / 2:.2f}s/micro-step, peak {human(torch.cuda.max_memory_allocated())}, "
                     f"state {human(st)}")
        del opt
    report("forward/backward + FrugalMuon step", "OK", f"micro batch {micro_bs}x{seq_len} | " + " | ".join(lines))


@check("wandb login")
def check_wandb():
    import wandb
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        try:
            key = wandb.Api(timeout=20).api_key
        except Exception:
            key = None
    if not key:
        report("wandb login", "WARN", "not logged in: run `wandb login` (key from https://wandb.ai/authorize) "
               "or export WANDB_API_KEY; only needed with run_grid.py --wandb")
        return
    user = wandb.Api(timeout=20).viewer
    name = getattr(user, "username", None) or getattr(user, "entity", None) or "?"
    try:
        from torchrun_main import _wandb_base_url
        host = _wandb_base_url()
    except Exception:
        host = os.environ.get("WANDB_BASE_URL", "?")
    report("wandb login", "OK", f"host {host}, logged in as {name}, default entity {getattr(user, 'entity', '?')}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--results_dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--micro_batch_size", type=int, default=128)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--c4_docs", type=int, default=2000)
    ap.add_argument("--skip_model", action="store_true", help="skip model download and the train step")
    ap.add_argument("--skip_c4", action="store_true")
    ap.add_argument("--skip_train_step", action="store_true")
    a = ap.parse_args()

    print(f"preflight on {socket.gethostname()} | repo {ROOT}\n", flush=True)
    check_libs()
    check_code()
    gpu_ok = check_gpu()
    check_nccl()
    check_dir("write: HF cache (HF_HOME)", hf_home(), need_gb=5)
    check_dir("write: results dir", a.results_dir, need_gb=5)
    check_dir("write: checkpoints dir", os.path.join(ROOT, "checkpoints"), need_gb=5)
    check_network()
    check_wandb()

    tok = model = None
    if a.skip_model:
        report("model + tokenizer download", "SKIP", "--skip_model")
    else:
        res = check_model(a.model)
        if res:
            tok, model = res
    if a.skip_c4:
        report("C4 streaming", "SKIP", "--skip_c4")
    else:
        if tok is None:
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(a.model)
            except Exception:
                tok = None
        check_c4(tok, a.c4_docs, a.seq_len)
    if a.skip_train_step or a.skip_model:
        report("forward/backward + FrugalMuon step", "SKIP", "skipped by flag")
    elif not gpu_ok or model is None:
        report("forward/backward + FrugalMuon step", "SKIP", "needs GPU and the model")
    else:
        check_train_step(model, a.micro_batch_size, a.seq_len, len(tok) if tok else 32000)

    n_fail = sum(s == "FAIL" for _, s, _ in RESULTS)
    n_warn = sum(s == "WARN" for _, s, _ in RESULTS)
    print("\n" + "=" * 70)
    for name, s, _ in RESULTS:
        print(f"  {s:4}  {name}")
    print("=" * 70)
    print("READY to launch the grid" if n_fail == 0 else f"NOT READY: {n_fail} FAIL", f"({n_warn} WARN)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
