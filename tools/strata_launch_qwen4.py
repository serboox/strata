"""Start the Strata server with Qwen4-35B-A3B (GGUF architecture qwen4exp): the engine's arguments, the tokenizer pack and a temperature limit."""
import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from serve.cpucap import MAX_MHZ, MIN_MHZ  # noqa: E402
from serve.gpucap import MAX_MHZ as GPU_MAX_MHZ  # noqa: E402
from serve.gpucap import MIN_MHZ as GPU_MIN_MHZ  # noqa: E402
from strata_launch import DEFAULT_CPU_MAX_MHZ, EXPERTS_USED_ENV, MODEL_EXPERTS_USED, RESIDENT_EXPERTS_RESERVE_MIB, iq_kernel_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "qwen4-35b-a3b"
MODEL_FILE = MODEL_DIR / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"   # the second shard (the n-gram table) is found beside it
# tools/requant_dense.py --to q4_K --groups all; the second shard of both files is a hard link of the original's (the table is the same)
DENSE_Q4K_FILE = MODEL_DIR / "Qwen4-35B-A3B-d4-00001-of-00002.gguf"
IQ4_XS_DENSE_Q4K_FILE = MODEL_DIR / "Qwen4-35B-A3B-UD-IQ4_XS-d4-00001-of-00002.gguf"   # Unsloth's UD-IQ4_XS file, dense Q4_K
MODEL_NAME = "qwen4-35b-a3b"
ARCH = "qwen4exp"
DEFAULT_MAX_TEMP_C = 70.0
DEFAULT_CONTEXT = 8192
# measured on 5 December 2026 (docs/qwen4-speed-backlog.html): under a 2.0-2.1 GHz cap the engine never pauses, 4 workers beat 2 and 6,
# one draft beats two (the second is accepted in about half of the steps), and a chunk of 1024 reads prompts 3.3 times faster than 256
DEFAULT_POOL_WORKERS = 4
DEFAULT_DRAFTS = 1
DEFAULT_CHUNK = 1024
DEFAULT_GPU_MAX_MHZ = 1000.0   # measured: sustained generation 17-22 tok/s with the card free, 28 with this limit
# what the model card advises; the engine drafts with the MTP block only for greedy requests
GREEDY_SAMPLING = {"temperature": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}


def default_model_file() -> Path:
    """The file served when --model is not given: the UD-IQ4_XS file with dense Q4_K (measured 18-23% faster than the UD-Q4_K_XL file
    with dense Q4_K at the same quality within the noise of the test), else that one, else the original, whose Q8_0 dense tensors leave
    no VRAM for resident experts on a 4 GiB card."""
    for candidate in (IQ4_XS_DENSE_Q4K_FILE, DENSE_Q4K_FILE):
        if candidate.exists():
            return candidate
    return MODEL_FILE


def engine_args(args) -> list:
    return ["--native", str(args.model), "--max-context", str(args.context), "--chunk", str(args.chunk), "--mmq-group", "16", "--att-scores", "4",
            "--kv", "q8", "--experts", "mapped", "--stream-io", "buffered", "--mtp", str(args.mtp), "--pool-workers", str(args.pool_workers),
            "--vram-reserve", str(args.vram_reserve)]


def strip_training_tags(template: Path) -> None:
    """The model's chat template marks the assistant text with `{% generation %}` blocks, a Hugging Face training tag that jinja2 does not know."""
    text = template.read_text(encoding="utf-8")
    cleaned = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", text)
    if cleaned != text:
        template.write_text(cleaned, encoding="utf-8")


def ensure_tokenizer_pack(model_file: Path) -> None:
    tokenizer_dir = MODEL_DIR / "pack" / "tokenizer"
    if not (tokenizer_dir / "vocab.json").exists():
        subprocess.run([sys.executable, str(ROOT / "tools" / "strata_tokenizer.py"), "--gguf", str(model_file), "--out", str(MODEL_DIR / "pack")], check=True)
    if (tokenizer_dir / "chat_template.jinja").exists():
        strip_training_tags(tokenizer_dir / "chat_template.jinja")


def build_config(args) -> dict:
    config = {"exe": "build/strata-q36", "args": engine_args(args), "cwd": str(ROOT),
              "tokenizer": str(MODEL_DIR / "pack" / "tokenizer"), "model_name": MODEL_NAME, "arch": ARCH,
              "log": str(ROOT / "logs" / "strata-qwen4.log"), "host": "127.0.0.1", "port": args.port}
    if args.sampling == "greedy":
        config["sampling"] = GREEDY_SAMPLING
    thermal = {}
    if args.max_temp > 0:
        thermal["max_temp_c"] = args.max_temp
    if args.cpu_max_mhz > 0:
        thermal["cpu_max_mhz"] = args.cpu_max_mhz
    if args.gpu_max_mhz > 0:
        thermal["gpu_max_mhz"] = args.gpu_max_mhz
    if thermal:
        config["thermal"] = thermal
    kernel_env = iq_kernel_env("auto", args.model)   # the AVX-512 i-quant kernels, for files whose experts are IQ3_S or IQ4_XS
    env = dict(kernel_env or {})
    if args.experts_used is not None:
        env[EXPERTS_USED_ENV] = str(args.experts_used)
    if env:
        config["env"] = env
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="first shard of the GGUF to serve, inside the model folder (default: the UD-IQ4_XS file with dense Q4_K "
                                                   "made with tools/requant_dense.py when it exists, else the UD-Q4_K_XL file with dense Q4_K, else the original)")
    parser.add_argument("--vram-reserve", type=int, default=RESIDENT_EXPERTS_RESERVE_MIB, metavar="MIB",
                        help="VRAM the expert placement leaves free (default: %(default)s); the engine's own 768 MiB leaves resident experts no room on a 4 GiB card")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK,
                        help="prompt chunk in rows (default: %(default)s): a bigger chunk reads prompts faster and leaves fewer experts resident in the 4 GiB of VRAM "
                             "(7 per layer at 1024, 11 at 256), which makes generation about 3%% slower")
    parser.add_argument("--mtp", type=int, default=DEFAULT_DRAFTS, help="MTP drafts per step (default: %(default)s; 0: none)")
    parser.add_argument("--pool-workers", type=int, default=DEFAULT_POOL_WORKERS, help="CPU expert worker threads (default: %(default)s)")
    parser.add_argument("--sampling", choices=["card", "greedy"], default="card")
    parser.add_argument("--max-temp", type=float, default=DEFAULT_MAX_TEMP_C, help="pause the engine at this CPU or GPU temperature in C (0: no limit)")
    parser.add_argument("--cpu-max-mhz", type=float, default=DEFAULT_CPU_MAX_MHZ, metavar="MHZ",
                        help="hold every CPU at or below this frequency while the server runs and put it back at exit (default: %(default)g; 0: no cap); "
                             "a steady cap avoids the pauses of the temperature limit")
    parser.add_argument("--gpu-max-mhz", type=float, default=DEFAULT_GPU_MAX_MHZ, metavar="MHZ",
                        help="limit the card's graphics clock while the server runs and put it back at exit (default: %(default)g; 0: no limit); "
                             "needs the passwordless helper hw-tune-root, otherwise the limit is skipped")
    parser.add_argument("--experts-used", type=int, default=None, metavar="N",
                        help="route each token through its N best experts of 8 (default: all 8); measured 7: about 4 percent faster, KLD 0.072 against 0.062; "
                             "6: about 8 percent faster, KLD 0.111")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.vram_reserve < 0:
        parser.error(f"--vram-reserve must not be negative, not {args.vram_reserve}")
    if args.pool_workers < 1:
        parser.error(f"--pool-workers must be at least 1, not {args.pool_workers}")
    if not (args.cpu_max_mhz == 0 or MIN_MHZ <= args.cpu_max_mhz <= MAX_MHZ):
        parser.error(f"--cpu-max-mhz must be 0 (off) or from {MIN_MHZ:g} to {MAX_MHZ:g} MHz, not {args.cpu_max_mhz:g}")
    if not (args.gpu_max_mhz == 0 or (math.isfinite(args.gpu_max_mhz) and GPU_MIN_MHZ < args.gpu_max_mhz <= GPU_MAX_MHZ)):
        parser.error(f"--gpu-max-mhz must be 0 (off) or above {GPU_MIN_MHZ:g} up to {GPU_MAX_MHZ:g} MHz, not {args.gpu_max_mhz:g}")
    if args.experts_used is not None and not 1 <= args.experts_used <= MODEL_EXPERTS_USED:
        parser.error(f"--experts-used must be from 1 to {MODEL_EXPERTS_USED}, not {args.experts_used}")
    if args.model is None:
        args.model = default_model_file()
    else:
        args.model = args.model.expanduser().resolve()
        if MODEL_DIR.resolve() not in args.model.parents:
            parser.error(f"--model must be a file inside {MODEL_DIR}: the tokenizer there belongs to this model")
    for path in (ROOT / "build" / "strata-q36", args.model):
        if not path.exists():
            print(f"strata-launch-qwen4: {path} does not exist", file=sys.stderr)
            return 1
    ensure_tokenizer_pack(args.model)
    run_dir = ROOT / "run"
    run_dir.mkdir(exist_ok=True)
    config_path = run_dir / "qwen4-config.json"
    config_path.unlink(missing_ok=True)
    config_path.write_text(json.dumps(build_config(args), indent=1) + "\n", encoding="utf-8")
    command = [str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(config_path),
               "--port", str(args.port)]
    print(f"strata-launch-qwen4: {args.model.name}, context {args.context}, chunk {args.chunk}, drafts {args.mtp}, workers {args.pool_workers}, port {args.port}, "
          f"temperature limit {args.max_temp:g} C" + (f", cpu cap {args.cpu_max_mhz:g} MHz" if args.cpu_max_mhz else "") + (f", gpu clock {args.gpu_max_mhz:g} MHz" if args.gpu_max_mhz else ""), file=sys.stderr)
    if args.dry_run:
        print(" ".join(command))
        return 0
    os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
