"""Start the Strata server with Qwen4-35B-A3B (GGUF architecture qwen4exp): the engine's arguments, the tokenizer pack and a temperature limit."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strata_launch import RESIDENT_EXPERTS_RESERVE_MIB  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "qwen4-35b-a3b"
MODEL_FILE = MODEL_DIR / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"   # the second shard (the n-gram table) is found beside it
# tools/requant_dense.py --to q4_K --groups all; its second shard is a hard link of the original's
DENSE_Q4K_FILE = MODEL_DIR / "Qwen4-35B-A3B-d4-00001-of-00002.gguf"
MODEL_NAME = "qwen4-35b-a3b"
ARCH = "qwen4exp"
DEFAULT_MAX_TEMP_C = 70.0
DEFAULT_CONTEXT = 8192
# what the model card advises; the engine drafts with the MTP block only for greedy requests
GREEDY_SAMPLING = {"temperature": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}


def default_model_file() -> Path:
    """The file served when --model is not given: the dense Q4_K variant when it exists, else the original, whose Q8_0 dense tensors
    leave no VRAM for resident experts on a 4 GiB card."""
    return DENSE_Q4K_FILE if DENSE_Q4K_FILE.exists() else MODEL_FILE


def engine_args(model_file: Path, context: int, chunk: int, drafts: int, vram_reserve_mib: int) -> list:
    return ["--native", str(model_file), "--max-context", str(context), "--chunk", str(chunk), "--mmq-group", "16", "--att-scores", "4",
            "--kv", "q8", "--experts", "mapped", "--stream-io", "buffered", "--mtp", str(drafts), "--pool-workers", "2",
            "--vram-reserve", str(vram_reserve_mib)]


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
    config = {"exe": "build/strata-q36", "args": engine_args(args.model, args.context, args.chunk, args.mtp, args.vram_reserve), "cwd": str(ROOT),
              "tokenizer": str(MODEL_DIR / "pack" / "tokenizer"), "model_name": MODEL_NAME, "arch": ARCH,
              "log": str(ROOT / "logs" / "strata-qwen4.log"), "host": "127.0.0.1", "port": args.port}
    if args.sampling == "greedy":
        config["sampling"] = GREEDY_SAMPLING
    thermal = {}
    if args.max_temp > 0:
        thermal["max_temp_c"] = args.max_temp
    if args.cpu_max_mhz > 0:
        thermal["cpu_max_mhz"] = args.cpu_max_mhz
    if thermal:
        config["thermal"] = thermal
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="first shard of the GGUF to serve (default: the dense Q4_K variant made with tools/requant_dense.py "
                                                   "when it exists, else the original file)")
    parser.add_argument("--vram-reserve", type=int, default=RESIDENT_EXPERTS_RESERVE_MIB, metavar="MIB",
                        help="VRAM the expert placement leaves free (default: %(default)s); the engine's own 768 MiB leaves resident experts no room on a 4 GiB card")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--chunk", type=int, default=256, help="prompt chunk: the card has 4 GiB, a bigger chunk leaves no room for the buffers")
    parser.add_argument("--mtp", type=int, default=2, help="MTP drafts per step (0: none)")
    parser.add_argument("--sampling", choices=["card", "greedy"], default="card")
    parser.add_argument("--max-temp", type=float, default=DEFAULT_MAX_TEMP_C, help="pause the engine at this CPU or GPU temperature in C (0: no limit)")
    parser.add_argument("--cpu-max-mhz", type=float, default=0, help="hold every CPU at or below this frequency while the server runs (0: no cap); a steady cap avoids the pauses of the temperature limit")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.vram_reserve < 0:
        parser.error(f"--vram-reserve must not be negative, not {args.vram_reserve}")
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
    print(f"strata-launch-qwen4: {args.model.name}, context {args.context}, drafts {args.mtp}, port {args.port}, temperature limit {args.max_temp:g} C",
          file=sys.stderr)
    if args.dry_run:
        print(" ".join(command))
        return 0
    os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
