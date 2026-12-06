import atexit
import shutil
import subprocess
from typing import Callable, Optional

HELPER = "/usr/local/sbin/hw-tune-root"
MIN_MHZ, MAX_MHZ = 300.0, 5000.0
FLOOR_MHZ = 300
COMMAND_TIMEOUT_S = 15


def say(message: str) -> None:
    print(message, flush=True)


class GpuCap:
    """Locks the card's graphics clock below its boost for the life of the server: the card is a large part of the heat, and a
    steadier clock keeps long generations from collapsing at the temperature limit. It runs the passwordless root helper and
    never asks for a password: without the helper the cap is skipped with a message."""

    def __init__(self, max_mhz: float, log: Callable[[str], None] = say, helper: str = HELPER):
        self.max_mhz = int(max_mhz)
        self.log = log
        self.helper = helper
        self.active = False
        self.timed_out = False

    def _run(self, *arguments: str) -> Optional[str]:
        """None when the helper ran, else why not."""
        sudo = shutil.which("sudo")
        if sudo is None:
            return "sudo is not installed"
        try:
            done = subprocess.run([sudo, "-n", self.helper, *arguments], capture_output=True, text=True, timeout=COMMAND_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired as error:
            self.timed_out = True
            return str(error)
        except OSError as error:
            return str(error)
        if done.returncode != 0:
            return (done.stderr or done.stdout).strip() or f"exit code {done.returncode}"
        return None

    def start(self) -> None:
        self.timed_out = False
        error = self._run("gpu-lock", str(FLOOR_MHZ), str(self.max_mhz))
        if error is not None:
            self.log(f"[strata] gpu cap: not applied ({error})")
            if self.timed_out:   # the helper may have applied the lock before it hung: the exit hook still resets it
                self.active = True
                atexit.register(self.stop)
            return
        self.active = True
        atexit.register(self.stop)
        self.log(f"[strata] gpu cap: graphics clock limited to {self.max_mhz} MHz")

    def stop(self) -> None:
        if not self.active:
            return
        error = self._run("gpu-reset")
        if error is not None:
            self.log(f"[strata] gpu cap: the clock limit could not be removed ({error}); run: sudo nvidia-smi -rgc")
            return
        self.active = False


def create(cfg: Optional[dict], log: Callable[[str], None] = say, helper: str = HELPER) -> Optional[GpuCap]:
    """The cap for the config's "thermal" block (key "gpu_max_mhz"), or None when it is absent or 0."""
    value = (cfg or {}).get("gpu_max_mhz")
    if value is None or value == 0:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not MIN_MHZ < value <= MAX_MHZ:
        raise ValueError(f'"thermal.gpu_max_mhz" must be 0 (off) or a number above {MIN_MHZ:.0f} up to {MAX_MHZ:.0f}, not {value!r}')
    return GpuCap(float(value), log=log, helper=helper)
