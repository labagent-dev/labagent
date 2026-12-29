"""Runs INSIDE the container (its text is passed to python3 -c): every GPU multiplies matrices for BURN_MINUTES while most of its memory holds a
pattern. The same product is computed again and again, so a result that differs by one bit is a hardware error, and so is a changed pattern.
With more than one GPU, each also sends data to the next one all the time: chips and links get hot together, as in real work.
One JSON object per line on stdout. The last is {"done": true}. BURN_CPU=N (N made-up GPUs), BURN_SIZE and BURN_EVERY are for tests without a GPU."""
import json
import os
import subprocess
import sys
import threading
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # makes a repeated product give the same bits
import torch  # noqa: E402

SECONDS = float(os.environ["BURN_MINUTES"]) * 60
FILL = float(os.environ.get("BURN_MEMORY", "0.85"))
SIZE = int(os.environ.get("BURN_SIZE", "8192"))
EVERY = float(os.environ.get("BURN_EVERY", "10"))
CPU = int(os.environ.get("BURN_CPU") or 0)
PATTERNS = (0x55555555, -0x55555556)                            # 0101... and its opposite, as signed 32-bit numbers
failed, stop, lock = [], threading.Event(), threading.Lock()


def say(**k):
    with lock:
        print(json.dumps(k), flush=True)


def burn(i, began):
    dev = torch.device("cpu") if CPU else torch.device("cuda", i)
    sync = (lambda: None) if CPU else (lambda: torch.cuda.synchronize(dev))
    gen = torch.Generator(device=dev).manual_seed(i)
    a, b = (torch.randn(SIZE, SIZE, device=dev, generator=gen) for _ in range(2))
    want, got = a @ b, torch.empty(SIZE, SIZE, device=dev)
    blocks, turn, room = [], 0, 64 * 2 ** 20 if CPU else int(torch.cuda.mem_get_info(dev)[0] * FILL)
    step = min(2 ** 28, room // 4)                              # 1 GB blocks of 4-byte numbers
    while (len(blocks) + 1) * step * 4 <= room:
        blocks.append(torch.full((step,), PATTERNS[0], dtype=torch.int32, device=dev))
    say(gpu=i, start=True, memory_gb=round(len(blocks) * step * 4 / 1e9, 1))
    while time.monotonic() - began < SECONDS and not stop.is_set():
        bad, n = torch.zeros((), dtype=torch.int64, device=dev), 0
        sync()
        t = time.monotonic()
        while time.monotonic() - t < EVERY and time.monotonic() - began < SECONDS:
            for _ in range(8):
                torch.matmul(a, b, out=got)
                bad += (got != want).any()
            sync()
            n += 8
        took = time.monotonic() - t
        bad_blocks = sum(int((x != PATTERNS[turn]).any()) for x in blocks)
        turn = 1 - turn
        for x in blocks:
            x.fill_(PATTERNS[turn])
        say(gpu=i, t=round(time.monotonic() - began, 1), tflops=round(2 * SIZE ** 3 * n / took / 1e12, 3) if n else None, products=n,
            bad_products=int(bad), bad_memory_blocks=bad_blocks)


def send(i, j, began):
    """Copy a pattern from GPU i to GPU j until the time is up, on streams of its own so the matrix math goes on, and look at every copy."""
    n = 2 ** 20 if CPU else 2 ** 26                             # 256 MB
    src, dst = (torch.device("cpu") if CPU else torch.device("cuda", d) for d in (i, j))
    a, b = torch.full((n,), PATTERNS[0], dtype=torch.int32, device=src), torch.zeros(n, dtype=torch.int32, device=dst)
    lanes = [] if CPU else [torch.cuda.Stream(src), torch.cuda.Stream(dst)]
    if not CPU:
        torch.cuda.synchronize(src)
        torch.cuda.synchronize(dst)
        torch.cuda.set_stream(lanes[1])
        torch.cuda.set_stream(lanes[0])
    while time.monotonic() - began < SECONDS and not stop.is_set():
        copied, bad, took, t0 = 0, 0, 0.0, time.monotonic()
        while time.monotonic() - t0 < EVERY and time.monotonic() - began < SECONDS:
            t = time.monotonic()
            for _ in range(8):
                b.copy_(a, non_blocking=True)
            for s in lanes:
                s.synchronize()
            took += time.monotonic() - t
            copied += 8
            bad += int((b != PATTERNS[0]).any())
            b.zero_()
        say(gpu=i, to=j, copy_gb_s=round(copied * n * 4 / 1e9 / took, 2) if took else None, bad_copies=bad)


def guarded(work, i, *rest):
    try:
        work(i, *rest)
    except Exception as e:                                      # an uncorrectable memory error or a lost GPU arrives as an exception
        failed.append(i)
        say(gpu=i, error=f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")


def watch():
    """Heat, power, clock and the reasons for a lower clock. That field was renamed in driver 535. What a GPU does not report is None."""
    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    for field in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        while not stop.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=index,power.draw,temperature.gpu,clocks.sm," + field + ",power.limit,temperature.memory,fan.speed", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, encoding="utf-8", timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                return
            if r.returncode:
                break
            for line in r.stdout.splitlines():
                w = [x.strip() for x in line.split(",")]
                try:
                    say(gpu=int(w[0]), watts=float(w[1]), celsius=float(w[2]), mhz=float(w[3]), reasons=int(w[4], 16),
                        t=round(time.monotonic() - start, 1), limit_watts=num(w[5]), memory_celsius=num(w[6]), fan_pct=num(w[7]))
                except (IndexError, ValueError):
                    pass
            stop.wait(EVERY)


count = CPU if CPU else torch.cuda.device_count()
if not count:
    say(error="PyTorch finds no GPU")
    sys.exit(1)
start = time.monotonic()
workers = [threading.Thread(target=guarded, args=(burn, i, start)) for i in range(count)]
if count > 1:
    workers += [threading.Thread(target=guarded, args=(send, i, (i + 1) % count, start)) for i in range(count)]
threading.Thread(target=watch, daemon=True).start()
for w in workers:
    w.start()
for w in workers:
    w.join()
stop.set()
say(done=True, gpus=count, seconds=round(time.monotonic() - start))
sys.exit(1 if failed else 0)
