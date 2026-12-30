# Benchmark a GPU machine: health check, burn-in and LLM speed

`labagent audit TARGET --profile NAME` logs in to a GPU machine over ssh, checks it, runs a **profile** and writes a result you can publish. The same profile runs on any machine, so results compare.

```bash
labagent audit --help                                    # the built-in profiles
labagent audit demo --profile smoke                      # what is this machine? CPU, RAM, disk, network, GPU, a tiny model
labagent audit demo --profile security                   # only the security part of smoke, about a minute
labagent audit demo --profile burn                       # about an hour: does it stay healthy and cool under load?
labagent audit demo --profile llm                        # how fast does it serve language models?
labagent audit demo --profile core --provider "Example Cloud"   # 3 to 4 hours: the run to publish, with the official tools
labagent audit demo --profile smoke,burn,llm --provider "Example Cloud"   # all three, one report
labagent audit demo                                      # no profile: read only, nothing is run or downloaded
labagent audit ubuntu@203.0.113.7 --profile llm --price 0.53   # any machine; the price gives $ per 1M tokens
labagent audit demo --profile smoke --dry-run                            # print every command, log in nowhere
```

It asks before a profile that puts load on the machine (`--yes` skips the question). The machine needs a working driver, Docker and the NVIDIA Container Toolkit: `labagent audit` says what is missing. The bench does not install those.

The machine keeps its driver. From R580 on, the built-in profiles use the vLLM image for CUDA 13 (`v0.36.0`). With R525 to R575 they use the newest one for CUDA 12 (`v0.32.0-cu129`): labagent picks it, says so, and the result gets its own test id, because another vLLM version is another test. An image you name yourself is never changed.

## What it does on the machine

1. The same checks as `labagent audit` without a profile. It stops if one fails (`--force` goes on).
2. The profile's steps, in order.
3. The checks again, to find GPU errors the load caused.

It downloads the image and the model and keeps them, so the next run starts faster (`docker volume rm labagent-hf` removes the models). It starts one container, `labagent-bench`, opens no port, and removes the container at the end.

## Profiles

A profile is a YAML file. Copy a built-in one and change it:

```bash
labagent host profiles qwen3-8b > my-test.yaml
labagent audit demo --profile my-test.yaml
```

| Step | What it runs | Settings |
|---|---|---|
| `security` | Known security problems: versions, open ports, logins, leftovers. Read only | none |
| `system` | Speed of the CPU, RAM, disk, network and each GPU, and the software versions | `image`, `seconds` for each test, `disk_gb` of the test file, `network` (true or false), `cache` |
| `diag` | NVIDIA DCGM diagnostics, from NVIDIA's own container: nothing is installed on the machine | `level` 1 to 4, `image`, `timeout_min` |
| `nvbandwidth` | NVIDIA's [nvbandwidth](https://github.com/NVIDIA/nvbandwidth): CPU to GPU, inside a GPU and between GPUs. The program is the one in NVIDIA's DCGM image | `image` |
| `nccl` | `all_reduce_perf` of NVIDIA's [nccl-tests](https://github.com/NVIDIA/nccl-tests), every value checked. Needs two GPUs and driver R580, else it is skipped | `image`, `max_bytes` |
| `cmax` | SemiAnalysis's [ClusterMAX](https://github.com/SemiAnalysisAI/ClusterMAX) audit of settings and security, read only. The result is private | `version` |
| `vllm` | Serves a model with vLLM and measures it with `vllm bench serve`, NVIDIA AIPerf or both | `image`, `model`, `revision`, `client` (vllm, aiperf or both), `aiperf_image`, `gpus`, `args`, `workloads`, `concurrency`, `repeats`, `requests_per_user`, `min_requests`, `warmups`, `warmups_per_user`, `goodput` (`ttft_ms` and `tpot_ms`, with AIPerf), `seed`, `start_timeout_min`, `cache`, `needs`, `cost` (false: no price per token), `on_failure` (stop or continue) |
| `burn` | Checked matrix math on every GPU with PyTorch, and traffic between the GPUs | `image`, `minutes`, `memory` (share of GPU memory to fill, default 0.85) |
| `shell` | Your own bash script on the machine. Exit code 0 is a pass | `name`, `run`, `timeout_min` |

A profile may have several steps of one kind, for example two models. `metrics: true` records heat, power and clock during the run ([below](#metrics-prometheus-and-grafana)). `needs` (`vram_gb`, `disk_gb`) stops a run before a download that cannot fit. Inside a `vllm` step it skips only that model.

Small changes need no file:

```bash
labagent audit demo --profile qwen3-8b --model Qwen/Qwen3-4B                          # another model, same test
labagent audit demo --profile qwen3-8b --param vllm.concurrency=1,16,64 --param vllm.args.gpu-memory-utilization=0.95
```

`--model` drops the pinned revision and the size check, because they belong to the profile's own model. For a gated model set `HF_TOKEN` on your computer: it is sent over ssh to the container and is in no result file.

## Smoke: the machine itself

The `system` step takes about 3 minutes, plus the download of the image. It runs in the vLLM container; `sysbench` and `fio` are installed there, not on the machine.

| Part | How |
|---|---|
| CPU | sysbench, on one thread and on all |
| RAM | sysbench, every thread with its own 64 MB (less on a machine with little RAM), so the CPU's cache cannot hold it |
| Disk | fio with direct I/O: 1 MB blocks in order and 4 KB blocks at random, on the disk that holds the models |
| Network | 8 connections to Cloudflare (down, up) and to Hugging Face (down), 10 seconds each. On a fast link this moves several GB. Above about 10 Gbit/s the test program itself may be the limit |
| GPU | PyTorch: matrix math in 16 and 32 bit, GPU memory, both ways over PCIe, and from each GPU to the next |

For the common data-center cards the report also gives the share of NVIDIA's own peak figure ([the list](../labagent/host/specs.py), with sources), and the clock, power and limits during the matrix math. A card without confirmed figures says so. No real program reaches a peak, so use the percentages to compare machines with the same card. A card at its power limit is as fast as it is built to be. Under 50% without that limit is a warning; the 50% is labagent's own.

The tiny model shows that the driver, Docker and vLLM work together. Its runs take seconds, so `smoke` gives no cost per token (`cost: false` in the profile). Use `llm` for that.

These are measurements, not grades. A test website that refuses (too many requests) is named and is no warning. It warns when a test could not run, when a PCIe link carries less than half of what it can, and when GPUs of one machine differ by more than 10%. It fails when a GPU does not work.

## Security: private by default

`smoke` starts with it, and the `security` profile runs only that. It reads settings, changes nothing, tries no attack and contacts no machine but the one you rented.

| Part | What it looks for |
|---|---|
| Critical versions | NVIDIA Container Toolkit before 1.17.8 (CVE-2025-23266) and runc before 1.1.12 (CVE-2024-21626): a container can take over the whole machine |
| Other versions | NVIDIA driver, Container Toolkit, Docker, containerd, runc and the Ubuntu kernel, against the minimum versions of [ClusterMAX](https://clustermax.semianalysis.com/) (your computer downloads the table) |
| Updates, restart | Security updates that wait (from the machine's own package list, which may be old), and fixes that need a restart |
| Ports | What listens on the network besides ssh. A firewall at the provider cannot be seen |
| ssh | Password and root logins, and other ways to decide who may log in |
| Leftovers | ssh keys that are not on your computer, accounts with a password, login files and command history in the home folders. Files are not opened |
| Docker, BMC | Docker's control port and socket, and whether the server's management controller is visible |

An old version is normal on a rented machine, so it is not a failure. Results are:

- `fix`: a hole that lets someone take the machine over. Only these: the two critical versions above, Docker's control port open to the network, logins with an empty password, and a second account with root's power.
- `look`: only you or the provider can tell whether it is right, for example an ssh key you do not know or password logins.
- `note`: a newer version with fixes exists, or updates wait. The terminal shows one line for all of them; the details are in `security.md`.
- `ok`, or `unknown` when it could not be read.

 The findings go to the terminal, `security.md` and `security.json`, readable only by you. **They are never in `report.md` or `result.json`, and they do not fail the run.** Send `security.md` to the provider and give them time to fix it before you write about it. It is not a complete security review.

## Core: the run to publish

`core` measures one machine with the official tools, for a public comparison of one card across clouds.

| Part | Tool | Whose |
|---|---|---|
| Settings and security | ClusterMAX audit 0.3.0 | SemiAnalysis |
| GPU health | DCGM diagnostics, level 3 | NVIDIA |
| Links | nvbandwidth | NVIDIA |
| All GPUs together | NCCL tests (two GPUs or more) | NVIDIA |
| Serving two models, on one GPU | vLLM as the server, AIPerf 0.15.0 to measure | vLLM project, NVIDIA |
| CPU, RAM, disk, network, 15 minutes of checked matrix math | sysbench, fio, PyTorch | labagent's own scripts |

- **What compares.** The report has a comparison id: the exact card, how many, their power limit, ECC and the test id. Compare results only when it is the same. One machine is one sample: test more than one before you write about a cloud.
- **The load** has the shape SemiAnalysis uses in InferenceX: 8,192 tokens in and 1,024 out, 10 requests and 2 warm-ups for each user. Their lengths vary from 80% to 100% and their models are other ones, so do not put these numbers next to theirs.
- **Fast enough** is the share of requests that kept to the time limits of MLPerf Inference: 2,000 ms and 100 ms per token for the 8B model (from Llama 3.1 8B), 3,000 and 80 ms for gpt-oss-120b. The limits come from MLPerf, the test does not: **this is not an MLPerf result**.
- **ClusterMAX's audit** runs on the machine as your login user, from a temporary folder that is removed. Its list is in `clustermax.txt`, readable only by you. Many of its checks are about clusters. It is not a ClusterMAX rating, and SemiAnalysis's performance tests are not public.
- With a driver before R580 there is no NCCL test, and vLLM is an older version with another test id.

After the test labagent also compares the corrected memory errors and the PCIe replays with those before it. New ones are a warning.

## LLM: several models

`llm` measures gpt-oss-20b, Qwen3.5-9B, Qwen3.6-35B-A3B and gpt-oss-120b, each with a chat (1,024 tokens in) and a long document (8,192 in), for 1, 8 and 32 users. A model that does not fit is skipped with the reason: one 48 GB GPU gets the first three. A model that fails does not stop the others, but the run then counts as failed. The disk check counts free space only, so on a nearly full disk it also skips a model that is already there; `--force` tries it anyway. All four need about 190 GB of disk with the image.

## Two load generators

vLLM is the server. What sends the requests and takes the time is a separate choice:

```bash
labagent audit demo --profile llm --param vllm.client=aiperf    # NVIDIA AIPerf
labagent audit demo --profile llm --param vllm.client=both      # one after the other, on the same server
```

| `client` | What it is |
|---|---|
| `vllm` (default) | `vllm bench serve`, from the vLLM image |
| `aiperf` | [AIPerf](https://github.com/ai-dynamo/aiperf) 0.15.0, from NVIDIA's own container (0.5 GB). It spreads the load over several processes, so the tool itself is less likely to be the limit with many users |

Both send the same number of requests with the same token counts, take token counts from the server and stop at the same length. The prompts differ, so small differences are normal. A big one at many users means that a load generator is the limit, not the GPU. The headline numbers of a report always come from the first one. `both` doubles the measuring time, and each AIPerf run needs some 20 seconds to start.

## Burn-in

Two parts, and both must pass:

1. **NVIDIA DCGM level 4** (`diag`). It drives each GPU towards its rated power and fails when the GPU does not get close, and stresses compute, memory and PCIe. NVIDIA decides per GPU model which tests run: the report names every test that did not. For the RTX A6000 its table has a 299 W target and no pulse test; the B200 also gets the pulse test. NVIDIA's times: under 45 minutes with 4 GPUs, under 2.25 hours with 8.
2. **Matrix math** (`burn`). Each GPU repeats the same matrix product while most of its memory holds a pattern, and every result is compared. 15 minutes in `burn`, 4 hours in `burn-long`, any other time with `--param burn.minutes=60`.

This is not NVIDIA's server qualification (NVQual), which manufacturers run on a server design. Do not present it as that.

What the matrix math reports:

- **fail**: a DCGM test failed or gave no result, data sent from one GPU to the next arrived wrong, a product or a memory block came out different, a GPU gave an error or disappeared, or the test ended early.
- **warn**: a GPU used less than 75% of its power limit (so it was not a full load), a heat or power-brake limit slowed a GPU, it lost more than 10% of its speed, or the GPUs of one machine differ by more than 5%. These limits are labagent's own. Reaching the normal power limit is expected and is not a warning.

The test runs detached, so a dropped connection does not end it; labagent keeps trying for about 10 minutes. Your computer must stay awake to collect the result: on a Mac labagent sees to that, but keep the lid open. Make sure the machine lives long enough: the bench does not check.

The report also shows heat over time: temperature, power, clock and speed in eight equal parts. With several GPUs, each sends data to the next one while it computes, so chips and links get hot together. The tests stay inside one machine: nothing here tests the network between machines.

## Metrics: Prometheus and Grafana

The `burn` profile records these by itself. `--no-metrics` turns it off for one run, `--metrics` turns it on for any other profile, and `metrics: true` in a profile file turns it on for good:

```bash
labagent audit NAME --profile burn                 # with metrics
labagent audit NAME --profile burn --no-metrics    # without
labagent audit NAME --profile smoke --metrics
```

This starts three containers next to the test: NVIDIA's DCGM exporter, Prometheus and Grafana. They read temperature, memory temperature, power, clock, load and used memory of every GPU each 5 seconds. It works with every profile. The first time downloads about 1 GB.

- **Live:** labagent prints an `ssh -L` command. Run it in another terminal and open http://localhost:3000. No login is needed, because all three listen on the machine's own 127.0.0.1 only and nothing is open to the network.
- **Saved:** `metrics.csv` has every reading with the time and the step it belongs to. `metrics.svg` is a chart of temperature, power and clock, ready for a page or a slide.
- **Afterwards** the containers and their data are removed from the machine. Take screenshots and recordings of Grafana while the test runs.
- Trouble with the metrics gives a warning and never stops the test. The test id stays the same, and `report.md` says that the metrics ran.

vLLM's own metrics (queue, tokens per second) are not recorded. In `smoke,burn,llm` they cover the whole run, because `burn` is part of it. The exporter reads device values only, not the `DCGM_FI_PROF_*` profiling values, which need extra rights.

NVIDIA says that nothing may read the GPU while its extended diagnostics (EUD) run. NVIDIA's DCGM image does not contain them, so level 4 here does not run them. If you name your own `diag` image that does, set `metrics: false`.

## Results

The folder (`--output`, default `~/.labagent/bench-results/PROFILE-TIME`) holds `report.md` (a page for a website), `result.json` (schema `labagent.host-bench/1`) and `raw/`, what each tool printed. The terminal shows a short table; the image digest, the model revision and every machine check are in `report.md`. The exit code is 0 when everything passed, 1 when something failed (what was measured is still written) and 2 when the run could not start.

- **test id**: a hash of the steps. Two results with the same id ran the same test. The GPU count and driver are not in it: they are in the result. When labagent changes how `system` measures something, that id changes too.
- Every number is the **median** of the repeats. **Spread** is the distance between the fastest and slowest repeat; above 5% the level is marked `warn`.
- **Prefix caching is off**. The repeats send the same prompts, and a cache would make them look faster than they are.
- **Power** is the mean while the GPUs were busy, added up over all GPUs.
- **$ per 1M output tokens** is the hourly price divided by the output tokens of that level, as if the machine ran at it all hour.

`report.md` and `result.json` hold no address, serial number or GPU UUID. `report.md` starts with YAML front matter (`title`, `description`, `slug`, `date`, `gpu`, `provider`, `test_id` and more). `draft: true` with a `draft_reason` means it is not ready to publish: the run failed, had fewer than 3 repeats, names no `--provider`, or was made with an unreleased labagent. **Read `raw/` and the output of your own `shell` steps before you publish them**: DCGM and your scripts may print such things.

**Verified on 2026-12-28**, on rented machines with one GPU: the tiny model of the `smoke` profile and the whole `burn` profile (DCGM level 4, then 15 minutes of matrix math) on an RTX A6000; `burn` with `--metrics`, DCGM level 2 and 5 minutes on an A100 80GB. On that A100 the matrix math drew only 63% of the 500 W power limit, so there it is not a full load, and labagent warns about it.

**Not verified yet:** the CUDA 12 image on a driver older than R580, the `system` step, `qwen3-8b` and `llm` on a GPU, `--metrics` next to DCGM level 4, AIPerf started by labagent (the same image and options ran by hand on both GPUs), and any machine with more than one GPU. Those are tested with a stub Docker and a made-up machine. The burn program also ran on a CPU, where it caught a wrong product, a flipped memory bit, data that arrived wrong and a GPU error put in on purpose.
