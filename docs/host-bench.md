# Benchmark a GPU machine: health check, burn-in and LLM speed

`labagent audit TARGET --profile NAME` logs in to a GPU machine over ssh, checks it, runs a **profile** and writes a result you can publish. The same profile runs on any machine, so results compare.

```bash
labagent audit --help                                    # the built-in profiles
labagent audit demo --profile smoke                      # what is this machine? CPU, RAM, disk, network, GPU, a tiny model
labagent audit demo --profile security                   # only the security part of smoke, about a minute
labagent audit demo --profile burn                       # about an hour: does it stay healthy at its rated power?
labagent audit demo --profile llm                        # how fast does it serve language models?
labagent audit demo --profile core,inference --provider "Example Cloud"   # about 2 hours: the run to publish, with the official tools
labagent audit demo --profile b200-node --provider "Example Cloud"   # a full 8x B200 node, with a 510 GB model over all 8 GPUs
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

## Whose test is it?

NVIDIA's own tool comes first. Where NVIDIA has none for a rented x86 machine, labagent uses the standard tool of the trade. Every report says which one ran, from which image.

| What | Tool | Whose |
|---|---|---|
| GPU health, stress, rated power | DCGM diagnostics and its power test | NVIDIA |
| CPU to GPU, GPU to GPU | nvbandwidth | NVIDIA |
| All GPUs together | NCCL tests | NVIDIA |
| GPU memory speed | STREAM, from NVIDIA HPC Benchmarks | NVIDIA |
| 64-bit math over the whole machine | HPL, from NVIDIA HPC Benchmarks | NVIDIA |
| Serving a model | vLLM as the server, AIPerf to measure | vLLM project, NVIDIA |
| Settings of the machine | ClusterMAX audit | SemiAnalysis |
| CPU, RAM, disk | sysbench, fio | open source, started by labagent's script |
| Internet speed | downloads from Cloudflare and Hugging Face | labagent's own |
| Known security problems | versions, ports, logins | labagent's own |

Two GPU tests of labagent itself are still there for your own profiles: `burn` (matrix math in PyTorch with every result compared) and `system` with `gpu: true`. No built-in profile uses them.

## One profile, different cards

An L4 and a B200 cannot run the same load. Like an Ansible playbook, a profile says *what* to test, and the settings come from the card that is found:

1. The facts of the machine: card, number of GPUs, GPU memory, CPUs, RAM.
2. [`cards/_by-memory.yaml`](../labagent/host/cards/_by-memory.yaml): models, number of users and matrix size for this much GPU memory.
3. The file of the exact card, for example [`cards/nvidia-b200.yaml`](../labagent/host/cards/nvidia-b200.yaml), goes on top. So a card without a file still gets a load that fits.
4. The `vars` of the profile, then `--param`.

**Only the card and the number of GPUs decide the load.** Every H100 on every cloud gets the same test and the same test id, whatever CPU and RAM the provider put next to it. The CPU and RAM tests use all threads of the machine by themselves.

The words are Ansible's:

```yaml
name: mine
vars: {minutes: 30}
steps:
  - use: nccl
    when: gpu_count >= 2            # or: card == nvidia-b200, NAME, not NAME
  - use: power
    minutes: "{{ minutes }}"
  - use: vllm
    loop: "{{ models }}"            # each entry's settings are added to the step
    image: vllm/vllm-openai:v0.36.0
    gpus: 1
    client: aiperf
```

Names you can use: `card`, `gpu_name`, `gpu_count`, `gpu_memory_gb`, `cpus`, `ram_gb`, and everything in the card files. `result.json` holds the profile as it ran, with the values filled in. To see the commands for a card you do not have:

```bash
labagent audit --profile core --param card=nvidia-b200 --param gpu_count=8 --dry-run
```

`needs: {gpus: 8, card: nvidia-b200}` makes a profile refuse every other machine before anything is downloaded.

## A full B200 node

`b200-node` tests the machine, runs a short burn-in and then loads the whole node with one large model. It asks for 700 GB of free disk and takes about 4 hours (an estimate, not measured yet).

| Part | What runs |
|---|---|
| While the 510 GB model downloads | ClusterMAX audit, DCGM level 3, 15 minutes with every GPU at rated power, STREAM on every GPU, five NCCL tests up to 16 GB with every value checked. None of them needs the disk or the network |
| On the quiet machine | nvbandwidth over all 56 pairs, HPL with NVIDIA's own `HPL-B200-8GPUs.dat`, then CPU, RAM, disk and network |
| The whole node as an inference server | 200 questions of GSM8K, then [AgentX](#agentx-a-whole-machine-under-real-use) with DeepSeek-V4.1-Flash: 512 users for an hour, then 64 and 576 for 20 minutes each |

- **Compared with a healthy node.** HPL and NCCL are put next to results MIT published for its B200 nodes: 34.4 TFLOPS for each GPU in HPL; 839, 682 and 658 GB/s in all-reduce, all-gather and all-to-all. The hour with 512 users is put next to SemiAnalysis InferenceX: 2,711 output tokens per second for each GPU. Under 90% is a warning, a reason to look and no proof of a fault. The 90% is labagent's own, and software versions differ for HPL and NCCL.
- **Longer burn-in:** `--param power.minutes=60`. For DCGM level 4 use `--profile burn`.
- **Shorter:** `--param 'agentx.points=[{users: 512, minutes: 20, args: {kv-cache-memory: 42949672960}}]'`.
- The network between nodes is not tested: one node has nothing to talk to.

### AgentX: a whole machine under real use

A few identical prompts say little about a node that serves hundreds of people. The `agentx` step replays 393 recorded sessions of coding agents with SemiAnalysis's open client, [agentx-harness](https://pypi.org/project/agentx-harness/). Each user sends the next request of its session when the last answer is there. Prompts are long, and most of each one is already in the server's cache.

- Image, server settings, router and client version are those of SemiAnalysis's InferenceX for this card. **The run is unofficial:** SemiAnalysis did not make or check it. Say so when you publish it.
- Every number of users gets a new server, so no run starts with a warm cache.
- Speculative tokens are accepted at InferenceX's measured rate, because the recorded text is synthetic. The speed is real, the answers in the speed runs are not. The accuracy check before them runs on the same server with real acceptance and must reach 90%, InferenceX's own limit.
- The load generator runs on the machine itself. The report shows how busy the CPUs were, and above 80% it warns that they may have been the limit.
- A run counts from 15 minutes. InferenceX publishes runs of an hour, so only those are compared with its numbers.
- **Load that pays the rent** is the hourly price divided by what the node would earn if every token were sold at the prices in the profile. They carry a source and a date: check them before you publish.

## Profiles

A profile is a YAML file. Copy a built-in one and change it:

```bash
labagent host profiles qwen3-8b > my-test.yaml
labagent audit demo --profile my-test.yaml
```

| Step | What it runs | Settings |
|---|---|---|
| `security` | Known security problems: versions, open ports, logins, leftovers. Read only | none |
| `system` | Speed of the CPU, RAM, disk and network, and the software versions | `image`, `seconds` for each test, `disk_gb` of the test file, `network` and `gpu` (true or false; `gpu` is labagent's own PyTorch test), `cache` |
| `diag` | NVIDIA DCGM diagnostics, from NVIDIA's own container: nothing is installed on the machine | `level` 1 to 4, `image`, `timeout_min` |
| `power` | DCGM's power test: every GPU at its power target at the same time. NVIDIA's own length is 2 minutes | `minutes`, `image` |
| `stream` | NVIDIA STREAM, one GPU after the other. Needs driver R580, else it is skipped | `elements` of each array (8 bytes each, three arrays), `image` |
| `hpl` | NVIDIA HPL over all GPUs. HPL checks its own answer, and a speed without a passed check does not count. Needs driver R580, else it is skipped | `sample` (first part of the name of NVIDIA's input file, e.g. `HPL-B200`), `mem_gib` (matrix for each GPU where there is no such file), `gpus`, `repeats`, `env`, `image` |
| `nvbandwidth` | NVIDIA's [nvbandwidth](https://github.com/NVIDIA/nvbandwidth): CPU to GPU, inside a GPU and between GPUs. The program is the one in NVIDIA's DCGM image | `image` |
| `nccl` | NVIDIA's [nccl-tests](https://github.com/NVIDIA/nccl-tests), every value checked. Needs two GPUs and driver R580, else it is skipped | `tests` (all_reduce, all_gather, reduce_scatter, alltoall, sendrecv), `max_bytes`, `image` |
| `cmax` | SemiAnalysis's [ClusterMAX](https://github.com/SemiAnalysisAI/ClusterMAX) audit of settings and security, read only. The result is private | `version` |
| `vllm` | Serves a model with vLLM and measures it with `vllm bench serve`, NVIDIA AIPerf or both | `image`, `model`, `revision`, `client` (vllm, aiperf or both), `aiperf_image`, `gpus`, `args`, `workloads` (each may have its own `concurrency`), `concurrency`, `repeats`, `requests_per_user`, `min_requests`, `warmups`, `warmups_per_user`, `goodput` (`ttft_ms` and `tpot_ms`, with AIPerf), `seed`, `start_timeout_min`, `cache`, `needs`, `cost` (false: no price per token), `on_failure` (stop or continue) |
| `fetch`, `fetched` | `fetch` starts to download the images and models of all later steps and lets the run go on. `fetched` waits for it, stops the run when it failed, and reports size and speed | `timeout_min` of `fetched` |
| `agentx` | [AgentX](#agentx-a-whole-machine-under-real-use): recorded coding sessions against one model on the whole machine | `image`, `model`, `revision` (a commit), `gpus`, `args`, `env`, `router` (used with data-parallel servers), `points` (each `users`, `minutes` and own `args`), `accuracy` (`questions`, `at_least`, `users`, `args`), `prices`, `dataset`, `harness`, `max_context` (leaves out sessions with more tokens, at least 44,048: for a check of the setup on a small card), `start_timeout_min`, `cache`, `needs`, `cost`, `on_failure` |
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

DCGM level 2 and nvbandwidth check the GPUs and their links. Then the `system` step takes about 3 minutes, plus the download of the image. It runs in the vLLM container; `sysbench` and `fio` are installed there, not on the machine.

| Part | How |
|---|---|
| CPU | sysbench, on one thread and on all |
| RAM | sysbench, every thread with its own 64 MB (less on a machine with little RAM), so the CPU's cache cannot hold it |
| Disk | fio with direct I/O: 1 MB blocks in order and 4 KB blocks at random, on the disk that holds the models |
| Network | 8 connections to Cloudflare (down, up) and to Hugging Face (down), 10 seconds each. On a fast link this moves several GB. Above about 10 Gbit/s the test program itself may be the limit |

The tiny model shows that the driver, Docker and vLLM work together. Its runs take seconds, so `smoke` gives no cost per token (`cost: false` in the profile). Use `llm` for that.

These are measurements, not grades. A test website that refuses (too many requests) is named and is no warning.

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

It runs every part once, in about 90 minutes: the ClusterMAX audit, DCGM level 2, nvbandwidth, STREAM, NCCL (two GPUs or more), HPL, the CPU, RAM, disk and network tests, and then an hour at rated power. DCGM levels 3 and 4 stress the same parts again, so they are left to `burn`.

`inference` measures the models of the card, each on one GPU, three times per load, in 30 to 40 minutes. It sends few requests for each user to stay short, so read the median and not p95 or p99. `--profile core,inference` runs both on one machine and gives one report.

HPL's own trial runs of its parts are off (`HPL_CUSOLVER_MP_TESTS=0`, NVIDIA's switch). They are not in the score, and on an L4 they had not finished after several minutes.

- **HPL is 64-bit math.** It loads an A100, H100, H200 or B200 fully. An L4, A10, L40S, A6000 or RTX PRO 6000 is built with little 64-bit math, so there its number is low by design and the power test is the real load.
- **What compares.** The report has a comparison id: the exact card, how many, their power limit, ECC and the test id. Compare results only when it is the same. One machine is one sample: test more than one before you write about a cloud.
- **The load** `document` has the lengths SemiAnalysis uses in InferenceX: 8,192 tokens in and 1,024 out. They send 10 requests and 2 warm-ups for each user, `inference` sends 1 and 1 (at least 2 requests). Their lengths vary from 80% to 100% and their models are other ones, so do not put these numbers next to theirs.
- **Fast enough** is the share of requests that kept to the time limits of MLPerf Inference: 2,000 ms and 100 ms per token for the 8B model (from Llama 3.1 8B), 3,000 and 80 ms for gpt-oss-120b, 2,000 and 80 ms for DeepSeek-R1. The limits come from MLPerf, the test does not: **this is not an MLPerf result**.
- **ClusterMAX's audit** runs on the machine as your login user, from a temporary folder that is removed. Its list is in `clustermax.txt`, readable only by you. Many of its checks are about clusters. It is not a ClusterMAX rating, and SemiAnalysis's performance tests are not public.
- With a driver before R580 there is no NCCL, STREAM or HPL, and vLLM is an older version with another test id.

After the test labagent also compares the corrected memory errors and the PCIe replays with those before it. New ones are a warning.

## LLM: several models

`llm` measures gpt-oss-20b, Qwen3.5-9B, Qwen3.6-35B-A3B and gpt-oss-120b, each with a chat (1,024 tokens in) and a long document (8,192 in), for the number of users its card has room for (1, 8 and 32 from 48 GB on). NVIDIA AIPerf measures. A model that does not fit is skipped with the reason: one 48 GB GPU gets the first three. A model that fails does not stop the others, but the run then counts as failed. The disk check counts free space only, so on a nearly full disk it also skips a model that is already there; `--force` tries it anyway. All four need about 190 GB of disk with the image.

## Two load generators

vLLM is the server. What sends the requests and takes the time is a separate choice:

```bash
labagent audit demo --profile llm --param vllm.client=vllm      # vLLM's own
labagent audit demo --profile llm --param vllm.client=both      # one after the other, on the same server
```

| `client` | What it is |
|---|---|
| `vllm` (default of the step) | `vllm bench serve`, from the vLLM image |
| `aiperf` (all built-in profiles) | [AIPerf](https://github.com/ai-dynamo/aiperf) 0.15.0, from NVIDIA's own container (0.5 GB). It spreads the load over several processes, so the tool itself is less likely to be the limit with many users |

Both send the same number of requests with the same token counts, take token counts from the server and stop at the same length. The prompts differ, so small differences are normal. A big one at many users means that a load generator is the limit, not the GPU. The headline numbers of a report always come from the first one. `both` doubles the measuring time, and each AIPerf run needs some 20 seconds to start.

## Burn-in

Two parts, both NVIDIA's own, and both must pass:

1. **DCGM level 4** (`diag`). It stresses compute, memory and PCIe. NVIDIA decides per GPU model which tests run: the report names every test that did not. The B200 also gets the pulse test. NVIDIA's times: under 45 minutes with 4 GPUs, under 2.25 hours with 8.
2. **DCGM's power test** (`power`). Every GPU at its power target together, and it fails when a GPU does not get close. NVIDIA's own length is 2 minutes; here it is 15 in `burn` and `b200-node`, an hour in `core`, 4 hours in `burn-long`, any other time with `--param power.minutes=60`. Both parts record heat, power and clock ([below](#metrics-prometheus-and-grafana)).

This is not NVIDIA's server qualification (NVQual), which manufacturers run on a server design. Do not present it as that.

labagent's own `burn` step (in no built-in profile, for your own ones) repeats one matrix product on every GPU while most of its memory holds a pattern. It reports:

- **fail**: a DCGM test failed or gave no result, data sent from one GPU to the next arrived wrong, a product or a memory block came out different, a GPU gave an error or disappeared, or the test ended early.
- **warn**: a GPU used less than 75% of its power limit (so it was not a full load), a heat or power-brake limit slowed a GPU, it lost more than 10% of its speed, or the GPUs of one machine differ by more than 5%. These limits are labagent's own. Reaching the normal power limit is expected and is not a warning.

The test runs detached, so a dropped connection does not end it; labagent keeps trying for about 10 minutes. Your computer must stay awake to collect the result: on a Mac labagent sees to that, but keep the lid open. Make sure the machine lives long enough: the bench does not check.

For the `burn` step the report also shows heat over time: temperature, power, clock and speed in eight equal parts. With several GPUs, each sends data to the next one while it computes, so chips and links get hot together. The tests stay inside one machine: nothing here tests the network between machines.

## Metrics: Prometheus and Grafana

`burn`, `burn-long`, `core`, `inference` and `b200-node` record these by themselves. `--no-metrics` turns it off for one run, `--metrics` turns it on for any other profile, and `metrics: true` in a profile file turns it on for good:

```bash
labagent audit NAME --profile burn                 # with metrics
labagent audit NAME --profile burn --no-metrics    # without
labagent audit NAME --profile smoke --metrics
```

This starts four containers next to the test: NVIDIA's DCGM exporter, the Prometheus node exporter, Prometheus and Grafana. They read the GPUs, the machine and the running vLLM server each 5 seconds. It works with every profile. The first time downloads about 1 GB.

Grafana has these dashboards. All but the first are other people's, unchanged, each at a fixed version whose checksum labagent checks:

| Dashboard | From | Shows |
|---|---|---|
| GPU during the test | labagent | 21 readings per GPU: heat, power and its limit, clocks, tensor cores, memory and PCIe traffic, NVLink, slowdowns, memory errors, driver errors, energy |
| NVIDIA DCGM Exporter Dashboard | [NVIDIA](https://github.com/NVIDIA/dcgm-exporter/tree/main/grafana) | Heat, power, clock, load, memory and tensor cores |
| vLLM | [vLLM](https://github.com/vllm-project/vllm/tree/main/examples/observability) | Tokens per second, waiting time, queue, cache |
| Performance Statistics, Query Statistics | [vLLM](https://github.com/vllm-project/vllm/tree/main/examples/observability/dashboards) | Waiting time and speed as percentiles, size of the requests |
| Node Exporter Full | [Grafana 1860](https://grafana.com/grafana/dashboards/1860) | CPU, memory, disk and network of the machine |

- **Live:** labagent opens an ssh tunnel by itself and prints the address, for example `Grafana: http://localhost:3000`. If that port is taken, for example by another test, it uses the next free one. The tunnel closes when the test ends. No login is needed, because all of them listen on the machine's own 127.0.0.1 only and nothing is open to the network.
- **Saved:** `metrics.csv` has every GPU reading with the time and the step it belongs to. `metrics.svg` is a chart of temperature, power and clock, ready for a page or a slide.
- **Afterwards** the containers and their data are removed from the machine. Take screenshots and recordings of Grafana while the test runs.
- Trouble with the metrics gives a warning and never stops the test. The test id stays the same, and `report.md` says that the metrics ran.

The vLLM dashboards are empty until a step starts a model, and what they and the machine's dashboard show is not saved: the results of the load generator are. In `smoke,burn,llm` the metrics cover the whole run, because `burn` is part of it.

The readings of tensor cores, memory and PCIe traffic (`DCGM_FI_PROF_*`) need the `SYS_ADMIN` right, which the exporter's container gets. If the exporter does not start with them, labagent says so and records the others.

NVIDIA says that nothing may read the GPU while its extended diagnostics (EUD) run. NVIDIA's DCGM image does not contain them, so level 4 here does not run them. If you name your own `diag` image that does, set `metrics: false`.

## Results

The folder (`--output`, default `~/.labagent/bench-results/PROFILE-TIME`) holds `report.md` (a page for a website), `result.json` (schema `labagent.host-bench/1`) and `raw/`, what each tool printed. The terminal shows a short table; the image digest, the model revision and every machine check are in `report.md`. The exit code is 0 when everything passed, 1 when something failed (what was measured is still written) and 2 when the run could not start.

- **test id**: a hash of the steps. Two results with the same id ran the same test. The GPU count and driver are not in it: they are in the result. When labagent changes how `system` measures something, that id changes too.
- Every number is the **median** of the repeats. **Spread** is the distance between the fastest and slowest repeat; above 5% the level is marked `warn`.
- **Prefix caching is off**. The repeats send the same prompts, and a cache would make them look faster than they are.
- **Power** is the mean while the GPUs were busy, added up over all GPUs.
- **$ per 1M output tokens** is the hourly price divided by the output tokens of that level, as if the machine ran at it all hour.

`report.md` and `result.json` hold no address, serial number or GPU UUID. `report.md` starts with YAML front matter (`title`, `description`, `slug`, `date`, `gpu`, `provider`, `test_id` and more). `draft: true` with a `draft_reason` means it is not ready to publish: the run failed, had fewer than 3 repeats, names no `--provider`, used a step that has not been verified on real hardware yet, or was made with an unreleased labagent. **Read `raw/` and the output of your own `shell` steps before you publish them**: DCGM and your scripts may print such things.

## Results are saved after every step

While a test runs, its folder holds `unfinished.json` and what each tool printed so far (`raw/`). A lost connection or a closed laptop costs the step that was running, not the ones before it. At the end `result.json` and `report.md` take its place.

## Launch time, cost, and a database of every result

For a machine that labagent rented, the result also holds where it was rented, the price, the seconds from the request to the first login, and what the test cost. Each step has its own length (`seconds`, of which `pull_seconds` went into downloading its image). `labagent delete` adds the whole rental to `~/.labagent/rentals/`: its length, the cost by the hourly price (`estimated_usd`), and on Shadeform the cloud's own figure (`billed_usd`). These are estimates before tax, and the invoice decides. The files hold no address, key or machine id.

```bash
python scripts/bench_db.py        # in a copy of the repository: makes ~/.labagent/bench.db from all results and rentals
sqlite3 ~/.labagent/bench.db "SELECT place, provider, value FROM ranking WHERE metric = 'output_tok_s' AND workload = 'chat' AND users = 8"
```

`ranking` compares only runs with the same comparison id, and leaves out every draft. `ranking_all` shows the drafts too. The JSON files are the source: the database can be deleted and built again. Findings of the security check and the ClusterMAX audit are never in it.

## What has been proven on real hardware

A test with a made-up machine shows that labagent starts the right command and reads the answer. It does not show that a benchmark works. This is where each part stands:

| Part | State |
|---|---|
| DCGM levels 2, 3 and 4, nvbandwidth, AIPerf, vLLM (CUDA 13), sysbench, fio, metrics | Ran on rented machines with one GPU (RTX A6000, A100 80GB, L4) in December 2026 |
| Reading NCCL's results for 8 GPUs | Checked against raw logs of two real 8x B200 nodes that MIT published. labagent has not run it on such a node itself |
| `stream`, `hpl` | The exact commands ran by hand on a rented L4 on 2026-12-30: 264 GB/s, and 0.411 TFLOPS with the answer checked. The readers were checked against that output and against raw logs of an H100 that the Kempner Institute published. A full run by labagent has not been read line by line yet |
| `power`, `nccl` with several GPUs, both B200 profiles, DeepSeek-R1, the CUDA 12 images on an old driver | **Not run on real hardware by labagent yet** |

A report with `power`, `stream`, `hpl` or `nccl` over several GPUs is marked `draft: true` and names the step. That stays until somebody has run it and read the result line by line.
