# Changelog

## Unreleased

- `report.md` says what each test found and what counts as good, instead of "ok" and "pass". Where nobody publishes a limit, it says that too.
- New step `agentx`: SemiAnalysis's AgentX, recorded sessions of coding agents, against one model on the whole machine. A new server for every number of users, vLLM's router in front of data-parallel servers, an accuracy check with
  lm-evaluation-harness, and what the node costs and could earn. Runs are unofficial. New steps `fetch` and `fetched` download large models in the background while other tests run.
- `--metrics` comes with the dashboards of NVIDIA, vLLM (three) and Node Exporter Full, and records 21 readings per GPU instead of 6: also tensor cores, memory and PCIe traffic, NVLink, slowdowns, memory errors and energy.
  `metrics.csv` has a column for each. While a model runs, Prometheus also reads the vLLM server.
  labagent opens the ssh tunnel to Grafana itself and prints the address. It picks a free port, so several tests can run at once.
- JarvisLabs: `disk_gb` in a launch file sets the size of the disk (200 GB if you leave it out). `spot: true` rents a spot VM.
- RunPod: `labagent audit` runs vLLM, AgentX and the accuracy check in a rented container, which has no Docker (`labagent/host/pod.py`). GPU readings come from `nvidia-smi`. DCGM, HPL, STREAM and
  NCCL need more than a container may do and are listed as not run. Launch file: `app: none`, `os:` the vLLM image of the profile, `disk_gb`. RunPod stops the pod after `hours`, and `labagent delete` removes it. Not tried on a real pod yet.
- AgentX: a new server keeps what vLLM compiled and tuned before. On 8x B200 that is about 10 of the 15 minutes a start took.
- The accuracy check uses the GSM8K task of InferenceX. The one of lm-eval cuts off models that think before they answer.
- Results say how long the launch took (request to first login), how long each step took, and what the test cost. `labagent delete` records the length and cost of the whole rental in `~/.labagent/rentals/`.
- `scripts/bench_db.py` turns every result and rental into one SQLite database with a ranking per metric, between runs with the same comparison id only.
- JarvisLabs machines get a 200 GB disk instead of 100 GB (about $0.03 per hour): the full benchmark did not fit.
- Fixed: `--metrics` did not start on machines with NVIDIA Container Toolkit 1.16.
- Fixed, found on the first real L4: STREAM and HPL ran out of GPU memory. STREAM allocates eight arrays, not three, and HPL takes about 7 GiB on top of its matrix. The sizes for every card are corrected.
- Fixed: two false warnings on a healthy 8x B200: nvbandwidth's sum of both directions was read as a third speed, and a short NCCL test was held against results at 16 GiB.
- Fixed: HPL hung on a JarvisLabs VM while it looked for a network it does not need. STREAM and HPL now run without one.
- Fixed: HPL was rounded to one decimal, too coarse to compare two small cards.
- `core` runs every part once and takes about 90 minutes instead of 3 to 5 hours. The models moved to the new profile `inference`: `--profile core,inference` gives one report.
- The result so far is saved after every step, so a lost connection does not cost the steps before it.
- The built-in profiles test the GPUs with NVIDIA's own tools only. New steps: `power` (DCGM's power test, for as long as you like), `stream` and `hpl` (NVIDIA HPC Benchmarks),
  and `nccl` now runs five tests. `smoke` runs DCGM level 2 and nvbandwidth, `burn` and `burn-long` run DCGM only, and AIPerf measures every model.
  labagent's own PyTorch tests stay as steps for your own profiles. **All test ids changed: do not compare with results of older versions.**
- Settings follow the card. `labagent/host/cards/` holds models, users and matrix sizes per amount of GPU memory and per card, and profiles use them with Ansible's words: `vars`, `when`, `loop`, `{{ name }}`.
  Only the card and the number of GPUs decide the load, so the same card gets the same test on every cloud. `--param card=nvidia-b200 --param gpu_count=8 --dry-run` shows the commands for a machine you do not have.
- New profile `b200-node` for a full 8x B200 node: NVIDIA's tests with its own HPL input for this node, a 15 minute burn-in, then AgentX with DeepSeek-V4.1-Flash over all 8 GPUs. It refuses any other machine.
- HPL, STREAM and NCCL results are put next to published results of the same card, with the source. Under 90% of a healthy machine is a warning.
- A report that used a step nobody has verified on real hardware yet is a draft and says which step.
- New profile `core`, the machine test to publish: SemiAnalysis's ClusterMAX audit and NVIDIA's DCGM, nvbandwidth, STREAM, NCCL and HPL.
  New steps for your own profile: `nvbandwidth`, `nccl`, `cmax`. New in `vllm`: `goodput` (share of requests within a time limit) and `warmups_per_user`.
- Every result has a comparison id: the exact card, number of GPUs, power limit, ECC and test. Only results with the same one compare.
- New corrected memory errors and PCIe replays during a test are a warning.
- Fix: `burn` stopped at once on a machine whose persistence mode is off, because DCGM fails its software check for that. Now it is a warning: every hardware test still has to pass.
- Fix: a test website that answers "too many requests" no longer makes the machine's result a warning.
- `smoke` compares each GPU with NVIDIA's own peak figures and shows the clock, power and what held it back during the matrix math. Under half of the peak without being at the power limit is a warning.
- Fix: the RAM speed of `smoke` could be the speed of the CPU's cache, because all threads shared one 64 MB block. Now each has its own. **Do not compare RAM numbers from 0.4.7 with new ones.** The test id of `smoke` changed.
- Fix: the command in `report.md` names the exact labagent version. A report made with an unreleased version is a draft.
- `smoke` no longer gives a cost per token: its runs take seconds. `cost: false` does the same in your own profile.
- The `burn` profile records temperature, power, clock and memory by itself, live in Grafana, and saves `metrics.csv` and `metrics.svg`. The first run downloads about 1 GB more.
  `--no-metrics` turns it off. In your own profile file: `metrics: true`. The test id does not change.
- Test results go to `~/.labagent/bench-results/`, not into the folder you happen to be in. `--output` still names another place.
- Removed the last of the RAG lab: its dev container, and the messages for the old `rag`, `dataset`, `bootstrap-path` and `ask` commands.
- Six short commands: `offers [GPU]`, `create FILE`, `list [NAME]`, `audit [TARGET]`, `delete NAME`, `mcp`. Each gives its whole answer without more flags: `list` shows the ssh command,
  price and end time, and `audit` is the machine check and the security check in one, read only. `audit --profile NAME|FILE` runs a load test and asks first (`--yes` skips that).
  The older commands (`instance create`, `offer list`, `host bench` ...) keep working. A mistake is answered in one line. [A prompt](docs/claude-prompt.md) for Claude to write the YAML file.

- `host bench` works with the driver the machine has. With R525 to R575 it uses the vLLM image for CUDA 12 instead of failing with "unsatisfied condition: cuda>=13.2",
  and GeForce cards are no longer refused by the image's own list of cards. `host check` no longer warns about these drivers.
- The security step of `host bench` says `fix` only for a hole that lets someone take the machine over. Older versions and waiting updates are now one quiet line,
  with the details in `security.md`. Password logins and an open Docker socket are `look`.
- API keys work the same on every cloud: the environment variable, then the `[cloud]` section of `~/.labagent/credentials`, then
  `~/.labagent/keys/<cloud>_api_key`. Shadeform was the one cloud without a key file: `keys/shadeform_api_key` now works. Existing setups need no change.
- Fix: `cloud list` told Nebius Devlab users to use a `[nebius-devlab]` section that was never read. It is `[nebius]`, the same login as Nebius.
- Fix: the web console did not copy a JarvisLabs key kept in `keys/jarvislabs_api_key`.

## 0.4.7

- One ssh key by default, everywhere: `instance create` now makes labagent's shared key when there is none and adds its public half to the cloud
  account when it is missing, instead of stopping. A key file you name yourself is still never added without being told. New:
  `labagent ssh-key add --to user@address` puts the key on a machine labagent did not rent. `--name` is now optional.
- New command: `labagent host bench TARGET --profile NAME|FILE` measures a GPU machine. `smoke`: a read-only security check (findings stay in a private file), CPU, RAM, disk, network and GPU speed.
  `burn`: DCGM level 4, then checked matrix math with heat over time. `llm`: four models with vLLM, 9B to 120B, skipping what does not fit; the load comes from `vllm bench serve`, NVIDIA AIPerf or both (`vllm.client`). `smoke,burn,llm`
  runs all three with one report. Models are measured at several load
  levels, each repeated. A profile is a YAML file with ordered steps (`system`, `diag`, `vllm`, `burn`, `shell`), with a pinned image and model revision;
  `--model` and `--param` change it, `--dry-run` prints every command. It writes `result.json` and a `report.md` with no address in it.
  `--metrics` records every GPU with Prometheus, shows it live in Grafana over an ssh tunnel, and saves `metrics.csv` and a chart, `metrics.svg`.
  `labagent host profiles` lists the built-in ones. `smoke` (without its newer `system` step) and `burn` ran on a real RTX A6000, `burn --metrics` on an A100; the others are tested with a stub Docker only. [Guide](docs/host-bench.md).
- New command: `labagent host check user@address` (or an instance name) reads a GPU machine over ssh and says whether it is ready to benchmark:
  GPUs on the PCI bus against `nvidia-smi`, driver and kernel module type, NVLink fabric, GPU errors, Docker, disk, and with `--speed` a timed
  download. It changes nothing on the machine. Run on one real RTX A6000; machines with several GPUs are tested against a made-up one only. [Guide](docs/host-check.md).
- Fix: a rerun of `labagent instance create NAME` could turn an existing machine into another one. A VM made with `--app jupyter --mode whole
  --ttl 2h`, created again with fewer flags, was resumed as a plain VM (it reported "nothing installed" while JupyterLab still ran on it) and
  its record lost the TTL. Now a rerun reuses the settings the first create saved, and one that changes the cloud, GPU, vendor, region, os, app,
  mode, notebooks or TTL of a machine that was already rented is refused before anything runs, with the delete command to use instead. Before
  anything is rented, new settings still simply apply.
- `labagent instance delete --all` and `--expired`: delete every instance created from this machine, or only those whose `--ttl` has run out
  (by at least `--grace`, default 10m), on any cloud. `--cloud` and `--cohort` narrow the selection. Without `--apply` it only lists what it
  would delete; `--apply` asks first on a terminal and needs `--yes` without one (cron). Each instance goes through the same delete as
  `delete NAME`; one failure does not stop the rest, and the exit code is 1 if any failed. Not offered over MCP: an agent still deletes one
  named instance at a time. It sees only `~/.labagent/instances.json`, not instances made on another machine or in the console.
- **Changed default:** `labagent instance create` on a VM cloud now rents the GPU VM and prints its ssh command, with nothing installed.
  JupyterLab is opt-in with `--app jupyter` (`app: jupyter` in an instance file or job). `--mode` and `--notebooks` apply only with it.
  Instance files and scripts that expect JupyterLab must add `app: jupyter`; the web console now sends it. Container clouds (RunPod,
  Nebius Devlab) are unchanged: they are always the cloud's own JupyterLab.
- New cloud: JarvisLabs (`--cloud jarvislabs`, key `JL_API_KEY`). Offers for VMs and containers in India, SSH keys, and VM launch with the `vm` kind.
  Not yet verified on a live account; `--cloud auto` does not pick it. Accounts billed in INR are refused (labagent shows US dollars only).

## 0.4.6

- Docs and metadata: new homepage labagent.dev, repo moved to labagent-dev.
