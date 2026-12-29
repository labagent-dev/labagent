# Changelog

## Unreleased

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
