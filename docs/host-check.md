# Check a GPU machine before you benchmark on it

`labagent audit` logs in to a GPU machine over ssh, reads its state and says whether it is ready to benchmark. It works on any Linux machine you can log in to, whoever rented it. It also looks for open ports and known critical holes. It installs nothing, starts no container and changes no setting there.

```bash
labagent audit ubuntu@203.0.113.7                 # any machine
labagent audit demo                               # an instance labagent created, by name
labagent audit ubuntu@203.0.113.7 --speed         # also time an 8 second download from huggingface.co (nothing is kept)
labagent audit ubuntu@203.0.113.7 --json --output host.json
```

| Check | What it reads |
|---|---|
| `security` | Open ports, logins and known critical holes, below the checks |
| `system` | OS, kernel, CPUs, RAM, a pending reboot, whether this is a container |
| `gpus` | GPUs on the PCI bus against GPUs in `nvidia-smi`. The GPU model is known even with no driver |
| `driver` | Version and kernel module type. Grace Hopper and Blackwell GPUs (B200, B300, RTX 50) work only with NVIDIA's open module |
| `gpu-health` | Uncorrected memory errors, memory already in use, MIG, ECC, PCIe width |
| `fabric` | The NVLink fabric of an NVSwitch machine: its state on the GPUs, and Fabric Manager's version against the driver's |
| `nvlink` | Links up on each GPU |
| `xid` | GPU errors in the kernel log since boot. Needs root or passwordless sudo |
| `docker` | Docker, the NVIDIA Container Toolkit and the `nvidia` runtime |
| `disk` | The largest free space (`--min-disk GB` sets the warning, default 100) |
| `download` | Only with `--speed` |

Each check is `ok`, `warn` (it works, but the numbers may mislead), `fail`, `unknown` (it could not be read) or `skip` (it does not apply). The exit code is 0 when nothing failed, 1 when something did, and 2 when the machine could not be checked.

**What "Ready" does not mean.** The check reads settings and counters. It runs no GPU work, so it does not prove that a container gets the GPU, that the memory is sound under load, or that the links reach full speed.

**Login.** `--key FILE`, else `LABAGENT_SSH_KEY_FILE`, else labagent's own key and then your usual ssh keys. An address that was never seen before is added to your `known_hosts`.

**JSON.** `target` holds the address you typed. `facts` holds no address, serial number or GPU UUID, so it can be published beside a result.

**Verified on 2026-12-28** on one rented RTX A6000 (Ubuntu 22.04). Machines with several GPUs, NVLink or a fabric are tested only against a made-up one.
