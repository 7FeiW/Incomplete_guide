# Remote Computing

Remote research systems require careful handling of access credentials,
environment-specific commands, storage, and scheduled workloads. The examples
below target Linux-based high-performance computing (HPC) systems and use Bash.

## Deploy and Run on Remote Compute

### Configure SSH Access to a Git Repository

1. Create a separate SSH key (for example, `mykey2`) and add the public key to your Git hosting account:
   - For Bitbucket, add the key in [Bitbucket SSH keys settings](https://bitbucket.org/account/settings/ssh-keys/).
   - For key-creation instructions, see [Atlassian's SSH configuration guide](https://support.atlassian.com/bitbucket-cloud/docs/configure-ssh-and-two-step-verification/).
2. Copy the private key to `~/.ssh/` on the remote machine and restrict its permissions to `600` using `chmod 600 ~/.ssh/mykey2`.
3. Edit `~/.ssh/config` (create it if it does not exist):
   - For Bitbucket:

     ```text
     Host bitbucket.org
     HostName bitbucket.org
     IdentityFile ~/.ssh/mykey2
     IdentitiesOnly yes
     ```

   - For GitHub, use:

     ```text
     Host github.com
     HostName github.com
     IdentityFile ~/.ssh/mykey2
     IdentitiesOnly yes
     ```

## Digital Research Alliance of Canada

Use the following overview to find software and run Apptainer containers on
Canadian national research-computing systems.

### What Is the Alliance?

The Digital Research Alliance of Canada (often shortened to the Alliance or AllianceCan) is the national organization that provides advanced research computing, cloud, storage, and support services for academic research across Canada.

### Find Software and Libraries

On these HPC systems, software is typically provided through a module system
(Environment Modules or Lmod), rather than installed system-wide by each user.

- List available modules:

```bash
module avail
```

- Search for a module or package (Lmod/spider):

```bash
module spider python
```

- Load a module into your session:

```bash
module load python/3.12
```

- Load the standard environment (loaded by default):

```bash
module load StdEnv/2023
```

- Load a CUDA module (not required for PyTorch when PyTorch uses its pip-installed CUDA packages):

```bash
module load cuda/12.9
```

### Find Python Packages

For details, see the [Alliance Python documentation](https://docs.alliancecan.ca/wiki/Python).

### Run Containers with Apptainer

Apptainer (formerly Singularity) is the container runtime commonly used on HPC systems because it runs containers without requiring root privileges and integrates with shared filesystems and batch schedulers.

The examples use two basic concepts:

- Images: typically `.sif` (Singularity Image Format) files.
- Execution: run commands inside an image with `apptainer exec` or open an interactive shell with `apptainer shell`.

Replace `image.sif` and `script.py` with your image and script paths in these
examples:

- Run a command inside an image:

```bash
apptainer exec image.sif python script.py
```

- Start an interactive shell inside the container:

```bash
apptainer shell image.sif
```

- Bind host directories into the container (common on HPC; replace `/home/youruser/data` with your host path):

```bash
apptainer exec --bind /home/youruser/data:/data image.sif python /data/script.py
```

- Pull an image from a registry (Docker Hub or Singularity Library):

```bash
apptainer pull docker://python:3.9
```

Notes on building images:

- `apptainer build image.sif docker://...` can create an image from a Docker source but often requires root; many centers provide remote or service-based builders.
- If you cannot build on the cluster, build locally (or use `apptainer pull`) and transfer the `.sif` file to the HPC system.

To use Apptainer in a batch job, adapt this Slurm script snippet:

```bash
#SBATCH --job-name=python-job
module load apptainer
apptainer exec --bind $HOME/data:/data image.sif python /data/script.py
```

## What to Ask an LLM Agent

Avoid: "Run this on the cluster."

Ask instead:

```text
Inspect the project's documented remote-compute setup, job script, environment,
input/output paths, and the target site's published constraints that I provide.
Report missing prerequisites, site-specific assumptions, likely storage or
resource issues, and a dry-run or small-test plan. State the exact proposed
submission command, requested resources, and output locations. Do not connect
to a remote system, transfer data, build images, or submit a job without my
explicit approval.
```
