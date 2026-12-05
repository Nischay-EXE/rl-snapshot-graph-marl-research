# VS Code and GPU environment

This folder uses an isolated Conda environment at `.conda-env`. The environment
has Python 3.12, NumPy, Matplotlib, and PyTorch 2.11.0 with CUDA 12.8.

## Set up a fresh copy

The environment is already installed in this project folder. On a fresh copy,
open this folder in VS Code and run these commands in its PowerShell terminal:

```powershell
conda env create --prefix .\.conda-env --file environment.yml
conda run --prefix .\.conda-env python -m pip install -r requirements-gpu.txt
```

VS Code is configured to select `.conda-env\python.exe`. If it does not select
it automatically, use **Python: Select Interpreter** → **Enter interpreter path**
and choose that interpreter. Automatic terminal activation is disabled because
this is a project-local Conda prefix, not an environment registered by name.

In a new PowerShell terminal opened at this project folder, activate it by its
full project path:

```powershell
conda activate "$PWD\.conda-env"
```

The prompt should then start with `(.conda-env)`. If you only need to run one
command without activating the shell, use:

```powershell
& .\.conda-env\python.exe -c "import torch; print(torch.cuda.is_available())"
```

## Check GPU availability

```powershell
conda run --prefix .\.conda-env python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

The comparison runners use `--device auto` by default and move the Graph-MARL
network onto CUDA when available. Pass `--device cpu` to force CPU or
`--device cuda` to require the GPU. The simulator's workload and metric
calculations still run on the CPU; the neural network runs on the selected device.

## Run comparisons from this folder

```powershell
& .\.conda-env\python.exe run_marl_comparison.py --episodes 250 --seeds 5 --n-eval 10 --device auto
```

For Azure 2021, use the smoke command first, then the matched graph/no-graph commands in `README.md`. Long experiments are intentionally left for you to run on your local GPU.
