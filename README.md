# MOG-DFM

MOG-DFM generates candidate peptides for a target concentration and predicts peptide concentrations.

## Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- pandas
- transformers
- SciPy
- scikit-learn
- matplotlib
- tqdm
- torchdiffeq
- ESM-2 model `facebook/esm2_t12_35M_UR50D` available in the Hugging Face cache
- A CUDA GPU is optional; CPU execution is supported.

Keep the included `weights/` and `trainning_data/` directories in the repository root.

## Installation

1. Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd <repository-directory>
```

2. Create and activate a Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows, activate the environment with:

```bash
.venv\Scripts\activate
```

3. Install the dependencies:

```bash
pip install --upgrade pip
pip install torch numpy pandas transformers scipy scikit-learn matplotlib tqdm torchdiffeq
```

For GPU use, install the PyTorch build appropriate for your system before running the dependency installation command.

4. Download the ESM-2 model once so that it is available locally:

```bash
huggingface-cli download facebook/esm2_t12_35M_UR50D
```

Run all commands below from the repository root directory.

## Usage

### Generate ranked candidate peptides

```bash
python use.py \
  --peptide_class labeled \
  --total_num 100 \
  --target_log10_conc_um -0.699 \
  --output_csv Result.csv
```

Main options:

- `--peptide_class`: conditioning class, one of `labeled`, `hyd`, `cat`, `amp`, or `unlabeled` (default: `labeled`).
- `--num_peptides`: number of peptides to sample (default: `100`).
- `--target_log10_conc_um`: target concentration in log10(µM); `0.0` = 1 µM and `-1.0` = 0.1 µM.
- `--min_length`, `--max_length`, `--max_cys`, `--max_lys`: optional sequence constraints.

By default, accepted peptides contain 8–20 residues, no Cys, at most two Lys, and no homopolymer run longer than five residues.

The ranked candidates are written to `Result.csv`, and all generated sequences are written to `Resultall.csv`. The top 15 ranked candidates are also printed to the terminal.

To view all available options:

```bash
python use.py --help
```
