# sisso-post

Post-processing toolkit for [SISSO](https://github.com/rouyang2017/SISSO) output files. Automates feature renaming, model assembly, metric evaluation, and scatter plot generation.

## What it does

1. Reads `train.dat` and maps original feature names to short letter labels (`a`, `b`, `c`, …)
2. Copies required SISSO output files into a clean working directory
3. Parses `Uspace.expressions` and writes `feature.csv` with renamed formulas and SIS scores
4. Assembles linear model formulas from `top*D00*` and `top*D00*_coeff`
5. Evaluates the top-N models on train/verify sets — computes RMSE, MaxAE, and R²
6. Saves scatter plots (`b_pred` vs `b_true`) for each evaluated model

## Requirements

- Python >= 3.8
- `pandas`, `numpy`, `matplotlib`

```bash
pip install pandas numpy matplotlib
```

## Usage

```bash
python sisso_post.py [--workdir sisso_workdir] [--train train.dat] [--verify verify.dat] [--top N]
```

Run from the directory containing your SISSO output files. If `--top` is omitted, you will be prompted interactively.

**Expected input files:**

```
train.dat
verify.dat
SIS_subspaces/Uspace.expressions
top*D00*
top*D00*_coeff
```

## Output

All results are saved to the working directory (default: `sisso_workdir/`):

| File | Description |
|------|-------------|
| `name_map.csv` | Mapping of original feature names to letter labels |
| `feature.csv` | Renamed feature formulas with SIS scores |
| `models.csv` | Model formulas, SISSO-reported and evaluated metrics |
| `formula_records.csv` | Per-model feature IDs, formulas, and coefficients |
| `plots/` | Scatter plots for each evaluated model |

## License

MIT
