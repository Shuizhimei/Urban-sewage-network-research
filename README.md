# Cost-effective sensor optimization and sensibility of large-scale urban sewage networks

The project combines network analysis, stream-pattern indicators, and NSGA-II sensor placement optimization. It evaluates a network's topology and computes sensibility as the trade-off between sensor coverage and search cost.

## Features
- Optimizes sensor placement with NSGA-II using:
  - Sensor count
  - Network coverage
  - Search cost
- Extracts Pareto-front results and quantify sensibility indexs.
- Computes network topological indicators.
- Compares sewage networks with idealized binary-tree reference networks.

## Project structure

```text
.
├── Optimization/
│   ├── main.py          # NSGA-II optimization entry point
│   ├── evolution.py     # Evolutionary search loop
│   ├── problem.py       # Optimization problem and objective evaluation
│   ├── objective.py     # Sensor count, coverage, and search-cost objectives
│   ├── topology.py      # Subnetwork extraction
│   └── utils.py         # NSGA-II sorting and population operators
├── network_analysis.py
├── stream_pattern_analysis.py
└── get_sensibility.py
```

## Requirements

- Python 3.10
- NumPy
- SciPy
- pandas
- Matplotlib
- NetworkX
- seaborn
- tqdm

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "networkx<3" numpy scipy pandas matplotlib seaborn tqdm
```

## Data layout

The scripts expect prepared pickle data under `DATA/real_life_case_network/`:

```text
DATA/
└── real_life_case_network/
    └── <REGION>_prepared/
        ├── pipe_<REGION>_clean_relabel.pkl
        ├── upstream_set.pkl
        ├── upstream_arr.pkl
        └── conn_dict.pkl
```

## Usage

Run commands from the repository root.

### Optimize sensor placement

```bash
PYTHONPATH=. python Optimization/main.py \
  --region TM \
  --iter 10000 \
  --mp 0.10 \
  --cp 0.80 \
  --upbound 40 \
  --lowerbound 40 \
  --cc 0 \
  --netdir DATA/real_life_case_network/ \
  --outdir TESTOUTPUT/real_life_case_nsga_no_dup/
```

Key arguments:

| Argument | Default | Description |
|---|---:|---|
| `--region` | `TM` | Region identifier |
| `--iter` | `10000` | Number of NSGA-II generations |
| `--mp` | `0.10` | Mutation probability |
| `--cp` | `0.80` | Crossover probability |
| `--upbound` | `40` | Maximum sensor count |
| `--lowerbound` | `40` | Minimum sensor count |
| `--cc` | `0` | Coverage constraint |
| `--netdir` | `DATA/real_life_case_network/` | Prepared network input directory |
| `--outdir` | `TESTOUTPUT/real_life_case_nsga_no_dup/` | Optimization output directory |


### Analyze network indicators

```bash
python network_analysis.py --region TM --outfile Result/network_indicators.csv
```

This writes a row of network indicators to the CSV file and produces plots under `Data_overview/<REGION>/`.

### Analyze stream patterns

```bash
python stream_pattern_analysis.py --region TM
```

This adds stream-pattern statistics to `Result/network_indicators_sum.csv`.

### Calculate network sensibility

```bash
python get_sensibility.py \
  --region ST \
  --iter 10000 \
  --sensor_num 120 \
  --netdir TESTOUTPUT/real_life_case_nsga_no_dup/
```

The script reads the optimization solution, fits the coverage-versus-resolution Pareto front, and prints the fitted sensibility coefficient. 