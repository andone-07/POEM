# POEM: Phase-Aware SO(2) Feature Rotation for Time Series Forecasting Under Periodicity Drift

This repository contains the implementation of **POEM** for the AAAI 2027 paper:
**“POEM: Phase-Aware SO(2) Feature Rotation for Time Series Forecasting Under Periodicity Drift.”**

### Environment Setup

Create a Python 3.10 environment and install the required dependencies:

```bash
conda create -n poem python=3.11
conda activate poem
pip install -r requirements.txt
```

### Dataset Preparation

Place the benchmark datasets in the `./dataset` directory using the following structure:

```text
dataset/
├── ETT-small/
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── exchange_rate/
│   └── exchange_rate.csv
├── weather/
│   └── weather.csv
├── NN5/
│   └── nn5_daily_dataset.csv
├── US_Birth/
│   └── us_births_dataset_1.csv
└── ZafNoo/
    └── ZafNoo.csv
```

### Running Experiments

Run the corresponding script for each benchmark:

```bash
# ETT benchmarks
bash ./scripts/POEM/ETTh1.sh
bash ./scripts/POEM/ETTh2.sh
bash ./scripts/POEM/ETTm1.sh
bash ./scripts/POEM/ETTm2.sh

# Other benchmarks
bash ./scripts/POEM/exchange.sh
bash ./scripts/POEM/Weather.sh
bash ./scripts/POEM/NN5.sh
bash ./scripts/POEM/US_Birth.sh
bash ./scripts/POEM/ZafNoo.sh
```
