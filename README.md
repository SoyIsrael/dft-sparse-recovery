Recovers an s-sparse signal of length n from only its first 2s DFT coefficients. The solver builds an annihilating-filter system from the coefficients, finds the support from the filter's roots, then solves for the nonzero values. Experiments test robustness to noise, wrong sparsity assumptions, and extra measurements.

## How to Start it

1. Clone the repo and navigate to the project folder:
```bash
git clone https://github.com/SoyIsrael/dft-sparse-recovery.git
cd dft-sparse-recovery
```

2. Set up the virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy matplotlib # Installing necessary packages
```

3. Run the solver:
```bash
python3 solver.py
```

4. Run the noise experiment:
```bash
python3 noise_experiment.py
```

5. Run the sparsity mismatch experiment:
```bash
python3 sparsity_mismatch_experiment.py
```

6. Run the extra measurements experiment:
```bash
python3 extra_measurements_experiment.py
```
