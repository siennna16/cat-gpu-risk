# GPU-Accelerated Catastrophe Risk Modelling
**A Monte Carlo approach for a South-East Asia property book**

Independent project | Insurance & reinsurance analytics | Python, NumPy, PyTorch (CUDA)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/siennna16/cat-gpu-risk/blob/main/notebooks/cat_gpu_risk_colab.ipynb)

This repo builds a small but complete catastrophe model, end to end, and measures where a GPU actually helps:

```
synthetic exposure ─► stochastic event catalogue ─► Event Loss Table (events × locations)
      ─► Monte Carlo Year Loss Table ─► AAL · VaR · TVaR · OEP/AEP ─► Cat XoL layer analysis
```

The same model code runs on **NumPy (CPU)** and **PyTorch (CPU or CUDA GPU)** through a thin backend layer, so the CPU-vs-GPU comparison is like for like: same assumptions, same inputs, same outputs, checked against each other by tests.

> All data is synthetic and every parameter is illustrative. Nothing here represents a real portfolio, a vendor cat model or a market price.

---

## The model

| Component | What it does |
|---|---|
| **Exposure** | 5,000 commercial property locations, USD 40bn TIV, across Manila, Cebu, Ho Chi Minh City, Hanoi, Jakarta, Surabaya and Bangkok; four construction classes. |
| **Event catalogue** | 20,000 stochastic events from six source zones: typhoon (Philippines, Vietnam/SCS), earthquake (Java–Sumatra, Philippines; truncated Gutenberg–Richter magnitudes) and flood (Chao Phraya, Jakarta). Each event carries an annual rate. |
| **Hazard** | Radial typhoon wind profile; distance-based earthquake intensity (MMI); basin flood depth by site elevation and event extent. |
| **Vulnerability** | Mean damage ratio curves by construction class for each peril. |
| **Financial terms** | Per-location deductible as % of TIV (TC 1%, EQ 2%, FL 1%). |
| **ELT** | Mean loss, standard deviation and exposed value per event (100m event–location pairs). |
| **YLT simulation** | Poisson frequency, event selection by rate, Beta-distributed secondary uncertainty. Fully vectorised over all occurrences. |
| **Risk metrics** | AAL, OEP/AEP curves, VaR, TVaR, peril contribution to AAL vs to the 1-in-200 tail (co-TVaR). |
| **Reinsurance** | Occurrence Cat XoL layers with reinstatements; expected loss, loss on line, attachment probability, indicative ROL; a 10 × 10 attachment × limit sensitivity grid. |

## Results (200,000 simulated years, CPU run)

| Metric | USD m |
|---|---:|
| Average Annual Loss (AAL) | 128 (0.32% of TIV) |
| 1-in-100 OEP / AEP | 1,117 / 1,259 |
| 1-in-200 OEP / AEP (VaR 99.5%) | 1,454 / 1,602 |
| TVaR 99.5% (AEP) | 2,149 |

**Earthquake is 27% of the AAL but 72% of the 1-in-200 tail.** Flood is the largest AAL contributor (40%) yet only 19% of the tail; typhoon is 33% of AAL and 9% of the tail. A book managed on AAL alone would buy cover for the wrong peril.

![EP curves](results/charts/ep_curves.png)
![Peril contribution](results/charts/peril_contribution.png)

### Illustrative Cat XoL programme (one reinstatement each)

| Layer | Structure | Expected loss | Loss on line | Attaches about once in | Indicative ROL |
|---|---|---:|---:|---:|---:|
| 1 | 150m xs 150m | 23.5m | 15.6% | 5 years | 27.5% |
| 2 | 300m xs 300m | 18.2m | 6.1% | 10 years | 12.9% |
| 3 | 600m xs 600m | 10.6m | 1.8% | 30 years | 5.2% |
| 4 | 800m xs 1,200m | 3.3m | 0.4% | 118 years | 2.0% |

Indicative ROL = (EL + 0.25σ) ÷ (1 − 10% expenses) ÷ limit. This is a teaching loading, not a market price.

![Layer grid](results/charts/layer_loss_on_line_grid.png)

## Performance

All timings below come from **one Google Colab session**: its 2-core CPU for NumPy and PyTorch-CPU, and an **NVIDIA Tesla T4** for PyTorch-CUDA. Same code, same inputs.

| Stage | Size | NumPy (CPU) | PyTorch (CPU) | PyTorch CUDA (T4) | GPU speed-up |
|---|---|---:|---:|---:|---:|
| ELT (events × locations) | 20k × 20k = 400m pairs | 22.7 s | 19.7 s | **0.53 s** | **42×** |
| YLT | 1m years | 0.49 s | 0.94 s | **0.017 s** | **29×** |
| YLT + 100 XoL layers | 1m years | 4.83 s | 2.41 s | **0.41 s** | **12×** |

- **The biggest gain is where the compute is.** The event × location step is 42× faster on the GPU, and the gap widens with portfolio size: 26× at 1,000 locations, 32× at 5,000, 42× at 20,000.
- **No accuracy cost.** GPU and NumPy event losses agree to a maximum relative difference of 7.4e-05.
- **Memory is modest:** peak GPU memory 1.7 GB for the largest ELT run, 275 MB for the 100-layer grid over a million years.
- With about two loss-causing events a year, the year simulation is already fast on a CPU; at vendor scale (hundreds of thousands of events, millions of locations) the ELT step is what turns hours into minutes.

![Benchmark (CPU run)](results/benchmark_cpu/benchmark.png)

*Chart: an earlier CPU-only run (NumPy vs PyTorch-CPU). Run the Colab notebook to reproduce the GPU chart.*

## Run it

```bash
pip install -r requirements.txt
python scripts/run_model.py --backend numpy --years 200000     # full model + charts -> results/
python scripts/benchmark.py --quick                             # CPU benchmark
python -m pytest -q                                             # correctness tests
```

On a GPU: open `notebooks/cat_gpu_risk_colab.ipynb` in Google Colab, choose *Runtime → Change runtime type → T4 GPU*, and *Run all* (or click the Open in Colab badge above). Or: `python scripts/run_model.py --backend torch-cuda --years 1000000`.

## Validation

`tests/test_model.py` checks that:
- the GPU/torch ELT matches the NumPy ELT to float32 precision;
- the simulated AAL equals the analytic Σ(rate × mean loss), with and without secondary uncertainty;
- NumPy and torch simulations agree on AAL and the 1-in-100 within sampling error;
- OEP ≤ AEP in every year, peril losses add up to the total, TVaR ≥ VaR;
- layer losses respect limits and reinstatement caps, and equal clip(loss − attachment, 0, limit) in single-event years.

## Repository layout

```
catmodel/
  backend.py     NumPy / PyTorch backend (random numbers, segment reductions, timing)
  catalogue.py   synthetic exposure and stochastic event catalogue
  elt.py         hazard → vulnerability → financial module → Event Loss Table
  ylt.py         Monte Carlo year simulation and XoL layer losses
  metrics.py     AAL, EP curves, VaR, TVaR, peril contribution
  treaty.py      Cat XoL layer analysis and sensitivity grid
scripts/         run_model.py, benchmark.py
notebooks/       Colab notebook (GPU)
tests/           correctness tests
results/         outputs from the CPU run
```

## Limitations

- Synthetic hazard: point-footprint typhoons (no tracks or decay over land), one generic earthquake attenuation, bathtub-style floods.
- Vulnerability curves are illustrative and not calibrated to claims data.
- Deductibles apply to the mean damage ratio; secondary uncertainty is added at event level, with location correlation as a single parameter.
- No demand surge, post-event loss amplification or non-modelled perils.
- Pricing uses a standard-deviation loading only: no cost of capital, reinstatement premium or market cycle.

## Next steps

- **Phase 2 (ML):** train a surrogate model (e.g. gradient boosting or a small neural net) to predict event losses from event parameters, and compare its speed and tail accuracy with the full ELT calculation.
- Typhoon tracks with wind-field decay along the path.
- Reinstatement premiums and a capital-based pricing view (e.g. return on 1-in-200 capital).
- Retrocession view: price the reinsurer's own retro on the layer losses.
