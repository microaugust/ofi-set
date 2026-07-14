# Order Flow Imbalance and Price Impact on the Stock Exchange of Thailand

A reproduction and extension of **Cont, Kukanov & Stoikov (2014), "The Price Impact of
Order Book Events"** on the Stock Exchange of Thailand (SET) — an emerging market with
wide discrete ticks, call-auction opens, and retail round-trip costs near 0.40%.

📄 **Paper:** [`paper/ofi_set_paper.pdf`](paper/ofi_set_paper.pdf) — full write-up with
methodology, results, and appendix tables. Every number in it is produced by the six
executed notebooks in [`notebooks/`](notebooks/).

## The four questions (and answers)

| # | Question | Answer |
|---|----------|--------|
| 1 | Does OFI explain contemporaneous mid-price changes on SET, reproducing CKS 2014? | **Yes.** Daily β positive on 87% of 250 stock-days, significant on 82%; sign-test z = 11.6. |
| 2 | Does a multi-level OFI using all 10 visible book depths improve explanatory power? | **Yes, a lot.** Mean stock-day R² rises from 0.12 (top-of-book) to 0.25 (weighted composite) to **0.91** (integrated 10-level fit). |
| 3 | Is the impact coefficient β stable over time? | **Partly.** A Kalman filter and a 2-state HMM both reject constancy statistically, but the drift is estimation noise (it *worsens* one-step prediction) and the regime effect has no consistent sign. Not exploitable. |
| 4 | Does OFI *predict* the next short-horizon move? | **No.** 97.7% of 30-second windows are flat. Conditional on a move, a logistic model's 0.543 accuracy is statistically indistinguishable from the 0.516 majority baseline, and even the best MLP (0.613) sits far below the ~0.77 break-even hit rate implied by SET costs. |

The headline finding is the separation between **price formation**, which the order book
explains almost completely, and **price prediction**, which it does not deliver on this
market.

## Repository layout

```
ofi-set/
├── paper/                  # LaTeX source + compiled PDF + figures
├── notebooks/              # six executed notebooks, run in order:
│   ├── 01_eda.ipynb            #   data quality, sessions, zero-inflation
│   ├── 02_baseline_ofi.ipynb   #   Q1: stock-day impact regressions, interval sweep
│   ├── 02b_multilevel_ofi.ipynb#   Q2: per-level OFI, composite, integrated fit
│   ├── 03_kalman.ipynb         #   Q3: time-varying beta, LR test, Q selection
│   ├── 04_hmm.ipynb            #   Q3: calm/turbulent regimes, interaction slopes
│   └── 05_predictive.ipynb     #   Q4: 3-class + conditional prediction, cost bar
└── src/                    # the pipeline the notebooks import
    ├── data/preprocessor.py    #   cleaning, session handling, tick sizes
    ├── features/ofi.py         #   L1 + multi-level OFI, window aggregation
    ├── models/baseline.py      #   stock-day OLS harness
    ├── models/kalman.py        #   scalar Kalman filter + Q-MLE
    ├── models/hmm.py           #   2-state Gaussian HMM regime detector
    └── utils/metrics.py        #   directional scoring, break-even hit rate
```

## Data (not included — see below)

Ten-level order-book snapshots for **10 SET stocks** (5 large-cap: AOT, PTT, KBANK,
ADVANC, CPALL; 5 mid-cap: GULF, BH, MINT, HMPRO, AP), collected through the
**Settrade Open API** bid/offer depth stream during continuous trading hours,
**18 March – 12 May 2026** (25 trading days per stock).

Each raw file is `data/raw/<SYMBOL>/<YYYY_MM_DD>.parquet` with 44 columns:

```
symbol, bid_flag, ask_flag,
bid_price1..10, ask_price1..10, bid_volume1..10, ask_volume1..10,
timestamp   (ISO-8601 string with +07:00 offset)
```

**The raw data is not distributed with this repository.** It is exchange market data
collected under the Settrade Open API terms, which do not permit redistribution. To
reproduce the dataset you need Settrade Open API access: subscribe to the bid/offer
depth stream for the ten symbols during SET trading hours (10:00–12:30, 14:30–16:30
Bangkok time) and write one parquet per symbol per day in the schema above; the
pipeline in `src/` takes it from there.

Every notebook is committed **with its outputs**, so all results, tables, and
diagnostics can be inspected without the data.

## Running it

```bash
pip install -r requirements.txt
jupyter lab notebooks/     # run 01 → 05 in order (requires data/raw/, see above)
```

The paper builds with [tectonic](https://tectonic-typesetting.github.io):

```bash
cd paper && tectonic ofi_set_paper.tex
```

## Honest-limitations notes

- ~8 weeks of data; one volatility environment.
- Snapshots, not a message feed — flow is inferred from consecutive book states.
- The integrated 10-level R² ≈ 0.9 is *price formation*, not forecastability: deep-level
  flows are partly determined jointly with the mid move inside the same window.
- Directional "edges" are benchmarked against the majority-class baseline and SET's
  cost structure, both of which they fail.

## Author

Supanutt Maleemongkol — MIT license (see [LICENSE](LICENSE)).
