# Used Car Price Estimator

Describe a used car and get an estimated US price, from a model trained on about 4,000 real listings.

![The app estimating a 2020 Toyota Camry](docs/app.png)

## Quick start (Windows)

1. Install [Python 3.12 or newer](https://www.python.org/downloads/) and tick "Add python.exe to PATH".
2. Download this repository and double-click **`setup.bat`**. It installs everything, trains the model in a few seconds and opens the app.
3. Next time, double-click **`run.bat`**.

More options are in [SETUP.md](SETUP.md).

## How accurate is it?

Tested on 20% of the listings, which the models never saw in training:

| Model | R² | Average error | RMSE |
|---|---|---|---|
| **Random forest** (used by the app) | **0.860** | **$7,342** | $14,554 |
| XGBoost | 0.847 | $7,685 | $15,232 |
| Linear regression | 0.768 | $12,344 | $18,745 |

Treat an estimate as a starting point, not a valuation. The data covers US listings up to $300,000, and prices were collected at one point in time, so they will not follow the market.

An earlier version reported a slightly better 0.876. It grouped cars into Budget, Mid-Range and Luxury using every price, including the prices it was then tested on. That is now learned from the training cars only, and a test checks it stays that way.

## How it works

```mermaid
flowchart LR
    A[Raw listing] --> B[Clean text: mileage, engine, colour]
    B --> C[Fill gaps and add price segment]
    C --> D[Encode and scale]
    D --> E[Random forest]
    E --> F[Estimated price]
```

Cleaning, encoding and the model are saved together as one scikit-learn pipeline, so a single car goes through exactly the same steps as the training data.

![Price against age and mileage](docs/listing_overview.png)

## Command line

```
python train.py      # train all three models, save the best
python explore.py    # redraw the charts in docs/
python predict.py --brand Toyota --model "Camry LE" --year 2020 --mileage 45000 --fuel Gasoline --transmission Automatic --clean-title
python -m pytest     # run the tests
```
