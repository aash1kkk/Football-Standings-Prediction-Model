# Football Standings Prediction Model

## Overview

The Football Standings Prediction Model is a machine learning-based system that predicts the final league standings of football teams using historical season statistics and current season performance.

The model trains on historical league data to learn team performance patterns and predicts each team's expected points-per-match (PPM). A Monte Carlo simulation is then used to simulate the remaining fixtures thousands of times to estimate the final league table.

---

## Features

- Historical football season data processing
- Automatic feature engineering using per-match statistics
- XGBoost regression model for team strength prediction
- Monte Carlo simulation for remaining fixtures
- Final league standings prediction
- Team-wise projected wins, draws, losses, and points
- Model performance evaluation using RMSE, MAE, and R²

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Computation |
| Scikit-learn | Data Preprocessing & Evaluation |
| XGBoost | Regression Model |
| tqdm | Progress Monitoring |
| Google Colab | Development Environment |

---

## Workflow

```
Historical Season Data
        │
        ▼
Data Cleaning & Alignment
        │
        ▼
Feature Engineering
 (Per Match Statistics)
        │
        ▼
Train/Test/Validation Split
        │
        ▼
Standard Scaling
        │
        ▼
XGBoost Regression Model
        │
        ▼
Predict Team Strength
 (Points Per Match)
        │
        ▼
Current Season Statistics
        │
        ▼
Remaining Fixtures
        │
        ▼
Monte Carlo Simulation
(1000 Simulations)
        │
        ▼
Predicted Final League Standings
```

---

## Dataset

The project requires three types of input datasets.

### 1. Historical Season Data

Multiple CSV/Excel files containing previous league seasons.

Each dataset should contain statistics such as:

- Squad
- Wins
- Draws
- Losses
- Goals
- Goal Difference
- Points
- Rank

---

### 2. Current Season Statistics

Current season statistics after a fixed number of matches.

Example:

- Squad
- Matches Played
- Goals
- Possession
- Shots
- Expected Goals (xG)
- Defensive Statistics

---

### 3. Fixtures File

CSV containing remaining fixtures.

Format:

| home | away |
|------|------|
| Arsenal | Chelsea |
| Liverpool | Tottenham |

---

### 4. Current League Table

Current standings including:

- Team
- Matches Played
- Points

---

## Model

The project uses **XGBoost Regressor** to predict **Points Per Match (PPM)**.

### Training Configuration

- Estimators: 500
- Learning Rate: 0.05
- Maximum Depth: 6
- Subsample: 0.8
- Column Sample: 0.8
- Random State: 42

---

## Feature Engineering

The model converts raw season statistics into **per-match features**.

Examples:

- Goals per Match
- Assists per Match
- Wins per Match
- Shots per Match
- xG per Match
- Defensive Actions per Match

Columns with excessive missing values (>70%) are automatically removed.

---

## Data Split

The dataset is divided into:

| Dataset | Percentage |
|----------|------------|
| Training | 75% |
| Validation | 10% |
| Testing | 15% |

---

## Simulation

The trained model predicts each team's expected Points Per Match (PPM).

A Monte Carlo simulation is then performed using:

- 1000 season simulations
- Poisson Goal Model
- Home Advantage
- Random Match Variability

For every simulation:

- Remaining fixtures are played
- League points are updated
- Final standings are recorded

The average of all simulations is reported as the predicted league table.

---

## Evaluation Metrics

The following metrics are calculated.

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score
- Prediction Accuracy
- Percentage of predictions within ±10% of actual values

---

## Installation

Clone the repository.

```bash
git clone https://github.com/<username>/Football-Standings-Prediction-Model.git

cd Football-Standings-Prediction-Model
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run the notebook or Python script.

```bash
python football_prediction.py
```

The program will prompt you to upload:

1. Historical season datasets
2. Current season statistics
3. Remaining fixtures
4. Current league table

The predicted final standings will then be generated.

---

## Project Structure

```
Football-Standings-Prediction-Model/
│
├── README.md
├── requirements.txt
├── football_prediction.py
├── datasets/
│   ├── historical/
│   ├── current/
│   └── fixtures/
│
├── sample_output/
│   └── predicted_standings.csv
│
└── notebooks/
```

---

## Sample Output

The model predicts:

- Expected Final Points
- Expected Wins
- Expected Draws
- Expected Losses
- League Position

Example:

| Rank | Team | Mean Final Points |
|------|------|-------------------|
| 1 | Arsenal | 91.6 |
| 2 | Manchester City | 87.4 |
| 3 | Liverpool | 84.8 |



---

## Future Improvements

- Player-level statistics
- Expected Goals (xG) integration
- Deep Learning models (LSTM/Transformer)
- Bayesian team strength estimation
- Live prediction updates during the season

---

## Results

The model is evaluated using multiple regression metrics.

Example output:

```
Train → RMSE = ...
Validation → RMSE = ...
Test → RMSE = ...

Train → MAE = ...
Validation → MAE = ...
Test → MAE = ...

R² Score = ...

Prediction Accuracy = ...
```

---

## Dependencies

- pandas
- numpy
- scikit-learn
- xgboost
- tqdm

Install using:

```bash
pip install -r requirements.txt
```

---
