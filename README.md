# Malligai Fibernet - AI/ML Project

## Project Overview

This project predicts broadband customer churn and classifies
customer support tickets using machine learning and natural
language processing.

## Requirements

- Python 3.12
- pandas
- scikit-learn
- matplotlib
- pytest

## Installation

Create and activate a virtual environment:

    python3.12 -m venv .venv
    source .venv/bin/activate

Install the required libraries:

    pip install -r requirements.txt

## How to Run

| Task | Command |
|---|---|
| Data cleaning and EDA | `python prep.py` |
| Churn prediction | `python train.py` |
| Ticket classification | `python tickets.py "net not working since morning"` |

## Unit Testing

    python -m pytest -v

## Documentation

- MODEL_CARD.md - Model performance, fairness and limitations.
- BUGS.md - Six identified bugs, corrections and verification.

## Automated Testing

GitHub Actions automatically runs the unit tests on every
push and pull request.
