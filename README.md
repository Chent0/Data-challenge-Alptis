# Alptis Data Challenge: Churn Prediction

This repository contains the code for predicting customer churn for a broker insurer (Alptis). 

The pipeline automatically downloads raw data from AWS S3, applies domain-specific feature engineering, runs NLP on customer emails, and saves the ready-to-use aggregated features back to S3.

## Repository Structure

The project is structured to separate configuration, core logic, and orchestration.

```text
PROJET_ALPTIS/
│
├── main.py                   # Main entry point to run the pipeline
├── data_processing.py        # Script that does the same thing as main.py
├── requirements.txt          # Python dependencies
│
├── src/                      # Core pipeline source code
│   ├── config/
│   │   └── settings.py       # Global variables, dates, and S3 paths
│   ├── utils/
│   │   └── s3_client.py      # S3 connection and file handling
│   ├── features/             # Feature engineering logic per domain
│   │   ├── base.py           
│   │   ├── consommations.py  # Health claims
│   │   ├── impayes.py        # Unpaid bills 
│   │   ├── reclamations.py   # Formal complaints 
│   │   └── interactions.py   # Emails & calls + NLP 
│   └── pipeline/
│       └── orchestrator.py   # Coordinates data loading, processing, and saving
│
├── notebooks/                # Notebooks
│   └── ...                   
│
├── docs/                     # Documentation regarding data choices
└── reports/                  # Deliverables, PNGs, and LaTeX/Beamer source
```

## How to Run the Pipeline

Simply execute the main script from your terminal:

```bash
python main.py
```

Or: 

```bash
python data_processing.py
```
