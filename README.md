# Alptis Data Challenge — Churn Prediction

**School:** ENSAE Paris (3rd Year)  
**Partner:** Alptis (Wholesale Insurance Broker)  
**Context:** Data Challenge 2024–2025

## 1. Project Overview

### Objective
The main goal of this project is to develop a predictive model to identify individual contract holders likely to initiate a **voluntary cancellation within the next 6 months**. This allows Alptis to implement targeted retention strategies, reduce churn, and optimize acquisition costs.

### The Problem
*   **Target Variable:** Binary Classification (`1` = voluntary cancellation, `0` = retention).
*   **Scope:** Individual health insurance contracts.
*   **Business Impact:** High acquisition costs and front-loaded commission structures make first-year retention critical.

### Timeline
*   **Phase 1:** Data Understanding & Foundations (Dec 2024)
*   **Phase 2:** Modeling & Validation (Jan - Feb 2025)
*   **Phase 3:** Interpretation, Business Impact & Reporting (March - April 2025)

---

## 2. Data Architecture

The data is hosted on the **GENES Onyxia** platform (S3 storage). The dataset consists of a main portfolio table enriched by three secondary transactional tables.

### Input Datasets

#### A. Main Table: `data_portefeuille`
*   **Description:** Snapshot of the contract portfolio. Contains static information about the client and the contract.
*   **Key Features:**
    *   **Client:** Age, gender, family structure (`client_structure_familiale`), location (`departement`, `code_postal`), regime (RO).
    *   **Contract:** Product type, guarantees, premiums (`cotisations`), contract age (`anciennete`), payment frequency.
    *   **Broker:** Broker network segmentation, commission type, commercial performance.
    *   **Target:** `target_resiliation_6mois`.

#### B. Secondary Tables (Transactional)
These tables contain one-to-many relationships (multiple rows per client) and require aggregation.

1.  **Healthcare Consumption (`data_consommation`)**
    *   Details on medical expenses and reimbursements.
    *   **Columns:** Amounts reimbursed by Alptis, by Social Security (RO), and Out-of-Pocket (RAC) broken down by category (Dental, Optical, Hospitalization, etc.).

2.  **Unpaid Premiums (`data_impaye`)**
    *   History of payment incidents.
    *   **Columns:** Amount unpaid, recovery actions taken (reminders, litigation), dates of incidents.

3.  **Claims & Complaints (`data_reclamation`)**
    *   Interactions regarding customer service issues.
    *   **Columns:** Date of complaint, channel (email, phone), reason/topic (reimbursement, management), resolution status, sensitivity level.

---

## 3. Current Pipeline & Methodology

*Current status as of Dec 2024 (Preprocessing & EDA).*

### 3.1 Data Engineering & Aggregation
To prepare the dataset for machine learning, we transformed the relational schema into a flat table (**one row per client**):

*   **Aggregation:**
    *   **Consumption:** Calculated mean reimbursements per category and total Out-of-Pocket expenses.
    *   **Unpaid:** Aggregated total/average unpaid amounts and counts of recovery actions.
    *   **Complaints:** Extracted the most frequent complaint channel/reason (mode) and counts of interactions.
*   **Merging:** All secondary tables were left-joined onto the main `data_portefeuille` using `client_code`.
*   **Missing Values:**
    *   Transactional `NaNs` (e.g., no unpaid record) were imputed with `0`.
    *   Categorical `NaNs` were treated as a specific "Unknown" or "None" category.
    *   Date flags were created to capture the existence of past interactions.

### 3.2 Feature Engineering
New features were created to capture business logic:
*   **`seg_garantie`:** Segmentation of clients (Eco, Standard, Premium) based on annual premium quartiles.
*   **`seg_produit`:** Clustering of insurance products based on volume and average cost.
*   **`seg_zone`:** Zoning based on tariff areas.
*   **Ratios:** Calculation of specific ratios like "Reimbursement rate" or "Claim frequency".

### 3.3 Exploratory Data Analysis (EDA)
Key insights identified during exploration:
*   **Imbalance:** The target class is unbalanced (~11% churn vs 89% retention).
*   **Geography:** Significant variance in churn rates across different French departments (e.g., higher churn in specific regions like dept 40 or 62).
*   **Product:** High correlation between specific legacy products and 100% churn rates (likely discontinued offers).

---

## 4. Setup & Usage

### Prerequisites
*   Access to **Onyxia** (GENES) with ENSAE credentials.
*   Python 3.10+ environment (Pandas, Numpy, Seaborn, Scikit-learn).

### Project Structure
```bash
.
├── data/                  # Local data storage (do not commit confidential data)
├── notebooks/             # Jupyter notebooks for exploration
│   ├── 01_preprocessing.ipynb  # Aggregation and cleaning (Done)
│   ├── 02_eda.ipynb            # Visualizations (Done)
│   └── 03_modeling.ipynb       # Planned: Baseline models
├── src/                   # Source code for modular functions
├── output/                # Generated reports and figures
└── README.md              # Project documentation
```

### How to Run
1.  Launch a JupyterLab service on Onyxia.
2.  Clone this repository.
3.  Ensure access to the S3 bucket: `s3://projet-bdc-data/alptis/training/`
4.  Run `01_preprocessing.ipynb` to generate the aggregated dataset.

---

## 5. Team
*   **Students:** HOUNKPEVI Crespin elisee, CHEN Thomas, DUMONT Mathis, 
KEITA Xavier-Bouna
*   **Faculty:** Yuanzhe Tang, Michael Visser
*   **Company Contact:** Quentin Morel (Alptis)

---
*Note: This data is strictly confidential. Do not share outside the secure environment.*