# Alptis Data Challenge: churn prediction

**Project:** predict individual contract cancellations (churn) within a 6-month horizon.  
**Context:** ENSAE 3rd Year Data Challenge (2025-2026).  
**Platform:** GENES Onyxia.

---

## 👥 Team & Responsibilities

| Student | Focus Area | Status |
| :--- | :--- | :--- |
| **Crespin** | `data_portefeuille` + **Master Merge & Modeling** | 🔄 In Progress |
| **Mathis** | `data_impaye` (Unpaid premiums) | ✅ **Done** |
| **Thomas** | `data_consommation` (Healthcare expenses) | ⏳ To Do |
| **Bouna** | `data_reclamation` (Complaints/Claims) | ⏳ To Do |

---

## 📂 Repository Structure

To ensure reproducibility and easy merging, we follow this structure:

```text
PROJET_ALPTIS/
│
├── data/
│   ├── raw/                  # Source files (Read-only / S3)
│   ├── processed/            # Aggregated files (1 row per client)
│   │                         # Output of individual notebooks
│   └── final/                # Final merged dataset for Modeling
│
├── docs/                     # Documentation 
│   ├── README_IMPAYES.md     # Specific documentation for unpaid data
│   └── ...                   # Docs for other datasets
│
├── notebooks/                # Working notebooks
│   ├── 01_preprocessing_portefeuille_Crespin.ipynb
│   ├── 01_preprocessing_impayes_Mathis.ipynb
│   ├── 01_preprocessing_conso_Thomas.ipynb
│   ├── 01_preprocessing_reclam_Bouna.ipynb
│   └── 02_merge_and_baseline_Crespin.ipynb
│
├── reports/                  # Deliverables
│   ├── figures/              # Exported PNGs for reports
│   └── presentation_latex/   # Source code for Beamer/Slides
│
├── requirements.txt          # Python dependencies
└── README.md                 # Project Overview
```

---

## ⚙️ Setup & Installation

1.  **Environment:** use a Jupyter Data Science service on Onyxia.
2.  **Dependencies:** install required libraries (especially `s3fs` for data access).
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚀 Workflow Strategy

1.  **Split:** each member works on their specific dataset in a dedicated notebook.
2.  **Process:**
    *   Flean data (dates, types).
    *   **Feature Engineering:** aggregate transactional data to create **client-level indicators** (e.g., *Total amount unpaid*, *Frequency of claims*, *Avg consumption*).
3.  **Output:** save the processed dataframe as a `.csv` in `data/processed/`.
4.  **Merge:** Crespin joins all processed CSVs onto the main `Portefeuille` base using `client_code` (Left Join).
5.  **Model:** Train baseline models (Logistic Regression, Random Forest) on the merged dataset.

---

## ✅ Task List (Roadmap)

### Phase 1: Preprocessing & Aggregation (Deadline: Monday Night)
- [x] **Portefeuille (Crespin)** 
- [x] **Impayés (Mathis)**
- [ ] **Consommation (Thomas)** 
- [ ] **Réclamation (Bouna)** 

### Phase 2: Consolidation
- [ ] **Documentation:** ensure each folder in `docs/` explains how to fill NaNs after merging.
- [ ] **Master Merge:** join all 4 datasets into `data/final/base_complete.csv`.
- [ ] **Review:** check for data leakage (ensure no future data is used).

### Phase 3: Deliverables
- [ ] **LaTeX Presentation:** compile individual parts into the main Beamer.
- [ ] **Baseline Model:** first churn prediction results.