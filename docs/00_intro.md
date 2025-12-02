# Data Challenge with Alptis — Project Notes

## ESPACE COMMUN SECURISE : https://code.groupe-genes.fr/

## ACCEDER AUX DONNEES :
https://onyxia.lab.groupe-genes.fr/file-explorer


## 1) Context & Stakeholders
- **School / Program:** ENSAE — 3rd year
- **Team:** 4 students
- **Company:** **Alptis** (wholesale insurance broker)
- **Scope:** Individual contracts only
- **Faculty:** Yuanzhe **TANG**, Michael **VISSER**
- **Company contact:** Quentin **MOREL** — <Q.MOREL@alptis.fr>

---

## 2) Logistics & Cadence
- 4 meetings with Alptis (incl. kick-off + checkpoints + final)
- Data are **private / confidential**
- Work mode: act as consulting team (problem framing → modeling → delivery)

---

## 3) Deliverables & Timeline (2024–2025)
| When | What |
|---|---|
| **Early December** | Data exploration, problem framing, first baselines/regressions |
| **End of January** | Methodology selection (models, features, evaluation plan) |
| **End of February** | Checkpoints / interim results |
| **Early April** | Final meeting (early report version) |
| **Mid-April** | **Final report** (≤ 25 pages, **English**) + **commented Python code** |
| **End of April** | **Slide deck** (20 min presentation + 10 min Q&A) |

---

## 4) Business Background

### 4.1 Value chain
1. **Alptis designs** the product (target, needs, pricing).
2. A **partner insurer** bears the financial risk.
3. **Distribution** via a network of brokers.
4. **Administration** of contracts handled by Alptis.

### 4.2 Distribution channels (relevance for cancellations)
- **Broker agency (in-person):** tends to produce more **loyal** customers.
- **Online brokers/aggregators:** customers more **price-sensitive**, churn more often.
- **Call-center prospecting:** possible **regret/early churn** after signup.

### 4.3 Broker commissions (how they are set)
- **Linear:** constant commission rate over time (e.g., 15% every year).
- **Front-loaded:** higher rate in year 1 (e.g., 30% in Y1, then 10%).  
  - For front-loaded structures, brokers **pay back part of the commission** if the contract is cancelled in the first **two years**.
- Sometimes commissions are **paid as a single annual installment**.

### 4.4 Premium adjustments (January 1st renewal)
- **Automatic age-based increase:** typically **2–3%**.
- Possible **negotiated** adjustments with the insurer.

### 4.5 Cancellation focus
- ~**67%** of total cancellations are **consumer-initiated** → **our focus**.
  - Customers may cancel **any time after the first year**.
  - They may also terminate **on December 31** before renewal.

### 4.6 Why retention matters
- **High acquisition costs**.
- **High first-year commissions** (especially with front-loaded schemes).
- Products often **not profitable in early years**.

### 4.7 Business model & cash flows

#### Who does what?
- **Client (policyholder):** buys the contract, pays the premium.
- **Retail broker** (agency, online, call center): advises and sells.
- **Alptis (wholesale broker / administrator):** designs the offer, manages the broker network, and handles policy admin (onboarding, billing, customer service).
- **Partner insurer (risk carrier):** bears the insurance risk, pays claims/benefits, validates pricing/terms.

#### Money flows (high level)
```

Client ── premium ──► Alptis (billing/administration)
│                           │
│                           ├─► Broker commission (linear or front-loaded)
│                           ├─► Alptis administration/management fees
│                           └─► Technical premium transferred to the insurer
│                                                  │
└◄── claims/benefits paid ◄────────────────────────┘

```
---

## 5) Challenge Definition

- **Objective:** Predict **voluntary cancellations** within the **next 6 months**.
- **Target variable:** Binary  
  - `1` = voluntary cancellation  
  - `0` = no voluntary cancellation
- **Evaluation split (as provided):**
  - **Training set:** data up to **Nov 30, 2023**
  - **Validation set:** **30%** of data up to **Nov 30, 2024**
  - **Final evaluation set:** **70%** of data up to **Nov 30, 2024**

> _Note:_ Splits imply modeling with information available prior to each cutoff; ensure **no leakage** across time.

---

## 6) Available Data 

- **Customer data:** demographics, contract details, premiums.
- **Broker data:** profile, **channel**, commissions, **portfolio** trends.
- **Healthcare expenses:** monthly aggregates by type of care.
- **Interactions:** emails/calls, reasons, content summaries.
- **Complaints:** issue types, channel, severity/sensitivity.
- **Unpaid premiums:** actions taken following **payment-related** issues.

---

## 7) Work Plan — Phases

### Phase 1: Data Understanding & Foundations
**Objective:** Understand the structure, quality, and characteristics of the datasets.  
**Tasks:**
- Analyze the main customer table.
- Explore secondary tables.
- Identify how to **aggregate** or **summarize** the tables.
- Check data quality: missing values, consistency, outliers.
- **Visualize** key relationships between features.
- Test simple baseline models.
**Goal:** Build solid **foundations** for modeling.

### Phase 2: Modeling & Validation
**Objective:** Develop and validate predictive models for contract cancellations.  
**Tasks:**
- Train/validate with the prescribed temporal splits; prepare final evaluation.
- Compare candidate models; perform hyperparameter tuning; calibrate probabilities.
**Goal:** Identify the **best-performing** model (accuracy + business suitability).

### Phase 3: Interpretation & Business Impact
**Objective:** Communicate findings and demonstrate the business value of the model.  
**Tasks:**
- Model **interpretability** (global & local), feature importance, SHAP.
- Quantify **business impact** (actionable lift, expected savings, contact policy).
- **Metric justification** (choice of AUC and complementary metrics such as PR/AUPRC).
- **Leaderboard:** teams/models ranked by AUC (and secondary metrics).

---

## 8) Data Access & Environment (GENES Onyxia)

### How to access the data
- Use **GENES Onyxia**.
- Access with your **ENSAE** account.
- Launch a service from the **“Catalogue de services”**.

### Inside a Python service
- Set up a **working directory** with `code/`, `data/`, `output/` folders.
- **Plan task allocation** beforehand to avoid simultaneous edits in the same notebook.
- **Back up** data to **S3 storage** and/or local storage as needed.
- Access through the **Onyxia web interface**.
- **Lifetime:** each Onyxia service is valid for **2 weeks** only.

### Getting help for Onyxia
- Teachers on Teams: **datalab**.
- By email: **support@ensae.fr** (add **[BDC]** in the subject).

---
