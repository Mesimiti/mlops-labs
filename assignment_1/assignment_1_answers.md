# Module 1: Introduction to MLOps — Assignment 1

## Short Answer Questions (2 x 5 = 10 Marks)

1. **Definition and Importance of MLOps**
   - **Definition:** MLOps is a set of engineering practices, workflows, and automated pipelines that connect ML model development (training, validation, experimentation) with reliable production deployment, monitoring, and governance.
   - **Importance:** It bridges notebook or local experiments and live production systems, preserves reproducibility across data, code, and hyperparameters, and supports safe retraining when data or model behavior shifts.

2. **Two Challenges in Adopting MLOps**
   - **Data and Concept Drift:** Real-world input distributions and target relationships shift over time, causing model accuracy to degrade quietly without continuous monitoring and retraining triggers.
   - **Reproducibility and Environment Mismatches:** Models depend on dataset versions, preprocessing steps, random seeds, library versions, and runtime environments; without versioning and consistent environments, results are hard to reproduce or deploy reliably.

3. **Difference Between DevOps and MLOps**
   - **Focus:** DevOps primarily manages deterministic application code, CI/CD builds, and service reliability, whereas MLOps manages probabilistic models alongside evolving datasets, pipelines, evaluation metrics, and model lineage.
   - **Lifecycle and Triggers:** DevOps releases are typically driven by code commits or scheduled releases, whereas MLOps workflows also require data validation, model quality checks, and retraining triggered by drift or metric degradation.

4. **Two Advantages of MLOps in Enterprises**
   - **Faster, Safer Releases:** Standardized experiment tracking, automated validation, and repeatable deployment workflows shorten time-to-market while reducing manual release errors.
   - **Governance and Cost Visibility:** Centralized tracking of datasets, model versions, parameters, and metrics supports compliance and auditing while helping manage training and inference compute costs.

5. **Real-World Application of MLOps**
   - **Financial Fraud Detection:** Transaction scoring models are monitored on live payment traffic for precision/recall shifts and concept drift, using automated pipelines to validate and retrain models on newly confirmed fraud labels before promotion.

---

## Long Answer Questions (5 x 3 = 15 Marks)

### Q1. Need for MLOps in the Machine Learning Lifecycle
A machine learning lifecycle covers problem framing, data collection and cleaning, feature engineering, model training and hyperparameter tuning, evaluation, deployment, monitoring, and retraining. Without MLOps, teams often struggle with the prototype-to-production gap where models work in isolated notebooks or scripts but stall or fail in production.
- **Experiment-to-Production Alignment:** Interactive experimentation differs from production needs such as modular pipelines, versioned artifacts, and predictable latency.
- **Data and Lineage Tracking:** Because model behavior depends on both code and data, tracking dataset snapshots, transformations, and parameters prevents irreproducible runs and leakage.
- **Drift Detection and Retraining:** Production inputs can suffer from missing values, schema changes, or data/concept drift, requiring automated checks and feedback loops to retrain models safely.
- **Controlled Rollouts:** Updating a model affects statistical predictions rather than deterministic logic, making staged releases, evaluation gates, and rollbacks essential.

### Q2. Advantages and Challenges of Implementing MLOps in Large-Scale Systems
- **Advantages:** Automated CI/CD/CT pipelines reduce manual toil and speed up releases; centralized registries and lineage simplify auditing and governance; unified monitoring catches latency or accuracy regressions early; shared infrastructure avoids duplicate compute across teams.
- **Challenges:** Debugging failures across data ingestion, feature pipelines, model registries, and serving endpoints can be complex; enforcing consistent governance across teams and legacy systems takes coordination; storage, GPU training, and telemetry logging can create high compute costs; bridging data science, software engineering, and operations requires cross-functional skills.

### Q3. Defining MLOps and Its Significance Compared to Traditional DevOps
MLOps is the discipline of applying repeatable, automated, and observable engineering workflows across the entire ML lifecycle—from data preparation and model training to deployment, monitoring, and continuous retraining.
- **Why DevOps Alone Is Not Enough:** Traditional DevOps centers on deterministic code where behavior changes mainly through code updates and unit/integration tests. In ML systems, behavior also depends on learned data patterns, so accuracy can drop even when application code does not change.
- **Significance:** MLOps extends version control to data, features, and model artifacts alongside code; adds statistical data/model validation alongside software tests; and turns production monitoring into a continuous improvement loop.
