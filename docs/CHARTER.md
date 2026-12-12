# Project Charter

**Project:** Transformers vs Classical ML for SMS and Email Spam Classification
**Team:** Nazly Beisenbek, Altynay Zhumagazykyzy (SE-2420) · **Track:** B — Engineering Governance & Zero-Defect
**CLO:** CLO1 (charter, MVP), CLO3 (repository, board, responsibilities)

## 1. Problem statement
Spam filters can use fast classical models or heavy transformer models, but published studies disagree on which is better. Only 1 of 11 reviewed studies tested statistical significance, none measured computational cost next to accuracy, and none compared SMS and email under one protocol. Teams therefore cannot tell whether a transformer is worth its extra cost.

## 2. Stakeholders
| Stakeholder | Role / Interest | Influence | Engagement |
|---|---|---|---|
| Instructor / Product Owner | Evaluates CLO1/CLO3 alignment, MVP quality, sprint progress | High | Weekly demos and artifact reviews |
| Team members (Nazly, Altynay) | Run experiments, write code and docs, review PRs | High | Twice-weekly syncs; shared repo and board |
| ML practitioners / spam-filter developers | Need evidence on which model to deploy and its cost | Medium | Results table and README recommendation |
| Researchers in spam detection | Need a reproducible baseline with significance tests | Medium | Public code, fixed seeds, documented protocol |
| Dataset providers (UCI, Enron-Spam) | Licence and correct citation | Low | Cite sources, follow licence terms |

## 3. Objectives
- **Academic:** show practical skills in project initiation, MVP scoping, workspace setup and team coordination (CLO1, CLO3).
- **Research:** compare DistilBERT with Naive Bayes, Linear SVM and Random Forest on spam-class F1, statistical significance and cost.
- **Product:** release a reproducible benchmark pipeline and a demo that classifies a pasted message and shows latency.

## 4. Scope
**In scope:** dedup and seeded 80/10/10 splits; 4 models; significance tests with Bonferroni; latency and training time; tables and charts; Streamlit demo; README, CHARTER, MVP, PRIOR_WORK and a configured board.

**Out of scope (v1):** hyperparameter tuning; other languages and AI-generated spam; larger transformers and quantised models; production deployment, plug-ins, mobile apps.

## 5. Success criteria
1. Charter and MVP accepted by the instructor with no open scope issues.
2. Repo and board set up; each member has ≥3 merged PRs; zero direct pushes to `main`.
3. `python run_all.py --seed 42` reproduces reported spam F1 within ±0.005.
4. F1, precision, recall, p-values and latency reported for 4 models × 2 datasets × 5 seeds.
5. Demo classifies a pasted message and shows latency with no blocking defects.
6. PRIOR_WORK.md lists the baseline commit hash, date and links to earlier assets.
