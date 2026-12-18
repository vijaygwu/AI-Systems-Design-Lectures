<div align="center">

# AI Systems Design Lectures

**A self-study course on building machine learning systems that work in production**

*Ten lectures that follow an ML system through its whole life: framing the problem, the data, the features, the model,<br>deployment, monitoring, retraining, the infrastructure underneath, and the people and rules around it.*

![Lectures](https://img.shields.io/badge/Lectures-10-1f6feb?style=for-the-badge)
![Slides](https://img.shields.io/badge/Slides-730%2B-8250df?style=for-the-badge)
![Notebooks](https://img.shields.io/badge/Notebooks-10-e8590c?style=for-the-badge)
![Case studies](https://img.shields.io/badge/Case_studies-4-7048e8?style=for-the-badge)
![Pace](https://img.shields.io/badge/Pace-Self--study-0a7f5a?style=for-the-badge)
![Level](https://img.shields.io/badge/Level-Graduate-f9ab00?style=for-the-badge)

[![Notebooks](https://github.com/vijaygwu/AI-Systems-Design-Lectures/actions/workflows/notebooks.yml/badge.svg)](https://github.com/vijaygwu/AI-Systems-Design-Lectures/actions/workflows/notebooks.yml)

**By Vijay Raghavan, PhD**

<sub>Developed for SEAS 8500 · Fundamentals of AI-Enabled Systems</sub>

</div>

---

## 📌 Contents

- [What you'll learn](#-what-youll-learn)
- [Getting started](#-getting-started)
- [The big picture](#-the-big-picture)
- [Lectures](#-lectures)
- [Lectures in depth](#-lectures-in-depth)
- [Notebooks](#-notebooks)
- [Case studies](#-case-studies)
- [Check yourself](#-check-yourself)
- [Corrections and updates](#-corrections-and-updates)
- [Ethics & responsible AI](#-ethics--responsible-ai)
- [Textbooks & references](#-textbooks--references)
- [License](#-license)

---

## 🎯 What you'll learn

Most machine learning courses end when the model scores well on a test set. This one starts there. A model is a small part of an ML system, and most of the work, and most of the failures, happen in the parts around it. By the end of these lectures you will be able to:

1. **Decide whether a problem needs ML at all**, and frame it so that the ML metric moves a business metric.
2. **Design the data side of a system**: sources, formats, storage, batch and stream processing, sampling, labeling and class imbalance.
3. **Engineer features without leaking the label**, and judge a feature by its importance and how well it generalizes.
4. **Choose, train and evaluate models honestly**: against baselines, by slice, for calibration and robustness, not just on one average score.
5. **Deploy a model** as a batch or online service, compress it to meet a latency or memory budget, and choose between the cloud and the edge.
6. **Detect and respond to distribution shift** with monitoring, observability and retraining, and test changes safely in production.
7. **Pick infrastructure and tools** for a team at a reasonable scale: containers, schedulers, orchestrators, model stores, feature stores, and when to build or buy.
8. **Build responsibly**: protect privacy, document models, defend against data poisoning, and design for the regulations that apply.

---

## 🚀 Getting started

### What you should already know

The lectures assume you're comfortable with:

- **Machine learning basics**: supervised learning, train/validation/test splits, overfitting, and common models such as logistic regression and gradient-boosted trees
- **Probability and statistics**: conditional probability, distributions, and hypothesis tests
- **Python with NumPy, pandas and scikit-learn**, for the notebooks
- **Some software engineering**: what an API, a database and version control are

No experience with production systems or cloud infrastructure is needed.

### How to study

Work through the lectures in order. They follow the life of a system, from framing the problem to running it in production, and later lectures assume the earlier ones. For each lecture:

1. **Read the slides.** Open the deck from the [lecture table](#-lectures). Lecture 8 has no slides; its notes follow the textbook chapter instead.
2. **Read the notes.** Every lecture has written notes in Markdown that work through the reasoning, the formulas and worked examples behind the slides. The notes are new drafts and have not yet been reviewed by the instructor. Then read the textbook chapter listed in the table.
3. **Run the notebook.** Every lecture has a [notebook](#-notebooks). Each opens in Google Colab with one click and runs in under a minute on the free CPU runtime. They generate their own data and end with things to try.
4. **Check yourself.** Answer the [questions for that lecture](#-check-yourself), then compare with the model answers.
5. **Read one paper.** Pick one from the papers listed by lecture under [Textbooks & references](#-textbooks--references).

Plan on **about 4 hours per lecture**, roughly 42 hours for the course.

> [!NOTE]
> **About the textbook.** The course follows Chip Huyen's *Designing Machine Learning Systems* (O'Reilly, 2022) closely, one chapter per lecture. It is a paid book. Many university libraries offer it through O'Reilly Online Learning, so check yours first. The author's [companion repository](https://github.com/chiphuyen/dmls-book) has free chapter summaries and resources. If you can't get the book, the slides and notes cover the core ideas.

### What's in this repository

```
AI-Systems-Design-Lectures/
├── README.md                ← you are here: syllabus and study guide
├── LICENSE.md
├── requirements.txt         ← packages for running the notebooks locally
├── case-studies/            ← four end-to-end system design case studies
├── slides/                  ← lecture decks as PDFs (no deck for Lecture 8)
│   ├── 01-overview-of-ai-systems.pdf
│   ├── …
│   └── 10-ethics-and-responsible-ai.pdf
├── notes/                   ← written notes for all ten lectures (drafts)
│   ├── 01-overview-of-ai-systems.md
│   ├── …
│   └── 10-ethics-and-responsible-ai.md
└── notebooks/               ← one hands-on notebook per lecture
    ├── 01-when-to-use-ml.ipynb
    ├── …
    └── 10-fairness-metrics.ipynb
```

---

## 🧭 The big picture

An ML system is an iterative loop, not a pipeline you run once. The lectures follow that loop.

```mermaid
flowchart LR
    A["Frame the problem<br/>L1–L2"] --> B["Data<br/>L2–L3"]
    B --> C["Features<br/>L4"]
    C --> D["Model and<br/>offline evaluation<br/>L5"]
    D --> E["Deploy<br/>L6"]
    E --> F["Monitor<br/>L7"]
    F --> G["Retrain and test<br/>in production<br/>L8"]
    G --> B
    H["Infrastructure and tooling · L9"] -.-> B & D & E & F
    I["People, ethics and regulation · L10"] -.-> A & F
```

Three ideas run through every lecture:

- **ML systems are part code, part data.** Data changes faster than code, so the system has to be built to change with it.
- **ML systems fail silently.** A crash is easy to spot; a model that is confidently wrong is not. Evaluation and monitoring exist to catch what errors won't.
- **Everything is a trade-off.** Accuracy against latency, freshness against cost, consistency against accuracy, building against buying. The lectures name the trade-off and the evidence that should decide it, rather than a single right answer.

---

## 📅 Lectures

| # | Lecture | Textbook | Slides | Notes | Notebook | Time |
|:-:|:--|:-:|:-:|:-:|:-:|:-:|
| 1 | Overview of AI systems | Ch. 1 | [PDF](slides/01-overview-of-ai-systems.pdf) | [Draft](notes/01-overview-of-ai-systems.md) | [Open](notebooks/01-when-to-use-ml.ipynb) | ~4 h |
| 2 | Objectives, framing and data | Ch. 2–3 | [PDF](slides/02-objectives-framing-and-data.pdf) | [Draft](notes/02-objectives-framing-and-data.md) | [Open](notebooks/02-objectives-and-framing.ipynb) | ~4.5 h |
| 3 | Data engineering and training data | Ch. 3–4 | [PDF](slides/03-data-engineering-and-training-data.pdf) | [Draft](notes/03-data-engineering-and-training-data.md) | [Open](notebooks/03-sampling-and-class-imbalance.ipynb) | ~4.5 h |
| 4 | Feature engineering | Ch. 5 | [PDF](slides/04-feature-engineering.pdf) | [Draft](notes/04-feature-engineering.md) | [Open](notebooks/04-data-leakage.ipynb) | ~4.5 h |
| 5 | Model development and offline evaluation | Ch. 6 | [PDF](slides/05-model-development-and-evaluation.pdf) | [Draft](notes/05-model-development-and-evaluation.md) | [Open](notebooks/05-baselines-calibration-and-slices.ipynb) | ~4.5 h |
| 6 | Deployment and prediction service | Ch. 7 | [PDF](slides/06-deployment-and-prediction-service.pdf) | [Draft](notes/06-deployment-and-prediction-service.md) | [Open](notebooks/06-model-compression.ipynb) | ~4 h |
| 7 | Distribution shifts and monitoring | Ch. 8 | [PDF](slides/07-distribution-shifts-and-monitoring.pdf) | [Draft](notes/07-distribution-shifts-and-monitoring.md) | [Open](notebooks/07-detecting-distribution-shift.ipynb) | ~4.5 h |
| 8 | Continual learning and testing in production | Ch. 9 | — | [Draft](notes/08-continual-learning-and-testing-in-production.md) | [Open](notebooks/08-testing-in-production.ipynb) | ~3.5 h |
| 9 | Infrastructure and tooling for MLOps | Ch. 10 | [PDF](slides/09-infrastructure-and-mlops.pdf) | [Draft](notes/09-infrastructure-and-mlops.md) | [Open](notebooks/09-pipelines-and-infrastructure.ipynb) | ~4 h |
| 10 | Ethics at scale: reliable AI, ethics and regulation | Ch. 11 | [PDF](slides/10-ethics-and-responsible-ai.pdf) | [Draft](notes/10-ethics-and-responsible-ai.md) | [Open](notebooks/10-fairness-metrics.ipynb) | ~4.5 h |

Textbook chapters are from Huyen, *Designing Machine Learning Systems*. Times cover the slides, the notes, the notebook and the check-yourself questions, but not the textbook chapter or a paper.

---

## 📖 Lectures in depth

<details>
<summary><b>Lecture 1 · Overview of AI systems</b></summary>

<br>

What makes something an ML problem: there are complex patterns to learn, data to learn them from, a predictive question, unseen data that resembles the training data, and a task that is repetitive, at scale, cheap to get wrong, or changing over time. When not to use ML: when it's unethical, when a simpler solution works, or when it doesn't pay. Consumer and enterprise use cases, from recommenders to fraud detection, churn and support-ticket routing.

**Key ideas:** research optimizes one benchmark metric and fast training; production juggles many stakeholders, fast inference, messy and shifting data, fairness and interpretability. ML systems differ from traditional software because they are part code and part data, so data must be tested and versioned too. The model is a small box in Sculley et al.'s diagram of everything around it.

</details>

<details>
<summary><b>Lecture 2 · Business objectives, framing and data</b></summary>

<br>

Tying ML metrics to business metrics, and why A/B tests settle the question. The four requirements of an ML system: reliability, scalability, maintainability and adaptability. Framing: classification vs. regression, binary vs. multiclass vs. multilabel, and why "predict the next app" works better as a per-app regression than a giant classifier. Loss functions. The "mind vs. data" debate (Pearl and Manning vs. Sutton and Norvig) and the growth of training data. Data sources, JSON, row- vs. column-major formats, and relational, document and graph data models.

**Key ideas:** decouple multiple objectives by training one model per objective and combining scores, so you can re-weight them without retraining. More data helps only if it is good data.

</details>

<details>
<summary><b>Lecture 3 · Data engineering and training data</b></summary>

<br>

Transactional vs. analytical processing, ACID, ETL vs. ELT, data lakes and lakehouses. Three modes of dataflow: through databases, through services, and through real-time transports like Kafka. Batch vs. stream processing, and batch vs. streaming features. Sampling: nonprobability sampling and its biases, simple random, stratified, weighted, reservoir and importance sampling. Labeling: hand labels, label multiplicity, data lineage, natural labels and feedback loops, weak supervision, semi-supervision, transfer learning and active learning. Class imbalance: the right metrics, resampling, cost-sensitive, class-balanced and focal losses. Data augmentation.

**Key ideas:** reservoir sampling keeps a uniform sample of a stream in fixed memory. On imbalanced data, accuracy hides failure; precision, recall, F1 and PR curves show it.

</details>

<details>
<summary><b>Lecture 4 · Feature engineering</b></summary>

<br>

Missing values (MNAR, MAR, MCAR) and deletion vs. imputation. Scaling, log, Box-Cox and Yeo-Johnson transforms. Fixed-width and quantile binning. Encoding categories that change in production with the hashing trick. Feature crosses, embeddings and positional embeddings. Rolling and expanding windows for time series. Data leakage: its six common causes, and how to detect it with correlation checks and ablation. Feature importance with SHAP, and feature generalization through coverage and distribution. Tools: Feature-engine and scikit-learn.

**Key ideas:** split first, then fit every transform on the training split only. Every feature is a liability as well as a signal: more features mean more chances for leakage, overfitting and latency.

</details>

<details>
<summary><b>Lecture 5 · Model development and offline evaluation</b></summary>

<br>

Six tips for model selection: avoid the state-of-the-art trap, start simple, avoid your own biases, compare performance now and later, weigh the trade-offs, and know your model's assumptions. Ensembles: bagging, boosting and stacking. Experiment tracking and versioning code and data. Distributed training: gradient checkpointing, data parallelism, synchronous vs. asynchronous SGD, model and pipeline parallelism. AutoML from hyperparameter tuning to architecture search. Offline evaluation: baselines, perturbation, invariance and directional-expectation tests, calibration, confidence, and slice-based evaluation with Simpson's paradox.

**Key ideas:** a metric means nothing without a baseline. A model can win on average and still fail a group that matters.

</details>

<details>
<summary><b>Lecture 6 · Model deployment and prediction service</b></summary>

<br>

Four deployment myths: that you deploy only one or two models, that performance stays the same, that you rarely need to update, and that scale is someone else's problem. Batch vs. online prediction, streaming features, and unifying batch and streaming pipelines so training and inference compute features the same way. Model compression: low-rank factorization, knowledge distillation, pruning and quantization. Cloud vs. edge, compiling models to diverse hardware through intermediate representations, optimizations such as vectorization, loop tiling and operator fusion, ML-guided compilers such as autoTVM, and ML in the browser with WebAssembly.

**Key ideas:** most train–serve bugs come from two pipelines computing the "same" feature differently. Quantizing from 32 to 8 bits cuts a model's memory by 4× and often costs little accuracy.

</details>

<details>
<summary><b>Lecture 7 · Data distribution shifts and monitoring</b></summary>

<br>

Why ML systems fail after deployment: software failures (most of them, in Google's study), and ML failures from train–serve skew, edge cases and degenerate feedback loops. Covariate shift, label shift and concept drift, plus feature and label-schema changes. Detecting shifts with summary statistics and two-sample tests such as Kolmogorov–Smirnov, and choosing time windows. Responding with retraining, stateless or stateful. Monitoring operational and ML metrics, the toolbox of logs, dashboards and alerts, and observability. Data poisoning and how to defend against it.

**Key ideas:** labels arrive late or never, so you usually monitor inputs and predictions as proxies. A statistically significant shift isn't always a harmful one, and too many alerts are as bad as none.

</details>

<details>
<summary><b>Lecture 8 · Continual learning and testing in production</b> (notes only)</summary>

<br>

This lecture has no slides; the notes follow Huyen's Chapter 9. Stateless retraining vs. stateful training. Why continual learning helps: fresher data and the cold-start problem. Its challenges: getting fresh data and labels fast, evaluating each update, and algorithms that don't learn incrementally. The four stages, from manual retraining to fully continual learning, and how to measure what fresh data is worth. Testing in production: shadow deployment, A/B testing, canary releases, interleaving experiments and bandits.

**Key ideas:** "how often should we retrain?" is an empirical question, answered by measuring how fast a model goes stale. Offline evaluation is necessary but never sufficient; the final test is live traffic, introduced safely.

</details>

<details>
<summary><b>Lecture 9 · Infrastructure and tooling for MLOps</b></summary>

<br>

The four layers of ML infrastructure: storage and compute, resource management, the ML platform, and the development environment. Public cloud vs. private data centers, cloud repatriation and multicloud. Standardizing dev environments, notebooks, and moving from dev to prod with containers and Kubernetes. Cron vs. schedulers vs. orchestrators, and workflow managers: Airflow, Argo, Prefect, Kubeflow and Metaflow. The ML platform: model deployment, model stores and feature stores. How to decide whether to build or buy.

**Key ideas:** in the cloud, engineers' time usually costs more than compute, so optimize for productivity. A feature store has three jobs: managing, computing and keeping features consistent between training and serving.

</details>

<details>
<summary><b>Lecture 10 · Ethics at scale: reliable AI, ethics and regulation</b></summary>

<br>

User experience with probabilistic systems: the consistency–accuracy trade-off, humans in the loop, and failing smoothly with backup models. How to structure ML teams. Responsible AI: the Strava heatmap and the limits of "anonymized" data, model cards, threats to the ML ecosystem from data poisoning to adversarial examples, technical debt, and countermeasures such as data provenance. Cybersecurity and platform control: Equifax and Cambridge Analytica. Fairness, companies as information fiduciaries, and the regulatory landscape: US federal guidance, NIST, the EU AI Act's risk tiers, and China's approach. The notes add two papers on evaluating and aligning language-model systems.

**Key ideas:** responsibility has to be designed in early, because it can't be bolted on after deployment. Regulation is moving quickly; see [Corrections and updates](#-corrections-and-updates) for what has changed since the slides were made.

</details>

---

## 💻 Notebooks

Each notebook runs from top to bottom in under a minute on a laptop or the free Colab CPU runtime. They use only NumPy, SciPy, pandas, scikit-learn and Matplotlib, and they generate their own data.

| Lecture | Notebook | What it does | Run |
|:-:|:--|:--|:-:|
| 1 | [When to use ML](notebooks/01-when-to-use-ml.ipynb) | Pits a hand-written fraud rule against a gradient-boosted model, draws learning curves to show when ML pays off, and simulates a change in fraud tactics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/01-when-to-use-ml.ipynb) |
| 2 | [Objectives and framing](notebooks/02-objectives-and-framing.ipynb) | Compares regression and classification framings, multiclass vs. pair scoring when a new app appears, decoupled objectives with a weight sweep, and an offline metric that disagrees with the business metric | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/02-objectives-and-framing.ipynb) |
| 3 | [Sampling and class imbalance](notebooks/03-sampling-and-class-imbalance.ipynb) | Verifies reservoir sampling empirically, shows how the proposal distribution affects importance sampling, and compares cross-entropy, weighted and focal loss on imbalanced data | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/03-sampling-and-class-imbalance.ipynb) |
| 4 | [Data leakage](notebooks/04-data-leakage.ipynb) | Measures how much scaling before splitting, random splits of time-correlated data, and duplicates across splits inflate offline scores, then fixes each | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/04-data-leakage.ipynb) |
| 5 | [Baselines, calibration and slices](notebooks/05-baselines-calibration-and-slices.ipynb) | Compares a model with trivial baselines, draws reliability diagrams before and after calibration, and builds a Simpson's-paradox example | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/05-baselines-calibration-and-slices.ipynb) |
| 6 | [Model compression](notebooks/06-model-compression.ipynb) | Quantizes, prunes and factorizes a small neural network and plots size against accuracy | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/06-model-compression.ipynb) |
| 7 | [Detecting distribution shift](notebooks/07-detecting-distribution-shift.ipynb) | Simulates covariate shift, label shift and concept drift, detects them with KS tests, and shows why naive alerting raises false alarms | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/07-detecting-distribution-shift.ipynb) |
| 8 | [Testing in production](notebooks/08-testing-in-production.ipynb) | Sizes an A/B test, shows interleaving needing about 12× fewer users in a simulation, compares fixed splits with epsilon-greedy, UCB and Thompson sampling by regret, and runs a data-freshness experiment | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/08-testing-in-production.ipynb) |
| 9 | [Pipelines and infrastructure](notebooks/09-pipelines-and-infrastructure.ipynb) | Builds a DAG runner with critical path, caching and retries, compares on-demand and spot instances with checkpointing (Young's formula), and models batch size against GPU utilization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/09-pipelines-and-infrastructure.ipynb) |
| 10 | [Fairness metrics](notebooks/10-fairness-metrics.ipynb) | Shows a proxy feature defeating fairness through unawareness, computes demographic parity and equalized-odds gaps, demonstrates the calibration trade-off, and tests per-group thresholds and counterfactual flips | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijaygwu/AI-Systems-Design-Lectures/blob/main/notebooks/10-fairness-metrics.ipynb) |

To run them locally instead: `pip install -r requirements.txt` (Python 3.12 or later), then `jupyter lab`.

---

## 🧪 Case studies

Four fictional but realistic systems, each followed from "does this need ML?" to monitoring in production. Read the scenario, sketch your own design, then compare. Each ends with design questions and model answers. Plan on about an hour each. See the [case studies guide](case-studies/README.md) for how to use them.

| Case | Core challenge | Lectures it draws on most |
|:--|:--|:--|
| [1 · Real-time card fraud detection](case-studies/01-real-time-fraud-detection.md) | Extreme class imbalance, labels that arrive weeks late, attackers who adapt, a 100 ms latency budget, and thresholds set by cost | 2, 3, 4, 5, 6, 7, 8 |
| [2 · Ranking a home feed](case-studies/02-feed-ranking-and-recommendations.md) | Framing with decoupled objectives, degenerate feedback loops and position bias, online evaluation with A/B tests, interleaving and bandits, and freshness | 1, 2, 3, 7, 8 |
| [3 · Demand forecasting for a grocery chain](case-studies/03-demand-forecasting.md) | Time-series features without leakage, time-based backtests, nightly batch prediction, seasonality and shift, retraining cadence and pipeline orchestration | 2, 4, 5, 6, 7, 8, 9 |
| [4 · Content moderation with LLMs and classifiers](case-studies/04-llm-content-moderation.md) | LLM vs fine-tuned classifier on cost and latency, human-in-the-loop labeling, evaluation by slice, fairness across languages and dialects, and EU transparency rules | 3, 5, 6, 7, 10 |

---

## ✅ Check yourself

Try to answer these before moving to the next lecture, then open the model answers. Most questions come from the discussion slides in the decks; the rest test a key idea or calculation.

Questions marked 💬 are for discussion and have no single right answer. A good answer takes a position, names the trade-off that decides it, and says what evidence would change your mind. For these, the answer block lists the points a strong answer should cover.

<details>
<summary><b>Lecture 1</b></summary>

<br>

1. 💬 Geoffrey Hinton asked: if you had cancer, would you want a black-box AI surgeon with a 90% cure rate to be illegal, when the human alternative has an 80% cure rate? What is your answer, and what would change it?
2. 💬 Model A recommends the items users are most likely to click. Model B recommends the items that earn the company the most money. Which should be deployed, and who should decide?
3. 💬 Pick a problem from your own work. Using the conditions from the lecture (learnable complex pattern, existing data, predictive, unseen data resembles training data, repetitive, cheap errors, scale, changing patterns), argue whether ML is the right tool.
4. 💬 Sculley et al. (2015) draw the ML code as a small box inside a large system. Name three of the surrounding components and describe how a change in one could break a model without any change to the model's code.
5. A server answers a single query in 20 ms. If it waits for 10 queries and processes them together in 100 ms, what happens to throughput and to latency?
6. A support team routes 5,000 tickets a day by hand at about 2 minutes each. How many staff hours a day could a routing model save? Would the answer justify a model if the team got 20 tickets a day?
7. In Mitchell's definition of learning, identify the task $T$, performance measure $P$ and experience $E$ for a model that predicts Airbnb rental prices.

<details>
<summary><i>Model answers</i></summary>

<br>

1. **Points to cover:** The 90% vs. 80% gap is a large benefit in expected outcomes, which argues against banning the AI. But a cure rate is an average: ask whether it was measured on patients like you, and whether the AI fails differently (rare, severe or biased errors). Interpretability matters for accountability, for catching errors and for consent, and regulators may require it. Production ML is rarely judged on one metric, unlike research. Reasonable positions include allowing it with independent validation, monitoring and human oversight, rather than requiring a full explanation.
2. **Points to cover:** There is no purely technical answer; it is a business decision with several stakeholders (ML engineers, sales, product, platform, leadership). Clicks and revenue can conflict, and optimizing revenue alone can hurt long-term engagement. Run an A/B test on the business metric that matters. Better still, decouple the objectives: keep both models and rank by $\alpha \cdot$ click score $+ \beta \cdot$ revenue score, so the trade-off can be tuned without retraining (Week 2).
3. **Points to cover:** A good answer checks each condition explicitly, says which fail, and considers a simpler baseline (rules, lookups). It should weigh the cost of a wrong prediction, the prediction volume, whether the data exists and will resemble production data, and whether the use is ethical and cost-effective. It may conclude that ML fits one part of the problem only.
4. **Points to cover:** Components include data collection, data verification, feature extraction, configuration, serving infrastructure, monitoring and resource management. Examples: an upstream team changes a field's units, so features shift silently (entanglement, CACE); a configuration flag changes a feature window; a new data source adds duplicates; the model's own predictions change the data it later trains on (feedback loop); another team starts consuming outputs (undeclared consumers). None of these touch the model code.
5. Processing one at a time gives $1/0.020 = 50$ queries per second with 20 ms latency. Batching 10 gives $10/0.100 = 100$ queries per second, double the throughput, but each query now takes at least 100 ms, plus time waiting for the batch to fill: latency at least five times worse.
6. $5{,}000 \times 2 = 10{,}000$ minutes, about 167 hours a day, or roughly 20 people on 8-hour shifts. At 20 tickets a day the saving is about 40 minutes a day, which would not repay the cost of building, deploying and monitoring a model.
7. $T$: predict the nightly price of a listing from its features (size, rooms, neighborhood, amenities, rating). $P$: a regression error such as RMSE or MAE on listings not used in training. $E$: a dataset of past listings with their features and actual prices.

</details>

</details>

<details>
<summary><b>Lecture 2</b></summary>

<br>

1. 💬 Where do large language models fit in the "mind vs. data" debate: are they evidence for Sutton's bitter lesson, for Pearl and Manning, or for both?
2. 💬 A newsfeed ranker uses `loss = α × quality_loss + β × engagement_loss` in one model. Why does Huyen recommend training two models and combining their scores instead? Are there costs to doing so?
3. 💬 Your team improves a model's accuracy from 94% to 94.2%. What would you need to show before the business cares?
4. 💬 Why might an ML system fail silently where traditional software would crash? Give an example and say how you would detect it.
5. Four houses have true prices 200, 300, 250 and 400 (thousands of dollars), and a model predicts 210, 290, 260 and 340. Compute MAE and RMSE. Why do they differ?
6. A spam email ($y = 1$) is scored $p = 0.9$ by one model and $p = 0.1$ by another. Compute the log loss for each. A bank request truly belongs to Accounting, and the model predicts (Accounting, Inventory, HR, IT) $= (0.7, 0.1, 0.1, 0.1)$. What is its cross-entropy?
7. Post A has quality 0.9 and engagement 0.3; post B has quality 0.4 and engagement 0.8. Which ranks first under $\alpha = 0.7, \beta = 0.3$, and under $\alpha = 0.3, \beta = 0.7$?

<details>
<summary><i>Model answers</i></summary>

<br>

1. **Points to cover:** The case for data: LLMs use a fairly general architecture (the transformer), and scaling laws show steady gains from more data and compute, consistent with the bitter lesson. The case for mind: architecture choices such as attention mattered, and much recent progress has come from curated data, instruction tuning and human feedback, which put human structure back in. Critics argue LLMs still struggle with causal reasoning, which supports Pearl. Note the scale facts correctly: GPT-3's dataset was about 500B tokens, but it was trained on 300B. A strong answer concludes that the two are complementary and that data *quality* matters as much as quantity.
2. **Points to cover:** With one combined loss, any change to $\alpha$ or $\beta$ requires retraining. With separate models, the weights are applied at serving time, so you can retune without retraining, and each model can be retrained on its own schedule (spam changes faster than quality). Costs: two models to maintain and serve; the scores must be put on comparable scales before weighting; a joint model might learn shared features more efficiently. Pareto optimization is one systematic way to pick the weights.
3. **Points to cover:** Tie the ML metric to a business metric (revenue, purchase-through rate, active users), for example with historical evidence of how accuracy moves that metric, as in Huyen's e-commerce example. Ideally run an A/B test. Weigh the gain against its cost in data, compute and engineering time. Note that some links are easy (ad clicks, fraud) and others ambiguous (better support may reduce spend).
4. **Points to cover:** ML code can run without error and still return wrong predictions, and without ground truth no one notices. Example: a translation the user cannot read, or a feature pipeline that starts sending zeros after an upstream schema change. Detection: monitor input feature distributions and prediction distributions, collect delayed or natural labels, sample predictions for human review, and track business metrics.
5. Errors are $-10, 10, -10, 60$. MAE $= 90/4 = 22.5$. Squared errors are 100, 100, 100, 3,600, mean 975, so RMSE $= \sqrt{975} \approx 31.2$. RMSE is higher because squaring makes the one large error dominate. Use RMSE when big errors are especially bad, MAE when you want robustness to outliers.
6. $-\ln 0.9 \approx 0.105$ and $-\ln 0.1 \approx 2.303$, about 22 times larger: log loss punishes confident mistakes. The cross-entropy for the bank request is $-\ln 0.7 \approx 0.357$; only the probability on the true class enters.
7. Under $\alpha = 0.7, \beta = 0.3$: A $= 0.63 + 0.09 = 0.72$, B $= 0.28 + 0.24 = 0.52$, so A first. Under $\alpha = 0.3, \beta = 0.7$: A $= 0.27 + 0.21 = 0.48$, B $= 0.12 + 0.56 = 0.68$, so B first. Both rankings come from the same two trained models.

</details>

</details>

<details>
<summary><b>Lecture 3</b></summary>

<br>

1. 💬 Your fraud model gets worse after you add a new batch of labeled data from a vendor. How would data lineage help you find out why, and what would you record from now on?
2. 💬 A lung-cancer classifier reports 99.9% accuracy on a dataset where 0.1% of X-rays are cancerous. What would you ask, and which metrics would you report instead?
3. 💬 You need labels for a million nurses' notes and have one clinician for a week. Compare hand labeling, weak supervision, semi-supervision, transfer learning and active learning for this situation.
4. 💬 A ride-sharing app needs a driver's average rating and the number of ride requests in the last five minutes. Which should be a batch feature and which a streaming feature, and why?
5. Reservoir sampling with $k = 4$: after the 5th item and after the 6th item, what is the probability that any given item seen so far is in the reservoir? Show why. (The lecture slide gives "1/5" and "2/6"; explain what is wrong.)
6. A test set has 10,000 cases, 100 of them positive. A model gives $TP = 80$, $FN = 20$, $FP = 120$, $TN = 9{,}780$. Compute accuracy, precision, recall, $F_1$ and false positive rate. Compare with a model that always predicts negative.
7. With focal loss ($\gamma = 2$, $\alpha_t = 1$), compute the loss for an easy example with $p_t = 0.9$ and a hard one with $p_t = 0.1$, and compare with cross-entropy. What does focal loss reduce to when $\gamma = 0$?

<details>
<summary><i>Model answers</i></summary>

<br>

1. **Points to cover:** Data lineage records the origin of each sample and label: source, annotator, guideline version, date. With it you can evaluate the model with and without the new batch, compare the vendor's labels with your existing ones on overlapping items (label multiplicity), check whether the batch's distribution differs (different region, time or definition of fraud), and roll back if needed. Without it, the new data is mixed in and the failure is hard to trace. Record source, annotator or labeling method, timestamps, guideline version and any transformations.
2. **Points to cover:** Always predicting "normal" would score 99.9%, so accuracy says almost nothing. Ask for the confusion matrix with cancer as the positive class, and report recall (missed cancers are the costly error), precision, $F_1$, and a precision-recall curve, which shows rare-class performance better than ROC under heavy imbalance. Ask how the test set was sampled, and that it was not resampled. Consider cost-sensitive thresholds.
3. **Points to cover:** Hand labeling is slow, costly and raises privacy concerns; one clinician cannot label a million notes. Weak supervision lets the clinician encode knowledge as labeling functions (keywords, regular expressions, lists of dangerous conditions, outputs of existing systems), combined with a tool such as Snorkel; in the radiology study, labeling functions written in a few hours of clinician time came within a few points of ROC-AUC of models trained on physician-years of hand labels. Semi-supervision (self-training) needs a small seed set. Transfer learning starts from a pretrained clinical language model. Active learning focuses the clinician's limited time on the most uncertain notes. A good plan combines them.
4. **Points to cover:** The average rating changes slowly, so compute it in a cheap daily batch job (a static feature). The five-minute request count changes by the minute and matters for pricing and dispatch, so compute it by stream processing as events arrive (a dynamic feature), updating a running count rather than recomputing. Many models need both joined, and stream engines can also do the batch work (batch is a bounded stream).
5. After item 5, the new item enters with probability $4/5$; each original survives with probability $1 - (4/5)(1/4) = 4/5$. So every one of the 5 items has probability $4/5$. After item 6, the new item enters with probability $4/6$; each item already there survives with probability $1 - (4/6)(1/4) = 5/6$, so it remains with probability $(4/5)(5/6) = 4/6$. In general, by induction, after $n$ items each is kept with probability $k/n$. The original classroom slide's 1/5 is the chance an original is *removed* at step 5, and 2/6 is the chance the new item does *not* enter at step 6; neither is the chance of staying.
6. Accuracy $= (80 + 9{,}780)/10{,}000 = 98.6\%$. Precision $= 80/200 = 0.40$. Recall $= 80/100 = 0.80$. $F_1 = 2(0.40)(0.80)/1.20 \approx 0.53$. FPR $= 120/9{,}900 \approx 0.012$. The always-negative model has higher accuracy (99%) but recall 0 and undefined precision. The low FPR hides that 60% of alarms are false, which is why precision-recall is preferred here.
7. Easy: $CE = -\ln 0.9 \approx 0.105$, $FL = 0.01 \times 0.105 \approx 0.00105$, 100 times smaller. Hard: $CE = -\ln 0.1 \approx 2.303$, $FL = 0.81 \times 2.303 \approx 1.865$, only 19% smaller. The hard-to-easy ratio rises from about 22 to about 1,770, so training focuses on hard examples. With $\gamma = 0$ (and $\alpha_t = 1$), focal loss equals cross-entropy.

</details>

</details>

<details>
<summary><b>Lecture 4</b></summary>

<br>

1. Name the leakage cause in each case: (a) a fraud model is trained on a random 80/20 split of three years of transactions; (b) a team fills missing lab values with the median of the whole dataset, then splits; (c) a skin-lesion classifier has several photos of the same lesion, some in train and some in test; (d) at one clinic, suspected cases are scanned on a newer machine, and the model learns to recognize the machine.
2. Classify each as MNAR, MAR or MCAR: (a) people with large debts often leave the "total debt" field blank; (b) older respondents more often skip an online-only question, and age is recorded; (c) a sensor drops readings at random because of a radio glitch unrelated to anything measured.
3. 💬 A feature has only 1% coverage. When should you drop it, and when should you keep it?
4. 💬 Explain why fitting a standard scaler on the full dataset before splitting inflates offline scores, and describe a setup that prevents it by construction.
5. You hash 5,000 brand names into an 18-bit space. How many buckets are there, and roughly how many colliding pairs should you expect? What happens with a 20-bit space?
6. Compute the sinusoidal positional encoding for position $k = 2$ with $d = 4$ and $n = 10{,}000$.
7. An account-balance feature has negative, zero and positive values. Which power transform can you use, and what does Yeo-Johnson do when $\lambda = 1$?

<details>
<summary><i>Model answers</i></summary>

<br>

1. (a) Splitting time-correlated data randomly instead of by time: train on earlier months, test on later ones. (b) Filling in missing data with statistics from the test split: compute the median on the training split only. (c) Group leakage: split by lesion or by patient. (d) Leakage from the data generation process: find it by understanding how and where the data was collected.
2. (a) MNAR: the value is missing because of the value itself. (b) MAR: missingness depends on another observed variable (age). (c) MCAR: there is no pattern. This is rare, so confirm the glitch really is unrelated to the data.
3. **Points to cover:** low coverage usually means the feature will not generalize, as in the deck's example of number of children known for only 1% of people. But if the values are missing not at random, the presence of the feature can itself be a strong signal. If 99% of the rows that have it are positive, keep it. Also check that its distribution in training overlaps with what production will see, and consider adding a "was missing" indicator.
4. **Points to cover:** the scaler's mean and variance then include test samples, so information about the test set shapes training, and the test score no longer reflects data the model has never seen. Production data will not have this advantage. The fix is to split first, fit the scaler on the training split only, and apply those statistics to validation, test and production data. Wrapping the scaler and model in a scikit-learn `Pipeline` and cross-validating the pipeline enforces this.
5. $2^{18} = 262{,}144$ buckets. Expected colliding pairs are about $k(k-1)/(2m) = 5{,}000 \times 4{,}999 / (2 \times 262{,}144) \approx 47.7$. With 20 bits ($2^{20} = 1{,}048{,}576$ buckets) it falls to about 11.9. Either way, only a small fraction of the 5,000 brands share a bucket.
6. For $i = 0$ the divisor is 1: $\sin 2 \approx 0.909$, $\cos 2 \approx -0.416$. For $i = 1$ the divisor is $10{,}000^{2/4} = 100$: $\sin 0.02 \approx 0.020$, $\cos 0.02 \approx 1.000$. So $PE(2) \approx (0.909, -0.416, 0.020, 1.000)$.
7. Yeo-Johnson, because Box-Cox needs strictly positive data. With $\lambda = 1$: for $y \ge 0$, $((y+1)^1 - 1)/1 = y$; for $y < 0$, $-((1-y)^{1} - 1)/1 = y$. So $\lambda = 1$ leaves the data unchanged, and the fitted $\lambda$ shows how far from that the data needs to be pushed.

</details>

</details>

<details>
<summary><b>Lecture 5</b></summary>

<br>

1. 💬 List the six tips for model selection. Which two would you lean on most for a team that wants to start a new text-classification project with the newest large transformer?
2. 💬 A team chose a pretrained BERT over a gradient-boosted tree because BERT scored 5% higher. Months later, a new engineer found the tree was better. What went wrong, and how should the comparison have been run?
3. Three independent classifiers are each 70% accurate. What is the accuracy of their majority vote? What about five such classifiers? What happens if the classifiers are perfectly correlated?
4. A model outputs 0.8 for 1,000 emails, and 600 of them are spam. Is the model calibrated in that bin? How would you fix it, and what does the fix learn?
5. Model A is 98% accurate on a majority group and 80% on a minority group. Model B is 95% on both. Which has higher overall accuracy if the split is 90/10? If it is 70/30?
6. A job trains with batch 512 and learning rate 0.05 on one GPU. It moves to 64 GPUs with 128 samples each. What is the effective batch size, and what learning rate does the linear scaling rule suggest? What else should you add?
7. With gradient checkpointing every $\sqrt{n}$ layers, roughly how much activation memory does a 400-layer network need compared with storing everything, and what does it cost?

<details>
<summary><i>Model answers</i></summary>

<br>

1. **Points to cover:** the six tips are: avoid the state-of-the-art trap; start with the simplest model; avoid human biases in selecting models; weigh performance now against performance later; evaluate trade-offs; understand your model's assumptions. Here the first two matter most. State of the art means best on a benchmark, not best for this data, budget or latency. A simple baseline such as logistic regression on TF-IDF features tests the pipeline end to end and gives a number the transformer must beat.
2. **Points to cover:** the comparison was biased by effort. The team was excited about BERT and ran more experiments and more tuning on it, while the tree got little tuning. The 5% gap measured the effort, not the models. A fair comparison gives each candidate the same budget, the same data and test conditions, and a comparable hyperparameter search. Results should be revisited as data and tooling change.
3. Three: $0.7^3 + 3(0.7^2)(0.3) = 0.343 + 0.441 = 0.784$. Five: the vote is right when at least 3 are right, $10(0.7^3)(0.3^2) + 5(0.7^4)(0.3) + 0.7^5 = 0.3087 + 0.3602 + 0.1681 \approx 0.837$. Perfectly correlated classifiers always agree, so the ensemble stays at 70%. Diversity is what makes ensembles work.
4. No. The model says 80% but the observed rate is 60%, so it is overconfident in this bin. Platt scaling fits a logistic regression $\sigma(a f(x) + b)$ to the model's scores on a held-out set, learning only $a$ and $b$, so that the adjusted probabilities match observed frequencies. Check the result with a reliability diagram.
5. 90/10: A is $0.9 \times 98 + 0.1 \times 80 = 96.2\%$, B is 95%, so A wins. 70/30: A is $0.7 \times 98 + 0.3 \times 80 = 92.6\%$, so B wins. The slice scores did not change; only the mix did. This is why key slices must be reported separately.
6. The effective batch is $64 \times 128 = 8{,}192$, which is 16 times the original 512. The linear scaling rule gives $0.05 \times 16 = 0.8$. Add a warmup that ramps the rate up over the first few epochs, because a large rate is unstable early in training. Expect the rule to break down at very large batches.
7. $\sqrt{400} = 20$. You store about 20 checkpoints plus 20 layers of activations while recomputing a segment, about 40 units instead of 400, a tenfold saving. The cost is about one extra forward pass per mini-batch, roughly a third more compute.

</details>

</details>

<details>
<summary><b>Lecture 6</b></summary>

<br>

1. 💬 Choose batch or online prediction for each, and say why: (a) a weekly email of recommended articles; (b) a fraud check when a card is used; (c) dish suggestions after a user opens a restaurant's page in a delivery app.
2. 💬 Why is knowledge distillation less used in production than quantization or pruning?
3. 💬 A team computes "average speed on the route in the last 5 minutes" in Spark for training and in a separate stream job for serving. What can go wrong, and how would you prevent it?
4. A model has 350 million parameters. How much memory do its weights need in fp32, fp16 and int8?
5. A layer's weights lie in $[-0.50, 2.05]$. Using affine uint8 quantization over 0 to 255, find the scale and zero point, then quantize and dequantize $x = 1.234$.
6. A dense layer is $4096 \times 1024$. How many parameters does a rank-128 factorization use, and what is the reduction factor?
7. What is the cost ratio of a depthwise-separable convolution to a standard one with $5 \times 5$ kernels and 128 output channels?

<details>
<summary><i>Model answers</i></summary>

<br>

1. **Points to cover:** (a) batch: the inputs are known ahead of time, nobody waits for the result, and a nightly or weekly job is cheap. (b) online: the decision must be made at the moment of payment, from streaming features such as the last few minutes of activity on the card. (c) online, or a hybrid: the restaurant ranking can be precomputed in batch, but dish suggestions depend on what the user just selected. Precomputing for every user would also waste work, as in the Grubhub 2020 figures, where only about 2% of users ordered on a given day.
2. **Points to cover:** it needs a teacher. If none exists, you must train a large model first, which costs more data and time than training the small model alone. Results are sensitive to the task and to the choice of teacher and student architectures. It adds a second model to build and maintain. Quantization, by contrast, works on almost any trained model in a few lines with tools such as TensorFlow Lite or TensorRT. Distillation does work well where a strong pretrained teacher exists, as DistilBERT shows.
3. **Points to cover:** the two implementations drift apart (different window boundaries, time zones, handling of missing GPS points), or one is changed and the other is not. The model then sees different feature values in production than in training: training-serving skew. It fails silently. Prevention: one shared feature library or one engine for both, such as Apache Flink; a feature store; cross-team code review; integration tests that compare the two pipelines' outputs on the same events; and monitoring feature distributions in production.
4. fp32: $350\text{M} \times 4$ bytes = 1,400 MB (1.4 GB). fp16: 700 MB. int8: 350 MB.
5. $s = (2.05 - (-0.50))/255 = 2.55/255 = 0.01$. $z = \text{round}(0.50/0.01) = 50$. $q = \text{round}(1.234/0.01) + 50 = 123 + 50 = 173$. Dequantized: $0.01 \times (173 - 50) = 1.23$. The error, 0.004, is within $s/2 = 0.005$.
6. The original has $4096 \times 1024 = 4{,}194{,}304$ parameters. The factorization has $128 \times (4096 + 1024) = 655{,}360$. The reduction is 6.4 times.
7. $1/N + 1/D_K^2 = 1/128 + 1/25 \approx 0.0078 + 0.0400 = 0.0478$, so the separable version needs about 21 times fewer multiply-adds.

</details>

</details>

<details>
<summary><b>Lecture 7</b></summary>

<br>

1. Classify each scenario as covariate shift, label shift or concept drift: (a) a spam filter trained before a new scam style appears, where emails with the same words are now spam far more often; (b) a loan model whose applicants suddenly skew younger after a campaign aimed at students, while default rates within each age group are unchanged; (c) a disease screener where a vaccine lowers prevalence, but patients who do have the disease show the same symptom profile as before.
2. 💬 Explain how a music recommender can fall into a degenerate feedback loop. How would you detect it, and what two fixes does the lecture describe?
3. 💬 What is the difference between monitoring and observability? Give an example of a question observability lets you answer that a monitoring dashboard does not.
4. 💬 Your team gets 150 drift alerts a day and has started ignoring them. What is this problem called, and what would you change?
5. Why can a KS test report a statistically significant shift that does not matter? Why can it not be used directly on a 50-feature input vector?
6. A service promises 99.99% uptime. How many minutes of downtime does that allow in a 30-day month? In a 365-day year?
7. Compute the KS statistic $D$ for sample A $= \{2, 4, 6, 8\}$ and sample B $= \{5, 7, 9, 11\}$.
8. You test 50 independent features each hour at the 5% level, and nothing has changed. How many false alarms do you expect per day? What is the probability of at least one false alarm in a single hourly check?

<details>
<summary><i>Model answers</i></summary>

<br>

1. (a) Concept drift: the inputs look the same, but $P(Y \mid X)$ changed. (b) Covariate shift: $P(X)$ changed, $P(Y \mid X)$ did not. (c) Label shift: $P(Y)$ fell, but $P(X \mid Y)$, the symptoms given the disease, stayed the same.
2. **Points to cover:** the model ranks song A slightly above B, A gets more exposure and more clicks, and the next model learns to rank A even higher, so popular items get more popular whatever their quality (popularity or exposure bias). It cannot be seen offline. Detect it by tracking the diversity of recommendations and by bucketing items by popularity and comparing hit rates across buckets (Chia et al., 2021). Fix it with randomization or smarter exploration (for example, TikTok's random traffic pool for new videos, or contextual bandits), and with positional features: train with "position shown" as a feature, set it to a fixed value at inference, or use a two-model design that separates "saw it" from "clicked once seen."
3. **Points to cover:** monitoring tracks metrics chosen in advance and alerts when they cross thresholds; it tells you *that* something is wrong. Observability is a property of the system, achieved through instrumentation: it collects fine-grained, tagged telemetry so you can infer internal state and ask new questions later. Example: "accuracy fell last Tuesday; which device types, regions or feature values were involved, and which features drove the bad predictions?" In ML, observability includes interpretability.
4. **Points to cover:** alert fatigue. Many features times frequent checks at a 5% level produces many false alarms by chance. Fixes: alert only on conditions a human must act on; correct for multiple tests (for example, Bonferroni) or test fewer, important features; require a shift to persist over several windows or use larger windows; check whether a shift affects predictions or business metrics before alerting; prefer monitoring the prediction distribution; give each alert a clear description and runbook.
5. With large samples, the KS test detects very small differences: with 10,000 points per sample, $D$ around 0.02 is already significant at 5%, though such a gap may not change predictions at all. Significance says the change is probably real, not that it is large or harmful. The KS test compares one-dimensional distributions, so it can test each feature separately but not their joint distribution, and testing 50 features separately creates the multiple-testing problem.
6. A 30-day month has $43{,}200$ minutes, so $43{,}200 \times 0.0001 = 4.32$ minutes. A year has $525{,}600$ minutes, so about $52.6$ minutes.
7. Pooled sorted values: 2, 4, 5, 6, 7, 8, 9, 11. $F_A$: 0.25, 0.50, 0.50, 0.75, 0.75, 1.00, 1.00, 1.00. $F_B$: 0, 0, 0.25, 0.25, 0.50, 0.50, 0.75, 1.00. Gaps: 0.25, 0.50, 0.25, 0.50, 0.25, 0.50, 0.25, 0. So $D = 0.50$.
8. Expected false alarms per check: $50 \times 0.05 = 2.5$, so $2.5 \times 24 = 60$ per day. Probability of at least one in a check: $1 - 0.95^{50} \approx 1 - 0.077 = 0.923$.

</details>

</details>

<details>
<summary><b>Lecture 8</b></summary>

<br>

1. What is the difference between stateless and stateful retraining? Give one advantage of each.
2. 💬 For each scenario, choose shadow deployment, A/B testing, canary release, interleaving or a bandit, and justify: (a) a new fraud model where a bad decision blocks real payments; (b) two search-ranking algorithms where you want an answer from few users; (c) choosing among five headline-ranking models while losing as few clicks as possible; (d) a rewrite of the serving code you want to roll out gradually with easy rollback.
3. 💬 Describe how you would measure the value of data freshness for a click-through model, and how you would use the result to choose a retraining schedule.
4. 💬 Describe Huyen's four stages from manual retraining to continual learning. What new requirement does each stage add?
5. Why is fresh-data access, especially label access, the main obstacle to continual learning? Give one way to reduce it.
6. An A/B test compares a 4.0% baseline conversion rate with a hoped-for 4.4%, at a 5% significance level and 80% power. Estimate the users needed per group.
7. An ε-greedy bandit has three models and $\varepsilon = 0.15$. What share of traffic goes to the current best model, and to each other model?

<details>
<summary><i>Model answers</i></summary>

<br>

1. Stateless retraining trains a new model from scratch each time on a full window of data. Stateful retraining (fine-tuning, incremental learning) starts from the previous model and trains only on new data. Stateless: it can handle new features or architectures (model iteration), and it is simple. Stateful: it needs much less compute and data per update, converges faster, and may let you keep less old data.
2. **Points to cover:** (a) shadow deployment first: no user sees the new model's decisions, so you can compare its predictions with the champion's at no risk, accepting double inference cost; then a cautious canary. (b) Interleaving: each user sees a mixed list, using team-draft interleaving to remove position bias; Netflix found it needs far fewer users than A/B testing. Note that it measures preference, not overall engagement. (c) A bandit: it shifts traffic toward the best model as evidence comes in, so less traffic goes to weaker models. It needs short feedback loops (clicks are fast). (d) Canary release: start at 1% and increase step by step, watching errors and latency, and roll back if needed.
3. **Points to cover:** fix a test period (for example, the first week of July). Train the same model on equal-length windows that end at different times before the test period (0, 1, 2, 4 weeks earlier) and compare test metrics. The drop in performance as the data gets older shows how quickly the model goes stale. Then compare the gain from updating more often with the compute and engineering cost. Repeat at finer gaps (days, hours) if needed, and rerun the experiment as conditions change.
4. **Points to cover:** Stage 1, manual stateless retraining: ad hoc, when someone notices a problem. Stage 2, automated retraining: a script on a schedule; needs a scheduler, reliable access to fresh labeled data, and a model store. Stage 3, automated stateful training: continues from checkpoints; needs lineage tracking of which model and data produced each version. Stage 4, continual learning: updates triggered by time, performance, data volume or drift; needs solid monitoring and automatic evaluation and deployment of challengers.
5. A model can only learn from data that is labeled, and labels often arrive slowly: they wait on user behavior, joins between logs, or human annotators, and warehouse loads may be daily. Ways to reduce it: choose tasks with natural labels and short feedback loops; read training data from streams (Kafka, Kinesis) instead of the warehouse; compute labels with stream processing joins; speed up or prioritize annotation.
6. $p_1(1-p_1) = 0.04 \times 0.96 = 0.0384$; $p_2(1-p_2) = 0.044 \times 0.956 \approx 0.0421$; sum $0.0805$. $(1.96 + 0.84)^2 = 7.84$. Difference squared $= 0.004^2 = 0.000016$. $n \approx 7.84 \times 0.0805 / 0.000016 \approx 39{,}400$ users per group.
7. The best model gets $1 - 0.15 + 0.15/3 = 0.85 + 0.05 = 0.90$, so 90%. Each of the other two gets $0.15/3 = 0.05$, so 5%.

</details>

</details>

<details>
<summary><b>Lecture 9</b></summary>

<br>

1. What is the difference between cron, a scheduler and an orchestrator? Give an example tool for the last two.
2. 💬 A 15-person startup and a large bank are each deciding whether to build or buy a feature store. Using the three factors from the lecture, how might their answers differ?
3. Name the three jobs a feature store can do, and explain which one prevents train–serving skew.
4. 💬 Why does Huyen argue most companies underinvest in the development environment? What would you standardize first, and why might a cloud dev environment help?
5. What does `#SBATCH --time=11:00:00` mean in a SLURM script? The original classroom slide got this wrong; what is the correct meaning?
6. List three bugs in the slide's Metaflow `RecSysFlow` example and how to fix them.
7. A GPU has a peak of $3 \times 10^{14}$ FLOPS. A job needs $9 \times 10^{17}$ floating-point operations and takes 2 hours. What utilization did it achieve? An AWS instance has 96 vCPUs; about how many physical cores is that on a typical instance type?

<details>
<summary><i>Model answers</i></summary>

<br>

1. Cron runs scripts at fixed times and knows nothing about dependencies, failures or resources. A scheduler decides *when* jobs run: it understands DAGs, waits for upstream jobs, retries failures and knows each job's resource needs (SLURM, Borg, Airflow's scheduler). An orchestrator decides *where* jobs run: it provisions machines and places and scales workloads (Kubernetes). Schedulers usually run on top of orchestrators.
2. **Points to cover:** company stage: the startup needs speed and has few engineers, so it should buy or adopt an open-source or managed option (Feast, a cloud feature store); the bank has scale, so vendor fees add up and in-house teams are an option. Competitive advantage: build what sets you apart; for most companies, including many banks, a feature store is not a differentiator. Tool maturity: if the market lacks streaming or compliance features the bank needs, it may build. The bank's security, privacy and regulatory requirements may limit which vendors it can use. Both should count maintenance and opportunity costs, not just upfront cost, and revisit the decision later.
3. Feature management (a catalog for finding and sharing features), feature computation (compute once, reuse across models), and feature consistency (one definition used for batch training and streaming or online serving). Consistency prevents train–serving skew, because the same logic produces the feature in both places.
4. **Points to cover:** companies invest in scalable production systems, but code reaches production through an ad hoc path, and the dev environment affects every engineer every day. Standardize package versions (a pinned `requirements.txt` or lock file) and the Python version first, since mismatches cause machine-specific bugs. A cloud dev environment gives everyone the same machine and tools, simplifies IT support, improves security (instant access revocation, no data on laptops), and brings dev closer to prod. Engineers can still use their own IDE over SSH. Manage cost with auto-shutdown.
5. `--time` sets the job's maximum run time (wall-clock limit): here 11 hours, after which SLURM stops the job. The original classroom slide called it "when to start the job," which is wrong; a start time is set with `--begin`.
6. Any three of: the `end` step lacks the `@step` decorator, so Metaflow will not treat it as a step; the `ensemble` step builds a generator `for input in inputs` but ignores `input` and reads `inputs.fitA` and `inputs.fitB` directly (fix: loop over `inputs` and average the predictions); a generator cannot be stored as an artifact (fix: compute a concrete value); `self.data` is not automatically available in a join step (fix: `self.merge_artifacts(inputs, exclude=["model"])`); `numpy` version `0.9.8` does not exist (fix: pin a real version, such as 1.21.5).
7. Achieved FLOPS $= 9 \times 10^{17} / 7{,}200 \text{ s} = 1.25 \times 10^{14}$. Utilization $= 1.25 \times 10^{14} / 3 \times 10^{14} \approx 42\%$. An AWS vCPU is roughly one hyperthread, half a physical core on most instance types, so 96 vCPUs is about 48 physical cores.

</details>

</details>

<details>
<summary><b>Lecture 10</b></summary>

<br>

1. 💬 Explain the consistency–accuracy trade-off using the Booking.com filter example. How did the team resolve it?
2. 💬 Compare the two team structures in the lecture (separate production team vs. data scientists owning everything). What problems does each create, and what makes end-to-end ownership work?
3. 💬 Strava said its heatmap used anonymized data. Why did it still expose military bases, and what design changes would have reduced the risk?
4. Under the EU AI Act, which risk tier is each system most likely in? (a) a CV-screening tool that ranks job applicants; (b) a customer-service chatbot; (c) a government social-scoring system; (d) a spam filter.
5. What are the two phases of Constitutional AI, and what replaces human harmlessness labels in the second phase?
6. How did Tamkin et al. measure discrimination in language model decisions? What kind of intervention reduced it?
7. A company with €800 million in annual turnover breaks a high-risk obligation that is not a prohibited practice. What is the maximum fine under Article 99 of the EU AI Act? What would it be for an SME with €10 million turnover committing the same breach?

<details>
<summary><i>Model answers</i></summary>

<br>

1. **Points to cover:** ML predictions change with context, so a model that always shows its most accurate filter suggestions may show different filters each time, confusing users who cannot find a filter they just used. Accuracy (best suggestion now) conflicts with consistency (a stable interface). Booking.com wrote rules for when suggestions must stay the same (for example, after a filter is applied) and when they may change (for example, a new destination). The general lesson: user experience can matter more than a small accuracy gain.
2. **Points to cover:** a separate production team makes hiring easier and lets people focus, but creates coordination overhead (Brooks's point), hard cross-team debugging, finger-pointing and narrow context, where no one sees the whole process. Data scientists owning everything avoids hand-offs but creates "grumpy unicorns" who must know everything and write boilerplate. End-to-end ownership works when a platform team provides tools that hide infrastructure, so data scientists can deploy and monitor without managing it themselves (Netflix's full-cycle developers).
3. **Points to cover:** the heatmap aggregated about a billion activities, and in sparse areas (remote bases) the few tracks came almost entirely from soldiers, so the aggregate revealed locations and routes even without names. Aggregation is not anonymization. Contributing factors: opt-out defaults, unclear privacy settings, some only changeable on the website. Fixes: opt-in by default; clear settings in the app; suppress or blur areas with few users (minimum-count thresholds); test whether outputs reveal sensitive locations before release; avoid shifting responsibility onto users.
4. (a) High risk: AI used in employment and recruitment is listed as high risk. (b) Limited risk: transparency, so users must be told they are talking to an AI. (c) Unacceptable: social scoring is prohibited. (d) Minimal risk: no new obligations.
5. Phase 1 (supervised): the model answers harmful prompts, critiques its own answer against a randomly drawn principle from the constitution, and revises it. The model is fine-tuned on the revisions. Phase 2 (reinforcement learning from AI feedback, RLAIF): an AI model compares pairs of responses using constitutional principles. Its judgments train a preference model, which then provides the reward for RL. AI judgments guided by written principles replace human harmlessness labels; human labels are still used for helpfulness.
6. They had an LLM generate yes/no decision prompts for 70 scenarios (loans, visas, housing, hiring and others), then varied age, gender and race in each prompt, either explicitly or through names. They took the model's normalized probability of "yes," converted it to log-odds, and fit a mixed-effects regression with demographic fixed effects and scenario random effects. The coefficients, relative to a 60-year-old white male baseline, are discrimination scores. Prompt-based interventions, such as stating that discrimination is illegal or telling the model to ignore demographic details, cut the scores sharply, often to near zero, while keeping decisions highly correlated with the originals.
7. Most non-prohibited obligations carry up to €15 million or 3% of worldwide annual turnover, whichever is higher. 3% of €800 million is €24 million, which is higher than €15 million, so the cap is €24 million. For an SME the cap is the lower of the two: 3% of €10 million is €0.3 million, lower than €15 million, so €300,000.

</details>

</details>

---

## 🔧 Corrections and updates

The slides in this repository were corrected from the versions used in class:

- **Lecture 2:** the loss-function slide labeled a mean squared error formula as RMSE, and its cross-entropy formula was missing the minus sign. Both formulas are now correct. The GPT-3 slide now says GPT-3 drew on about 500 billion tokens but was trained on 300 billion of them.
- **Lecture 1:** Mitchell's definition of learning is dated 1997 (the slide said 1998).
- **Lecture 3:** the reservoir sampling slide gave the wrong chance of an earlier sample staying in the reservoir (it said 1/5 and 2/6). Every sample seen so far has the same chance, k/n, of being in the reservoir: 4/5 after the 5th sample and 4/6 after the 6th. The ACID slide's definition of isolation is reworded.
- **Lecture 4:** the agenda slide was a copy of Lecture 3's. The positional-embedding slide said RNNs lose word order; it is transformers that need positions added, because they process all words at once. BERT is described as fine-tuning well from little labeled data, rather than as few-shot learning.
- **Lecture 5:** the gradient-checkpointing slide now separates OpenAI's package results (models more than 10× larger for about 20% more compute) from Chen et al.'s (48 GB to 7 GB for about 30% more time). auto-sklearn is a separate library, not part of scikit-learn.
- **Notes fact-check (December 2026):** every checkable claim in the ten lecture notes (about 240 in all) was checked against primary or reputable sources, and about 30 were corrected or qualified. The claim-by-claim logs, with sources, are in [`docs/fact-check/`](docs/fact-check/). The notes are still awaiting the instructor's review.
- **Lecture 9:** the SLURM example's comment said `--time` sets when the job starts. It sets the job's maximum run time.
- **Lecture 10:** two update slides were added. The EU AI Act fines on the slide (€30 million or 6%) were from the 2021 proposal; the Act as adopted in 2024 sets up to €35 million or 7% for prohibited practices. The Blueprint for an AI Bill of Rights was a non-binding white paper and was withdrawn from the White House website in January 2025. Both slides also cover later changes: Executive Order 14365 (December 2025) and the Digital Omnibus, Regulation (EU) 2026/1744, which moved the high-risk deadlines to December 2027 and August 2028. Two smaller points are corrected in the notes only: Strava published its heatmap in November 2017 (the military-base exposure was reported in January 2018), and the adopted Act handles AI in vehicles through vehicle type-approval rules rather than listing autonomous vehicles directly as high-risk.
- **All lectures:** class logistics slides and a doctoral praxis section were removed.

Other dated material, such as survey statistics from 2019 to 2022 and tool comparisons, is kept as the slides had it and is marked with its year in the notes. The notes also flag smaller issues that were not worth changing a slide for.

---

## 🌍 Ethics & responsible AI

Responsible AI is not confined to Lecture 10. These are the places where it comes up in the course:

| Lecture | Topic |
|:-:|:--|
| 1 | Fairness and interpretability as production requirements; Hinton's AI-surgeon question |
| 2 | Engagement-maximizing newsfeeds that learn to promote extreme content |
| 3 | Sampling and labeling biases; data lineage |
| 5 | Invariance tests for protected attributes; slice-based evaluation for fairness |
| 7 | Degenerate feedback loops that amplify bias; data poisoning |
| 10 | Privacy, model cards, security, information fiduciaries, and regulation in the US, EU and China |

---

## 📚 Textbooks & references

### Textbook

- **Chip Huyen**, *Designing Machine Learning Systems: An Iterative Process for Production-Ready Applications*. O'Reilly Media, 2022. ISBN 978-1-098-10796-3. [Companion repository](https://github.com/chiphuyen/dmls-book).

### Further reading

- Alice Zheng and Amanda Casari, *Feature Engineering for Machine Learning*. O'Reilly Media, 2018. (Lecture 4)
- Sinan Ozdemir, *Feature Engineering Bookcamp*. Manning, 2022. (Lecture 4)
- Ben Wilson, *Machine Learning Engineering in Action*. Manning, 2022. (Lecture 5)
- Marco Iansiti and Karim R. Lakhani, *Competing in the Age of AI*. Harvard Business Review Press, 2020. (Lecture 10)

### Key papers by lecture

| Lecture | Paper |
|:-:|:--|
| 1, 10 | D. Sculley et al., [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html), NeurIPS 2015 |
| 2 | H. Touvron et al., [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971), 2023 |
| 3 | T.-Y. Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), ICCV 2017 |
| 5 | T. Chen et al., [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174), 2016 |
| 5 | S. Li et al., [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704), VLDB 2020 |
| 10 | M. Hardt, E. Price and N. Srebro, [Equality of Opportunity in Supervised Learning](https://arxiv.org/abs/1610.02413), NeurIPS 2016 |
| 10 | J. Kleinberg, S. Mullainathan and M. Raghavan, [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807), ITCS 2017 |
| 10 | A. Chouldechova, [Fair Prediction with Disparate Impact](https://arxiv.org/abs/1703.00056), Big Data 2017 |
| 10 | M. Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993), FAT* 2019 |
| 10 | Y. Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073), 2022 |
| 10 | A. Tamkin et al., [Evaluating and Mitigating Discrimination in Language Model Decisions](https://arxiv.org/abs/2312.03689), 2023 |

### Regulation and standards (Lecture 10)

- [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj), the EU Artificial Intelligence Act
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)

---

## 📄 License

Copyright © 2026 Vijay Raghavan. All rights reserved. The materials are shared for viewing and personal study; see [LICENSE.md](LICENSE.md). Slides credit the figures and text they adapt, much of it from Chip Huyen's *Designing Machine Learning Systems*. The slides also draw on material by Dr. Carl Busart and Dr. John M. Fossaceca.
