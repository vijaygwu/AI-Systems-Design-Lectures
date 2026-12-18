# Model Development and Offline Evaluation

*Choosing, Training and Testing Models Before They Meet Real Users*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover how to pick a model, how ensembles work, why experiment tracking matters, how training scales across many machines, what AutoML can and cannot do, and how to evaluate a model offline, before deployment, in ways that go beyond a single accuracy number. Read Chapter 6 of Chip Huyen's *Designing Machine Learning Systems* alongside them. Two papers support the distributed-training section: Chen et al. (2016) on gradient checkpointing and Li et al. (2020) on PyTorch's distributed data parallel training.

The notebook [`05-baselines-calibration-and-slices.ipynb`](../notebooks/05-baselines-calibration-and-slices.ipynb) goes with this lecture. It builds random and zero-rule baselines, draws reliability diagrams and applies Platt scaling, and reproduces Simpson's paradox in a slice-based evaluation.

## 1 Choosing a Model

Time and compute are limited, so model selection has to be deliberate. Deep learning gets the attention, but classical algorithms remain central: collaborative filtering and matrix factorization in recommenders, tree-based models for tabular tasks with tight latency. It is also rarely either/or. A k-means model can produce features for a neural network, and BERT embeddings can feed a logistic regression.

Accuracy, F1 and log loss are only part of the picture. A model also has a data appetite, a training cost, an inference latency and a degree of interpretability. A logistic regression may be a few points less accurate than a neural network, yet it needs less labeled data, trains faster, deploys more easily and is easier to explain.

## 2 Six Tips for Model Selection

1. **Avoid the state-of-the-art trap.** "State of the art" usually means best on a particular benchmark dataset in a research setting. It says nothing about cost, speed, or performance on *your* data. Newer is not automatically better.
2. **Start with the simplest model.** Simple models are quick to deploy, which lets you test the whole pipeline end to end early. They are easier to debug, and they give a baseline that later models must beat. *Simple* means low complexity, not low effort: a pretrained BERT from Hugging Face is little effort to use but is not simple, and if it underperforms, it is hard to know why or how to improve it.
3. **Avoid human biases in selecting models.** The deck's story: a team compares a pretrained BERT with a gradient-boosted tree, finds BERT 5% better, and ships BERT. Months later a new engineer re-runs the comparison, tunes the tree properly, and finds it beats BERT. The original gap came from effort: engineers who are excited about an architecture run more experiments on it. A fair comparison gives every candidate the same experimental budget, the same test conditions and the same hyperparameter search.
4. **Weigh performance now against performance later.** The best model today may not be best with more data. A **learning curve** plots performance against the number of training samples. It gives a direction, not a forecast. The deck's example compares collaborative filtering with a neural network for recommendations. Collaborative filtering was better at first, but it needed the whole dataset to update, while the neural network could update incrementally on new data. In production, the neural network eventually won.
5. **Evaluate trade-offs.** False positives and false negatives have different costs in different products. Fingerprint unlocking must keep false positives very low: letting the wrong person in is the worse error. COVID-19 screening should keep false negatives low: missing an infected patient is the worse error.
6. **Understand your model's assumptions.** Common assumptions include: that $Y$ can be predicted from $X$ at all; that samples are **independent and identically distributed** (IID); **smoothness** (similar inputs give similar outputs); **tractability** (a generative model can compute the probability $P(Z \mid X)$ of a latent variable); **linear boundaries** for linear classifiers; **conditional independence** of features given the class for naive Bayes; and **normality** for many statistical methods. Check which ones your data breaks.

## 3 Ensembles

### 3.1 Why majority vote helps

An **ensemble** combines several models, called **base learners**. Take three spam classifiers, each 70% accurate, whose errors are independent. A majority vote is right whenever at least two of the three are right.

All three right: $0.7^3 = 0.343$. Exactly two right: there are 3 ways to choose which one is wrong, so $3 \times 0.7^2 \times 0.3 = 0.441$. Total:

$$
P(\text{ensemble correct}) = 0.7^3 + 3 (0.7^2)(0.3) = 0.343 + 0.441 = 0.784
$$

Three 70% models give a 78.4% ensemble.

The calculation assumes the errors are independent. That assumption is doing all the work. If the three classifiers are perfectly correlated, they always agree and the ensemble is exactly as good as one of them. So **diversity** is what makes ensembles work. In practice, ensembles mix different model types (a transformer, an RNN and a gradient-boosted tree) or train the same type on different data.

Ensembles pay off where a small gain is worth a lot, such as ad click-through prediction, but they are harder to deploy and maintain.

### 3.2 Bagging

**Bagging** (bootstrap aggregating) trains each base learner on a **bootstrap** sample: a sample of the training data drawn with replacement, the same size as the original. Each learner sees a slightly different dataset. The ensemble votes (classification) or averages (regression).

Bagging mainly reduces **variance**, so it helps most with *unstable* learners whose output changes a lot with small changes in the data, such as deep decision trees and neural networks. It can slightly hurt stable methods such as k-nearest neighbors. A **random forest** is bagged decision trees with one extra source of diversity: each split considers only a random subset of features.

### 3.3 Boosting

**Boosting** trains learners in sequence. Each new learner focuses on the examples that earlier learners got wrong, by re-weighting those examples (as in AdaBoost) or by fitting the remaining error (as in gradient boosting). The final model is a weighted combination, with more accurate learners getting more weight. Boosting mainly reduces **bias**.

**Gradient boosting machines** (GBMs) fit each new tree to the negative gradient of a differentiable loss. **XGBoost** and **LightGBM** are fast, widely used implementations.

### 3.4 Stacking

**Stacking** trains a **meta-learner** on the outputs of the base learners. The meta-learner can be as simple as a vote or average, or a model such as logistic regression that learns how much to trust each base learner. To avoid leakage, the meta-learner must be trained on base-learner predictions for data the base learners did not train on, typically out-of-fold predictions.

## 4 Experiment Tracking and Versioning

Small changes, such as a different learning rate, can change results a lot. **Experiment tracking** records what happens during training. Track loss curves on train and evaluation splits, task metrics (accuracy, F1, perplexity), sample predictions with labels, system metrics (speed, memory, GPU use), and internals such as learning rate and gradient norms. Tracking everything has a cost: too many charts hide the few that matter.

**Versioning** records the code, data, configuration and environment of each experiment, so it can be rerun and compared. Tools such as MLflow and Weights & Biases now do both tracking and versioning.

Code versioning is solved; data versioning is not. Data can be too big to diff or copy per version, it is unclear what counts as a change (DVC uses file checksums), merging versions is ill-defined, and laws such as GDPR can require deleting data you would otherwise keep.

Even then, hardware and nondeterministic GPU operations limit exact reproducibility.

## 5 Distributed Training

### 5.1 When memory is the limit

Some data does not fit in memory, such as medical images, genomes or LLM text corpora, so preprocessing and batching need out-of-core or parallel processing. And a large model may leave room for only a small, noisy batch.

### 5.2 Gradient checkpointing

Backpropagation needs every layer's activations (intermediate outputs) from the forward pass. Storing them all makes memory grow linearly with depth; in-place operations and memory sharing only cut it by a constant factor.

Chen et al. (2016) trade compute for memory. Keep activations only at a few **checkpoint** layers, and during the backward pass recompute each segment between checkpoints from the earlier checkpoint.

For an $n$-layer network, place a checkpoint every $\sqrt{n}$ layers. You store about $\sqrt{n}$ checkpoints, plus the activations of one segment of $\sqrt{n}$ layers while it is being recomputed. Total memory is about $2\sqrt{n}$, which is $O(\sqrt{n})$. Recomputing each segment once costs about one extra forward pass per mini-batch.

For $n = 100$: storing everything costs 100 units of activation memory. With checkpoints every 10 layers you store 10 checkpoints plus 10 layers during recomputation, about 20 units, a fivefold saving. Since a backward pass costs roughly twice a forward pass, one extra forward pass adds about a third to the compute.

The paper reports training a 1,000-layer residual network with memory cut from 48 GB to 7 GB for about 30% more running time. OpenAI's gradient-checkpointing package (2018) reported fitting models more than 10 times larger on a GPU for about 20% more computation. PyTorch provides it as `torch.utils.checkpoint`.

### 5.3 Data parallelism

**Data parallelism** copies the model to each machine, gives each a slice of each batch, and combines their gradients. In **synchronous SGD**, gradients from all workers are averaged before one shared update. The weakness is **stragglers**: every step waits for the slowest worker.

In **asynchronous SGD**, each worker updates as soon as it is ready. The weakness is **gradient staleness**: a gradient may come from weights others have since changed, so convergence can need more steps. When updates are **sparse** (each touches only a few parameters), stale updates rarely conflict, and asynchronous training can be about as effective as synchronous training. This is the idea behind Hogwild!.

### 5.4 The big-batch problem

With 1,000 machines each processing 1,000 samples, one synchronous step processes $1{,}000 \times 1{,}000 = 1{,}000{,}000$ samples. That is the **effective batch size**. Two things change:

- **Fewer steps per epoch.** On a dataset of 100 million samples, an epoch is 100,000 steps at batch 1,000 but only 100 steps at batch 1,000,000.
- **The learning rate must change.** Averaging over a larger batch gives a less noisy gradient of about the same size, so each step makes the same progress as one small-batch step while consuming 1,000 times more data.

Goyal et al. (2017) proposed the **linear scaling rule**: when the batch grows by a factor of $k$, multiply the learning rate by $k$. With a base rate $\eta = 0.1$ at batch 256 and a batch of 8,192 ($k = 32$), the rate becomes 3.2. Large rates are unstable at the start of training, so they add a **warmup**: start with a small rate and raise it gradually over the first few epochs (five in their ImageNet work). With these two changes they trained ResNet-50 on ImageNet with a batch of 8,192 on 256 GPUs in one hour with no loss of accuracy.

The rule has limits. Beyond some batch size, accuracy degrades and extra machines bring **diminishing returns**. A naive linear rule at batch 1,000,000 would multiply the rate by 1,000 relative to batch 1,000, which no ordinary training run would tolerate. The main worker often does extra work, so it can be given a smaller batch.

### 5.5 PyTorch DDP: bucketing and overlap

Li et al. (2020) describe how PyTorch's `DistributedDataParallel` (DDP) makes synchronous data parallelism fast. Gradients are averaged across processes with an **all-reduce** operation. One all-reduce per parameter tensor would waste bandwidth on many small messages, and waiting for the whole backward pass before communicating would leave the network and GPU taking turns being idle.

DDP therefore groups gradients into **buckets** (25 MB by default). Buckets are filled roughly in reverse order of the parameters, because backpropagation produces gradients for the last layers first. As soon as every gradient in a bucket is ready, DDP launches that bucket's all-reduce *while the backward pass continues* on earlier layers. Communication **overlaps** with computation. The paper reports near-linear scaling on up to 256 GPUs.

### 5.6 Model and pipeline parallelism

**Model parallelism** puts different parts of a model on different machines. If layer 2 needs layer 1's output, the machine holding layer 2 waits. **Pipeline parallelism** reduces the waiting by splitting each mini-batch into **micro-batches**: when machine 1 finishes micro-batch 1, it passes it on and starts micro-batch 2.

Some idle time, the **pipeline bubble**, remains while the pipeline fills and drains. In the GPipe schedule, with $p$ stages and $m$ micro-batches, the idle fraction is $(p - 1)/(m + p - 1)$. With 4 stages and 4 micro-batches that is $3/7 \approx 43\%$; with 16 micro-batches it falls to $3/19 \approx 16\%$. Large systems combine all three kinds of parallelism.

## 6 AutoML

**Soft AutoML** is hyperparameter tuning. **Hyperparameters** are settings chosen by the user rather than learned, such as learning rate, batch size, number of layers, dropout rate, or even numeric precision (32-bit versus 16-bit). Methods include grid search, random search and Bayesian optimization. Tools include auto-sklearn (a separate library built on scikit-learn), Keras Tuner and Ray Tune. Spend the budget on the hyperparameters that matter most, and tune on the validation split, never the test split.

**Hard AutoML** searches over architectures and even training rules. **Neural architecture search** (NAS) has three parts: a **search space** of building blocks and how they can be combined; a **performance estimation strategy** that judges candidates without fully training each one; and a **search strategy**, such as random search, reinforcement learning or evolution. EfficientNet's base network came from such a search. **Learned optimizers** replace rules like SGD or Adam with a neural network. Both are expensive, so few organizations do this research, though many use its results.

## 7 Four Phases of Model Development

1. **Before ML.** Try a heuristic first; it may be good enough.
2. **Simplest ML models.** Prove the pipeline and set a baseline.
3. **Optimize simple models.** Better features, objectives, hyperparameters and data.
4. **Complex models.** Only when simple ones hit their limits.

## 8 Baselines

### 8.1 Why a number needs context

A raw metric means little alone. Suppose a model has an F1 of 0.90 on data where 90% of labels are positive. A "model" that predicts positive at random 90% of the time has precision 0.9 (the base rate) and recall 0.9, so its F1 is

$$
F_1 = \frac{2 \times 0.9 \times 0.9}{0.9 + 0.9} = 0.90
$$

A model that always predicts positive does even better: precision 0.9, recall 1.0, $F_1 = 1.8/1.9 \approx 0.947$. The 0.90 model is worse than a constant.

Baselines to compare against:

- **Random baseline.** Predict at random, uniformly or following the label distribution.
- **Simple heuristic.** A rule without ML, such as ranking a feed in reverse chronological order.
- **Zero-rule baseline.** Always predict the most common class, such as suggesting a user's most-used app.
- **Human baseline.** Expert performance, such as human drivers.
- **Existing solutions.** The rules or third-party tool the model would replace. A slightly worse but much cheaper model can still win.

### 8.2 Good versus useful

A *good* system beats earlier systems; a *useful* one creates value. A self-driving system can beat its previous version and still not be useful until it matches human drivers. A next-word predictor need not match a native speaker; it only needs to help people type faster.

Offline evaluation is hard in production settings because ground-truth labels may arrive late or never. (You cannot easily count the drone intrusions you failed to detect.) Proxies such as clicks carry their own biases, so monitoring (Week 7) fills the gap.

## 9 Evaluation Methods Beyond Accuracy

### 9.1 Perturbation tests

A model to detect COVID-19 from coughs is trained on clean hospital recordings, but users record on cheap phones in noisy rooms and sometimes late. **Perturbation tests** add realistic noise to test inputs (background chatter, clipping, different microphones) and check how much performance drops. Between two close models, prefer the one that degrades less. Noise-sensitive models are also easier to attack.

### 9.2 Invariance tests

Some inputs should not change the output: a loan decision should not depend on race. An **invariance test** changes only the sensitive attribute and checks that the prediction stays the same. The deck cites a UC Berkeley study (Bartlett et al., 2019) whose 2018 summary reported that lenders rejected 1.3 million creditworthy Black and Latino mortgage applicants between 2008 and 2015; the working paper gives a range of 0.74 to 1.3 million minority applications rejected because of discrimination in 2009–2015 ([NBER w25943](https://www.nber.org/papers/w25943)). Removing sensitive attributes from training data is a start but not a full fix: zip code, name or school can act as **proxies** that carry the same information.

### 9.3 Directional expectation tests

Some changes should move the output in a known direction. In a house-price model, a larger lot should raise the price and less square footage should lower it, other things equal. If the model moves the wrong way, investigate.

### 9.4 Calibration

A model is **calibrated** if its predicted probabilities match observed frequencies: of all the times it says 70%, the event should happen about 70% of the time. Two examples from the deck:

- A user watches 80% romance and 20% comedy. A calibrated recommender shows roughly that mix, not only romance.
- An ad model predicts a 10% click-through rate for ad A, but the true rate is 5%. Over 1,000,000 impressions it expects 100,000 clicks and gets 50,000. Bids and budgets built on that number are off by a factor of two, even if the ad ranking is right.

To measure calibration, group predictions into bins (say 0.0–0.1, 0.1–0.2, and so on), and for each bin plot the mean predicted probability against the observed fraction of positives. This **reliability diagram** lies on the diagonal for a perfectly calibrated model. Modern neural networks are often overconfident (Guo et al., 2017).

**Platt scaling** fixes calibration after training. Take the model's score $f(x)$ on a held-out set and fit a one-feature logistic regression:

$$
\hat{p}(y = 1 \mid x) = \frac{1}{1 + \exp\left(-(a f(x) + b)\right)}
$$

Only $a$ and $b$ are learned. In scikit-learn this is `CalibratedClassifierCV(method="sigmoid")`; `method="isotonic"` is a more flexible alternative when there is plenty of held-out data.

### 9.5 Confidence measurement

**Confidence measurement** looks at each prediction rather than the average. Uncertain predictions annoy users, and in high-stakes settings such as predictive policing they can cause real harm. Set a threshold, and below it discard the prediction, send it for human review, or ask the user for more information.

### 9.6 Slice-based evaluation

**Slicing** means measuring performance on subgroups of the evaluation data. The deck's example has a majority group (90% of data) and a minority group (10%):

| | Majority (90%) | Minority (10%) | Overall |
|---|---|---|---|
| Model A | 98% | 80% | $0.9 \times 98 + 0.1 \times 80 = 96.2\%$ |
| Model B | 95% | 95% | 95% |

Model A wins overall, yet it is much worse for the minority group.

### 9.7 Simpson's paradox

Aggregation can do worse than hide a difference; it can reverse one. In **Simpson's paradox**, a model is better on every slice yet worse overall. The classic numbers come from a 1986 kidney-stone study (Charig et al.), recast here as two models evaluated on two groups of cases:

| | Group 1 (easy cases) | Group 2 (hard cases) | Overall |
|---|---|---|---|
| Model A | 81/87 = 93.1% | 192/263 = 73.0% | 273/350 = 78.0% |
| Model B | 234/270 = 86.7% | 55/80 = 68.8% | 289/350 = 82.6% |

Model A is better on both groups, but Model B is better overall. The reason is the mix: 263 of Model A's 350 cases (75%) are hard, while only 80 of Model B's 350 (23%) are. Model B's overall score is inflated by easier cases. This happens whenever models are evaluated on differently composed data, such as logs from non-randomly assigned traffic.

> [!NOTE]
> **Key idea**
>
> An aggregate metric is a weighted average over slices, and the weights matter as much as the slice scores. Compare models on the same data, and report the important slices separately.

Slicing also finds non-ML problems, such as a button half hidden on mobile screens.

To find critical slices, use **domain heuristics** (mobile versus desktop), **error analysis** (read misclassified examples), or automated **slice finders** using beam search, clustering or decision trees. Each slice needs enough labeled data for a reliable metric.

> [!TIP]
> Before trusting a model offline: compare it with a zero-rule and a heuristic baseline; run perturbation, invariance and directional tests; check its reliability diagram; and report key slices next to the overall score.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media. Chapter 6, "Model Development and Offline Evaluation."
- Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training deep nets with sublinear memory cost. [arXiv:1604.06174](https://arxiv.org/abs/1604.06174)
- Li, S., Zhao, Y., Varma, R., Salpekar, O., Noordhuis, P., Li, T., Paszke, A., Smith, J., Vaughan, B., Damania, P., & Chintala, S. (2020). PyTorch Distributed: Experiences on accelerating data parallel training. *Proceedings of the VLDB Endowment*, 13(12). [arXiv:2006.15704](https://arxiv.org/abs/2006.15704)
- Goyal, P., Dollár, P., Girshick, R., Noordhuis, P., Wesolowski, L., Kyrola, A., Tulloch, A., Jia, Y., & He, K. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. [arXiv:1706.02677](https://arxiv.org/abs/1706.02677)
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of ICML 2017*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
