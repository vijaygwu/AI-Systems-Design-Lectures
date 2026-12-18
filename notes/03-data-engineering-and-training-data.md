# Data Engineering and Training Data

*Storage and dataflow, sampling, labeling, class imbalance and data augmentation*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover the third week. The first half finishes the data engineering material: how databases process transactions and analytics, how data moves between processes, and the difference between batch and stream processing. The second half turns to training data: how to sample it, how to get labels for it, how to handle classes of very different sizes, and how to create more of it. Read the second half of Chapter 3 and all of Chapter 4 of Huyen's *Designing Machine Learning Systems* alongside these notes.

The notebook [`03-sampling-and-class-imbalance.ipynb`](../notebooks/03-sampling-and-class-imbalance.ipynb) covers reservoir sampling, importance sampling, and cross-entropy vs. focal loss on an imbalanced dataset.

## 1 Data Storage Engines and Processing

### 1.1 Transactional processing

In software a **transaction** is any user action: posting, ordering a ride, uploading a model. Systems that record them as they happen are **online transaction processing** (OLTP) systems, which need low latency and high availability.

Many transactional databases guarantee **ACID**:

- **Atomicity**: all steps succeed together or none take effect. If payment fails, the ride is not booked.
- **Consistency**: every transaction follows the database's rules.
- **Isolation**: transactions that run at the same time give the same result as if they had run one after another. In other words, concurrent transactions do not see each other's partial work. Two users cannot book the same driver at once.
- **Durability**: once a transaction is committed, it stays committed even if the system fails.

Some transactional databases drop ACID as too restrictive. Because each transaction is a unit, they are usually **row-major**, which makes them slow for "what was the average ride price in San Francisco in September?", a query over one column of many rows.

### 1.2 Analytical processing

**Analytical databases** are built for such aggregations: **online analytical processing** (OLAP). Both terms are fading. The split came from technical limits that are going away, storage and compute are now decoupled (BigQuery and Snowflake scale query compute separately from storage), and "online" is overloaded (internet-connected, in production, or a processing speed).

### 1.3 ETL and ELT

**ETL** converts data before storing it: **extract** what you need from each source and reject invalid records; **transform** it (join, clean, fix units, deduplicate), where most of the work happens; and **load** it into a file, database or **data warehouse** of structured data.

**ELT** stores raw data first in a **data lake** and transforms it when needed. Data arrives fast and no schema is fixed early, but scanning huge raw volumes becomes slow and costly, and as cloud applications standardized data, schemas became easier to keep. **Data lakehouses** combine a lake's flexible storage with a warehouse's management. The deck's examples are Databricks (Spark-based, with Delta Lake adding ACID transactions to a lake) and Snowflake (a cloud warehouse with separate storage and compute). Vendor features change quickly; compare them against your workload.

## 2 Modes of Dataflow

Production has many processes that do not share memory, so data must flow between them in one of three ways.

1. **Through databases.** A writes, B reads. Simple, but both need access to the same database, and it can be too slow for low-latency uses.
2. **Through services.** A sends B a REST or RPC request (such as HTTP GET or POST). This is the **microservice** pattern: a price service asks a driver service how many drivers are free. Requests are synchronous, so if B is slow, A waits.
3. **Through real-time transport.** Processes publish **events** to a **broker** such as Apache Kafka or Amazon Kinesis, and others read the events they need. With $N$ services, direct requests can link up to $N(N-1)/2$ pairs of services; through a broker, each service needs only one connection.

## 3 Batch vs. Stream Processing

**Batch processing** runs jobs on accumulated data on a schedule, such as daily, using mature systems like MapReduce and Spark. It is simple and cheap, and computes **batch** (or **static**) **features** that change slowly, such as a driver's rating.

**Stream processing** computes on data as it arrives, continuously, every few minutes, or on demand (which drivers are free right now?). It has low latency because data is processed before it is stored, and engines like Apache Flink scale well. Its strength is **stateful** computation: update a running 30-minute average with new events instead of recomputing it. The results are **streaming** (or **dynamic**) **features**, such as ride requests in the last five minutes.

Many applications, such as fraud detection, join hundreds of streaming features with batch ones. Streaming is harder because data is unbounded and arrives at varying rates. It is easier to make a stream processor do batch work than the reverse; Flink's maintainers argue that **batch is a special case of stream processing**, a bounded stream.

## 4 Training Data

Data is messy and unpredictable, and full of **biases** introduced during collection, sampling or labeling. Models trained on historical data can repeat its human biases. The rest of these notes follow the steps that create training data.

## 5 Sampling

Sampling happens throughout a project: choosing training data from the real world, splitting train, validation and test sets, and choosing events to log for monitoring. Training data is always a sample, and how it was drawn matters.

### 5.1 Nonprobability sampling

**Nonprobability sampling** selects data without any probability rule. The samples are not representative, so they carry **selection bias**. The types are:

- **Convenience sampling**: take what is available. Language models are trained largely on easy-to-collect text (Wikipedia, Common Crawl, Reddit); sentiment data often comes from reviews whose star ratings give free labels.
- **Snowball sampling**: choose new samples from existing ones, such as the accounts followed by accounts you already have.
- **Judgment sampling**: experts choose what to include.
- **Quota sampling**: fill fixed quotas per group without randomness, for example 100 survey responses from each of three age groups, whatever the real age distribution.

These are often how a project starts. Know which you used, so you know what your model has not seen.

### 5.2 Random sampling methods

- **Simple random sampling** gives every item the same chance, say 10%. It is easy, but rare groups may be missed entirely.
- **Stratified sampling** samples each group (stratum) separately, say 1% of class A and 1% of class B, so both appear. It fails when items cannot be assigned to one group, as in multilabel data.
- **Weighted sampling** gives each item a selection weight: A, B and C with weights 0.5, 0.3 and 0.2 are chosen 50%, 30% and 20% of the time. This encodes domain knowledge, such as favoring recent data, and can correct a skewed sample: if your data is 25% red and 75% blue but the real world is 50/50, give red items three times the weight of blue ones.

Weighted *sampling* differs from *sample weights*, which keep the data but make some examples count more in the loss. Heavily weighted points pull the decision boundary so that they are classified correctly, as the deck's figure illustrates.

### 5.3 Reservoir sampling

For a stream too large to store, of unknown length, **reservoir sampling** (Algorithm R, which Vitter 1985 describes and credits to Alan Waterman) keeps $k$ items so that at every moment each item seen so far is equally likely to be kept:

1. Put the first $k$ items in the reservoir.
2. When item $n$ arrives ($n > k$), draw a random integer $i$ uniformly from $1$ to $n$.
3. If $i \le k$, replace the item in slot $i$ with item $n$. Otherwise discard item $n$.

**Claim.** After $n \ge k$ items have arrived, each of them is in the reservoir with probability $k/n$.

**Proof by induction.** For $n = k$ every item is in the reservoir, and $k/k = 1$. Now suppose the claim holds after $n - 1$ items, and item $n$ arrives.

- Item $n$ enters the reservoir when $i \le k$, which has probability $k/n$.
- An item already in the reservoir is removed only if item $n$ enters *and* lands in its slot. Given that item $n$ enters, its slot is uniform over the $k$ slots. So the item is removed with probability $(k/n)(1/k) = 1/n$, and survives with probability

$$
1 - \frac{k}{n}\cdot\frac{1}{k} = \frac{n-1}{n} .
$$

- An old item is therefore in the reservoir after step $n$ with probability

$$
\frac{k}{n-1}\cdot\frac{n-1}{n} = \frac{k}{n} .
$$

Both new and old items have probability $k/n$, which proves the claim.

> [!NOTE]
> **Worked example: $k = 4$**
>
> After 4 items, each is in the reservoir with probability 1.
>
> Item 5 arrives. It enters with probability $4/5$. Each of the original 4 survives with probability $1 - (4/5)(1/4) = 4/5$. So after the 5th item, **each of the 5 items is in the reservoir with probability $4/5$**.
>
> Item 6 arrives. It enters with probability $4/6$. Each item already there survives with probability $5/6$, so it remains with probability $(4/5)(5/6) = 4/6$. After the 6th item, **each of the 6 items is in the reservoir with probability $4/6 = 2/3$**.
>
> Check: the expected number of items in the reservoir is $6 \times 4/6 = 4$, which is the reservoir size.

The original classroom slide said that after the 5th item each original had a "1/5" chance of staying, and after the 6th a "2/6" chance. Those numbers are the chance that an original is *removed* at step 5 (1/5) and the chance that the new item does *not* enter at step 6 (2/6). The deck in this repository shows the corrected values, 4/5 and 4/6. The notebook checks the algorithm by simulation.

### 5.4 Importance sampling

Suppose you want to sample from a distribution $P(x)$ that is expensive or impossible to sample from, but you can easily sample from another distribution $Q(x)$. **Importance sampling** draws $x$ from $Q$ and gives each sample the weight

$$
w(x) = \frac{P(x)}{Q(x)} .
$$

$Q$ is the **proposal** (or **importance**) distribution. The weights undo $Q$'s over- or under-representation, because for any function $f$,

$$
\mathbb{E}_{P}\left[f(x)\right] = \sum_{x} P(x) f(x) = \sum_{x} Q(x)\frac{P(x)}{Q(x)} f(x) = \mathbb{E}_{Q}\left[w(x) f(x)\right] .
$$

This needs $Q(x) > 0$ wherever $P(x) f(x) \ne 0$; you cannot correct for values $Q$ never produces. The closer $Q$ is to $P$, the less the weights vary and the lower the variance of the estimate.

> [!NOTE]
> **Worked example**
>
> Three outcomes $a, b, c$ have $P = (0.1, 0.3, 0.6)$. We sample instead from the uniform $Q = (1/3, 1/3, 1/3)$, so the weights are $w = (0.3, 0.9, 1.8)$. Let $f = (10, 0, 1)$.
>
> Directly: $\mathbb{E}_P[f] = 0.1 \times 10 + 0.3 \times 0 + 0.6 \times 1 = 1.6$.
>
> Through $Q$: $\mathbb{E}_Q[wf] = \tfrac{1}{3}(0.3 \times 10 + 0.9 \times 0 + 1.8 \times 1) = \tfrac{1}{3}(4.8) = 1.6$.

In ML it is used in policy-based reinforcement learning, to reuse data from an old policy, and to correct for shift between training and production data.

## 6 Labeling

Most production models are supervised, so their performance depends on the quality and quantity of their labels.

### 6.1 Hand labels

Hand labeling is **expensive** when experts are needed (radiologists for X-rays), raises **privacy** issues because someone must see the data, and is **slow**, which makes it hard to adapt when the task changes.

### 6.2 Label multiplicity and data lineage

Data from several sources and annotators of different accuracy produces **label multiplicity**: conflicting labels for one item. Clear guidelines and a rule for disagreements (majority vote, or the most expert annotator) reduce it.

Mixing sources without checking their quality makes models fail in ways that are hard to trace. Record where each sample and label came from (source, annotator, guideline version). This **data lineage** lets you find out whether one batch caused a drop, and spot biases tied to one source.

### 6.3 Natural labels

Some tasks have **natural labels**: the system reveals the answer later. A two-minute stock forecast is labeled two minutes later; a predicted click, by whether the user clicked. The delay is the **feedback loop length**: minutes for many recommenders, years for loan defaults. "No click" becomes a negative label only after a waiting window, a trade-off between speed and accuracy.

### 6.4 When labels are scarce

The deck covers four methods for working with few labels.

**Weak supervision** labels data with domain heuristics called **labeling functions**. For triaging nurses' notes, these could be a keyword ("pneumonia" means high priority), a regular expression ("difficulty breathing" or "chest pain"), a lookup in a list of dangerous diseases, or another model's output (an existing system says EMERGENT).

Labeling functions are noisy, conflict and may not cover all the data. Tools such as Snorkel combine them by estimating each function's accuracy. Programmatic labels are cheap, private and adaptable: rewrite a function and relabel everything. In the deck's case study, labeling functions written in a few hours of clinician time (Huyen reports about eight hours from one radiologist) trained models that came within a few points of ROC-AUC of models trained on physician-years of hand labels, and beat models trained on physician-months of them (Dunnmon et al. 2020, [arXiv:1903.11101](https://arxiv.org/abs/1903.11101)).

**Semi-supervision** needs an initial labeled set. In **self-training**, train on it, predict on unlabeled data, add the most confident predictions as labels, and repeat. The deck's SimCLR example (Chen et al. 2020) is related: **contrastive learning** pulls together two augmented views of the same image and pushes apart views of different images, learning representations without labels, so that few labels are needed afterwards.

**Transfer learning** starts a **downstream task** from a model trained on a **base task** with plentiful data, as when a language model is fine-tuned or prompted with a few question-answer pairs.

**Active learning** labels the samples that help most, not random ones: those the model is least sure about (**uncertainty sampling**, near the boundary), or those on which a committee of models disagrees most (**query-by-committee**).

## 7 Class Imbalance

### 7.1 The problem

**Class imbalance** means some classes have far more examples than others: in lung-cancer X-rays, 99.99% might be normal. The model sees little of the rare class, can settle on always predicting the majority, and the rare class is usually the costly one to miss. Multiclass imbalance is harder than binary. The deck lists three remedies: choose the right metrics, change the data (resampling) and change the algorithm (the loss).

### 7.2 Metrics

The deck's metric slides are images; the standard definitions follow. For binary classification, with the rare class as **positive**, a classifier's results fall into a **confusion matrix**:

| | Predicted positive | Predicted negative |
|---|---|---|
| **Actually positive** | True positive (TP) | False negative (FN) |
| **Actually negative** | False positive (FP) | True negative (TN) |

From it:

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} .
$$

**Precision** asks: of the items flagged positive, what fraction are? **Recall** (also the **true positive rate**) asks: of the true positives, what fraction did we find? $F_1$ is their harmonic mean, which is low if either is low. These metrics depend on which class you call positive; $F_1$ for the rare class can differ greatly from $F_1$ for the common one.

> [!NOTE]
> **Worked example: why accuracy misleads**
>
> A test set has 10,000 cases, of which 100 (1%) are positive.
>
> A model that always predicts negative has accuracy $9{,}900/10{,}000 = 99\%$ and recall $0$.
>
> A second model finds 80 of the positives ($TP = 80$, $FN = 20$) and raises 120 false alarms ($FP = 120$, $TN = 9{,}780$). Its accuracy is $(80 + 9{,}780)/10{,}000 = 98.6\%$, lower than the useless model. But its precision is $80/200 = 0.40$ and its recall $80/100 = 0.80$, so
> $F_1 = (2 \times 0.40 \times 0.80)/(0.40 + 0.80) = 0.64/1.20 \approx 0.53$.

Most classifiers output a score, and you choose a threshold to turn it into a decision. Lowering the threshold raises recall and usually lowers precision. The **ROC curve** plots the true positive rate against the **false positive rate**, $FPR = FP/(FP + TN)$, as the threshold moves from high to low. The **area under the curve** (AUC) summarizes it in one number: the probability that a randomly chosen positive gets a higher score than a randomly chosen negative. AUC is 0.5 for random scores and 1.0 for perfect ranking.

ROC can look too good under heavy imbalance. Above, $FPR = 120/9{,}900 \approx 0.012$ looks tiny, yet 60% of alarms are false, because FPR divides by the many negatives. The **precision-recall curve** shows this directly and is usually better when positives are rare.

### 7.3 Data-level methods: resampling

**Resampling** changes the class mix of the training data.

- **Random undersampling** removes majority examples. It is fast, but throws data away.
- **Random oversampling** duplicates minority examples. It keeps all data but can lead to overfitting on the repeated points.
- **SMOTE** (Synthetic Minority Over-sampling Technique; Chawla et al. 2002) creates new minority examples rather than copies. For a minority point, pick one of its $k$ nearest minority neighbors and create a point at a random position on the line between them.
- **Tomek links** are opposite-class pairs that are each other's nearest neighbors. Removing the majority point of each pair cleans the boundary.

Both rely on nearest-neighbor distances, so they suit low-dimensional tabular data.

> [!WARNING]
> **Pitfall**
>
> Resample only the training data, and only after the split. Never evaluate on resampled data: test on the real class distribution, or your metrics will describe a world the model will not see. Oversampling before the split also leaks copies of test points into training.

### 7.4 Algorithm-level methods: changing the loss

Algorithm-level methods keep the data and change the loss, which normally treats all examples equally. If a mistake on $x_1$ costs more than one on $x_2$, the model works harder to get $x_1$ right.

**Cost-sensitive learning** (Elkan 2001) uses a cost matrix $C$, where $C_{ij}$ is the cost of predicting class $j$ when the true class is $i$. Correct predictions usually cost 0. If calling a positive negative is twice as bad as the reverse, set $C_{10} = 2\,C_{01}$. The loss for an example of class $i$ becomes its expected cost, $\sum_{j} C_{ij} \, P(j \mid x)$. The drawback is that someone must choose the costs.

**Class-balanced loss** weights classes inversely to their size. Plain inverse frequency overcorrects, because extra examples overlap and add less new information, so Cui et al. (2019) define the **effective number** of $n$ samples as

$$
E_n = \frac{1 - \beta^{n}}{1 - \beta}, \qquad 0 \le \beta < 1 ,
$$

and weight class $c$, with $n_c$ examples, by $1/E_{n_c}$ (normalized so the weights sum to the number of classes). With $\beta = 0$, $E_n = 1$ for every class and there is no reweighting. As $\beta \to 1$, $E_n \to n$, which is plain inverse-frequency weighting.

> [!NOTE]
> **Worked example: effective number**
>
> Take $\beta = 0.999$, a majority class with 10,000 examples and a minority class with 100.
>
> $E_{10000} = (1 - 0.999^{10000})/0.001 \approx (1 - 0.000045)/0.001 \approx 1{,}000$.
>
> $E_{100} = (1 - 0.999^{100})/0.001 \approx (1 - 0.905)/0.001 \approx 95.2$.
>
> The minority class gets about $1{,}000/95.2 \approx 10.5$ times the weight of the majority class, compared with $100$ times under inverse frequency.

**Focal loss** (Lin et al. 2017) down-weights examples the model already gets right. Let $p$ be the predicted probability of the positive class, and define $p_t = p$ if $y = 1$ and $p_t = 1 - p$ if $y = 0$, so $p_t$ is the probability given to the true class. Cross-entropy is $CE(p_t) = -\log p_t$. Focal loss is

$$
FL(p_t) = -\alpha_t \left(1 - p_t\right)^{\gamma} \log p_t ,
$$

where $\gamma \ge 0$ is the **focusing parameter** and $\alpha_t$ a class weight ($\alpha$ for positives, $1 - \alpha$ for negatives). With $\gamma = 0$ and $\alpha_t = 1$ it is exactly cross-entropy. Larger $\gamma$ silences easy examples ($p_t$ near 1). Lin et al. built it for object detection, where most candidate boxes are easy background, and used $\gamma = 2$, $\alpha = 0.25$.

> [!NOTE]
> **Worked example: focal loss vs. cross-entropy ($\gamma = 2$, $\alpha_t = 1$)**
>
> An easy example with $p_t = 0.9$: $CE = -\ln 0.9 \approx 0.105$. The factor $(1 - 0.9)^2 = 0.01$, so $FL \approx 0.00105$, 100 times smaller.
>
> A hard example with $p_t = 0.1$: $CE = -\ln 0.1 \approx 2.303$. The factor $(1 - 0.1)^2 = 0.81$, so $FL \approx 1.865$, only about 19% smaller.
>
> Under cross-entropy the hard example counts about 22 times as much as the easy one. Under focal loss it counts about 1,770 times as much.

The deck's closing plots (Li et al. 2018) show that skip connections make a ResNet's loss surface much smoother: the loss and architecture shape what the optimizer must cross.

## 8 Data Augmentation

**Data augmentation** creates more training data from existing data. It began where data is scarce, such as medical imaging, but also makes large-data models more robust to noise and adversarial attacks.

- **Label-preserving transformations**: crop, flip, rotate or erase part of an image; swap synonyms in text. Check the label really survives: a rotated "6" is a "9".
- **Perturbation**: add small noise. Networks can be fooled by tiny deliberate changes (**adversarial examples**); training on perturbed inputs strengthens weak spots near the boundary.
- **Synthetic data**: cannot yet replace real data, but can add rare cases and boost performance.

## 9 Summary

1. **OLTP** (row-major, often ACID) and **OLAP** (column aggregations) are converging. **ETL** transforms before storing; **ELT** stores first; lakehouses combine them.
2. **Data flows** through databases, services or brokers. **Batch** computes static features; **stream** computes dynamic ones.
3. **Sampling** shapes what a model sees. Reservoir sampling keeps each of $n$ streamed items with probability $k/n$. Importance sampling reweights samples from $Q$ by $P(x)/Q(x)$.
4. **Labels** are costly. Track data lineage; use natural labels, weak supervision, semi-supervision, transfer learning and active learning when hand labels are scarce.
5. **Class imbalance** calls for precision, recall, $F_1$ and PR curves rather than accuracy, plus resampling or reweighted losses: cost-sensitive, class-balanced and focal.
6. **Augmentation** adds label-preserving, perturbed or synthetic data.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 3, "Data Engineering Fundamentals" (storage, processing and dataflow), and Chapter 4, "Training Data".
- Vitter, J. S. (1985). Random sampling with a reservoir. *ACM Transactions on Mathematical Software*, 11(1), 37–57.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. *Proceedings of ICCV 2017*, 2980–2988. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)
- Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). Class-balanced loss based on effective number of samples. *Proceedings of CVPR 2019*, 9268–9277. [arXiv:1901.05555](https://arxiv.org/abs/1901.05555)
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
- Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). Snorkel: Rapid training data creation with weak supervision. *Proceedings of the VLDB Endowment*, 11(3), 269–282. [arXiv:1711.10160](https://arxiv.org/abs/1711.10160)
