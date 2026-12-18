# Case study 1: Real-time card fraud detection

*Part of the [case studies](README.md) for AI Systems Design Lectures.*

**Core challenge:** find a very rare event, in under 100 milliseconds, when the true labels arrive weeks later and the people you are trying to catch change their behavior to beat you.

> [!NOTE]
> The company, its numbers and its costs are invented for teaching. They are chosen to be plausible and to make the arithmetic easy to follow. They are not statistics about any real card issuer.

---

## 1 Scenario

**Kestrel Pay** is a fictional digital bank. It issues debit and credit cards to a few million customers. Today, fraud is caught by a rules engine: about 300 hand-written rules such as "decline if more than 5 transactions in 10 minutes at different merchants." The fraud team adds rules after each new attack. The rules catch the old attacks well and the new ones badly, and nobody is sure which rules still do anything.

Leadership wants an ML system that scores every card authorization in real time and decides whether to **approve**, **challenge** (send a one-time code to the customer's phone), or **decline**.

## 2 Requirements and constraints

All numbers are illustrative.

| Requirement | Value | Why it matters |
|:--|:--|:--|
| Volume | 20 million authorizations a day | Average about 231 per second; plan for about 1,000 per second at peak |
| Fraud rate | 0.1% of transactions | About 20,000 fraud transactions a day |
| Latency | p99 under 100 ms for the fraud decision | The card network times out the authorization if the issuer is slow |
| Availability | 99.99% | If the service is down, every purchase is affected |
| Challenge budget | At most 1% of transactions | More than that annoys customers and floods the SMS provider |
| Label delay | Most chargebacks arrive within 60 days | Ground truth is late |
| Explainability | Analysts and customers need a reason | Regulators and support staff ask "why was I declined?" |

The volume arithmetic: $20{,}000{,}000 / 86{,}400 \approx 231$ transactions per second on average. Traffic is uneven across the day, so a peak of four to five times the average, about 1,000 per second, is a sensible capacity target.

## 3 Problem framing

First, does this need ML at all (Lecture 1)? The pattern is complex, it changes, there is a lot of data, and each single error is cheap compared with the total. The rules engine already shows that a simpler solution has hit its limit. ML fits.

**The business objective** is to minimize total fraud cost: money lost to fraud, plus the cost of annoying good customers. That is not the same as maximizing accuracy. A model that approves everything is 99.9% accurate and useless.

**The ML framing** is binary classification: given an authorization request, predict $P(\text{fraud} \mid x)$. The model outputs a probability, and a separate **decision layer** turns it into an action. Keeping the two apart matters. The model is retrained often; the decision costs are set by the business and change for different reasons.

**Cost-sensitive thresholds.** Let $C_{FN}$ be the cost of approving a fraud and $C_{FP}$ the cost of challenging a good customer. Challenge when the expected cost of approving is larger than the expected cost of challenging:

$$
p \cdot C_{FN} > (1 - p) \cdot C_{FP}
$$

which rearranges to

$$
p > \frac{C_{FP}}{C_{FP} + C_{FN}} .
$$

Suppose a challenge costs a good customer about \$2 in friction and lost purchases, and a missed fraud costs the transaction amount plus a \$15 chargeback fee. Then the threshold depends on the amount:

| Amount | $C_{FN}$ | Challenge if $p$ is above |
|:--|:--|:--|
| \$10 | \$25 | $2/27 \approx 0.074$ |
| \$50 | \$65 | $2/67 \approx 0.030$ |
| \$500 | \$515 | $2/517 \approx 0.0039$ |

A large purchase gets challenged at a much lower fraud probability. This only works if $p$ is a **calibrated** probability (Lecture 5). A ranking score is not enough.

```mermaid
flowchart LR
    A["Card authorization"] --> B["Feature service"]
    S["Stream processor<br/>velocity counters"] --> B
    F["Online feature store"] --> B
    B --> M["Fraud model"]
    M --> D["Decision layer<br/>cost thresholds + hard rules"]
    D --> R1["Approve"]
    D --> R2["Challenge"]
    D --> R3["Decline"]
    D --> L["Prediction log"]
    L --> J["Join with labels<br/>days to weeks later"]
    J --> T["Retraining pipeline"]
    T --> M
```

## 4 Data and labels

**Sources.** Authorization requests (amount, merchant, merchant category, card-present or not, device, IP address, location), account data (age of account, card limits, past disputes), and events streamed through a real-time transport such as Kafka (Lecture 3).

**Labels are natural but late.** A transaction is labelled fraud when the customer disputes it, the bank confirms a chargeback, or an analyst confirms it. Illustrative arrival curve:

| Days after the transaction | Share of eventual fraud labels received |
|:--|:--|
| 7 | 50% |
| 30 | 80% |
| 60 | 95% |
| 120 | about 100% |

This has three consequences.

1. **Recent data looks cleaner than it is.** A transaction from last week with no dispute is not yet "legitimate". If you train on it as a negative, you teach the model that recent fraud patterns are fine. A common fix is a **label maturity window**: only train on transactions at least 60 days old, and accept that the model is two months behind.
2. **Fresh, noisy labels help.** Customer reports in the app ("I don't recognize this") arrive within hours. Failed challenges are another fast signal. These are weaker labels, but they let you see a new attack in days rather than months.
3. **You cannot see what you blocked.** A declined transaction never gets a chargeback, so you never learn whether it was really fraud. Over time, training only on approved transactions biases the data. One mitigation is to challenge rather than decline in the grey zone, since a passed or failed challenge is a label. Another is to approve a tiny random share of low-amount, moderate-score transactions so you can measure what the model would have missed. This costs real money, so the share and the amount cap are business decisions.

**Class imbalance** (Lecture 3). With 0.1% positives, the model sees few fraud examples. Keep every fraud example and **downsample the negatives**, for example to 2%. Over 90 days that is $90 \times 20{,}000 = 1.8$ million frauds and $90 \times 19{,}980{,}000 \times 0.02 \approx 36$ million negatives, about 1 fraud for every 20 legitimate transactions. Evaluate on data with the true class mix, never on the resampled data.

Downsampling changes the predicted probabilities. If negatives were kept at rate $w$, a model output $q$ maps back to a true-scale probability

$$
p = \frac{q}{q + (1 - q)/w} .
$$

With $w = 0.02$ and $q = 0.5$: $p = 0.5 / (0.5 + 25) \approx 0.0196$. Forget this step and the cost thresholds above are off by a factor of about 25.

## 5 Features

Fraud features are mostly about **behavior relative to the card's own history** (Lecture 4).

| Group | Examples | Computed as |
|:--|:--|:--|
| Velocity | Transactions on this card in the last 10 minutes, 1 hour, 24 hours; distinct merchants in the last hour | Streaming features |
| Deviation | Amount divided by the card's 90-day median amount; first purchase in this merchant category | Mix of batch and streaming |
| Device and network | New device for this account; IP country differs from card country; device seen on other accounts | Streaming plus lookups |
| Geography | Distance from the previous card-present transaction divided by time elapsed ("impossible travel") | Streaming |
| Merchant | Merchant's fraud rate over the past 90 days | Batch, daily |
| Account | Account age; days since last password or phone-number change | Batch plus event updates |

**Leakage traps** (Lecture 4). Ask of every feature: would I have this exact value at the moment of the authorization?

- "Account was closed" or "card was reissued" usually happens *because* of fraud. These leak the label.
- A merchant fraud rate computed over all time includes future chargebacks. Compute it as of the transaction date, from labels that had arrived by then.
- Velocity counts computed in a batch job after the fact can include transactions that happened a few seconds *after* the one being scored. Use point-in-time-correct joins.

**Train–serve consistency** (Lectures 6 and 9). The velocity counter at serving time comes from a stream processor. The same feature in training often comes from a SQL query over the warehouse. If they disagree even slightly, the model fails silently. A feature store that computes both from one definition is the usual remedy.

## 6 Model and baselines

**Baselines first** (Lecture 5).

1. The **current rules engine**. This is the baseline the business cares about.
2. **Logistic regression** on the same features. It is fast, easy to explain, and tells you how much a complex model really adds.

**Main model: gradient-boosted trees.** They handle mixed feature types and missing values well, train fast on tabular data, and score in well under a few milliseconds on a CPU. Deep sequence models over a card's transaction history can add signal, but start simple and add complexity only when a baseline shows a gap.

**Rules do not disappear.** Keep a small set of **hard rules** in the decision layer: sanctions lists, known compromised cards, regulatory blocks. They are cheap, auditable and cover cases where the model has no data. Retire the other rules one at a time, measuring each.

**Calibrate** the final model on a held-out, recent, non-downsampled set, using Platt scaling or isotonic regression (Lecture 5).

## 7 Offline evaluation

**Split by time**, never randomly (Lecture 4). Train on months 1 to 6, validate on month 7, test on month 8, all with mature labels. A random split lets the model see the same fraud ring in train and test.

**Pick metrics that match the decision.**

- **Precision-recall curve and PR-AUC**, not ROC-AUC alone. With 0.1% positives, a tiny false positive rate can still mean most alerts are false (Lecture 3).
- **Recall at the operating budget.** If at most 1% of transactions can be challenged, what share of fraud falls in that 1%?
- **Dollar-weighted recall.** Catching one \$2,000 fraud matters more than catching ten \$5 ones.
- **Expected cost** under the cost table above, compared with the rules engine.
- **Calibration**, with a reliability diagram.

*Worked example.* The model challenges 1% of the 20 million daily transactions, so 200,000 a day, and catches 75% of fraud: $0.75 \times 20{,}000 = 15{,}000$. Precision is $15{,}000 / 200{,}000 = 7.5\%$. That sounds poor, but it means $185{,}000$ good customers are challenged a day, about $185{,}000 / 19{,}980{,}000 \approx 0.93\%$ of them, while three in four frauds are stopped. Whether that is good depends on the costs, which is why you compare expected cost and not precision alone.

**Slices** (Lecture 5). Report every metric for: card-present vs card-not-present, new accounts (under 30 days), each region, high-value transactions, and customers who travel. A model can improve on average and get worse on new accounts, which is where much fraud begins.

## 8 Deployment and serving

This is **online prediction** with streaming features (Lecture 6). An illustrative latency budget:

| Step | p99 budget |
|:--|:--|
| Network and serialization | 10 ms |
| Online feature store lookups, in parallel | 25 ms |
| Streaming velocity counters | 10 ms |
| Model inference | 5 ms |
| Decision layer and hard rules | 5 ms |
| Headroom | 45 ms |
| **Total** | **100 ms** |

**Fail smoothly** (Lecture 10). If the model or the feature store does not answer within, say, 60 ms, fall back to the rules engine. A slow model must never block a purchase. Log every fallback; a rising fallback rate is an alert in its own right.

**Roll out safely** (Lecture 8):

1. **Shadow mode** for two to four weeks. The model scores live traffic, but the rules engine still decides. Compare decisions, and catch crashes and feature bugs.
2. **Canary**: let the model decide for 1%, then 5%, then 25% of traffic, with automatic rollback if the decline rate or latency moves beyond set bounds.
3. **A/B test** on the business metric, net fraud loss plus friction cost. Because labels are late, the readout on fraud loss takes weeks. Read early proxies first: challenge rate, challenge pass rate, customer complaints.

## 9 Monitoring and continual learning

Labels are late, so for the first weeks you monitor **inputs and predictions** as proxies (Lecture 7):

- **Operational:** latency percentiles, timeouts, fallback rate, feature-store freshness.
- **Prediction distribution:** share of transactions above each threshold, mean score, challenge and decline rates by segment.
- **Feature drift:** a two-sample test, such as Kolmogorov–Smirnov, on key features over daily windows. Expect many small, harmless shifts. Alert on the features that matter most to the model, and on shifts large enough to change decisions.
- **Fast labels:** customer reports and challenge failures, by day.
- **Mature labels:** precision, recall and cost, recomputed as labels arrive, on a lag.

**Adversarial drift.** Fraud is **concept drift** driven by people who watch your decisions. When the model blocks one pattern, the attackers move to another. Signs to watch: bursts of small "card testing" transactions just under a threshold, a jump in one merchant category, many accounts sharing one device. Fraudsters can also probe your thresholds by trying amounts and seeing what passes, so do not expose exact scores or reasons to the requester.

**Retraining cadence** (Lecture 8). Run the data-freshness experiment: train models whose windows end at different times and compare them on the same recent test period. An illustrative plan is **weekly** retraining on mature labels plus fast labels, and an **emergency path**: when analysts confirm a new attack, they can add a hard rule within hours while the next model learns it. Each retrained model must beat the current one on a fixed recent test set and on every key slice before it is promoted.

**Data poisoning** (Lecture 7). Labels come partly from customer disputes. A fraud ring that files false disputes, or a "friendly fraud" customer who disputes a real purchase, injects wrong labels. Monitor dispute rates per account and weight labels by their source.

## 10 Responsible AI and risks

- **Unequal false declines.** People who travel often, use foreign-issued phones, or have new accounts (often recent immigrants and young people) look "unusual" by design. Measure challenge and decline rates for these groups. A false decline at a pharmacy or a petrol station is not just friction.
- **Proxies.** Even without protected attributes, features such as location or device type can act as proxies. Check outcomes by slice, not only inputs (Lecture 10 and the fairness notebook).
- **Explanations.** Give analysts the top contributing features for each alert. Give customers a plain reason and a fast way to fix it ("Reply YES if this was you"). Do not give fraudsters a recipe.
- **Humans in the loop.** Analysts review high-value or ambiguous cases. Track how often they overturn the model, by segment; it is both a quality signal and a source of labels.
- **Regulation.** Card fraud systems touch consumer-protection and payments rules, which vary by country. The EU AI Act lists credit scoring as high-risk but excludes AI systems used to detect financial fraud from that entry ([Regulation (EU) 2024/1689, Annex III](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)). Check the current text and your own jurisdiction. A model card (Lecture 10) that records the data, slices and known gaps helps in any jurisdiction.

## 11 Trade-offs

| Decision | Option A | Option B | What should decide it |
|:--|:--|:--|:--|
| Label maturity | Train only on labels at least 60 days old | Include recent data with fast, noisy labels | Measure both on a recent test set; the speed of new attacks |
| Action in the grey zone | Decline | Challenge | Challenge gives a label and less friction; decline stops more fraud outright |
| Model family | Gradient-boosted trees | Sequence model over history | Latency budget, explainability, measured gain over the tree model |
| Threshold | One fixed threshold | Amount-dependent cost threshold | Requires calibration; the cost-based one minimizes expected loss |
| Exploration | Never approve high-score transactions | Approve a tiny capped share to measure misses | Cost of the measured losses against the value of unbiased data |
| Feature freshness | Daily batch features | Streaming features | Velocity features need streaming; batch is cheaper and simpler |

## 12 Design it yourself

Try each question before opening the answer.

**Q1.** Your new model has ROC-AUC 0.98 on a random 20% test split. A colleague says it is ready. What do you check first?

<details>
<summary>Model answer</summary>

Check the split. A random split of time-correlated data leaks: the same fraud ring, card or merchant appears in train and test. Re-evaluate on a later time period with mature labels. Then look at PR-AUC and recall at the 1% challenge budget, not ROC-AUC, because with 0.1% positives ROC hides false alarms. Check also for leaky features such as "card reissued", and compare against the rules engine on the same test period.

</details>

**Q2.** Training negatives were downsampled to 5%. The model outputs 0.2 for a \$50 purchase. Should you challenge it, using the costs in section 3?

<details>
<summary>Model answer</summary>

First correct the probability: $p = 0.2 / (0.2 + 0.8/0.05) = 0.2 / 16.2 \approx 0.0123$. The threshold for \$50 is $2/67 \approx 0.030$. Since $0.0123 < 0.030$, approve. Without the correction you would compare 0.2 with 0.030 and challenge, which is wrong.

</details>

**Q3.** Two weeks after launch, fraud loss is flat but the challenge rate for card-not-present purchases has doubled. No labels have arrived yet. What might be happening, and what do you do?

<details>
<summary>Model answer</summary>

Possibilities: a real attack (card testing online), a feature pipeline bug (for example, a velocity counter that stopped resetting, or a device ID that is now always "new"), or an upstream change such as a new checkout flow. Check feature distributions for card-not-present traffic against the training data, compare the online feature values with a recomputation from logs to spot train–serve skew, and look at the challenge pass rate. A high pass rate means most challenged people are genuine, which points to a bug or harmless shift rather than fraud.

</details>

**Q4.** The fraud team wants to retrain daily. The label curve says only half the fraud labels exist after a week. Argue for or against.

<details>
<summary>Model answer</summary>

Daily retraining on mature labels adds little, because the newest mature data is about 60 days old whether you retrain daily or weekly. Daily retraining helps only if you use fast labels (customer reports, failed challenges) for recent data, and that brings noise and possible poisoning. The honest answer is to run the freshness experiment: compare weekly and daily models, each using the label policy you would really use, on the same recent test period. Pair a modest cadence with a fast rule-based response for new attacks.

</details>

**Q5.** How would you find out what fraud the model is letting through, if declined transactions never get labels?

<details>
<summary>Model answer</summary>

Use the challenge action in the grey zone, since its outcome is a label. Keep a small random holdout, capped by amount, where the decision ignores the model, and measure fraud there. Sample approved transactions for analyst review. Compare model scores on transactions that later received chargebacks. Each of these costs something; the point is to buy a small amount of unbiased data on purpose.

</details>

**Q6.** A product manager asks to show customers the exact reason and score for every decline. What do you recommend?

<details>
<summary>Model answer</summary>

Give customers a plain, general reason and a fast way to confirm the purchase. Do not show exact scores or feature contributions: fraudsters would use them to learn the thresholds. Analysts and support staff can see the detailed explanation. Record the reasons given, and check whether some groups get declined, and confused, more than others.

</details>

## 13 Lectures referenced

| Topic | Notes | Notebook |
|:--|:--|:--|
| When to use ML; rules vs ML | [Lecture 1](../notes/01-overview-of-ai-systems.md) | [01-when-to-use-ml](../notebooks/01-when-to-use-ml.ipynb) |
| Business vs ML objectives, framing | [Lecture 2](../notes/02-objectives-framing-and-data.md) | [02-objectives-and-framing](../notebooks/02-objectives-and-framing.ipynb) |
| Streaming data, natural labels, class imbalance | [Lecture 3](../notes/03-data-engineering-and-training-data.md) | [03-sampling-and-class-imbalance](../notebooks/03-sampling-and-class-imbalance.ipynb) |
| Features, leakage, time-based splits | [Lecture 4](../notes/04-feature-engineering.md) | [04-data-leakage](../notebooks/04-data-leakage.ipynb) |
| Baselines, calibration, slices | [Lecture 5](../notes/05-model-development-and-evaluation.md) | [05-baselines-calibration-and-slices](../notebooks/05-baselines-calibration-and-slices.ipynb) |
| Online prediction, streaming features | [Lecture 6](../notes/06-deployment-and-prediction-service.md) | — |
| Drift, monitoring, data poisoning | [Lecture 7](../notes/07-distribution-shifts-and-monitoring.md) | [07-detecting-distribution-shift](../notebooks/07-detecting-distribution-shift.ipynb) |
| Retraining cadence, shadow, canary, A/B | [Lecture 8](../notes/08-continual-learning-and-testing-in-production.md) | [08-testing-in-production](../notebooks/08-testing-in-production.ipynb) |
| Feature store | [Lecture 9](../notes/09-infrastructure-and-mlops.md) | [09-pipelines-and-infrastructure](../notebooks/09-pipelines-and-infrastructure.ipynb) |
| Smooth failing, fairness, regulation | [Lecture 10](../notes/10-ethics-and-responsible-ai.md) | [10-fairness-metrics](../notebooks/10-fairness-metrics.ipynb) |
