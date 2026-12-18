# Data Distribution Shifts and Monitoring

*Why models degrade after deployment, and how to notice*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover what happens to a model after it ships. We sort production failures into software failures and ML-specific failures, look at edge cases and degenerate feedback loops, define the three classic kinds of distribution shift, and work through how to detect them with statistics. The second half covers monitoring and observability, and the lecture ends with data poisoning. Read Chapter 8 of Huyen, *Designing Machine Learning Systems*, alongside these notes.

The notebook [`07-detecting-distribution-shift.ipynb`](../notebooks/07-detecting-distribution-shift.ipynb) simulates covariate shift, label shift and concept drift, runs KS tests on features and predictions, and shows how window size changes the false-alarm rate.

## 1 A Cautionary Story

The deck opens with a grocery chain that hired a consulting firm to build a restocking model. It worked at first, and the company began calling itself AI-powered. Then predictions slowly got worse: stock spoiled on shelves and popular items ran out. Nothing crashed. The world had moved on from the training data. **Deploying a model is the start of its life, not the end.**

## 2 Two Kinds of Failure

A **failure** happens when the system breaks one or more of our expectations. Traditional software has *operational* expectations (latency, throughput, availability). ML systems add *ML performance* expectations. For a translator, "reply within one second" is operational; "translate 99% of sentences correctly" is ML. Operational failures are loud: a timeout, an HTTP 404. ML failures are often **silent**: a fluent but wrong translation that the user cannot spot.

### 2.1 Software system failures

- **Dependency failure.** A library or service you rely on breaks, which is worse when a third party maintains it.
- **Deployment failure.** You ship an old model binary, or the service lacks permission to read a file.
- **Hardware failure.** A CPU overheats; a GPU misbehaves.
- **Downtime or crashing.** A server or hosted service you depend on goes down.

Papasian and Underwood (2020) reviewed 96 failures of one large ML pipeline at Google over nearly 15 years ([OpML '20](https://www.usenix.org/conference/opml20/presentation/papasian)). **60 of the 96 were not ML-specific.** Most came from distributed systems (the workflow scheduler or orchestrator) or the data pipeline (bad joins, wrong data structures). The deck predicts that as tooling matures, plain software failures will shrink as a share and ML-specific failures will grow.

### 2.2 ML-specific failures

Earlier weeks covered failures that begin in development: bad data collection (Week 3), poor hyperparameters (Week 5), and training and inference pipelines that diverge (Week 6). This lecture covers three that appear after deployment: **distribution shifts**, **edge cases** and **degenerate feedback loops**.

## 3 Production Data Differs from Training Data

A model learns the distribution of its training data and **generalizes** if unseen data looks the same. That assumption fails in two ways. First, it is hard to build a training set that matches the real world, and the resulting gap between offline and production performance is called **train–serving skew**. Second, the world changes:

- **Sudden shifts**: a pandemic, a competitor's price change, a celebrity mention.
- **Gradual shifts**: slowly changing norms and tastes.
- **Seasonal shifts**: rideshare demand in winter differs from spring.

The deck adds a warning: many apparent shifts are bugs. Broken pipelines, wrongly filled missing values, features computed differently in training and serving, wrong standardization, the wrong model version, or a UI bug. Check for these first.

## 4 Edge Cases

A self-driving car that is safe 99.99% of the time and may cause a fatal crash in the other 0.01% is not usable. **Edge cases** are inputs on which the model makes catastrophic errors. They matter most in safety-critical work, but also elsewhere: a support chatbot that occasionally produces racist text is a serious brand risk.

Edge cases differ from **outliers**. An outlier is far from the other data points; an edge case is where the model does much worse than usual. A jaywalker on a highway is an outlier, but if the car detects them and stops, it is not an edge case. A rise in edge-case failures can signal a distribution shift.

In training you may remove outliers so one odd point does not bend the decision boundary. At inference you cannot drop a request. You can transform it (search engines correct "mechin learnin" to "machine learning") or design the system to handle odd inputs.

## 5 Degenerate Feedback Loops

The **feedback loop** is the time from showing a prediction to getting feedback on it, which is used to evaluate the model and train the next one. A **degenerate feedback loop** forms when predictions shape the data the system later learns from. It is common in recommenders and ad click-through prediction.

**Music example.** Song A is ranked slightly above song B, so it is shown more, gets more clicks, and the next model ranks it higher still. The gap grows for reasons unrelated to quality. Other names: *exposure bias*, *popularity bias*, *filter bubbles*, *echo chambers*.

**Resume example.** A screening model favors feature X ("went to Stanford"). Recruiters interview mostly X, the company hires mostly X, and the next model weights X even more. The loop hurts accuracy and magnifies existing bias.

### 5.1 Detecting the loop

The loop cannot be seen offline, because it only forms when users react. In production, measure the **popularity diversity** of recommendations; item popularity usually has a long tail, and increasingly uniform outputs suggest popularity bias. Chia et al. (2021) bucket items by popularity and measure accuracy per bucket. A toy example:

| Bucket | Interactions per item | Hit rate |
|---|---|---|
| 1 | under 100 | 2% |
| 2 | 100 to 1,000 | 6% |
| 3 | over 1,000 | 18% |

A hit rate nine times higher for the most popular bucket suggests the system mainly recommends what is already popular.

### 5.2 Correcting the loop

**Randomization.** Show some items the model would not have chosen, to measure their real quality. TikTok gives each new video a small random pool of viewers and uses their response to decide whether it gets more traffic. This improves diversity but can show irrelevant items. Smarter exploration uses **contextual bandits** (Week 8), and Schnabel et al. combine light randomization with causal inference to estimate each song's unbiased value.

**Positional features.** Users click the first item partly because it is first. Train with position as a feature, such as a Boolean "shown first," then set it to `False` for every candidate at inference, so the model scores the song independent of position. A stronger design uses two models: one predicts whether a user *sees and considers* an item given its position, the other whether they click *once they have seen it*, with no position feature. These are unrelated to transformer positional embeddings.

## 6 Types of Distribution Shift

Training data comes from the **source distribution**; data in use comes from the **target distribution**. When they differ and accuracy drops, we have a **distribution shift**. Research on this goes back at least to 1986.

### 6.1 Notation

Call the input $X$ and the output $Y$. Training data samples the joint distribution $P(X, Y)$, and supervised learning usually models $P(Y \mid X)$. The joint distribution splits two ways:

$$
P(X, Y) = P(Y \mid X)\,P(X) = P(X \mid Y)\,P(Y)
$$

| Shift | What changes | What stays the same | Which split |
|---|---|---|---|
| Covariate shift | $P(X)$ | $P(Y \mid X)$ | first |
| Label shift | $P(Y)$ | $P(X \mid Y)$ | second |
| Concept drift | $P(Y \mid X)$ | $P(X)$ | first |

> [!NOTE]
> **Key idea**
>
> Covariate shift: the inputs move, the input–output rule does not. Label shift: the mix of outcomes moves, but each outcome still looks the same. Concept drift: the same input now means a different output.

### 6.2 Covariate shift

A *covariate* is a variable that affects the outcome but is not the main object of study. In breast cancer detection with age as an input, suppose training data has more women over 40 than the population served. $P(X)$ differs, but the chance that a woman over 40 has cancer, $P(Y \mid X)$, does not.

Causes in development include **collection bias** (data from one clinic), **oversampling and augmentation**, and **active learning**, which picks samples on purpose. In production, a marketing campaign aimed at wealthier users changes the income mix of a conversion model's inputs, but not the conversion rate within each income band.

If you know how inputs will change, use **importance weighting**: weight each training example by

$$
w(x) = \frac{P_{\text{target}}(x)}{P_{\text{source}}(x)}
$$

*Worked example.* Training data is 70% over 40; production is 40%. Weights are $0.4/0.7 \approx 0.571$ for over-40 examples and $0.6/0.3 = 2.0$ for the rest. The weighted over-40 share is $0.7 \times 0.571 = 0.40$, matching production. The catch: you rarely know the future distribution. Learning **invariant representations** is a research answer not yet common in industry.

### 6.3 Label shift

**Label shift** (prior or target shift): $P(Y)$ changes but $P(X \mid Y)$ does not. In the cancer example, the training set's extra women over 40 also mean more positive labels. Yet a patient with cancer from training and one from production have the same chance of being over 40, so $P(X \mid Y)$ is unchanged. This is label shift as well as covariate shift; the two often co-occur.

Not every label shift is a covariate shift. If a new preventive drug lowers cancer risk at every age, $P(Y \mid X)$ falls, so it is not covariate shift. But among people who get cancer the age mix is the same, so it is still label shift.

*Worked example.* A calibrated classifier was trained where 10% of cases were positive; in production, 5% are. Under label shift, Bayes' rule scales the posterior odds by the ratio of prior odds: $(0.05/0.95)/(0.10/0.90) = 0.0526/0.111 \approx 0.474$. A score of 0.5 (odds 1) becomes odds $0.474$, a probability of $0.474/1.474 \approx 0.32$. Keeping a 0.5 threshold without adjusting flags too many positives.

### 6.4 Concept drift

**Concept drift** (posterior shift) is "same input, different output": $P(Y \mid X)$ changes while $P(X)$ does not. Before COVID-19, a three-bedroom apartment in San Francisco might have sold for about USD 2,000,000; early in the pandemic, as people left the city, the same apartment might fetch USD 1,500,000. Concept drift is often **cyclic or seasonal** (weekday vs. weekend rideshare prices, holiday airfares), and some companies run a separate model per regime.

### 6.5 Other changes

- **Feature change.** Features are added or removed, or their range changes: age recorded in months instead of years, or a bug that turns a feature into NaN.
- **Label schema change.** The set of possible $Y$ values changes, so both $P(Y)$ and $P(X \mid Y)$ change. A credit score scale moves from 300–850 to 250–900; a sentiment model splits NEGATIVE into SAD and ANGRY, which may require relabeling and retraining. This is common in tasks with many classes.

Several shifts can happen at once. In practice, teams focus on *managing* the shift more than naming it.

## 7 Detecting Distribution Shifts

The direct check is to monitor accuracy, F1, recall or AUC-ROC and investigate sudden changes. That needs labels, which in production often arrive late or never. Without labels, monitor inputs $P(X)$, outputs $P(Y)$ and, where possible, the conditionals. Methods such as **Black Box Shift Estimation** (Lipton et al., 2018) estimate label shift without target labels; most industry tools watch feature distributions.

### 7.1 Summary statistics

The simplest method compares min, max, mean, median, variance, quantiles, skewness and kurtosis between training and production. As of October 2021, TensorFlow Extended's data validation mostly used summary statistics. Matching statistics do not prove two distributions are the same; differing ones only hint at a shift.

### 7.2 Two-sample tests and the KS test

A **two-sample test** asks whether two samples are likely to come from the same distribution, for example yesterday's data and today's.

The **Kolmogorov–Smirnov (KS) test** is a basic one. Let $F_1$ and $F_2$ be the empirical cumulative distribution functions (the fraction of each sample at or below $x$). The KS statistic is the largest vertical gap between them:

$$
D = \sup_x \left| F_1(x) - F_2(x) \right|
$$

*Worked example.* Sample A is $\{1, 2, 3, 4, 5\}$ and sample B is $\{3, 4, 5, 6, 7\}$.

| $x$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $F_A(x)$ | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.0 | 1.0 |
| $F_B(x)$ | 0.0 | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
| gap | 0.2 | 0.4 | 0.4 | 0.4 | 0.4 | 0.2 | 0.0 |

So $D = 0.4$. A common large-sample rule rejects "same distribution" at the 5% level when

$$
D > 1.36 \sqrt{\frac{n + m}{n\,m}}
$$

for sample sizes $n$ and $m$. With $n = m = 5$ the threshold is $1.36 \times \sqrt{10/25} \approx 0.86$, so $D = 0.4$ is not significant. (Exact tables are used for samples this small; the conclusion is the same.)

The KS test is **nonparametric**: it assumes no particular distribution. But it works only on **one-dimensional** data. It suits predictions and labels, not the joint distribution of many features. Libraries such as Alibi Detect implement other tests, including multivariate ones.

### 7.3 Significant is not the same as important

With $n = m = 10{,}000$, the threshold is $1.36 \times \sqrt{2/10{,}000} \approx 0.019$, so a CDF gap of 0.02 counts as significant. Such a gap may not change the model's accuracy at all. Significance says a change is probably real, not that it matters. Before alerting, check whether the shift moves predictions or business metrics, and whether the feature matters to the model.

### 7.4 Many tests, many false alarms

Test each of 100 features at the 5% level when nothing has changed. You expect $100 \times 0.05 = 5$ false alarms per check, and the chance of at least one is $1 - 0.95^{100} \approx 0.994$. Checked hourly, that is about 120 false alarms a day. This is why the deck warns that KS tests "produce too many false positive alerts." Remedies: a stricter per-test level (Bonferroni uses $0.05/100 = 0.0005$), testing only important features, requiring a shift to persist over several windows, and testing the one-dimensional prediction distribution.

### 7.5 Time windows

Shifts can be abrupt (easier to catch) or gradual, and **spatial** (a new user group or device) or **temporal**. For temporal shifts, window size matters: with a weekly cycle, a window shorter than a week sees the cycle as a shift. Data from days 9 to 14 might suggest a shift on day 15, while days 1 to 14 show it is the usual pattern.

**Sliding statistics** are computed within one window; **cumulative statistics** keep adding earlier data, which can hide a change inside one window. Short windows detect faster but raise more false alarms. Good tools can merge small windows and run root cause analysis to find when a change began.

## 8 Addressing Distribution Shifts

After three to six months in production, many teams find their models getting worse. The usual response is **periodic retraining**, often on a schedule chosen by gut feel (Week 8 covers how to choose). There are three broad strategies: train on **huge datasets** and hope they cover everything; **adapt without new labels**, such as domain-invariant representation learning, still mostly research; or **retrain on labeled data** from the new distribution, from scratch or by fine-tuning.

Retraining raises two questions: start from scratch (**stateless**) or from the last checkpoint (**stateful**), and how much data to use. Test the options.

You can also design for robustness. An app's store ranking changes fast; its category barely changes but predicts less. Bucketing volatile features makes them steadier, and separate models for fast- and slow-moving markets let you retrain each at its own pace. Finally, many failures that look like ML problems are human mistakes, and finding a shift's root cause is harder than detecting it.

## 9 Monitoring and Observability

**Monitoring** tracks and alerts on metrics chosen in advance. **Observability** is a property of the system: how well you can infer its internal state from its outputs, including for questions you did not anticipate. Adding the logs, timings and traces that make this possible is **instrumentation**. Monitoring tells you *that* something is wrong; observability helps you find *why*.

### 9.1 Operational metrics

Track network, machine and application metrics: latency, throughput, HTTP status codes, CPU and memory. **Uptime** is usually promised in a service-level agreement (SLA) or objective (SLO).

*Worked example.* A 30-day month has $30 \times 24 \times 60 = 43{,}200$ minutes. At 99.99% uptime, allowed downtime is $43{,}200 \times 0.0001 = 4.32$ minutes; over an average month of 30.44 days, about 4.38, so "about 4.4 minutes a month." At 99.9% it is 43.2 minutes. The deck cites AWS EC2's 99.99% figure; check the provider's current SLA, since a region and a single instance can have different levels. Providers often pay service credits when they miss an SLA.

### 9.2 ML-specific metrics

A system can be "up" while its predictions are useless. Watch four artifacts, from closest to the business outcome to closest to the data:

- **Accuracy-related metrics**, from any feedback available: clicks, hides, upvotes. YouTube can track completion rate as well as click-through. Google Translate's user votes serve both evaluation and labeling.
- **Predictions.** They are low-dimensional, so easy to plot and test, and a shift in them often signals an input shift. Watch for odd patterns, like a long run of one class.
- **Features.** Validate against an expected schema (types, ranges, allowed values), as in Great Expectations. Hard parts: cost, telling harmful shifts from harmless ones, complex processing, and changing schemas.
- **Raw inputs.** These catch problems before processing hides them, but come in many formats and are often owned by the data platform team.

### 9.3 The monitoring toolbox

Metrics, logs and traces are called the **three pillars** of monitoring, though traces are a kind of log and metrics can be computed from logs.

**Logs** record events: container starts, memory use, function calls, crashes, error codes. A request may pass through 20 to 30 microservices, so tag every event with a request ID, timestamp, service, function and user. This is **distributed tracing**. Logs grow fast: Badoo reported 20 billion events a day in 2019, and one estimate valued the log-management market at USD 2.3 billion in 2021, projected to reach USD 4.1 billion by 2026. ML helps with log anomaly detection and event classification. Logs can be processed in batches (Spark, Hive) or streams (Kafka or Kinesis with Flink SQL or KSQL).

**Dashboards** make metrics visible to non-engineers, but graphs still need interpretation, and too many charts cause **dashboard rot**.

**Alerts** have a **policy** (accuracy below 90%; latency above one second for ten minutes), a **notification channel** (email, Slack, PagerDuty, via tools like Amazon CloudWatch), and a **description**, such as `Recommender accuracy below 90% at ${timestamp} from ${service-name}`, ideally with a runbook.

> [!WARNING]
> **Alert fatigue.** When alerts fire too often, people ignore them and miss the real one. Section 7.4 showed how easily many tests produce a stream of false alarms. Alert only on conditions that need a human to act.

### 9.4 Observability

Modern systems have many components, some run by other companies, so you often must infer internal state from **telemetry**, the outputs collected at run time (Greek *tele*, remote, and *metron*, measure). The idea comes from control theory. Observability keeps fine-grained, tagged data so you can ask new questions later: which users, devices or feature values were involved when accuracy fell last Tuesday? In ML it includes **interpretability**: which features drove the errors. Monitoring only detects; fixing needs action, such as the continual learning of Week 8.

## 10 Advanced Topic: Data Poisoning

Most slides in this part are images, so this section gives a general account. A **data poisoning attack** changes training data so the trained model behaves as the attacker wants. Cinà et al. (2023) survey the field. **Indiscriminate** attacks lower accuracy overall. **Targeted** attacks make one chosen input be misclassified while overall accuracy stays normal. **Backdoor** attacks teach the model to respond to a hidden trigger, such as a small image patch.

The deck uses CIFAR images, with slides titled *Target*, *Poisons* and *Misclassification*, which matches a targeted attack: the attacker crafts a few poison images that look normal and carry correct labels, adds them to the training set, and the retrained model misclassifies the target. Because the poisons look clean, label checks will not catch them. The deck's best practices are **data provenance** (know where every sample came from), **model verification** (explanations can reveal a model relying on strange evidence), and **robust metrics** (drift monitors can flag poisoning, which can look like a sudden shift).

## 11 Summary

1. Many production failures are plain software failures (60 of 96 in the Google study). ML failures are often silent.
2. Edge cases are inputs with catastrophic errors, not the same as outliers. Degenerate feedback loops form when predictions shape future training data; fix them with randomization, bandits and positional features.
3. Covariate shift: $P(X)$ changes, $P(Y \mid X)$ fixed. Label shift: $P(Y)$ changes, $P(X \mid Y)$ fixed. Concept drift: $P(Y \mid X)$ changes, $P(X)$ fixed.
4. The KS statistic $D = \sup_x |F_1(x) - F_2(x)|$ works on one-dimensional data. With large samples tiny shifts become significant; with many tests false alarms pile up. Window size trades speed against false alarms.
5. Monitor accuracy, predictions, features and raw inputs. Monitoring detects; observability explains.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*, Chapter 8, "Data Distribution Shifts and Monitoring." O'Reilly.
- Papasian, D., & Underwood, T. (2020). *How ML Breaks: A Decade of Outages for One Large ML Pipeline*. USENIX OpML '20.
- Lipton, Z. C., Wang, Y.-X., & Smola, A. (2018). Detecting and correcting for label shift with black box predictors. *ICML 2018*.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015*.
- Cinà, A. E., et al. (2023). Wild patterns reloaded: A survey of machine learning security against training data poisoning. *ACM Computing Surveys*, 55(13s), 1–39.
