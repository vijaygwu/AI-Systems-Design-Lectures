# Continual Learning and Testing in Production

*Keeping models fresh, and checking new models safely on live traffic*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the textbook chapter; this lecture has no slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

This lecture has no slide deck. These notes follow Chapter 9 of Huyen, *Designing Machine Learning Systems*, "Continual Learning and Test in Production," and should be read alongside it. Week 7 showed how to detect that a model has fallen behind the world. This week covers what to do about it: how to update models often and cheaply, and how to check that an updated model is actually better before it serves everyone.

The notebook [`08-testing-in-production.ipynb`](../notebooks/08-testing-in-production.ipynb) goes with this lecture. It sizes an A/B test, shows interleaving detecting the better ranker with far fewer users, compares bandit policies by regret, and measures how fast a model goes stale.

## 1 What Continual Learning Means

The phrase "continual learning" makes many people picture a model that updates itself after every single example. Few companies do this. Updating on one example at a time makes neural networks prone to **catastrophic forgetting**, where new data wipes out what the model learned earlier, and it wastes hardware, which is built to process batches.

In practice, continual learning means updating in **micro-batches**, for example every 512 or 1,024 examples, or every few minutes. The updated model is not deployed straight away. It is a **challenger** that is evaluated against the current model, the **champion**, and replaces it only if it is better.

> [!NOTE]
> **Key idea**
>
> Continual learning is mostly an infrastructure problem, not an algorithm problem. The hard parts are getting fresh data, retraining automatically, and evaluating each new model quickly and safely.

## 2 Stateless vs. Stateful Retraining

There are two ways to produce the next model.

**Stateless retraining** trains a new model from scratch each time, usually on a large window of data (say, the last three months).

**Stateful retraining**, also called **fine-tuning** or **incremental learning**, starts from the last model and continues training on only the new data since the last update.

*Worked example.* A team retrains daily on a 90-day window. Stateless, each run processes 90 days of data. Stateful, each run processes 1 day of new data, so about $90$ times less data per run. The savings are not always that large, because stateful runs may need more passes and you still need an occasional full retrain, but the order of magnitude is right. Huyen describes Grubhub moving from stateless to stateful daily training: Grubhub reported a 45× cut in training compute cost and a 20% rise in purchase-through rate, a purchase metric rather than revenue, which it credited to faster response to drift ([Egg, 2021](https://arxiv.org/abs/2107.07106)).

Stateful training has other benefits. You may not need to keep old data as long, which helps with privacy rules. Convergence is faster, because the model starts close to a good solution.

Stateful training has a limit. It updates the model's **weights**, which Huyen calls *data iteration*. If you change the model's **architecture** or add a feature, which she calls *model iteration*, the old weights may not fit, and you usually must retrain from scratch. Mature teams mix the two: mostly stateful updates, with an occasional stateless retrain on a large dataset to recalibrate.

## 3 Why Continual Learning

**Rare and sudden events.** On Black Friday, buying patterns change within hours. A model updated once a week misses the whole event. Huyen notes that continual learning is more common at Chinese tech companies. Alibaba, whose Singles' Day festival plays the same role as Black Friday, bought data Artisans, the company behind the stream processor Apache Flink, in January 2019.

**Distribution shifts.** Week 7 showed that the world drifts. The faster the model updates, the less time it spends out of date.

**Cold start.** A new user, or a returning user whose tastes changed, has little history. If the model only updates weekly, it must wait a week to adapt. A model that adapts within a session can respond to what the user is doing now. Huyen uses TikTok as the standard example: its recommendations learn a new user's preferences quickly, within a session.

The case is strongest when a model is out of date quickly and when stale predictions cost real money or users. It is weakest when the world changes slowly or labels arrive months later.

## 4 Challenges

### 4.1 Fresh data access

To update hourly you need data from the last hour. If your training data sits in a warehouse that is loaded once a day, you are stuck.

- **Pull from real-time transports.** Read training data straight from streams such as Kafka or Kinesis (Week 4) instead of waiting for the warehouse.
- **Labels are the real bottleneck.** Data is only useful if it is labeled. Tasks with **natural labels** and short feedback loops suit continual learning best: click-through, ride arrival times, stock prices. If labels come from human annotators, the labeling speed limits the update speed.
- **Compute labels with stream processing.** A click label may need to join an impression log with a click log that arrives later. Doing this join on streams (for example with Flink) gives fresh labels; doing it in daily batch jobs does not.

### 4.2 Evaluation

The more often you update, the more chances you have to ship a bad model. Frequent updates also open the door to coordinated manipulation. A classic warning is Microsoft's chatbot Tay (2016), which learned from user messages and was posting offensive content within a day of launch.

Every challenger must be tested before it replaces the champion, and evaluation takes time. If the metric needs a few thousand labeled outcomes that arrive slowly, you cannot evaluate faster than they arrive. For example, if fraud labels need 10,000 transactions and you see 2,000 an hour, one evaluation takes at least 5 hours, so hourly updates are not useful.

### 4.3 Algorithm challenges

This only affects some model types. Neural networks update naturally with gradient steps on a mini-batch. **Matrix factorization** and **tree-based models** such as gradient-boosted trees are harder to update incrementally; many implementations need the full dataset. Streaming variants exist (for example, Hoeffding trees), but they are less common.

Feature computation must keep up too. If you scale a feature to zero mean and unit variance, you need the mean and variance of recent data. Computing these over the full history each time is slow. Keep running estimates instead; scikit-learn's `StandardScaler` has a `partial_fit` method that updates its statistics batch by batch.

## 5 The Four Stages

Huyen describes four stages that teams usually pass through.

**Stage 1: Manual, stateless retraining.** The model is retrained only when someone notices a problem and finds time. A person pulls data, runs a notebook, checks results and deploys by hand. Most teams start here, and it is fine for a first model.

**Stage 2: Automated retraining.** A script runs the whole pipeline on a schedule, usually daily or weekly, with a scheduler such as cron or Airflow (Week 9). Retraining is still stateless. The schedule is often based on gut feel. To get here you need a scheduler, a reliable way to pull fresh labeled data, and a **model store** to version models and roll back. Many companies stop at this stage.

**Stage 3: Automated, stateful training.** The script continues from the last checkpoint. The main new requirement is **lineage tracking**: you must know which model each new one came from and which data each was trained on, so you can reproduce and debug.

**Stage 4: Continual learning.** Instead of a fixed schedule, updates are **triggered**. Huyen lists four kinds of trigger:

- **Time-based**: every five minutes.
- **Performance-based**: when accuracy falls below a threshold.
- **Volume-based**: when 10,000 new labeled examples have arrived.
- **Drift-based**: when a monitor from Week 7 detects a major shift.

Performance-based triggers need labels to arrive quickly. Drift-based triggers inherit the false-alarm problem from Week 7. This stage also needs solid monitoring and a pipeline that evaluates and deploys challengers automatically.

## 6 How Often to Update

The honest answer is: as often as the gain from fresher data is worth the cost. You can measure that gain.

### 6.1 The value of data freshness

Train several models on windows that end at different times before a fixed test period, and compare their scores on that test period.

*Worked example.* You want to know whether monthly or weekly updates are worth it for a click model. The test set is the first week of July. You train three models on six months of data each, with the window ending at different times:

| Training window ends | Gap before test | Test log loss |
|---|---|---|
| June 30 | 0 weeks | 0.400 |
| June 23 | 1 week | 0.404 |
| June 2 | 4 weeks | 0.420 |

Data four weeks old gives a loss $0.020/0.400 = 5\%$ worse than current data. One week old gives $0.004/0.400 = 1\%$ worse. If a 1% loss improvement is worth more than the cost of weekly retraining, retrain weekly. Repeat the experiment with gaps of hours or days if you think daily updates might pay off.

These are made-up numbers, but the method is the one Huyen recommends. A well-known real example is Facebook's 2014 ad click paper (He et al.), which found that prediction quality dropped steadily as the gap between training and test data grew, and that training daily rather than weekly cut normalized entropy by about 1%. It concluded that daily retraining was worth it.

### 6.2 Model iteration vs. data iteration

With limited compute, you can spend it on **model iteration** (new features, new architecture) or **data iteration** (retraining the same model on fresher data). There is no general rule. Compare them on cost per unit of improvement.

*Worked example.* A model iteration gains 3% in accuracy but takes 100 GPU-hours of experiments and retraining. Moving from weekly to daily data iteration gains 1% and costs an extra 6 runs of 2 GPU-hours each week, so 12 GPU-hours a week, or $12 \times 13 = 156$ GPU-hours over a 13-week quarter. Over a quarter, model iteration costs $100/3 \approx 33$ GPU-hours per percentage point and data iteration 156. Here model iteration wins on compute. But a one-off model gain can decay as the data drifts, and the two are not exclusive: once the new model exists, it also needs fresh data. Measure both; don't assume.

## 7 Testing in Production

Offline evaluation is not enough to choose between models, for the reason this whole lecture is about: the test set comes from the past. Week 6 covered offline methods. A static test set is useful but goes stale. **Backtests**, which evaluate on the most recent labeled data (say, the last hour), help, but a model that does well on the last hour can still do badly in the next. To know how a model behaves on real traffic, you must test it on real traffic, without putting users at too much risk. Huyen covers five methods.

### 7.1 Shadow deployment

Deploy the challenger next to the champion. Send every request to both, but return only the champion's prediction to the user. Log both, and compare later.

- **Pros:** No risk to users. It catches bugs, latency problems and crashes before any user sees the challenger.
- **Cons:** Inference cost roughly doubles. You cannot measure how users would react to the challenger's predictions, because they never see them. So it cannot measure clicks or purchases.

Shadow mode is the safe first step for any new model, especially when a bad prediction is costly.

### 7.2 A/B testing

Split traffic randomly between champion (A) and challenger (B), for example 50/50 or 90/10, and compare outcomes. Two rules: assignment must be **random**, so the groups differ only in which model they get, and the test must run on **enough samples** to reach a statistically sound conclusion.

*Worked example.* The champion's click-through rate is 5.0%. You want to detect a rise to 5.5%, at a 5% significance level with 80% power. The standard formula for comparing two proportions gives a per-group sample size of

$$
n \approx \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 \left[ p_1(1-p_1) + p_2(1-p_2) \right]}{(p_1 - p_2)^2}
$$

With $z_{0.975} = 1.96$ and $z_{0.80} = 0.84$, the numerator is $(2.80)^2 \times (0.0475 + 0.0520) = 7.84 \times 0.0995 \approx 0.780$. The denominator is $0.005^2 = 0.000025$. So $n \approx 31{,}200$ users per group. Detecting a smaller lift takes far more: the sample size grows with the inverse square of the difference, so halving the lift to 0.25 points roughly quadruples it.

A **p-value** only says how surprising the result would be if the models were equal. A significant result can still be a small effect, and an A/B test with many metrics or repeated peeks has the multiple-testing problem from Week 7. Decide the metric and sample size before you start.

### 7.3 Canary release

Deploy the challenger (the **canary**) to a small share of traffic, say 1%. If its metrics look healthy, increase step by step, for example 1% → 5% → 25% → 100%. If something goes wrong, roll back. The name comes from the canaries miners took underground to warn of gas.

A canary release limits the damage of a bad model. It need not be a formal A/B test; it can simply watch error rates and latency. It works well alongside A/B testing, and the steps can be automated.

### 7.4 Interleaving experiments

For ranking and recommendation, there is a more sensitive method. Instead of showing user group A model A's list and group B model B's list, show *each* user a single list that **mixes** items from both models, then count which model's items get clicked.

A naive mix gives an advantage to whichever model gets the top slot, since top positions get more clicks. **Team-draft interleaving** fixes this: like picking teams in a schoolyard, the two models take turns adding their best remaining item, with a coin flip deciding who goes first each round.

Netflix reported that interleaving finds the better ranking algorithm with far fewer users than an A/B test: in their simulations it needed more than 100× fewer users than their most sensitive A/B metric to reach 95% power ([Parks et al., 2017](https://netflixtechblog.com/interleaving-in-online-experiments-at-netflix-a04ee392ec55)). The trade-off is that interleaving measures *preference* between two rankers. It does not measure what each model would do to engagement over a whole session, so a final A/B test is still useful.

### 7.5 Bandits

A/B testing is **stateless**: traffic is split by a fixed rule no matter how each model is doing. **Bandit** algorithms are **stateful**: they shift traffic toward the model that performs better while still trying the others. The name comes from slot machines ("one-armed bandits"). Given several machines with unknown payouts, how do you balance **exploitation** (playing the best one so far) with **exploration** (trying others in case they are better)?

The simplest method is **ε-greedy**. With probability $1-\varepsilon$, send the request to the model with the best observed metric; with probability $\varepsilon$, send it to a random model.

*Worked example.* Two models, $\varepsilon = 0.1$. Model B has the better observed click rate. Each request goes to B with probability $0.9 + 0.1/2 = 0.95$ and to A with probability $0.1/2 = 0.05$. If B's click rate is 5.5% and A's is 5.0%, the expected click rate is $0.95 \times 5.5 + 0.05 \times 5.0 = 5.475\%$. A 50/50 A/B test gives $(5.5 + 5.0)/2 = 5.25\%$ during the test. The bandit loses less while it learns. Better methods include **Thompson sampling** and **upper confidence bound (UCB)** algorithms.

Bandits need less data than A/B tests to find the better model, and they waste less traffic on the worse one. But they are harder to build: you need short feedback loops, online computation of each model's performance, and a system that can route each request based on that state. That is why fewer companies use them.

**Contextual bandits** apply the same idea to the choice *within* one model's outputs: which item to show a given user. Each item is an arm, and the decision depends on the context (user features). This is the "intelligent exploration" mentioned in Week 7 for breaking degenerate feedback loops. It is harder than ordinary bandits because each user only sees a few items, so feedback is partial, and outcomes depend on position. Huyen calls contextual bandits more data-efficient than plain exploration but much harder to implement.

### 7.6 Choosing a method

| Method | Users see challenger? | Measures user reaction? | Main cost |
|---|---|---|---|
| Shadow deployment | No | No | Double inference |
| A/B test | Yes, a random share | Yes | Traffic on a worse model; time to reach sample size |
| Canary release | Yes, a growing share | Partly | Rollout and rollback machinery |
| Interleaving | Yes, mixed lists | Preference only | Ranking tasks only |
| Bandits | Yes, adaptive share | Yes | Complex, stateful infrastructure |

They combine well. A typical path is shadow (catch crashes), then canary (limit damage), then A/B or bandit (decide on the metric).

> [!TIP]
> Treat evaluation as part of the pipeline, not an afterthought. Write down for each model type which tests it must pass, in what order, with what thresholds, and who decides. Then automate as much as you can.

## 8 Summary

1. Continual learning means frequent micro-batch updates, each challenger evaluated against the champion before it is deployed.
2. Stateless retraining starts from scratch; stateful retraining continues from the last model on new data. Stateful is cheaper but cannot handle architecture or feature changes.
3. Continual learning helps with sudden events, drift and cold start. Its challenges are fresh data and labels, evaluation speed and safety, and models that do not update incrementally.
4. The four stages run from manual stateless retraining to triggered continual learning.
5. Measure the value of data freshness by training on windows that end at different times before a fixed test period. Compare model iteration and data iteration on cost per gain.
6. Test in production with shadow deployment, A/B tests, canary releases, interleaving and bandits. Each trades risk, cost and what it can measure.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*, Chapter 9, "Continual Learning and Test in Production." O'Reilly.
- He, X., et al. (2014). Practical lessons from predicting clicks on ads at Facebook. *Proceedings of ADKDD '14*.
- Parks, J., et al. (2017). Innovating faster on personalization algorithms at Netflix using interleaving. Netflix Technology Blog.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. *WWW 2010*.
