# Case study 2: Ranking a home feed

*Part of the [case studies](README.md) for AI Systems Design Lectures.*

**Core challenge:** rank posts so that people get value from the feed over months, not just clicks today, when the model's own choices shape the data it learns from next.

> [!NOTE]
> The company, its numbers and its costs are invented for teaching. They are chosen to be plausible and to make the arithmetic easy to follow. They are not statistics about any real platform.

---

## 1 Scenario

**Hearth** is a fictional community app. People join local and interest-based groups (a running club, a neighborhood, a gardening forum) and post updates, questions, photos and events. The home feed currently shows posts from a user's groups in reverse chronological order. Active users miss most posts, and quiet users see stale ones.

The product team wants a ranked feed. Their first draft of the goal was "maximize clicks." Your job is to design the system, and to push back on that goal.

## 2 Requirements and constraints

All numbers are illustrative.

| Requirement | Value | Why it matters |
|:--|:--|:--|
| Daily active users | 10 million | Scale of serving and experiments |
| Feed loads | 5 per user per day, so 50 million a day | About 580 a second on average, plan for about 1,700 at peak |
| Posts seen | About 20 per feed load, so 1 billion impressions a day | Volume of training data |
| Candidate pool | About 50 million posts from the last 7 days | Too many to score with a heavy model |
| Latency | p99 under 250 ms for a feed load, of which ranking gets 80 ms | A slow feed loses users |
| Freshness | A new post should be rankable within minutes | Events and questions go stale fast |
| Safety | Posts that break policy must not be amplified | Ranking decides reach |

The arithmetic: $50{,}000{,}000 / 86{,}400 \approx 579$ feed loads per second, and $10{,}000{,}000 \times 5 \times 20 = 10^9$ impressions a day.

## 3 Problem framing

**Business objective.** Hearth makes money when people keep coming back. The metric that matters is long-term: weekly active days per user, or 28-day retention. Clicks are a **proxy**, and a dangerous one. A feed tuned for clicks learns to show outrage and clickbait, which people click and then regret (Lecture 1, "Model A vs Model B").

**ML framing.** Ranking is framed as **pointwise prediction**: for each (user, post) pair, predict the probability of several actions. This is the "per-app regression" idea from Lecture 2. Instead of a giant classifier over all posts, you score each candidate and sort.

**Decoupled objectives** (Lecture 2). Train separate heads, or separate models, for:

- $P(\text{click})$
- $P(\text{comment or reply})$
- $E[\text{dwell time}]$
- $P(\text{hide, mute or report})$

Then combine them in a scoring formula outside the model:

$$
\text{score} = w_1 P(\text{click}) + w_2 P(\text{comment}) + w_3 E[\text{dwell}] - w_4 P(\text{hide})
$$

Because the weights live outside the model, product can change them without retraining.

*Worked example* (ignoring dwell). Post A: $P(\text{click}) = 0.30$, $P(\text{comment}) = 0.02$, $P(\text{hide}) = 0.05$. Post B: $0.12$, $0.06$, $0.005$. With weights $w_1 = 1$, $w_2 = 5$, $w_4 = 10$:

$$
\text{A}: 0.30 + 5(0.02) - 10(0.05) = -0.10 \qquad \text{B}: 0.12 + 5(0.06) - 10(0.005) = 0.37
$$

B ranks first. Ranked by clicks alone, A would win. The weights are a product decision, and A/B tests on retention, not offline metrics, should set them.

**Architecture: a funnel.** You cannot run a heavy model on 50 million posts per request. Use stages:

```mermaid
flowchart LR
    P["Post pool<br/>about 50M"] --> R["Candidate generation<br/>group posts + embedding retrieval"]
    R -->|"about 1,500"| L["Light ranker"]
    L -->|"about 500"| H["Heavy ranker<br/>multi-task model"]
    H --> X["Re-ranker<br/>diversity, freshness, safety rules"]
    X -->|"about 50"| U["User's feed"]
    U --> G["Impression and action logs"]
    G --> T["Training data"]
    T --> H
    T --> R
```

Candidate generation uses cheap sources: recent posts from the user's groups, plus nearest neighbors in a two-tower embedding space (a user embedding and a post embedding trained so that engaged pairs are close). The heavy ranker is where most features live. The re-ranker applies rules the model should not learn: no more than two posts in a row from one group, a cap on posts from any one author, and removal of anything flagged by moderation.

## 4 Data and labels

**Labels are natural and fast** (Lecture 3). A click or comment arrives within seconds of the impression. That makes the feedback loop short, which is good for retraining, and short feedback loops are what make degenerate loops form quickly.

**Log impressions, not just actions.** A negative example is "shown and not engaged with." If you only log clicks, you have no negatives. Log what was rendered on screen, with its **position**, the time and the model version.

**Log features at serving time.** Recomputing features later for training creates train–serve skew (Lecture 6). Write the exact feature vector used for each impression to the log, and train from that.

**Sampling.** A billion impressions a day is more than you need. Keep all positives for rare actions (comments, reports) and downsample negatives, then correct probabilities as in the fraud case study. Make sure to sample by user too, so heavy users do not dominate the training set (Lecture 3).

**Position bias.** Users click the top item partly because it is on top. Illustrative click-through rates for the same kind of post: 10% at position 1, 5% at position 5, 2% at position 20. If the model learns from these labels naively, it learns "whatever we ranked first is good," and reinforces its own ranking. Two remedies from Lecture 7:

- Add **position as a feature** during training, then set it to a fixed value (for example, position 1) for every candidate at inference, so all candidates are scored as if they were shown in the same place.
- Use a small amount of **randomized ranking** on a slice of traffic to measure how clicks fall with position, and use those estimates to reweight training examples.

## 5 Features

| Group | Examples | Freshness |
|:--|:--|:--|
| User | Groups joined, past engagement by post type, language, typical session time | Daily batch |
| Post | Text and image embeddings, post type, length, has a question, has an event date | At creation |
| Author | Author's past engagement rate, relationship to user (replied before?) | Daily batch plus streaming |
| Post engagement so far | Clicks, comments and hides in the last 15 minutes and 24 hours | Streaming |
| Context | Time of day, device, how long since the user's last session | Request time |
| Cross | User's engagement rate with this group; embedding similarity of user and post | Mixed |

**Cold start.** A new post has no engagement counts. Its content embedding, author history and group history carry it until counts build up. A new user has no history; use the groups they joined at sign-up and popular posts in those groups.

**Freshness features.** "Minutes since posted" lets the model learn that a question from 10 minutes ago is worth more than one from 3 days ago. Engagement counters must update in near real time, which needs a stream processor and an online feature store (Lectures 6 and 9).

**Leakage check** (Lecture 4). "Total comments on this post" computed at training time includes comments that arrived *after* the impression. Use the count as of the impression time.

## 6 Model and baselines

**Baselines.**

1. **Reverse chronological.** The current product, and the baseline that matters most.
2. **Popularity within group**: sort by engagement in the last 24 hours.
3. **Logistic regression** on the main features, one per objective.

**Main model.** A multi-task neural network: shared layers over user, post and context features, and one output head per action. Gradient-boosted trees per objective are a reasonable first version and are easier to debug. Choose based on measured gain, not fashion (Lecture 5).

**Latency.** At peak, about 1,700 feed loads a second times 500 candidates is about 850,000 candidate scores a second. Score candidates in batches, keep the heavy model small enough to fit the 80 ms ranking budget, and consider distillation or quantization if it does not (Lecture 6).

## 7 Offline evaluation

**Split by time.** Train on weeks 1 to 4, test on week 5. Random splits put the same viral post in both sets.

**Metrics per head.** Log loss and calibration for each probability, because the scoring formula adds probabilities and they must be on a real scale. AUC per head tells you about ranking within the head.

**Ranking metrics.** NDCG or recall at $k$ on logged sessions measure whether engaged posts were near the top.

**The offline–online gap.** Logged data only contains posts the old system chose to show, at the positions it chose. A new ranker that would surface different posts cannot be judged fairly on that log. Offline metrics are a filter for bad models, not proof of good ones (Lecture 8).

**Slices.** New users, low-activity users, each language, small groups vs large groups, and new authors. A ranker can raise average engagement by concentrating attention on large groups and popular authors, while small groups, the heart of a community app, go quiet.

## 8 Deployment and serving

**Online prediction** (Lecture 6). Candidate generation and ranking run per request. Precomputing feeds in batch would save compute, but it cannot react to a post from five minutes ago.

**Fallback** (Lecture 10). If the ranker times out, serve the light ranker's order, or reverse chronological. A worse feed is better than an empty one.

**Testing in production** (Lecture 8):

1. **Shadow** the new ranker to check latency and errors.
2. **Interleaving** to compare rankers quickly. Each user sees one list that mixes the two rankers' picks using team-draft interleaving; the ranker whose items get more engagement wins. Interleaving needs far fewer users than an A/B test, so it is a good filter when you have many candidate rankers.
3. **A/B test** on the business metric for the finalists. Interleaving measures preference within a session; it cannot measure retention.

*Sample size for the A/B test.* Suppose 40% of users return the next day, and you want to detect a change of 0.5 percentage points. The common rule of thumb for about 80% power at a 5% significance level is

$$
n \approx \frac{16\, p(1 - p)}{\delta^2} = \frac{16 \times 0.4 \times 0.6}{0.005^2} = \frac{3.84}{0.000025} = 153{,}600
$$

users per arm. With 10 million daily users, 2% of traffic per arm reaches that in a day. Run for at least two weeks anyway: a new feed often gets a **novelty effect** that fades, and weekly patterns need full weeks.

**Bandits for exploration.** Reserve a small share of feed slots, say 2%, for exploration. A **contextual bandit** picks which under-shown posts to try for which users, and learns from the result. This is how new posts and small groups get a fair chance (Lecture 8).

## 9 Monitoring and continual learning

**Degenerate feedback loops** (Lecture 7). Watch for:

- **Popularity concentration**: the share of impressions going to the top 1% of posts or authors. If it rises week after week, the system is feeding itself.
- **Accuracy by popularity bucket**: if hit rate is much higher for popular posts than for others, the model mainly recommends what is already popular.
- **Diversity per user**: number of distinct groups in a user's feed.

**Drift.** New groups, new slang, a local event that floods a region with posts. Monitor feature distributions and, because labels are fast, the real metrics too: click-through, hide rate and calibration by day.

**Retraining.** Labels arrive in minutes, so you can retrain often. Measure the value of freshness (Lecture 8): train models on windows that end at different times and compare them on the same test day. Illustrative plan: retrain the heavy ranker **daily**, update the engagement counters **continuously**, and refresh embeddings **weekly**. Every new model goes through an automatic offline gate and a canary before full rollout.

**Guardrail metrics.** Every experiment also reports hide rate, report rate, time to first post for new users, and notifications muted. A model that wins on clicks and loses on these does not ship.

## 10 Responsible AI and risks

- **Amplification.** Ranking decides reach. Content that is borderline, not quite against policy, often gets high engagement. Give $P(\text{hide or report})$ a large weight, and demote content that moderation marks as borderline.
- **Filter bubbles.** A feed tuned only to past behavior narrows over time. Diversity rules in the re-ranker and exploration slots push back.
- **Creator fairness.** Small groups and new authors get little exposure, so they get few engagements, so they get less exposure. Measure exposure share by author segment.
- **Vulnerable users.** Teens and people in crisis need different defaults. Some topics should never be optimized for engagement.
- **Transparency and choice.** In the EU, the Digital Services Act requires online platforms to explain the main parameters of their recommender systems in their terms, and very large platforms must offer at least one option not based on profiling ([Regulation (EU) 2022/2065, Articles 27 and 38](https://eur-lex.europa.eu/eli/reg/2022/2065/oj)). A reverse-chronological option is a simple way to meet the second. Check the current text and the rules where you operate.

## 11 Trade-offs

| Decision | Option A | Option B | What should decide it |
|:--|:--|:--|:--|
| Objective | One model, one engagement target | Decoupled heads with tunable weights | Need to change weights without retraining; long-term metric |
| Serving | Precomputed feeds in batch | Online ranking per request | Freshness requirement against compute cost |
| Position bias | Ignore it | Position feature or randomized slice | How strongly clicks fall with position |
| Exploration | None | Small share of slots via a bandit | Cost of showing weaker posts against cold-start and loop risk |
| Online test | A/B only | Interleaving to filter, A/B to decide | Number of candidate rankers, need to measure retention |
| Retraining | Weekly | Daily with streaming counters | Measured value of freshness against compute |

## 12 Design it yourself

**Q1.** The product lead proposes a single model trained on "click." Give two concrete ways this can hurt Hearth.

<details>
<summary>Model answer</summary>

It rewards clickbait and outrage, which get clicks and then hides or churn, so short-term clicks rise while retention falls. It also ignores actions that matter for a community, like replying to a neighbor's question. Use decoupled heads for click, comment, dwell and hide, combine them with tunable weights, and judge the weights by A/B tests on retention.

</details>

**Q2.** The new ranker improves offline NDCG by 4% but loses the A/B test on next-day return. List possible reasons.

<details>
<summary>Model answer</summary>

The offline log only contains posts the old system chose and positions it chose, so offline NDCG rewards copying the old ranker. The objective may not match retention (more clicks, more regret). There may be train–serve skew in a feature. The test may be too short, or the result noise. Check guardrail metrics, slices (new users, small groups), and feature values in serving logs versus training.

</details>

**Q3.** How does position bias create a feedback loop, and how would you break it?

<details>
<summary>Model answer</summary>

Top posts get more clicks because they are on top. The model trains on those clicks, learns that those posts are good, and ranks similar posts first again. Break it with a position feature at training time that is set to a fixed value at inference, by learning how clicks fall with position from a small randomized slice of traffic and reweighting examples, and by exploration slots so other posts get measured.

</details>

**Q4.** You have eight candidate rankers and limited experiment traffic. How do you choose one?

<details>
<summary>Model answer</summary>

Filter offline first, removing any that are worse than the current ranker on calibration or key slices. Shadow the rest for latency. Use interleaving to compare survivors against the current ranker, since it needs far fewer users. Take the top one or two into a full A/B test on retention with guardrails, for at least two weeks.

</details>

**Q5.** A post about a lost dog gets 200 comments in an hour, but your daily-retrained model was trained yesterday. How does it get ranked well?

<details>
<summary>Model answer</summary>

Through streaming features, not retraining. Engagement counts for the last 15 minutes and hour come from a stream processor and an online feature store, so the existing model sees the surge immediately. "Minutes since posted" and content features also help. Model weights change daily; feature values change in seconds.

</details>

**Q6.** Half of Hearth's groups have fewer than 50 members, and their posts are getting less reach since the ranked feed launched. Is this a bug?

<details>
<summary>Model answer</summary>

It may be the feedback loop working as designed. Small groups get fewer engagements in absolute terms, so the model ranks them lower, so they get fewer still. Measure exposure and engagement rate by group size. Possible fixes: normalize engagement features by group size, add exploration slots, add a re-ranker rule that guarantees a share of feed slots to a user's small groups, and test each with an A/B test that tracks small-group activity as a guardrail.

</details>

## 13 Lectures referenced

| Topic | Notes | Notebook |
|:--|:--|:--|
| Business vs ML metrics; click vs revenue models | [Lecture 1](../notes/01-overview-of-ai-systems.md) | [01-when-to-use-ml](../notebooks/01-when-to-use-ml.ipynb) |
| Framing, decoupled objectives | [Lecture 2](../notes/02-objectives-framing-and-data.md) | [02-objectives-and-framing](../notebooks/02-objectives-and-framing.ipynb) |
| Natural labels, sampling, feedback | [Lecture 3](../notes/03-data-engineering-and-training-data.md) | [03-sampling-and-class-imbalance](../notebooks/03-sampling-and-class-imbalance.ipynb) |
| Embeddings, crosses, leakage | [Lecture 4](../notes/04-feature-engineering.md) | [04-data-leakage](../notebooks/04-data-leakage.ipynb) |
| Baselines, calibration, slices | [Lecture 5](../notes/05-model-development-and-evaluation.md) | [05-baselines-calibration-and-slices](../notebooks/05-baselines-calibration-and-slices.ipynb) |
| Online prediction, streaming features, compression | [Lecture 6](../notes/06-deployment-and-prediction-service.md) | [06-model-compression](../notebooks/06-model-compression.ipynb) |
| Degenerate feedback loops, position bias, drift | [Lecture 7](../notes/07-distribution-shifts-and-monitoring.md) | [07-detecting-distribution-shift](../notebooks/07-detecting-distribution-shift.ipynb) |
| Freshness, A/B tests, interleaving, bandits | [Lecture 8](../notes/08-continual-learning-and-testing-in-production.md) | [08-testing-in-production](../notebooks/08-testing-in-production.ipynb) |
| Feature store, platform | [Lecture 9](../notes/09-infrastructure-and-mlops.md) | [09-pipelines-and-infrastructure](../notebooks/09-pipelines-and-infrastructure.ipynb) |
| Smooth failing, fairness, DSA | [Lecture 10](../notes/10-ethics-and-responsible-ai.md) | [10-fairness-metrics](../notebooks/10-fairness-metrics.ipynb) |
