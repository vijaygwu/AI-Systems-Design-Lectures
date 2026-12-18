# Case studies

*Part of [AI Systems Design Lectures](../README.md).*

The lectures take one topic at a time: framing, data, features, models, deployment, monitoring, infrastructure, ethics. Real systems need all of them at once, and the hard part is how they pull against each other. These four case studies follow one system each from the first question ("does this need ML?") to monitoring it in production.

Each company is fictional, and every number is illustrative. The numbers are chosen to be plausible and to make the arithmetic easy to check. They are not statistics about any real company.

## How to use them

1. **Read the scenario and the requirements, then stop.** Sketch your own design before reading on: the framing, the labels, the main features, the model, how you would evaluate it offline, how you would serve it, and what you would monitor.
2. **Read the rest and compare.** The case study is one reasonable design, not the only one. Where you disagree, write down what evidence would settle it.
3. **Answer the "Design it yourself" questions** at the end, then open the model answers.
4. **Follow the links back** to the lecture notes and notebooks for any idea that felt shaky.

Each case study has the same sections: scenario, requirements and constraints, problem framing, data and labels, features, model and baselines, offline evaluation, deployment and serving, monitoring and continual learning, responsible AI and risks, a trade-offs table, design questions, and the lectures referenced. Plan on about an hour each, longer if you design first.

## The case studies

| Case | Core challenge | Lectures it draws on most |
|:--|:--|:--|
| [1 · Real-time card fraud detection](01-real-time-fraud-detection.md) | Extreme class imbalance, labels that arrive weeks late, attackers who adapt, a 100 ms latency budget, and thresholds set by cost | 2, 3, 4, 5, 6, 7, 8 |
| [2 · Ranking a home feed](02-feed-ranking-and-recommendations.md) | Framing with decoupled objectives, degenerate feedback loops and position bias, online evaluation with A/B tests, interleaving and bandits, and freshness | 1, 2, 3, 7, 8 |
| [3 · Demand forecasting for a grocery chain](03-demand-forecasting.md) | Time-series features without leakage, time-based backtests, nightly batch prediction, seasonality and shift, retraining cadence and pipeline orchestration | 2, 4, 5, 6, 7, 8, 9 |
| [4 · Content moderation with LLMs and classifiers](04-llm-content-moderation.md) | LLM vs fine-tuned classifier on cost and latency, human-in-the-loop labeling, evaluation by slice, fairness across languages and dialects, and EU transparency rules | 3, 5, 6, 7, 10 |

Every case study touches all ten lectures in some way; the last column lists the ones it leans on hardest.

> [!NOTE]
> These case studies are new drafts, like the lecture notes, and have not yet been reviewed by the instructor. The regulatory sections describe the EU Digital Services Act and AI Act at a high level only. Laws change; check the current text before relying on any detail.
