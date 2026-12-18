# Overview of AI Systems

*What machine learning is, when to use it, and why production ML is a systems problem*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover the first week of the course. We define machine learning (ML), list the conditions under which it is the right tool, survey consumer and enterprise use cases, and then compare ML in research with ML in production. We close by arguing that an ML product is a system of many parts, of which the model is a small one. Read Chapter 1 of Chip Huyen's *Designing Machine Learning Systems* (O'Reilly, 2022) alongside these notes, and skim the opening pages of Chapter 2.

The notebook [`01-when-to-use-ml.ipynb`](../notebooks/01-when-to-use-ml.ipynb) goes with this lecture. It compares a hand-written rule with a learned model, draws learning curves, and shows what each does when the pattern changes.

## 1 Course Goals

The course uses tools, but it is not about tools. Frameworks, cloud services and vendors change every year. The goal is to learn approaches to problem solving that stay useful after the tools change: how to frame a problem, how to judge trade-offs, and how to evaluate a new tool against your own use case.

Many practical questions have the same honest answer: *it depends*. Which model should I use? How often should I retrain? How do I detect that the data has shifted? Should predictions run in batch or online? The course teaches you what the answer depends on. It takes a holistic view: the components of an ML system, the goals of the people who build and pay for it, and case studies.

## 2 What Is Machine Learning?

### 2.1 Two classic definitions

Two definitions are widely quoted. The first is usually attributed to Arthur Samuel (1959): ML is the field of study that gives computers the ability to learn without being explicitly programmed. (The exact sentence does not appear in Samuel's 1959 checkers paper, but it summarizes his work well.) The second is from Tom Mitchell's textbook *Machine Learning* (1997):

> A computer program is said to learn from experience $E$ with respect to some class of tasks $T$ and performance measure $P$, if its performance at tasks in $T$, as measured by $P$, improves with experience $E$.

The book was published in 1997 (the original classroom slide said 1998; the deck here is corrected).

Mitchell's version is useful because it forces you to name three things. For a spam filter, $T$ is labeling emails as spam or not, $P$ is the fraction labeled correctly, and $E$ is a set of emails that users have already marked. If you cannot name all three for your problem, you are not ready to build a model.

### 2.2 Models and learning algorithms

A **model** is a mathematical or computational representation of some real process. In ML, the model stores what was learned from data, in the form of parameters, and uses it to make predictions on new inputs.

The deck names three families of learning algorithms:

- **Supervised learning** learns from labeled pairs $(x, y)$.
- **Unsupervised learning** finds structure in inputs $x$ with no labels, for example clusters.
- **Semi-supervised learning** combines a small labeled set with a large unlabeled one (Week 3 returns to this).

In supervised learning we assume there is a function $y = f(x)$ that maps inputs to outputs. Given a training set $\{(x_1, y_1), \dots, (x_N, y_N)\}$, we choose $f$ from some family of functions to minimize the average prediction error on the training set:

$$
\hat{f} = \arg\min_{f} \frac{1}{N}\sum_{i=1}^{N} L\left(f(x_i), y_i\right) ,
$$

where $L$ is a **loss function** that measures how wrong one prediction is. At test time we apply $\hat{f}$ to an input it has never seen. In the slide's image example, $f$ maps the features of a picture to the label "apple", "tomato" or "cow".

### 2.3 The workflow

The deck lists five stages:

1. **Data collection.** Gather inputs, and labels if the task is supervised.
2. **Training.** Adjust the model's parameters to reduce the loss, usually by an iterative optimizer such as gradient descent.
3. **Validation.** Measure performance on held-out data to check that the model generalizes rather than memorizes. Validation scores also guide choices such as model size.
4. **Testing.** Measure performance once more on a separate test set that played no part in any choice. This gives an honest estimate of performance on unseen data.
5. **Inference.** Use the trained model to make predictions on new data.

The split between validation and test matters. If you pick the model with the best validation score out of fifty candidates, that score is optimistic, because you selected on it. The test set is untouched by selection, so its score is not biased that way.

The deck also lists common model types, from linear regression and decision trees to transformers. The choice among them is one decision among many, and often not the most important one.

## 3 When to Use Machine Learning

Huyen gives a working definition: *ML is an approach to learn complex patterns from existing data and use these patterns to make predictions on unseen data.* Each phrase in it is a condition. If one fails, ML is probably the wrong tool.

### 3.1 The core conditions

- **The system can learn.** A relational database stores relationships you state explicitly. It cannot discover them, so it is not an ML system. To learn, a system needs something to learn from, which is usually data. To predict Airbnb rental prices, for example, you need many listings with their features (size, rooms, neighborhood, rating) and their prices.
- **There are patterns, and they are complex.** If there is no pattern, there is nothing to learn. If the pattern is simple enough to write down, write it down. ML pays off when the pattern exists but is too complex to specify by hand. Note that a pattern may exist and still be beyond your data or your algorithm.
- **Data exists.** You cannot learn tax liability without tax and income data. **Zero-shot learning** (predicting on a task with no task data, thanks to training on related tasks) and **continual learning** (deploying first and learning from production traffic) still need data; they get it elsewhere or later.
- **It is a predictive problem.** ML outputs predictions. "Predict" need not mean the future. Any question can be framed as "what would the answer to this be?", whether it concerns the future, the present or the past. ML is most attractive when you benefit from many cheap, approximate answers.
- **Unseen data shares patterns with the training data.** Formally, the training data and the production data should come from similar distributions. A model of app downloads trained on 2008 data will do poorly on 2020 traffic. We never know the production distribution in advance, so we assume tomorrow will look like today and then monitor that assumption (later weeks cover distribution shift).

### 3.2 Conditions that make ML more useful

- **The task is repetitive.** People learn from a few examples. Most ML algorithms need many. A repetitive task shows the model the same pattern many times.
- **Wrong predictions are cheap.** Recommender systems are a large ML use case partly because a bad recommendation costs little: the user just does not click. When a mistake can be catastrophic, as in self-driving cars, ML can still be justified if, on average, the benefit of correct predictions outweighs the cost of the wrong ones.
- **It is at scale.** ML's up-front cost in data, compute and people is easier to justify over many predictions. An election forecast looks like one prediction every four years but may be updated hourly.
- **The patterns keep changing.** Hand-written rules go stale when tastes, technology or adversaries change. A spam filter's rules today will miss tomorrow's spam. An ML model can be retrained on new data without anyone having to work out exactly what changed.

> [!NOTE]
> **Worked example: why scale matters**
>
> A support team receives 5,000 tickets a day. Each is read and routed by hand, taking about 2 minutes. A routing model that handles them automatically saves $5{,}000 \times 2 = 10{,}000$ minutes a day, about 167 hours, or the work of roughly 20 people on 8-hour shifts. If the team received 20 tickets a day, the same model would save about 40 minutes a day and would not repay the cost of building, deploying and monitoring it.

### 3.3 When not to use ML

The deck gives three reasons to say no: the use is **unethical**, a **simpler solution** works, or the solution is **not cost-effective**. A useful habit is to build the simplest non-ML baseline first, such as a rule, a lookup or a heuristic. It tells you how much ML must improve to be worth it. Sometimes the right answer is in between: ML handles one part of the problem and rules handle the rest.

> [!TIP]
> **Design rule**
>
> Do not treat ML as a hammer looking for a nail. Write down the task, the data you have, the cost of a wrong prediction and the volume of predictions before you choose a model.

## 4 Consumer and Enterprise Use Cases

### 4.1 Consumer AI

Consumer applications reach individuals directly, usually at home, and a mistake usually affects one household. Examples are recommenders (Amazon, Netflix, YouTube, TikTok) and assistive tools (predictive typing, translation, voice assistants).

### 4.2 Enterprise AI

Enterprise applications usually have **stricter** accuracy requirements, because errors affect money or safety at scale, and **more forgiving** latency: a fraud review can take seconds where a search page cannot. Decisions are made by professionals with many stakeholders. Most ML deployments are in enterprises, even though consumer apps are more visible.

### 4.3 Common enterprise use cases

- **Fraud and anomaly detection.** Learn from past fraud to flag new transactions; flag unusual behavior in logistics, network traffic or malware.
- **Price optimization.** Choose a price that maximizes margin, revenue or growth, in markets with many transactions and fluctuating demand (ads, flights, hotels, ride-sharing).
- **Demand forecasting.** Predict demand to set budgets, stock and staffing, so a grocery store neither runs out nor lets food spoil.
- **Customer acquisition.** Acquiring customers is expensive. The deck quotes figures that Huyen reports as of 2019: about 86.61 US dollars on average for an app to acquire a user who makes an in-app purchase, and an estimated 158 US dollars per rider for Lyft (an outside analyst's 2019 estimate, not a figure Lyft reported). Treat these as illustrative of the order of magnitude, not as current values. ML can lower acquisition cost by finding likely customers, targeting ads and timing discounts.
- **Churn prediction.** Predict which customers are about to leave so you can act first. A widely cited estimate is that acquiring a new customer costs 5 to 25 times as much as keeping an existing one. The same idea applies to employee attrition.
- **Support ticket routing** and **brand monitoring** (sentiment analysis of mentions, explicit or implicit, such as "the search giant").
- **Healthcare.** Models can help detect skin cancer or diabetes. Because accuracy and privacy requirements are strict, they usually assist clinicians through a provider.

## 5 ML in Research vs. ML in Production

The deck's comparison table is an image. Its summary slide names the five dimensions it covers, which follow Huyen's Chapter 1: stakeholder requirements, computational priorities, data, fairness, and interpretability. We take them in turn.

### 5.1 Stakeholders and objectives

In research, people usually agree on one objective: model performance on a benchmark. To gain a fraction of a percent, researchers may use techniques, such as large ensembles, that make a model too slow or complex to deploy.

In production, many people have a stake, and they want different things. The deck lists ML engineers, sales, product, the ML platform team and the CEO. The engineers want the most accurate model. Sales wants the model that brings in the most revenue. Product wants fast responses, because latency loses users. The platform team wants a model that is easy to update and scale. The CEO wants margins and growth.

The deck makes the conflict concrete. Model A recommends the items a user is most likely to click. Model B recommends the items that will earn the company the most money. These can be very different lists. Which should be deployed? There is no technical answer; it is a business decision. Week 2 shows one way to keep the decision adjustable: train separate models for the separate objectives and combine their scores with weights.

### 5.2 Computational priorities

People new to production tend to focus on model development and neglect deployment and maintenance. The two phases have different bottlenecks.

During development you train many models, each making many passes over the training data, while validation sets are small. **Training is the bottleneck.** After deployment the model's job is to make predictions, so **inference is the bottleneck**. Research tends to optimize for fast training and high **throughput** (queries processed per unit time). Production tends to optimize for low **latency** (time from receiving a query to returning a result).

The two can pull against each other. Batching queries usually raises throughput but makes each query wait.

> [!NOTE]
> **Worked example: throughput vs. latency**
>
> A server answers one query in 20 ms. Processing queries one at a time, it handles $1 / 0.020 = 50$ queries per second, and each user waits 20 ms. If it instead waits for 10 queries and processes them together in 100 ms, throughput rises to $10 / 0.100 = 100$ queries per second. But each query now waits at least 100 ms, plus the time spent waiting for the batch to fill. Throughput doubled; latency at least quintupled.

Latency is a distribution, so report percentiles (50th, 90th, 99th) rather than the mean, which hides the slowest requests.

### 5.3 Data

Research datasets are clean, static and well studied, so methods can be compared on them. Production data is noisy, often unstructured, constantly shifting and biased in ways you do not know. Labels may be sparse, imbalanced or wrong, business changes can force relabeling, and user data brings privacy rules.

### 5.4 Fairness

In research, a model is not yet used on people, so fairness is easy to postpone. By the time the model is in production, postponing is too late. There is also no shared "state of the art" for fairness the way there is for accuracy, so there is little pressure to report it.

The deck's examples are familiar. A loan model can penalize applicants through their zip code, which carries information about income and race. A résumé-ranking model can penalize names. A mortgage rate that depends on credit scores can carry existing inequality forward. Responsible AI returns later in the course.

### 5.5 Interpretability

In 2020 Geoffrey Hinton posed a question online: if you had cancer, would you want a black-box AI surgeon with a 90% cure rate to be illegal, when the alternative is a human surgeon with an 80% cure rate? The question is meant to provoke. Most people use a microwave without knowing how it works, but feel differently about a system that decides something important about their lives.

Research is mostly judged on one metric, so researchers have little reason to work on interpretability. In industry it is often a requirement. Users and regulators want to know why a decision was made, and engineers need to understand a model's behavior to debug it.

> [!NOTE]
> **Key idea**
>
> Research ML optimizes one metric on a fixed dataset. Production ML must satisfy several stakeholders, run fast at inference time, cope with messy and changing data, and answer for fairness and interpretability.

## 6 ML Systems vs. Traditional Software

If ML is software, why not reuse the tools of software engineering? Many of them carry over, but ML adds new problems.

### 6.1 Code plus data

Traditional software aims at **separation of concerns**: code and data are kept apart, and the code's behavior is specified by the code. An ML system is part code, part data, and part **artifacts** (trained models, feature definitions) created from both. Its behavior depends on the data it was trained on. The deck's look-up table comparison makes the point: a table returns exactly what was stored, while a model returns what it inferred from what was stored, including for inputs it never saw.

Over the past decade, the applications with the most and best data have tended to win. Many companies now put more effort into their data than into their algorithms. Because data changes quickly, ML applications need faster development and deployment cycles than most software.

### 6.2 Versioning and testing data

In traditional software you test and version code. In ML you must also test and version data, which is harder. How do you version a dataset of many terabytes? How do you know whether a sample is good or bad for your model? Not all samples are equally valuable; some help the model much more than others, and a few bad ones can do real harm. (Data poisoning, the deliberate insertion of harmful samples, is one way this goes wrong.)

### 6.3 Model size

As of 2022, models with billions of parameters were common. At 4 bytes per 32-bit parameter, a 1-billion-parameter model needs about 4 GB just for its weights, which is hard to deploy on phones. It must also be fast: an autocomplete model slower than your typing is useless.

### 6.4 Monitoring and debugging

As models grow more complex and less transparent, it becomes harder to know what went wrong, or even that something went wrong. Week 2 discusses silent failures.

### 6.5 The transformer story

When BERT appeared in 2018, many saw it as too large and slow to be practical. BERT-large has about 340 million parameters, about 1.35 GB at 4 bytes each. Within about two years, BERT or its variants served almost every English query on Google Search, and transformers spread to vision and speech. Today's impractical model may be tomorrow's default, so build infrastructure that can absorb change.

## 7 Why It Is a System

### 7.1 Hidden technical debt

The deck's component diagram comes from Sculley et al. (2015), "Hidden Technical Debt in Machine Learning Systems". Its central figure shows the ML code as a small box surrounded by much larger ones: configuration, data collection, feature extraction, data verification, machine resource management, analysis tools, process management, serving infrastructure and monitoring.

**Technical debt** is the future cost of shortcuts taken now. The paper argues that ML systems collect debt in ways ordinary code does not:

- **Entanglement.** Changing any input feature can change how the model uses every other feature. The authors call this CACE: *Changing Anything Changes Everything*.
- **Glue code and pipeline jungles.** Much of the code exists only to move data in and out of general-purpose packages, or to join and transform data through steps that grew without a design.
- **Undeclared consumers.** Other systems quietly start using a model's outputs, so a change to the model breaks them.
- **Feedback loops.** A model's predictions influence the data it will later be trained on, as when a recommender shapes what users click.
- **Configuration debt.** Configuration grows large and is rarely tested as carefully as code.

### 7.2 Systems thinking

A production system must handle data, training, A/B testing, the path to production, scaling, telemetry and monitoring; each is a subsystem with its own design choices.

**Systems thinking** means understanding something through its wholes and the relationships among its parts, rather than by breaking it into parts and studying each alone. For ML this means asking how data, features, models, serving and users interact. A model that scores well in isolation can make the whole system worse, for example by creating a feedback loop or by being too slow for the product.

> [!WARNING]
> **Pitfall**
>
> Most effort in a first ML project goes into the model. Most failures in production come from somewhere else: data pipelines, feature mismatches between training and serving, missing monitoring, or a misunderstood business goal.

## 8 Summary

1. **ML learns complex patterns from existing data to predict on unseen data.** Name the task $T$, measure $P$ and experience $E$.
2. **Use ML** for learnable, complex, predictive problems with data that resembles production. It pays more when tasks repeat, errors are cheap, volume is high and patterns change. Do not use it when it is unethical, a simpler solution works, or it does not pay.
3. **Research and production differ** in stakeholders, computational priorities, data, fairness and interpretability.
4. **ML systems differ from traditional software**: behavior depends on data, data must be versioned, models are large, and failures are hard to see.
5. **The model is a small part of the system**, and much hidden debt lies elsewhere (Sculley et al. 2015).

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 1, "Overview of Machine Learning Systems", and the opening of Chapter 2.
- Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28* (NeurIPS 2015), 2503–2511.
- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Amershi, S., Begel, A., Bird, C., DeLine, R., Gall, H., Kamar, E., Nagappan, N., Nushi, B., & Zimmermann, T. (2019). Software engineering for machine learning: A case study. *Proceedings of ICSE-SEIP 2019*, 291–300.
