# Model Deployment and Prediction Service

*Serving Predictions: Batch or Online, Cloud or Edge, Big or Compressed*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover what it takes to move a model from a notebook to users. They start with four common myths about deployment, then compare batch and online prediction, explain why training and serving pipelines drift apart, and work through the four main ways to compress a model. They end with the choice between cloud and edge, how models are compiled for different hardware, and running models in a browser. Read Chapter 7 of Chip Huyen's *Designing Machine Learning Systems* alongside them.

The notebook [`06-model-compression.ipynb`](../notebooks/06-model-compression.ipynb) goes with this lecture. It applies post-training int8 quantization, magnitude pruning and low-rank factorization to a small NumPy model and measures size against accuracy.

## 1 What Deployment Means

To **deploy** a model is to make it available to users or to other systems. A basic version is short: package the model and its dependencies in a container, run the container on a cloud platform, and expose an API endpoint that returns predictions. Other applications send requests to that endpoint.

Getting this working once is easy. The difficulty is scale and time: millions of users, millisecond latency budgets, uptime targets, and models that must be monitored and updated without interrupting service. When a separate team runs deployment, communication overhead grows, updates slow down and bugs get harder to trace.

There are two big design choices. Predictions can be served **online** (on request) or in **batch** (in advance). And the model can run in the **cloud** or on the **edge** (the user's device). Both choices shape what model you can use.

## 2 Four Deployment Myths

### 2.1 "You only deploy one or two models at a time"

Research usually focuses on one model. Real applications use many. A ride-sharing app needs models for demand, arrival time, pricing, fraud and churn, often one per country or region. That quickly reaches hundreds or thousands of models. Uber runs thousands. Booking.com reported about 150 customer-facing models in 2019. A 2021 Algorithmia survey found that 41% of large companies had more than 100 models in production.

### 2.2 "If we do nothing, model performance stays the same"

Software degrades over time ("bit rot") as its environment changes. ML models have an extra problem: **data distribution shift**, where production data drifts away from the training data. Accuracy is usually best just after training and declines afterward (Week 7).

### 2.3 "You won't need to update your models much"

Because models decay, you want to update them often. DevOps practice shows what is possible: in 2015, Etsy deployed about 50 times a day, Netflix thousands of times a day, and Amazon about every 11.7 seconds. Many ML teams still update monthly or quarterly. Leaders move faster: around 2020, Weibo updated some recommendation models every 10 minutes, and Alibaba and ByteDance iterated at similar speeds. The goal is to deploy model updates as quickly as you safely can.

### 2.4 "Most ML engineers don't need to worry about scale"

"Scale" might mean hundreds of queries per second or millions of users a month. In the 2019 Stack Overflow developer survey, more than half of respondents worked at companies with at least 100 employees. Most ML jobs are likely at such companies, and scalability is easier to design in than to retrofit.

## 3 Batch Prediction Versus Online Prediction

### 3.1 The two modes

**Batch prediction** (also called asynchronous or offline prediction) generates predictions on a schedule or trigger, stores them, and looks them up when needed. Examples: precomputed recommendations, nightly customer segmentation.

**Online prediction** (on-demand, real-time or synchronous) generates a prediction when a request arrives, typically through a REST API, while the user waits. Latency matters directly.

### 3.2 Batch and streaming features

**Batch features** are computed from historical data, often in a data warehouse. **Streaming features** are computed from recent events as they arrive. Batch prediction can use only batch features. Online prediction can use both. Using both is sometimes called **streaming prediction**.

Delivery-time estimation is the deck's example. A restaurant's average preparation time over the past month is a batch feature. The number of orders it has right now and the number of couriers nearby are streaming features. A good estimate needs both.

Systems often mix the two modes. A food-delivery app might use batch prediction to rank restaurants, since there are many restaurants and the ranking changes slowly, and online prediction to suggest dishes once a user opens a restaurant's page.

### 3.3 Why batch prediction wastes work

Batch prediction must guess in advance whom to predict for. Grubhub's 2020 numbers illustrate the waste: about 31 million users, of whom about 622,000 placed an order on a given day. Precomputing recommendations for everyone each day would mean that only $622{,}000 / 31{,}000{,}000 \approx 2\%$ of predictions were used. About 98% of the compute would be wasted. Online prediction only spends compute on users who show up.

Batch prediction has other limits:

- **It cannot react to change.** If someone who watches horror films starts watching comedies tonight, batch recommendations stay horror-heavy until the next batch run.
- **You must know the inputs in advance.** Translation cannot precompute every possible sentence.
- **Some decisions cannot wait.** High-frequency trading, autonomous driving and fraud detection at the moment of payment need a prediction now.

Batch prediction still suits inputs that are known in advance and change slowly, and a precomputed lookup is fast even when the model is slow.

### 3.4 Moving toward online prediction

Faster hardware and better algorithms are making online prediction cheaper, and many companies are moving toward it. That needs a real-time feature pipeline and models fast enough for the latency budget.

## 4 Unifying the Batch and Streaming Pipelines

Historically, ML ran on batch systems such as MapReduce and Spark. Online prediction added streaming systems alongside them. Many teams ended up with two pipelines: a **batch pipeline for training** and a **streaming pipeline for inference**.

Take arrival-time prediction in a navigation app. One feature is the average speed of all cars on the user's route over the last 5 minutes. To train, you compute this feature from last month's data in batch, over dataframes. At inference time, you compute it live from a sliding window over a stream of GPS events.

These are two implementations of the same feature, often written by different teams in different languages. They drift apart. Common bugs include features computed slightly differently in training and serving, and changes made in one pipeline but not the other. The model then sees different inputs in production than it saw in training. This is often called **training-serving skew**.

Fixes include sharing one feature-extraction library between the pipelines, code review across the teams, integration tests that compare the two outputs, and monitoring features in production. A stronger fix is to use one engine for both. Uber and Weibo rebuilt their infrastructure around stream processors such as Apache Flink so that the same code computes features for training and serving. **Feature stores** help by holding feature definitions and values in one place for both uses.

> [!NOTE]
> **Key idea**
>
> A feature must be computed the same way at training time and at prediction time. Two pipelines that compute the "same" feature will drift apart unless something forces them to stay identical.

## 5 Model Compression

### 5.1 Why compress

For online prediction and edge deployment, a model must be fast and small. There are three levers: make inference itself faster (better kernels, compilers), use faster hardware, or make the model smaller. **Model compression** is the third lever. By April 2022 there were 168 open-source projects on model compression, a sign of how active the area is. The four main methods are low-rank factorization, knowledge distillation, pruning and quantization.

### 5.2 Low-rank factorization

The idea: replace a large weight tensor with a product of smaller ones. Many weight matrices have redundant structure, so a low-rank approximation keeps most of what matters.

For a dense layer with an $m \times n$ weight matrix $W$, approximate $W \approx UV$ with $U$ of size $m \times r$ and $V$ of size $r \times n$. The parameter count drops from $mn$ to $r(m + n)$. For a $1024 \times 1024$ layer with $r = 64$, that is from 1,048,576 to $64 \times 2{,}048 = 131{,}072$, an 8 times reduction. The truncated singular value decomposition gives the best rank-$r$ approximation in the least-squares sense.

For convolutional networks, the analogous idea is **compact convolutional filters**: replace large filters with smaller or factored ones.

**SqueezeNet** (Iandola et al., 2016) reached AlexNet-level accuracy on ImageNet with 50 times fewer parameters, largely by replacing many $3 \times 3$ filters with $1 \times 1$ filters.

**MobileNets** (Howard et al., 2017) split a standard convolution into two steps. A **depthwise** convolution applies one $D_K \times D_K$ filter to each input channel separately. A **pointwise** ($1 \times 1$) convolution then mixes the channels. With $M$ input channels, $N$ output channels and a $D_F \times D_F$ feature map, the costs in multiply-adds are:

$$
\text{standard} = D_K^2 \, M N D_F^2, \qquad \text{separable} = D_K^2 \, M D_F^2 + M N D_F^2
$$

Dividing gives

$$
\frac{\text{separable}}{\text{standard}} = \frac{1}{N} + \frac{1}{D_K^2}
$$

With $3 \times 3$ kernels the second term is $1/9$, so the reduction approaches 9 times when $N$ is large. A worked case: $M = N = 256$, $D_K = 3$, $D_F = 14$. The standard convolution costs $9 \times 256 \times 256 \times 196 = 115{,}605{,}504$ multiply-adds. The separable version costs $451{,}584 + 12{,}845{,}056 = 13{,}296{,}640$. The ratio is about 8.7, matching $1/(1/256 + 1/9) \approx 8.7$. Parameters shrink by the same factor (589,824 to 67,840).

Factored designs are specific to layer types and take expertise to design.

### 5.3 Knowledge distillation

In **knowledge distillation**, a small **student** model is trained to imitate a large **teacher** model (or an ensemble). The student learns from the teacher's output probabilities, which carry more information than hard labels: they show which wrong answers the teacher considered close.

**DistilBERT** (Sanh et al., 2019) is the best-known example. It is 40% smaller than BERT and 60% faster at inference, and it keeps 97% of BERT's language-understanding performance on the GLUE benchmark.

Distillation works across architectures; a transformer teacher could in principle train a random-forest student. With a pretrained teacher available, the student needs less data and training. But distillation is less used in production than the other methods, for two reasons. If no teacher exists, you must train one first, which costs more data and time than training the small model alone. Results are sensitive to the task and the choice of architectures.

### 5.4 Pruning

**Pruning** began as a way to remove unhelpful branches from decision trees. In neural networks it takes two forms:

- **Node pruning** removes whole neurons or channels. The architecture shrinks, and so does the parameter count.
- **Parameter pruning** sets the least important weights to zero. The architecture and the parameter count stay the same, but the number of nonzero weights falls.

The simplest rule is **magnitude pruning**: zero the weights with the smallest absolute values. For the weights $(0.9, -0.05, 0.3, 0.01, -0.6, 0.02)$, pruning 50% zeros $-0.05$, $0.01$ and $0.02$, leaving $(0.9, 0, 0.3, 0, -0.6, 0)$. Usually the model is fine-tuned afterward to recover accuracy.

The resulting **sparsity** can cut storage and speed up inference, with two caveats. A sparse matrix must store the positions of its nonzeros, so 50% sparsity saves less than half the memory. And general hardware only runs faster with sparse weights when the sparsity has structure (whole channels or regular patterns) or is very high.

Its value is debated. Liu et al. (2019) found that, for several methods, training the pruned *architecture* from scratch did as well as keeping the surviving weights, which suggests the main value of pruning is as an architecture search. Zhu and Gupta (2017) found that a large model pruned to be sparse beat a small dense model with the same number of nonzero parameters. Pruning can also introduce bias: compressed models can lose accuracy unevenly, doing worse on rare classes or underrepresented groups while overall accuracy barely changes (Hooker et al., 2019).

### 5.5 Quantization

**Quantization** stores numbers with fewer bits. It is the most widely used compression method, because it is general and well supported.

The memory arithmetic is simple. A model with 100 million parameters:

| Precision | Bytes per parameter | Model size |
|---|---|---|
| fp32 (single precision) | 4 | 400 MB |
| fp16 (half precision) | 2 | 200 MB |
| int8 (fixed point) | 1 | 100 MB |
| 1-bit (binary weights) | 1/8 | 12.5 MB |

**Binary-weight networks** such as BinaryConnect and XNOR-Net use one bit per weight. Xnor.ai, a startup built on this idea, was reported to have been acquired by Apple in 2020 for about 200 million US dollars.

**Affine int8 quantization** maps a real range $[x_{\min}, x_{\max}]$ to the 256 integers 0 to 255 using a **scale** $s$ and a **zero point** $z$:

$$
q = \text{round}\left(\frac{x}{s}\right) + z, \qquad s = \frac{x_{\max} - x_{\min}}{255}, \qquad z = \text{round}\left(-\frac{x_{\min}}{s}\right)
$$

and maps back with $\hat{x} = s(q - z)$. (Values outside the range are clipped to 0 or 255.) The zero point ensures that the real value 0 is represented exactly, which matters for padding and for zeroed weights.

A worked example. Suppose a layer's weights lie in $[-1.00, 1.55]$. Then $s = 2.55/255 = 0.01$ and $z = \text{round}(1.00/0.01) = 100$. The weight $x = 0.4237$ becomes $q = \text{round}(42.37) + 100 = 142$. Dequantizing gives $\hat{x} = 0.01 \times (142 - 100) = 0.42$. The error, 0.0037, is within the maximum rounding error of $s/2 = 0.005$.

Benefits: less memory, faster low-precision arithmetic, larger batches. Costs: fewer representable values, rounding error and overflow risk. One outlier weight stretches the range and coarsens the grid for all others.

There are two ways to apply it:

- **Post-training quantization** (PTQ) quantizes a model trained in full precision. It needs little or no retraining and is the most common in industry. Frameworks such as TensorFlow Lite, PyTorch Mobile and TensorRT do it in a few lines.
- **Quantization-aware training** (QAT) simulates low precision during training so the model learns to tolerate it. It usually recovers more accuracy at low bit widths.

Low precision is now common in training too. NVIDIA Tensor Cores support **mixed-precision training**, which computes in fp16 while keeping a master copy of weights in fp32. Google promotes **bfloat16** on its TPUs, a 16-bit format that keeps fp32's exponent range with less precision. Many edge devices support only fixed-point inference.

> [!TIP]
> When a model is too big or too slow, try post-training int8 quantization first. It is cheap to try and often costs little accuracy. Measure accuracy on your own validation set, including key slices, before and after.

## 6 ML on the Cloud and on the Edge

**Cloud** deployment runs the model in a data center that scales on demand and is maintained by the provider. Its costs are money (compute, storage and data transfer add up), network latency, and privacy risk, since user data is sent to and stored on central servers.

**Edge** deployment runs the model on the device: a phone, a car, a sensor in a mine. It works without a network connection, responds without a round trip, and keeps data on the device, which reduces exposure. Its costs are limited memory, compute and power, and the work of managing and updating models on many different devices.

Hardware is being designed for ML, such as Apple's Neural Engine and many low-power startup chips. The deck cites a forecast that edge devices would be everywhere by 2025, across sectors from healthcare to automotive. Treat that as a forecast made a few years earlier, not a measured result.

## 7 Compiling and Optimizing Models for Hardware

### 7.1 Why frameworks and hardware do not just work together

Running a model on a given chip needs support from both the framework and the hardware vendor, much as an application needs support from an operating system. When TPUs became publicly available, they supported TensorFlow but not PyTorch; PyTorch support came later through a separate effort.

The hardware differs at the level of basic operations. A CPU's primitive is the scalar, a GPU's is the one-dimensional vector, and a TPU's is the two-dimensional tensor. A convolution is executed very differently on each. Memory layouts, cache sizes and buffer sizes differ as well. Mapping every operator of every framework to every chip by hand does not scale.

### 7.2 Intermediate representations and lowering

Compilers solve this with **intermediate representations** (IRs). Each framework translates its model into a shared IR, and each hardware backend generates code from that IR. Supporting a new chip then means writing one backend, not one per framework.

Compilation proceeds by **lowering**: from a **high-level IR**, which is the model's **computation graph** (the operations and the data flowing between them), to **low-level IRs** closer to the hardware, and finally to machine code. TensorFlow 1.x built static graphs before running; PyTorch builds dynamic graphs as the code runs.

### 7.3 Common optimizations

Local optimizations work on one operator or a small group:

- **Vectorization**: process several data elements with one instruction (SIMD, single instruction multiple data). Compilers can often do this automatically for loops.
- **Parallelization**: split work across cores, either by running different tasks at once or by splitting the data.
- **Loop tiling** (blocking): reorder loops to work on blocks that fit in cache, so data is reused before it is evicted.
- **Operator fusion**: merge several operations, such as a convolution, a bias add and a ReLU, into one kernel, so intermediate results never leave fast memory.

These exploit **locality**: data used together stored together (spatial) and reused soon after loading (temporal). Global optimizations work on the whole graph.

### 7.4 Using ML to optimize ML

Hand-written rules are often suboptimal and slow to adapt. Vendors tune popular models such as ResNet-50, so a new architecture may run slowly at first.

In principle you could try every way of executing the graph and keep the fastest, but there are far too many. Instead, **autoTVM**, part of the TVM compiler (Chen et al., 2018), trains a **cost model** to predict how fast each candidate will run on the target hardware, measures only the promising ones, and updates the cost model with each measurement. It works on subgraphs of the computation graph, not only single operators, and the best results for each subgraph are combined.

By contrast, cuDNN's autotuning mode (for example `torch.backends.cudnn.benchmark = True` in PyTorch) tries several algorithms only for convolution operators and picks the fastest.

The trade-off is time: an ML-based compiler can take hours to tune a model. The result can be cached and reused, so it suits a final production model on a fixed target device.

## 8 ML in Browsers

Running a model in the browser decouples it from the device: the same model runs on a laptop or an Android phone. JavaScript libraries exist, including TensorFlow.js, Synaptic and Brain.js, but JavaScript is slow for heavy numeric work.

**WebAssembly** (WASM) is a binary instruction format for a stack-based virtual machine that runs in all major browsers. Code written in languages such as C++ or Rust can be compiled to WASM and run much faster than equivalent JavaScript, while still interacting with the page through JavaScript.

WASM is still slower than native code. A 2019 study (Jangda et al.) found WASM code ran on average about 45% slower than native in Firefox and 55% slower in Chrome. It also cannot use all hardware features, so GPU-heavy models do not run as well as native apps. WASM is worth considering when cross-device reach matters more than peak speed. (The WASM material goes beyond the textbook.)

## 9 Summary

- **Online prediction** responds to fresh data but must meet a latency budget. **Batch prediction** avoids that budget but cannot react to new inputs and wastes work on predictions no one requests.
- **Training-serving skew** comes from computing the same feature in two pipelines. Share code, or use one engine.
- **Compression**: low-rank factorization, distillation, pruning and quantization. Quantization is the most widely used: 100 million parameters take 400 MB in fp32, 200 MB in fp16 and 100 MB in int8.
- **Cloud inference** is powerful but costs money and latency. **Edge inference** is fast and private but limited by hardware.
- **Compilers** with IRs and ML-guided search map models efficiently onto diverse hardware.
- Deployment is not the end. Models must be monitored and updated, which is the topic of Week 7.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media. Chapter 7, "Model Deployment and Prediction Service."
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. [arXiv:1704.04861](https://arxiv.org/abs/1704.04861)
- Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *Proceedings of CVPR 2018*. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)
- Chen, T., et al. (2018). TVM: An automated end-to-end optimizing compiler for deep learning. *Proceedings of OSDI 2018*. [arXiv:1802.04799](https://arxiv.org/abs/1802.04799)
