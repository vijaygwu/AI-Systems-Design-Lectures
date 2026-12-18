# Infrastructure and Tooling for MLOps

*Storage, compute, dev environments, workflow tools and ML platforms*

Dr. Vijay Raghavan

> [!WARNING]
> Draft notes written from the lecture slides. Fact-checked against sources in December 2026; not yet reviewed by the instructor.

These notes cover the infrastructure underneath an ML system: where data lives and computation runs, how engineers write and ship code, how workloads are scheduled, and the shared platform tools (model stores, feature stores) that teams build or buy. Several code samples on the slides contain errors; the notes show corrected versions and say what changed. Read Chapter 10 of Huyen, *Designing Machine Learning Systems*, alongside these notes.

The notebook [`09-pipelines-and-infrastructure.ipynb`](../notebooks/09-pipelines-and-infrastructure.ipynb) goes with this lecture. It builds a small DAG runner with caching and retries, finds the cost-optimal checkpoint interval for spot instances, and models batch size against GPU utilization.

## 1 Why Infrastructure Matters

ML systems are complex. Good infrastructure automates routine work, speeds up development, and removes whole classes of bugs. Bad infrastructure makes every project rebuild the same plumbing.

How much you need depends on scale. A team running ad hoc analysis needs little. A self-driving car company or a web-scale search engine needs specialized infrastructure, and some of what such companies build later becomes public tools (Kubernetes grew out of Google's internal systems). Most companies sit in the middle: ordinary ML applications at a **reasonable scale**. This lecture is aimed at them.

The deck splits ML infrastructure into four layers:

1. **Storage and compute**: where data is kept and where workloads run.
2. **Resource management**: tools that schedule and orchestrate workloads, such as Airflow, Kubeflow and Metaflow.
3. **ML platform**: shared tools such as model stores, feature stores and monitoring; SageMaker and MLflow are examples.
4. **Development environment**: where code is written, versioned, tested and experiments are tracked.

The layers closest to the hardware are the most standardized and the most likely to be bought. The layers closest to the data scientist vary most between companies.

## 2 Storage and Compute

### 2.1 Storage

The storage layer holds the data, on hard disks (HDD) or solid-state drives (SSD), in one place or spread across many, on premises or in the cloud. Cloud storage has become the default because it is cheap and scales easily.

### 2.2 Compute and compute units

The compute layer is all the computing resources a company can use. It can be divided into **compute units** that run at the same time. A CPU core with several hardware threads gives several units. Units can be short-lived, such as a single AWS Step Functions task, or long-lived, such as a virtual machine. Systems like Spark, Ray and Kubernetes use their own units: jobs, tasks and **pods** (Kubernetes's smallest deployable unit).

A compute unit is described by two numbers:

- **Memory**: how much data fits at once, in gigabytes. More memory costs more.
- **Speed**: often given in **FLOPS**, floating-point operations per second. People disagree about what counts as one operation, and peak FLOPS is rarely reached.

**Utilization** is the share of peak speed a job actually achieves. *Worked example.* A chip has a peak of $10^{14}$ FLOPS. A training step needs $3 \times 10^{15}$ floating-point operations and takes 100 seconds. It achieves $3 \times 10^{15} / 100 = 3 \times 10^{13}$ FLOPS, which is 30% utilization. Low utilization often means the chip is waiting for data, which is why input/output bandwidth matters as much as raw speed. Benchmarks such as **MLPerf** measure how long real tasks (training a model to a target accuracy, serving predictions) take, which is more useful than peak FLOPS.

A simpler measure is the number of cores. On AWS, a **vCPU** is roughly one hyperthread, which is half a physical core on most instance types. So an instance with 128 vCPUs has about 64 physical cores.

### 2.3 Cloud compute

Compute, like storage, has become a commodity. Instead of building data centers, companies rent compute from AWS, Azure or GCP and pay for what they use. This suits ML well: development workloads are **bursty** (a big training run, then nothing for days), while production workloads are steadier.

Cloud compute is **elastic** but not unlimited. Providers set quotas, and the largest machine is still finite. When Huyen wrote the book, AWS's largest instance type, X1e, had 128 vCPUs and almost 4 TB of memory; larger types exist now. The deck shows GPU and TPU instances from AWS and GCP as of February 2022; prices and models change often. Cheap options such as **spot instances**, spare capacity that the provider can take back at short notice, save money but need jobs that can survive interruption.

### 2.4 Cost, repatriation and multicloud

Synergy Research Group reported that in 2020, enterprise spending on cloud infrastructure services grew 35% while spending on data centers fell 6%.

The cloud is cheap to start with but can become expensive at scale, sometimes a large share of a company's cost of revenue. Some companies move workloads back to their own data centers, called **cloud repatriation**. Dropbox is the best-known example. Many companies use a **hybrid** approach: most work in the cloud, with growing investment in their own hardware.

Many companies also use more than one cloud. A 2019 Gartner survey found that 81% of organizations worked with two or more public cloud providers. Reasons include avoiding lock-in, using each provider's best service (a common ML pattern is training on GCP or Azure and serving on AWS), separate teams choosing different clouds, acquisitions, and startups whose cloud investor gave them credits. Moving data between clouds is slow and costly, so multicloud often happens by accident rather than by design.

## 3 The Development Environment

The **dev environment** is where engineers write code, run experiments and interact with production. It has three parts: the **IDE**, **versioning**, and **CI/CD** (continuous integration and deployment, which runs tests automatically before code reaches staging or production).

Huyen's view, which the deck repeats, is that most companies **underinvest** here. They have scalable production systems, but code reaches them through an ad hoc path. Improving the dev environment raises every engineer's productivity.

### 3.1 Setup

- **Versioning.** ML needs to version more than code: data, parameters, configurations and experiment results. Teams typically use a mix: Git for code, DVC for data, and Weights & Biases, Comet.ml or MLflow for experiments. The aim is to be able to reproduce any past run.
- **CI/CD.** GitHub Actions, CircleCI and similar tools run the test suite on every change.
- **IDEs and notebooks.** Native editors such as VS Code and Vim, or browser-based ones such as AWS Cloud9. **Notebooks** (Jupyter, Colab) mix code with plots, tables and images, which suits exploration and reviewing results.

Notebooks are **stateful**: variables persist after a cell runs. That lets you rerun only the failed step instead of reloading a large dataset. It also lets you run cells out of order, which can make results impossible to reproduce. Netflix made notebooks a core part of its data infrastructure, using **Papermill** (run one notebook many times with different parameters and collect the results) and **Commuter** (browse and share notebooks across the company). Separately, **nbdev** from fast.ai lets you write, document and test library code in notebooks.

### 3.2 Standardizing the dev environment

When each engineer has a different laptop, OS, Python version and package versions, bugs appear that only happen on one machine. Standardize: one Python version, and a `requirements.txt` (or lock file) that pins every package version.

The deck's motivating example is Apple's switch to M1 chips, which broke many local setups. A **cloud dev environment** solves this: everyone works on the same kind of cloud machine with the same tools. Options include AWS Cloud9, Amazon SageMaker Studio, or plain EC2 or GCP instances. Many engineers keep their own local IDE (such as VS Code) and connect to the cloud machine over SSH, so the environment is standard but the editor is their choice.

Common worries and answers:

- **Cost.** Shut idle instances down automatically and pick cheap instance types. *Illustrative numbers:* a USD 0.50-per-hour instance left on all month costs $0.50 \times 24 \times 30 = 360$ dollars; used 8 hours a day for 22 working days, it costs $0.50 \times 8 \times 22 = 88$ dollars.
- **Security.** Access can be revoked at once if a laptop is stolen, and proprietary data never sits on personal machines.
- **Support.** IT supports one environment instead of many.
- **Dev–prod parity.** If development runs on the same kind of machine as production, fewer bugs appear only after deployment.

### 3.3 From dev to prod: containers

Development machines are stable; production scales up and down with traffic. Every new production instance must get exactly the right environment, automatically. **Containers** do this.

With **Docker**, you write a **Dockerfile** listing the steps to build the environment (base OS, packages, code). Building it produces an **image**. Running an image produces a **container**. You can start from **base images** others have published, such as NVIDIA's TensorFlow image, and share images through **container registries** such as Docker Hub or Amazon ECR.

Different steps often need different dependencies or hardware. Featurization may need lots of CPU and memory; training needs GPUs. Putting them in separate containers avoids version conflicts and lets each run on the right machine. Managing many containers by hand is error-prone, so we use a **container orchestrator**, almost always **Kubernetes (K8s)**. It creates networks between containers, shares resources, restarts failed containers and scales them up and down.

## 4 Resource Management

Before the cloud, storage and compute were fixed, and giving one application more meant taking from another. Resource management meant squeezing the most out of fixed hardware.

In the cloud, resources are elastic, so the question becomes **cost**, not maximum use. Engineers' time is often more expensive than compute. If an extra machine saves an engineer a day, it is usually worth it. Automation may use more compute but saves engineering time.

### 4.1 Cron, schedulers and orchestrators

**Cron** runs a script at fixed times. It knows nothing about dependencies: if job B needs job A's output and A fails, cron still runs B.

ML workflows have dependencies. The deck's example:

1. Pull last week's data from the warehouse.
2. Extract features.
3. Train models A and B on the features.
4. Evaluate both on a test set.
5. Deploy A if it beats B; otherwise deploy B.

This forms a **DAG** (directed acyclic graph): steps are nodes, dependencies are edges, and there are no cycles.

A **scheduler** handles *when* jobs run. It understands DAGs, priority queues and user quotas; it waits for upstream jobs, retries failures and knows what resources each job needs. SLURM and Google's Borg are schedulers.

An **orchestrator** handles *where* jobs run. It provisions machines, places workloads on them and scales the pool. Kubernetes is the main example. Schedulers suit periodic batch jobs; orchestrators suit long-running services. In practice they are layered: a scheduler runs on top of an orchestrator (Spark on Kubernetes, AWS Batch on EKS). Workflow tools such as Airflow come with their own scheduler and run on an orchestrator.

### 4.2 A SLURM example

```bash
#!/bin/bash
#SBATCH -J JobName
#SBATCH --time=11:00:00        # maximum run time (wall-clock limit): 11 hours
#SBATCH --mem-per-cpu=4096     # memory per CPU, in MB (4 GB)
#SBATCH --cpus-per-task=4      # CPU cores per task
```

`--time` is the job's maximum run time, after which SLURM stops it. (The original classroom slide's comment said it was "when to start the job"; the deck here is corrected.) To ask for a start time, SLURM uses `--begin`. This job requests $4 \times 4096 = 16{,}384$ MB, or 16 GB, of memory in total.

## 5 Data Science Workflow Management

**Workflow managers** such as Airflow, Argo, Prefect, Kubeflow and Metaflow let you define a whole workflow, as Python or YAML, and run it with a built-in workflow-aware scheduler. Their goal is a smooth path from experiment to production.

### 5.1 Airflow

Airflow (released 2014) was among the first. It pioneered **configuration as code**: workflows are Python files. A short example, close to the slide's:

```python
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.providers.docker.operators.docker import DockerOperator

dag = DAG(
    "docker_sample",
    default_args={"retries": 1},
    schedule_interval=timedelta(minutes=10),
    start_date=datetime(2021, 1, 1),
    catchup=False,
)
t1 = BashOperator(task_id="print_date", bash_command="date", dag=dag)
t2 = BashOperator(task_id="sleep", bash_command="sleep 5", retries=3, dag=dag)
t3 = DockerOperator(task_id="docker_op_tester", image="centos:latest",
                    command="/bin/sleep 30", docker_url="tcp://localhost:2375",
                    network_mode="bridge", dag=dag)
t4 = BashOperator(task_id="print_hello", bash_command='echo "hello world!!!"', dag=dag)

t1 >> t2
t1 >> t3
t3 >> t4
```

`t1` runs first; `t2` and `t3` both wait for it; `t4` waits for `t3`. Airflow 2.4 renamed `schedule_interval` to `schedule`, and Airflow 3.0 (April 2025) removed the old name, so on current Airflow write `schedule=timedelta(minutes=10)`.

The deck, following Huyen, lists three drawbacks: Airflow is **monolithic** (the whole workflow in one container), **not parameterized** (you cannot pass parameters into a workflow), and **static** (the DAG cannot create steps at run time).

> [!NOTE]
> **This comparison is dated.** It reflects Airflow as of about 2021–2022, before the features below. Airflow 2.x supports DAG-level `params` and run-time configuration, and Airflow 2.3 (2022) added **dynamic task mapping**, which creates tasks at run time from upstream results. Operators such as `DockerOperator` and `KubernetesPodOperator` let each task run in its own container. Check current documentation before choosing a tool.

### 5.2 Argo

Argo was built to fix Airflow's limits as they stood then. Workflows are YAML, fully parameterized and dynamic, and each step runs in its own container. It runs only on Kubernetes, and workflows are hard to test outside a cluster. The standard coin-flip example uses a conditional step:

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: coinflip-
spec:
  entrypoint: coinflip
  templates:
  - name: coinflip
    steps:
    - - name: flip-coin
        template: flip-coin
    - - name: heads
        template: heads
        when: "{{steps.flip-coin.outputs.result}} == heads"
      - name: tails
        template: tails
        when: "{{steps.flip-coin.outputs.result}} == tails"
  - name: flip-coin
    script:
      image: python:alpine3.6
      command: [python]
      source: |
        import random
        print("heads" if random.randint(0, 1) == 0 else "tails")
  - name: heads
    container:
      image: alpine:3.6
      command: [sh, -c]
      args: ["echo \"it was heads\""]
  - name: tails
    container:
      image: alpine:3.6
      command: [sh, -c]
      args: ["echo \"it was tails\""]
```

The outer list under `steps` runs in sequence; items in an inner list run in parallel. Only one of `heads` and `tails` passes its `when` condition.

### 5.3 Prefect, Kubeflow and Metaflow

**Prefect** was started by an early Airflow contributor. Workflows are Python, parameterized and dynamic. Containers are not its focus; you must configure them yourself.

**Kubeflow** and **Metaflow** aim to hide the infrastructure. You write and debug a workflow on your laptop, then run the same code in production. Kubeflow is more widely adopted and tightly tied to Kubernetes. The deck, following Huyen, judges Metaflow simpler and more productive. Metaflow came from Netflix.

In Metaflow, decorators describe each step's needs. `@conda` (or the newer `@pypi`) declares packages, and Metaflow builds the environment for that step; `@batch` or `@kubernetes` sends the step to the cloud with the stated resources. The deck's example ensembles two models, A trained locally and B on AWS with GPUs. It has several bugs: the `end` step is missing `@step`; the `ensemble` step builds a generator with `for input in inputs` but never uses `input` and reads `inputs.fitA` and `inputs.fitB` directly; a generator cannot be saved as a Metaflow artifact; `self.data` is not automatically available inside a join step; and NumPy 0.9.8 is a pre-1.0 release from 2006, far too old to install alongside any modern Python or scikit-learn. A corrected version:

```python
from metaflow import FlowSpec, step, conda, batch

class RecSysFlow(FlowSpec):
    """Ensemble of two models: A runs locally, B runs on AWS Batch."""

    @step
    def start(self):
        self.data = load_data()          # placeholder
        self.next(self.fitA, self.fitB)

    # fitA needs a different NumPy version from fitB
    @conda(libraries={"scikit-learn": "0.21.1", "numpy": "1.13.0"})
    @step
    def fitA(self):
        self.model = fit(self.data, model="A")   # placeholder
        self.next(self.ensemble)

    @conda(libraries={"numpy": "1.21.5"})
    @batch(gpu=2, memory=16000)          # 2 GPUs, 16,000 MB of memory for the task
    @step
    def fitB(self):
        self.model = fit(self.data, model="B")
        self.next(self.ensemble)

    @step
    def ensemble(self, inputs):
        # Bring in the shared 'data' artifact; 'model' differs per branch.
        self.merge_artifacts(inputs, exclude=["model"])
        preds = [inp.model.predict(self.data) for inp in inputs]
        self.outputs = sum(preds) / len(preds)   # average of the two models
        self.next(self.end)

    @step
    def end(self):
        print(self.outputs)

if __name__ == "__main__":
    RecSysFlow()
```

What changed: `@step` added to `end`; the generator replaced by a list over `inputs` and a plain average; `merge_artifacts` added so the join step can see `self.data`; NumPy pinned to a usable version; and the `@batch` comment fixed, since `memory` is the task's total memory in MB, not memory per GPU. Run it with `python recsys.py --environment=conda run`. `load_data` and `fit` stand in for your own code.

### 5.4 Choosing

Consider the team's skills and existing infrastructure. Most teams run their scheduler on a managed Kubernetes service such as AWS EKS rather than running Kubernetes themselves. The deck's summary: Metaflow balances productivity and scale, Prefect suits Python-heavy work, and Kubeflow fits teams already deep in Kubernetes.

## 6 The ML Platform

As companies run more ML applications, they notice each team building the same tools. They consolidate them into a shared **ML platform**. Huyen focuses on three parts: model deployment, the model store and the feature store. When evaluating a platform tool, ask whether it works with your cloud provider, whether it is open source or a managed service, and whether it meets your data privacy and security needs.

### 6.1 Model deployment

Deployment means making a trained model available, usually as an endpoint that returns predictions. Week 6 covered online versus batch prediction. All major clouds have deployment services (SageMaker, Vertex AI, Azure ML), as do tools such as MLflow, Seldon, Cortex and Ray Serve. Most handle online prediction well; batch prediction support varies. The slide's MLRun example shows a serving graph: an enrichment step, a preprocessing step with an error handler, a voting ensemble routing to two models, and a final response step.

### 6.2 Model store

Many teams "store" models by putting the weights in blob storage such as S3. That is not enough to debug a model in production. A useful model store keeps:

- the model **definition** and **parameters**;
- the **featurization and prediction functions** used with it;
- its **dependencies** (often as a container image);
- the **training data** it used and the **code** that generated it;
- **experiment artifacts** (metrics, plots);
- **tags**: owner, task, and other metadata.

MLflow is the most popular open-source model store (its Model Registry), but managing artifacts remains its weak point. Huyen notes there was no good general open-source option for the full list. Stitch Fix built its own, storing the model with its environment, code version and ownership tags.

### 6.3 Feature store

"Feature store" means different things to different vendors. Huyen describes three jobs:

1. **Feature management.** A catalog of features, so teams can find, share and control access to features others built. Data catalogs such as Amundsen (Lyft) and DataHub (LinkedIn) help here.
2. **Feature computation.** Compute a feature once and reuse it across models, like a data warehouse for features.
3. **Feature consistency.** Make sure a feature is computed the same way in training (batch) and in serving (often streaming), so you do not rewrite features for production and introduce train–serving skew (Week 6).

There is no agreement on which jobs a feature store must do, and many companies build their own. **Feast** is the most popular open-source option and is strongest for batch features. **Tecton** handles both batch and streaming. SageMaker and Databricks also offer feature stores.

Building a platform takes data engineering (pipelines), MLOps (deployment, monitoring) and infrastructure skills (Kubernetes, Spark, Airflow). A good platform brings standard practice, visibility and reuse of models and features, and less duplicate work. It also asks teams to think in terms of shared platforms rather than individual applications.

## 7 Build vs. Buy

At one extreme, a company outsources all its ML to vendors. At the other, it builds everything in house. Most land in between. Three factors drive the choice:

- **Company stage.** A startup usually buys, to move fast. A large company may find vendor costs high enough to build. The answer can change as the company grows.
- **Competitive advantage.** Stefan Krawczyk (formerly of Stitch Fix) suggests asking what the company wants to be very good at. Build what sets you apart; buy the rest. A tech company may build more; a bank or retailer may buy more.
- **Tool maturity.** If no mature tool exists, early adopters build their own. Later, vendors struggle to sell into companies that already have in-house systems, and a startup that copies a big tech company's custom infrastructure may face **integration hell** when it tries to connect it to standard tools.

Building is not always cheaper. *Illustrative numbers:* a vendor charges USD 200,000 a year. Building takes two engineers six months, about USD 200,000 at a loaded cost of USD 200,000 per engineer-year, and then half an engineer to maintain, USD 100,000 a year. Over three years, buying costs USD 600,000 and building costs $200{,}000 + 3 \times 100{,}000 = 500{,}000$ dollars. Building looks slightly cheaper, but this ignores the six months of delay before the in-house tool is ready, the features the vendor will add, and what those engineers could have built instead. A common pattern is to start by buying and build only to fill gaps, for example core managed services such as SageMaker and BigQuery, open-source pieces such as Feast, Airflow and Metaflow, and custom code for what is missing.

## 8 Summary

1. Infrastructure has four layers: storage and compute, resource management, the ML platform, and the dev environment.
2. Compute units are described by memory and speed. Utilization and I/O often matter more than peak FLOPS. An AWS vCPU is roughly one hyperthread.
3. The cloud is elastic and cheap to start, but costs grow with scale; repatriation and multicloud are common responses.
4. Invest in the dev environment: versioning, CI/CD, standard environments, often in the cloud. Containers carry the environment from dev to prod.
5. Cron runs jobs at fixed times; schedulers decide when jobs run and handle dependencies; orchestrators decide where they run.
6. Workflow managers (Airflow, Argo, Prefect, Kubeflow, Metaflow) define DAGs as code. Comparisons from 2021–2022 are dated.
7. A model store tracks everything needed to reproduce a model. A feature store manages, computes and keeps features consistent.
8. Build what gives you an edge; buy the rest; revisit as you grow.

## Further reading

- Huyen, C. (2022). *Designing Machine Learning Systems*, Chapter 10, "Infrastructure and Tooling for MLOps." O'Reilly.
- Burns, B., Grant, B., Oppenheimer, D., Brewer, E., & Wilkes, J. (2016). Borg, Omega, and Kubernetes. *ACM Queue*, 14(1).
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015* (the small share of ML code in a real system).
- Apache Airflow documentation, "Dynamic Task Mapping" (Airflow 2.3 and later): <https://airflow.apache.org/docs/>
- Metaflow documentation: <https://docs.metaflow.org/>
