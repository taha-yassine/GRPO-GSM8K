This repository contains the code for training and evaluating a language model on the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) dataset using Reinforcement Learning.

## Installation

After cloning the repository, run:

```bash
uv sync
```

## Quickstart

To train the model, run:

```bash
uv run python train.py
```
Logs and outputs will be saved in the `outputs` directory.

To resume training from a checkpoint, run:

```bash
uv run python train.py resume_from=/path/to/checkpoint
```

To evaluate the base model, run:

```bash
uv run python eval.py
```

To evaluate the fine-tuned model, run:

```bash
uv run python eval.py checkpoint=/path/to/final
```

Logging is done through TensorBoard, which can be run with:

```bash
uv run tensorboard --logdir outputs
```

## Repository Overview

This repository is organized as follows:
- `train.py`: The main training script.
- `eval.py`: The evaluation script.
- `reward.py`: Rewards used for the RL training.
- `objectives.py`: Dr. GRPO objective.
- `dataset.py`: GSM8K preparation and processing.
- `utils.py`: Utility functions.
- `data_analysis.ipynb`: Short analysis of the GSM8K dataset.
- `compare.ipynb`: Comparison of the original model and the fine-tuned model.

## Features
The code implements the following features:
- Fine-tuning of a model using RL.
- Fine-tuning using a LoRA adapter.
- LR scheduler
- Mixed precision training.
- Gradient checkpointing.
- Configuration and logging through Hydra for reproducibility.
- Logging to TensorBoard for visualization of the training process and the key metrics.
- Implementation of the Dr. GRPO objective.
- Tracking important metrics during training, including:
    - Total reward
    - Each reward component
    - Number of tokens consumed so far
    - Completions statistics (mean, min, max, clipped ratio)
    - PPO clipping (part of the Dr. GRPO objective) statistics (low, high, region)
    - Loss
- Evaluation using a high performance vLLM backend.
- Periodic evaluation of the model during training.
- Checkpointing + ability to resume training from a checkpoint.

## Design and Implementation Choices

### Model choice
The code should theoretically work with any model that can be fine-tuned using a LoRA adapter. However, the instructions were very clear that the model should be a pre-trained MoE, and that it should be trained on a consumer GPU. This means that the model should be small enough to fit in the memory of a consumer GPU.
Taking into account these constraints, I was able to narrow down the choice to the following models:
- [Phi-tiny-MoE](https://huggingface.co/microsoft/Phi-tiny-MoE-instruct): This model was my initial choice, because on paper it respected the assignment constraints. I spent most of my time on this task trying to make it work. Unfortunately, this model didn't work because it required custom modeling code (provided in the corresponding HF hub repo), and that code was already outdated and didn't work with the latest version of `transformers`. I tried:
    1. trying to patch the code to update it, but as I made progress, I realized that the refactoring would be too much work and it wasn't worth it. The part of the code that was outdated was related to KV caching.
    2. trying to pin the dependencies to versions that were compatible with the model. After trying for a while, I was able to find the combination that was working, but when I tried to train the model, I realized that it was extremely slow. After some investigation, I was able to determine that the reason was most likely because I couldn't use a static cache during the rollout (generation) phase of the GRPO algorithm. After a lot of effort, I ultimately decided to abandon using this model because of the aforementioned reasons.
- [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b): This model recently released by OpenAI was also a viable option. After some effort, I was able to get it to train at reasonable speed. However, while benchmarking it, I realized that it was able to easily score >90% on the GSM8K test set. This means that this dataset is saturated for this model. Trying to further fine-tune it would be very difficult. Indeed, from the point of view of the GRPO algorithm, most of the answers in a group will be correct, and the reward almost always maximized. This means that the advantage is almost always 0, which results in 0 policy gradient (see https://arxiv.org/pdf/2503.14476). In summary, this dataset is not challenging enough for this model, and training doesn't bring any improvement.

At this point, I couldn't find any other MoE models that were small enough to fit in the memory of a consumer GPU and not too outdated. I had to resort to a non-MoE model.

- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): Although this model is small, and to my surprise, it was also able to score >90% on the GSM8K test set. For the same reasons as for gpt-oss-20b, I decided to not use this model.
- [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct): This was my final choice. It is small enough to fit in the memory of a consumer GPU and light enough to train at a reasonable speed. It also didn't score well on the GSM8K initially, meaning that effective training would be able to bring some noticeable improvements.

### RL Algorithm design
Since the release of DeepSeek-R1 and the [DeepSeekMath paper](https://arxiv.org/pdf/2402.03300), GRPO has become the de-facto standard for training math reasoning models. [Dr. GRPO](https://arxiv.org/pdf/2503.20783) is a variant that fixes some of the numerical issues of GRPO. And like many other variants, it also gets rid of the KL divergence term, removing the need for loading and keeping a seperate reference model.
For these reasons, I decided to implement Dr. GRPO with the following rewards (inspired by [Unsloth](https://unsloth.ai/)):
- `exact_format_reward`: checks presence of `<think>...</think><answer>...</answer>` structure.
- `approx_format_reward`: checks the presence of the delimiters `<think>`, `<think>`, `<answer>`, and `<answer>` individually.
- `accuracy_strict_reward`: compares extracted final answer against gold using exact/trim matches or near numeric ratios.
- `accuracy_flexible_reward`: more flexible version of `accuracy_strict_reward` that extracts the first number after `<answer>` and rewards exact numeric equality.

The total reward is the sum of the four rewards. These rewards help the model to learn to generate the correct answer, and enforce a structured output format, resembling that of reasoning models (DeepSeek-R1 in this case).

### Data and Prompting

- System prompt:
    ```text
    You are given a problem.
    Think about the problem and provide your working out.
    Place it between <think> and </think>.
    Then, provide your solution between <answer></answer>
    ```

Looking at the dataset analysis in `data_analysis.ipynb`, I noticed that it contained some outliers in terms of length. This hurt the training because some of batches were too long to fit in memory. I decided to remove those outliers and limit the training set to samples of length <= 500 characters.

### Evaluation
The model is periodically evaluated during training on an evaluation set of 5% of the training set. To perform the evaluation, I tried:
- evaluating through invoking `generate()` in inference mode, but this was too slow.
- evaluating through the [continuous batching feature](https://huggingface.co/blog/faster-transformers#continuous-batching--paged-attention) of `transformers`, but since it was introduced only recently, I encountered some bugs that weren't worth spending time on.
- using the vLLM. Since the model was small, I had headroom to load another separate instance for the evaluation. vLLM is able to process the whole evaluation set in under 1 minute, which was key to be able to evaluate the model during training.

## Results
The configuration and hyperparameters used are available in `outputs/2025-09-22/09-51-24/.hydra/config.yaml`. The training run was able to complete 1000 steps in ~3 hours on a single RTX 3090.

Accuracy (strict): 0.083
Accuracy (flexible): 0.256

Accuracy (strict): 0.358
Accuracy (flexible): 0.431

While the non-fine-tuned model was able to score strict=0.8% and flexible=25.6% on the GSM8K test set, the fine-tuned model was able to achieve an accuracy of strict=35.8% (+25.0%) and flexible=43.1% (+17.5%). This shows that the training was effective.

![reward_curves](./assets/reward.png)

The reward curves show that the model was able to gradually learn the structured output format and to produce a correct answer. In particular, the format reward was quickly saturated. While, this proves that the model was able to generate outputs in the correct format, this causes reward imbalance, and probably has negative impact on the training by remaining gradient signal associated with the remaining objectives (which in this case are arguably more important). This can be as a form of reward hacking.

![accuracy_curves](./assets/accuracy.png)

Both accuracies on the evaluation set grew gradually, showing that the model was able to learn to produce a correct answer. Curiously, multiple dips are visible on the flexible accuracy curve, while the strict accuracy curve is more stable.

![response_length](./assets/response_length.png)

Response length stayed consistent throughout the training.

Finally, bellow is an example of a question that the model was only able to answer correctly after the training.
```text
Question: Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy.  She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed.  In the afternoon, she gives her chickens another 25 cups of feed.  How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?
```
Before training:
```text
<think> 
To find the total amount of feed needed for the final meal, we need to add the amount of feed given in the morning and afternoon. 

In the morning, Wendi gives 15 cups of feed to each of the 20 chickens. So, the total amount of feed given in the morning is 15 * 20 = 300 cups.

In the afternoon, Wendi gives 25 cups of feed to each of the 20 chickens. So, the total amount of feed given in the afternoon is 25 * 20 = 500 cups.

To find the total amount of feed needed for the final meal, we add the amount of feed given in the morning and afternoon: 300 + 500 = 800 cups.

</answer>
```
After training:
```text
<think>
Each chicken needs 3 cups of feed per meal, so for 20 chickens, she needs 20 * 3 = 60 cups of feed per day.
In the morning, she gives 15 cups of feed, and in the afternoon, she gives 25 cups of feed, so in total she gives 15 + 25 = 40 cups of feed.
Therefore, she needs 60 - 40 = 20 cups of feed for the final meal.
</think>

<answer>20</answer>
```

All in all, the model was able to improve in terms of accuracy and format adherence. While the absolute scores are still low compared to other models, the fact that a model of this size was able to learn to reason is quite impressive.

## Improvement Ideas
- Implementing gradient accumulation to allow for larger batch sizes and more stable training.
- Priming the model first with an SFT step to teach it the structured output format.
- Compiling the model through `torch.compile()` to further improve the training speed. I tried this, but encountered numerous issues.
- Using Flash Attention 2/3 to further improve the training speed. I tried this, but it caused more trouble than expected. It would trigger a lot of warnings and errors. I ended up disabling it, and the models still managed to train at a reasonable speed.
- Improve reward design, possibly keeping a single straightforward objective as recommended by recent work.
- Remove the first logprobs computation, as I realized too late that it was redundant.
- While the requirements of the assignment stated that the training loop should be implemented manually, using a library like [TRL](https://github.com/huggingface/trl) or [verl](https://github.com/volcengine/verl) would have been a lot more convenient.
- Occasionally, the GPU would spend some time idling between batches. This makes the training slower and needs to be investigated and improved.
  ![](./assets/gpu_idling.png)