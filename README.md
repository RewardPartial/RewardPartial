# RewardPartial

Official repository for the paper
**[RewardPartial: A Completion Potential Evaluation Framework for
Truncated Best-of-N Paradigm](https://aclanthology.org/2026.findings-emnlp.488/)**
(Findings of EMNLP 2026).

RewardPartial estimates **how good an unfinished answer is likely to be once
completed**. In Truncated Best-of-N, a language model generates several answer
prefixes, RewardPartial ranks them, and the language model finishes only the
highest-ranked candidate.

![Three Best-of-N workflows. Standard ranking can discard promising prefixes, while RewardPartial ranks them by their expected quality after completion.](assets/rewardpartial-figure-1.png)

*Figure 1 from the paper. Standard Best-of-N generates every candidate in full
(a). Truncation saves tokens. A reward model trained on complete answers may
misrank the resulting prefixes (b). RewardPartial estimates their completion potential
before the generator commits to one answer (c).*

## Illustrative example

For the question **“Why are shadows longer in the morning than at noon?”**,
consider two candidate prefixes.

| Candidate | Partial answer |
| --- | --- |
| A | Shadows change length as the Sun moves across the sky. |
| B | In the morning, the Sun is lower, so its rays reach the ground at a shallower angle and… |

B identifies the angle of sunlight before the sentence is finished. A reward
model trained on complete answers may penalize the unfinished sentence. If
RewardPartial ranks B higher, the generator continues B and discards A.

## Data and training

[TruncEval](TruncEval/) includes 5,000 RewardPartial training examples, 5,000
RewardFull training examples, and 995 test examples. The [SFT configs](llama-factory-config-SFT/)
are for LLaMA-Factory. Register `RewardPartial_train.json` as `RewardPartial_train`
in LLaMA-Factory's `dataset_info.json` before training.

## Inference

With PyTorch and Transformers installed, run [infer.py](infer.py) with a fine-tuned
RewardPartial checkpoint to score one partial answer.

```bash
python infer.py --model /path/to/rewardpartial-checkpoint \
  --question 'Why are shadows longer in the morning than at noon?' \
  --prefix 'In the morning, the Sun is lower, so its rays reach the ground at a shallower angle and'
```
