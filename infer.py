"""Score a partial response with a fine-tuned RewardPartial checkpoint."""

import argparse
import re


PROMPT = """Evaluate a submitted unfinished response to a user's query. First provide a rating score, then complete it before writing your critiques.

[BEGIN DATA]
***
[Query]: {question}
***
[Response]: {prefix}
***
[END DATA]

First provide your final rating for the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".

Then
1. First write "[Response Completion]" and provide what you judge to be a natural completion.
2. Write "[Judgment]" and your critiques of both the original and completed portions.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Fine-tuned checkpoint path or Hugging Face model ID"
    )
    parser.add_argument("--question", required=True, help="Original user question")
    parser.add_argument("--prefix", required=True, help="Partial model response to score")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to(device).eval()
    prompt = PROMPT.format(question=args.question, prefix=args.prefix)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=16, do_sample=False, return_dict_in_generate=False
        )

    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    rating = re.match(r"\s*(?:Rating:\s*)?\[\[\s*(10|[1-9])\s*\]\]", text, re.IGNORECASE)
    if rating is None:
        parser.exit(1, f"The checkpoint did not generate a valid 1–10 rating: {text!r}\n")
    print(f"Rating: [[{rating.group(1)}]]")


if __name__ == "__main__":
    main()
