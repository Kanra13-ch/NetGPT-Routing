import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from utils.actions import parse
from utils.examples import prompt, response


class Scorer:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                path, dtype=torch.float32
            )
            .to("cuda" if torch.cuda.is_available() else "cpu")
            .eval()
        )

    @torch.inference_mode()
    def __call__(self, text, action):
        answer = response(action, router=True)
        batch = self.tokenizer(text + " " + answer, return_tensors="pt").to(
            self.model.device
        )
        return self.model(**batch).logits.item()


class Planner:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = (
            AutoModelForCausalLM.from_pretrained(path, dtype="auto")
            .to("cuda" if torch.cuda.is_available() else "cpu")
            .eval()
        )

    @torch.inference_mode()
    def __call__(self, row):
        inputs = self.tokenizer(prompt(row), return_tensors="pt").to(self.model.device)
        ids = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        if ids[0, -1].item() not in (eos if isinstance(eos, list) else [eos]):
            return None
        return parse(
            self.tokenizer.decode(
                ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
        )
