"""
"""
from transformers import pipeline

LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # small (~0.5B params, ~1GB), Apache-2.0

class colony:
    def __init__(self):
        self.LLM = pipeline("text-generation", model=LLM_MODEL, device_map="auto")
        self.attention_channels = <instanatiate>
        self.STM = <instantiate>
        self.LTM = <instantiate>

    def prompt(self, user, system=None, history=None, max_new_tokens=64, temperature=None):
        """Send one prompt to self.LLM and return its reply as a string.

        user:           the prompt text
        system:         optional system message (role / rules for the model)
        history:        optional earlier turns, e.g. from STM:
                        [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...]
        max_new_tokens: cap on reply length
        temperature:    None = greedy (deterministic); e.g. 0.7 for sampling
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user})

        gen_kwargs = {"max_new_tokens": max_new_tokens}
        if temperature is None:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs.update(do_sample=True, temperature=temperature)

        out = self.LLM(messages, **gen_kwargs)
        # the pipeline returns the whole chat; the last message is the model's reply
        return out[0]["generated_text"][-1]["content"].strip()


