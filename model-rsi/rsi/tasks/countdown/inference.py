"""Countdown 单步本地推理。每次生成一行算式。"""


def stop_ids(tokenizer):
    # Qwen 词表中以 Ċ 起始的词元包含换行，也是当前动作的结束标记。
    stops = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    stops.update(token for piece, token in tokenizer.get_vocab().items() if piece.startswith("Ċ"))
    return stops


class CountdownClient:
    def __init__(self, model, template, config, temperature):
        self.model = model
        self.tokenizer = template
        self.stop = sorted(x for x in stop_ids(template) if x is not None)
        self.limit = config["max_tokens"]
        self.decoding = dict(do_sample=temperature > 0)
        if temperature:
            self.decoding.update(temperature=temperature, top_k=config.get("top_k", 0),
                                 top_p=config.get("top_p", 1.0))

    def generate(self, prompt):
        import torch

        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **self.decoding, max_new_tokens=self.limit,
                                         eos_token_id=self.stop, pad_token_id=self.tokenizer.eos_token_id)
        tokens = output[0, inputs.input_ids.shape[1]:].tolist()
        stopped = bool(tokens and tokens[-1] in self.stop)
        # 未遇到停止词元时视为截断，交由适配器记录提前停止。
        return self.tokenizer.decode(tokens[:-1] if stopped else tokens), not stopped
