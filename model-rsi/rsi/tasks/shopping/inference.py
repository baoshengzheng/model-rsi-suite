"""本地 Qwen3.5 工具调用。沿用购物端的上下文预算和页面投影，不访问推理服务。"""
import json
import re

import torch
from shopping_grpo.environment.tools import SHOP_TOOL_SCHEMAS
from shopping_grpo.evaluation.rollout import OpenAIChatClient
from shopping_grpo.training.sft.dataset import normalize_messages_for_chat_template


_TOOL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)
_REQUIRED = {
    t["function"]["name"]: set(t["function"]["parameters"]["required"])
    for t in SHOP_TOOL_SCHEMAS
}


def parse_assistant(text):
    """仅解析完整调用。截断输出作为普通模型失败，不能补全后执行购买。"""
    plain = {"role": "assistant", "content": text}
    calls = []
    for body in _TOOL.findall(text):
        function = _FUNCTION.fullmatch(body)
        if not function:
            return plain
        name, parameters = function.groups()
        args = {}
        for key, value in _PARAM.findall(parameters):
            if key in args:
                return plain
            # ASIN 和规格都按字符串传递，保留前导零。
            args[key] = value.strip()
        if _PARAM.sub("", parameters).strip() or _REQUIRED.get(name, set()) - args.keys():
            return plain
        calls.append({
            "id": f"call_{len(calls)}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    if not calls:
        return plain
    # 购物采集器负责只执行第一条，并记录并行调用被截断的次数。
    return {"role": "assistant", "content": "", "tool_calls": calls}


class _LocalModel:
    def __init__(self, model, template, top_k=0):
        self.top_k = top_k
        self.model = model
        self.template = template
        self.tokenizer = template.tokenizer
        self.pending = None
        # 合并模型的生成配置可能只指定 im_end，购物推理还在 endoftext 处终止。
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        stops = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        stops.extend((self.tokenizer.eos_token_id, self.tokenizer.pad_token_id))
        self.stops = list(dict.fromkeys(t for t in stops if t is not None))
        if not self.stops:
            raise ValueError("购物模型缺少终止 token")

    def _prompt_ids(self, messages, tools):
        normalized = normalize_messages_for_chat_template(messages)
        if normalized is None:
            raise ValueError("历史工具参数无法转换成 Qwen 模板需要的对象")
        text = self.template.apply_chat_template(
            normalized, tools=tools or None, tokenize=False, add_generation_prompt=True,
        )
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def count_chat(self, messages, tools):
        # 预算检查与实际请求通常共用一份消息，避免长轨迹每步重复分词。
        ids = self._prompt_ids(messages, tools)
        self.pending = (messages, tools, ids)
        return len(ids)

    def count_text(self, text):
        return len(self.tokenizer(str(text), add_special_tokens=False)["input_ids"])

    @torch.inference_mode()
    def transport(self, url, payload, headers, timeout):
        messages, tools = payload["messages"], payload["tools"]
        cached, self.pending = self.pending, None
        if cached and cached[0] is messages and cached[1] is tools:
            ids = cached[2]
        else:
            ids = self._prompt_ids(messages, tools)
        tokens = torch.tensor([ids], device=self.model.device, dtype=torch.long)
        temperature = payload["temperature"]
        sampling = {}
        if temperature > 0:
            sampling = {"temperature": temperature, "top_p": payload.get("top_p", 1.0), "top_k": self.top_k}
        pad = self.tokenizer.pad_token_id
        output = self.model.generate(
            input_ids=tokens, attention_mask=torch.ones_like(tokens),
            max_new_tokens=payload["max_tokens"], do_sample=temperature > 0,
            eos_token_id=self.stops, pad_token_id=pad if pad is not None else self.stops[0],
            return_dict_in_generate=False, **sampling,
        )
        # 只解析新生成的后缀，防止把历史示范或工具回包当成本次调用。
        text = self.tokenizer.decode(output[0, len(ids):], skip_special_tokens=True)
        return {"choices": [{"message": parse_assistant(text)}]}


def build_client(model, template, config, temperature):
    """本地回调覆盖推理和两种分词请求。随机种子由轮次控制器按任务设置。"""
    backend = _LocalModel(model, template, config.get("top_k", 0))
    return OpenAIChatClient(
        model="shopping-agent", base_url="local://transformers", api_key="",
        transport=backend.transport, token_counter=backend.count_chat,
        observation_token_counter=backend.count_text,
        temperature=temperature, top_p=config.get("top_p", 1.0),
        max_tokens=config.get("max_tokens", 512),
        context_window=config.get("context_window", 24576),
        context_safety_margin=config.get("context_safety_margin", 512),
        observation_token_budget=config.get("observation_token_budget", 1536),
        observation_detail_token_budget=config.get("observation_detail_token_budget", 4096),
        observation_generic_token_budget=config.get("observation_generic_token_budget", 768),
        observation_search_top_k=config.get("observation_search_top_k", 20),
    )
