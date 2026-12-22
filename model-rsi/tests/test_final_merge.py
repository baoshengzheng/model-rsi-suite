"""离线构造微型语言模型，验证合并后有 LoRA 增量且可独立加载。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class FinalMergeTests(unittest.TestCase):
    def test_standalone_checkpoint_contains_delta(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        from rsi.loop.controller import Backend
        from rsi.training.merge import publish

        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            base, adapter = root / "base", root / "adapter"
            config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=2)
            model = LlamaForCausalLM(config).to(torch.bfloat16)
            model.save_pretrained(base)
            vocab = Tokenizer(WordLevel({"test": 0, "[UNK]": 1}, unk_token="[UNK]"))
            PreTrainedTokenizerFast(tokenizer_object=vocab, unk_token="[UNK]").save_pretrained(base)

            tuned = get_peft_model(model, LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj"]))
            layer = tuned.base_model.model.model.layers[0].self_attn.q_proj
            with torch.no_grad():
                layer.lora_A["default"].weight.fill_(0.25)
                layer.lora_B["default"].weight.fill_(0.25)
                expected = (layer.base_layer.weight.float() + 0.125).to(torch.bfloat16)
            tuned.save_pretrained(adapter)

            source = {"base": str(base)}
            backend = Backend(source)
            target = publish(root, source, lambda out: backend.merge(root, adapter, out))
            self.assertTrue((root / "merge/run.log").is_file())
            standalone = AutoModelForCausalLM.from_pretrained(target, dtype=torch.bfloat16, local_files_only=True)
            self.assertTrue(torch.equal(standalone.model.layers[0].self_attn.q_proj.weight, expected))
            self.assertFalse((target / "adapter_config.json").exists())
            self.assertTrue((target / "merge_manifest.json").is_file())
