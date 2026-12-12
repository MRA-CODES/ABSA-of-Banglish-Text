import contextlib, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from common import build_messages

BASE = 'Qwen/Qwen2.5-0.5B-Instruct'

class Analyzer:
    def __init__(self, adapter_dir):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.tok = AutoTokenizer.from_pretrained(BASE)
        base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
        self.model = PeftModel.from_pretrained(base, adapter_dir).to(self.device).eval()
        self.aspects = json.load(open(os.path.join(adapter_dir, 'aspects.json')))

    def generate(self, text, tuned=True):
        prompt = self.tok.apply_chat_template(build_messages(text, self.aspects), tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors='pt', add_special_tokens=False).to(self.device)
        mode = contextlib.nullcontext() if tuned else self.model.disable_adapter()   # adapter off = normal model
        with mode, torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=250, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()

if __name__ == '__main__':
    import sys
    a = Analyzer(sys.argv[1] if len(sys.argv) > 1 else 'adapter')
    print('Type a comment (empty line to quit)')
    while True:
        t = input('> ').strip()
        if not t:
            break
        print('NORMAL MODEL:\n' + a.generate(t, tuned=False) + '\n\nOUR MODEL:\n' + a.generate(t, tuned=True) + '\n')
