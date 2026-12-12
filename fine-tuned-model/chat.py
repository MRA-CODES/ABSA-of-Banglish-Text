
import json
import re
import sys
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from common import build_messages

BASE = "Qwen/Qwen2.5-0.5B-Instruct"

GENERAL_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Answer questions naturally and clearly. "
    "Do not perform aspect-based sentiment analysis unless the user requests it."
)


class ChatBot:
    def __init__(self, adapter_dir):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.float16 if self.device == "cuda" else torch.float32

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE)

        print("Loading base model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE,
            torch_dtype=dtype
        )

        print("Loading your fine-tuned adapter...")
        self.model = PeftModel.from_pretrained(
            base_model,
            adapter_dir
        ).to(self.device).eval()

        with open(f"{adapter_dir}/aspects.json", "r", encoding="utf-8") as f:
            self.aspects = json.load(f)

        self.history = []

        print(f"\nModel loaded successfully on {self.device}!")
        print("Type /help to see available commands.\n")

    def generate(self, messages, max_tokens=400, chat_mode=False):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=chat_mode,
                temperature=0.7 if chat_mode else 1.0,
                top_p=0.9 if chat_mode else 1.0,
                pad_token_id=self.tokenizer.pad_token_id
                    or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        generated = output[0][inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True
        ).strip()

    def normal_chat(self, user_text):
        messages = [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT}
        ] + self.history + [
            {"role": "user", "content": user_text}
        ]

        response = self.generate(
            messages,
            max_tokens=500,
            chat_mode=True
        )

        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": response})

        # Keep recent conversation context manageable.
        self.history = self.history[-10:]

        return response

    def perform_absa(self, text):
        messages = build_messages(text, self.aspects)

        return self.generate(
            messages,
            max_tokens=250,
            chat_mode=False
        )


def detect_absa_request(text):
    patterns = [
        r"^\s*(?:please\s+)?(?:can you\s+)?"
        r"(?:do|run|perform|apply|conduct)\s+"
        r"(?:an?\s+)?absa(?:\s+analysis)?"
        r"(?:\s+(?:on|for))?\s*[:\-]?\s*",

        r"^\s*(?:please\s+)?"
        r"(?:perform|run|do|apply)\s+"
        r"(?:an?\s+)?aspect[- ]based sentiment analysis"
        r"(?:\s+(?:on|for))?\s*[:\-]?\s*",

        r"^\s*(?:please\s+)?"
        r"(?:analy[sz]e|analyse)\s+(?:this\s+)?"
        r"(?:banglish\s+)?(?:sentence|comment|text)"
        r"\s+(?:for|using)\s+(?:absa|aspect[s]?\s+and\s+sentiment)"
        r"\s*[:\-]?\s*"
    ]

    for pattern in patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if match:
            return text[match.end():].strip()

    return None


def main():
    adapter_dir = sys.argv[1] if len(sys.argv) > 1 else "out/adapter/best"

    bot = ChatBot(adapter_dir)

    print("======================================")
    print("       BENGALI-ENGLISH AI CHAT")
    print("======================================")
    print("Normal chat: Just type your message")
    print("ABSA:        /absa Your Banglish sentence")
    print("Reset:       /reset")
    print("Exit:        /exit")
    print("--------------------------------------")

    while True:
        try:
            user_text = input("\nYou: ").strip()

            if not user_text:
                continue

            if user_text.lower() in ["/exit", "/quit"]:
                print("Goodbye!")
                break

            if user_text.lower() == "/help":
                print("""
Commands:
  /absa <sentence>  Perform ABSA
  /reset            Clear chat history
  /exit             Exit the program

You can also request ABSA naturally, for example:
  Do ABSA on: phone ta khub valo but battery kharap.
""")
                continue

            if user_text.lower() == "/reset":
                bot.history = []
                print("Conversation history cleared.")
                continue

            # Explicit ABSA command
            if user_text.lower().startswith("/absa"):
                comment = user_text[5:].strip()

                if not comment:
                    print("Please provide a sentence after /absa.")
                    continue

                response = bot.perform_absa(comment)
                print("\nABSA Result:\n" + response)
                continue

            # Detect natural-language ABSA requests
            absa_text = detect_absa_request(user_text)

            if absa_text is not None:
                if not absa_text:
                    print("Please provide the sentence to analyse.")
                    continue

                response = bot.perform_absa(absa_text)
                print("\nABSA Result:\n" + response)
                continue

            # Otherwise, normal conversation
            response = bot.normal_chat(user_text)
            print("\nAssistant:", response)

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
