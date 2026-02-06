import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import List, Dict, Optional

class AIAnalyzer:
    def __init__(self, model_name: str = "distilgpt2", device: str = 'cpu'):
        self.device = torch.device(device)
        print(f"[*] Loading pre-trained model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Use a pre-trained model for actual useful synthesis
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def analyze_text(self, text: str, max_new_tokens: int = 100) -> str:
        """
        Analyzes the given text using a pre-trained model for zero-shot synthesis.
        """
        if not text:
            return "No content to analyze."

        # Truncate text to fit model context
        input_text = f"Content: {text[:800]}\n\nSummary of the content:"

        inputs = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=1024).to(self.device)

        with torch.no_grad():
            output_tokens = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )

        full_analysis = self.tokenizer.decode(output_tokens[0], skip_special_tokens=True)
        # Extract only the generated part
        analysis = full_analysis[len(input_text):].strip()
        return analysis

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python analyzer.py <text>")
        return

    text = sys.argv[1]
    analyzer = AIAnalyzer()
    print("Analyzing...")
    result = analyzer.analyze_text(text)
    print("--- Analysis Result ---")
    print(result)

if __name__ == "__main__":
    main()
