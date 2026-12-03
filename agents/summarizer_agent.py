from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class SummarizerAgent:
    def __init__(self, model_path=None):
        self.tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")

    def summarize(self, text, max_len=150, min_len=40):
        inputs = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=1024)
        summary_ids = self.model.generate(
            inputs['input_ids'],
            max_length=max_len,
            min_length=min_len,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
