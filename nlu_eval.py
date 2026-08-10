import torch
from model_setup import load_model

TEXT_SAMPLES = ["The quick brown fox jumps over the lazy dog.",
    "Paris is the capital of France, a country in Western Europe.",
    "Water boils at 100 degrees Celsius at sea level.",
    "The stock market experienced significant volatility this week.",
    "She walked into the room and turned on the lights.",
    "Photosynthesis is the process by which plants convert sunlight into energy.",
    "He picked up the phone and dialed the number quickly.",
    "The committee will meet on Thursday to discuss the proposal."]

def compute_perplexity(model, tokenizer, texts, device="cuda"):
    total_loss, total_tokens = 0.0, 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model(input_ids=ids, labels=ids)
        total_loss += out.loss.item() * ids.shape[1]
        total_tokens += ids.shape[1]
    return torch.exp(torch.tensor(total_loss / total_tokens)).item()


if __name__ == "__main__":
    base_model, processor, _ = load_model()
    base_ppl = compute_perplexity(base_model, processor.tokenizer, TEXT_SAMPLES)
    print(f"base model perplexity: {base_ppl:.2f}")

    ft_model, processor, _ = load_model(checkpoint_dir="checkpoints/final")
    ft_ppl = compute_perplexity(ft_model, processor.tokenizer, TEXT_SAMPLES)
    print(f"fine-tuned model perplexity: {ft_ppl:.2f}")

    print(f"relative increase: {(ft_ppl - base_ppl) / base_ppl:.1%}")
