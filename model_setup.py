import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model, PeftModel

MODEL_PATH = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def get_dtype(device="cuda"):
    if device == "cpu" or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


def load_model(checkpoint_dir=None, device="cuda"):
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    processor.image_processor.do_image_splitting = False

    model = AutoModelForImageTextToText.from_pretrained(MODEL_PATH, dtype=get_dtype(device)).to(device)

    base_vocab_size = processor.tokenizer.vocab_size  

    if checkpoint_dir:
        model = PeftModel.from_pretrained(model, checkpoint_dir, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model, processor, base_vocab_size
