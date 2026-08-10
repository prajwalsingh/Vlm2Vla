import numpy as np
import torch
from PIL import Image
from transformers import LogitsProcessor, LogitsProcessorList

from data_pipeline import build_prompt_text


class RestrictToActionVocab(LogitsProcessor):
    # forces generate() to only ever pick action-bin tokens, never an ordinary vocab word
    def __init__(self, begin, end):
        self.begin, self.end = begin, end

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self.begin:self.end] = scores[:, self.begin:self.end]
        return mask


def make_policy(model, processor, action_tokenizer, device="cuda"):
    model.eval()
    logits_processor = LogitsProcessorList([
        RestrictToActionVocab(action_tokenizer.action_token_begin_idx, action_tokenizer.vocab_size)
    ])

    def policy(obs, instruction):
        agent_img = Image.fromarray(obs["agentview_image"])
        wrist_img = Image.fromarray(obs["robot0_eye_in_hand_image"])
        text = build_prompt_text(instruction)
        enc = processor(text=[text], images=[[agent_img, wrist_img]], return_tensors="pt").to(device)

        with torch.no_grad():
            generated = model.generate(
                **enc, max_new_tokens=7, min_new_tokens=7,
                do_sample=False, logits_processor=logits_processor,
            )

        action_token_ids = generated[0, -7:].cpu().numpy()
        action = action_tokenizer.decode(action_token_ids)
        return np.asarray(action, dtype=np.float64).reshape(7)

    return policy
