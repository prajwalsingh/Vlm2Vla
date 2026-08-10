import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ACTION_KEY = "action"
IMAGE_KEYS = ["observation.images.image", "observation.images.wrist_image"]
INSTRUCTION_KEY = "task"


def chw_to_pil(img):
    # lerobot returns images as CHW float tensors in [0,1], processor wants HWC uint8
    arr = (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def build_prompt_text(instruction):
    return f"<image><image>What action should the robot take to: {instruction}?"


class LiberoVLADataset(torch.utils.data.Dataset):
    def __init__(self, repo_id, action_tokenizer, fit_tokenizer=False):
        self.ds = LeRobotDataset(repo_id)
        self.action_tokenizer = action_tokenizer

        if fit_tokenizer:
            actions = np.asarray(self.ds.hf_dataset[ACTION_KEY])  # reads the column directly, skips decoding every image
            self.action_tokenizer.fit(actions)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        images = [chw_to_pil(ex[k]) for k in IMAGE_KEYS]
        instruction = ex[INSTRUCTION_KEY]
        action = np.asarray(ex[ACTION_KEY], dtype=np.float32)
        episode_index = torch.tensor(ex["episode_index"], dtype=torch.long).unsqueeze(0)
        frame_index = torch.tensor(ex["frame_index"], dtype=torch.long).unsqueeze(0)
        return {
            "images": images,
            "instruction": instruction,
            "action_token_ids": self.action_tokenizer.encode(action),
            "episode_index": episode_index,
            "frame_index": frame_index,
        }


def collate_fn(batch, processor):
    b = batch[0]  # batch_size=1 always: avoids padding messing up where action tokens land
    text = build_prompt_text(b["instruction"])
    enc = processor(text=[text], images=[b["images"]], return_tensors="pt")

    action_ids = torch.tensor(b["action_token_ids"], dtype=torch.long).unsqueeze(0)
    input_ids = torch.cat([enc["input_ids"], action_ids], dim=1)
    attention_mask = torch.cat([enc["attention_mask"], torch.ones_like(action_ids)], dim=1)

    labels = torch.full_like(input_ids, -100)
    labels[:, enc["input_ids"].shape[1]:] = action_ids  # only supervise the 7 action-token positions

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": enc["pixel_values"],
        "labels": labels,
    }

if __name__ == "__main__":
    from model_setup import load_model
    from action_tokenizer import ActionTokenizer

    model, processor, base_vocab_size = load_model(device="cuda")
    action_tokenizer = ActionTokenizer(vocab_size=base_vocab_size, n_bins=128)

    ds = LiberoVLADataset("lerobot/libero_goal_image", action_tokenizer=action_tokenizer, fit_tokenizer=True)

    episode_indices = []
    frame_index = []

    for ex in tqdm(ds):
        frame_index.append(ex["frame_index"].item())
        episode_indices.append(ex["episode_index"].item())

    frame_counts    = np.bincount(episode_indices)
    # Plot histogram of episode indices to see how many frames belong to each episode. This is useful for understanding the distribution of data across episodes.
    # unique, counts = np.unique(episode_indices, return_counts=True)

    print(frame_counts)
    print(np.sum(frame_counts))  # should equal len(ds)

    print(frame_index)
    # total_count = counts.sum()  # normalize to get frequencies
    # counts      = counts / total_count
    # counts      = counts * t
    # import matplotlib.pyplot as plt
    # plt.bar(unique, counts)
    # plt.xlabel("Episode Index")
    # plt.ylabel("Frequency")
    # plt.title("Distribution of Frames Across Episodes")
    # plt.show()