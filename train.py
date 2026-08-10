import random
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from action_tokenizer import ActionTokenizer
from data_pipeline import LiberoVLADataset, collate_fn
from model_setup import load_model


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(
    data_repo_id="lerobot/libero_goal_image",
    n_action_bins=128,
    grad_accum_steps=8,  # this is effective batch size, real batch_size is 1
    lr=2e-4,
    lr_min=2e-6,
    num_steps=13000,
    log_every=20,
    ckpt_every=1000,
    ckpt_dir="checkpoints",
    device="cuda",
    seed=42,
):
    set_seed(seed)

    model, processor, base_vocab_size = load_model(device=device)
    action_tokenizer = ActionTokenizer(vocab_size=base_vocab_size, n_bins=n_action_bins)

    dataset = LiberoVLADataset(data_repo_id, action_tokenizer, fit_tokenizer=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=lambda b: collate_fn(b, processor))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps, eta_min=lr_min)

    model.train()
    step = 0
    running_loss = 0.0
    data_iter = iter(loader)

    while step < num_steps:
        optimizer.zero_grad()
        accum_loss = 0.0

        for _ in range(grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)  # labels included, HF computes masked cross-entropy internally
            loss = outputs.loss / grad_accum_steps
            loss.backward()
            accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        step += 1
        running_loss += accum_loss

        if step % log_every == 0:
            print(f"step {step} | loss {running_loss / log_every:.4f} | lr {scheduler.get_last_lr()[0]:.2e}")
            running_loss = 0.0

        if step % ckpt_every == 0:
            save_path = f"{ckpt_dir}/step_{step}"
            model.save_pretrained(save_path)
            action_tokenizer.save(f"{save_path}/action_tokenizer.json")
            print(f"saved {save_path}")

    model.save_pretrained(f"{ckpt_dir}/final")
    action_tokenizer.save(f"{ckpt_dir}/final/action_tokenizer.json")
    print("training complete")


if __name__ == "__main__":
    train()
