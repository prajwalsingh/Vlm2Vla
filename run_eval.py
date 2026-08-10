from action_tokenizer import ActionTokenizer
from model_setup import load_model
from policy_wrapper import make_policy
from eval_harness import LiberoEval


def run(checkpoint_dir="checkpoints/final", n_episodes=5, task_ids=None, device="cuda"):
    model, processor, _ = load_model(checkpoint_dir=checkpoint_dir, device=device)
    action_tokenizer = ActionTokenizer.load(f"{checkpoint_dir}/action_tokenizer.json")
    policy = make_policy(model, processor, action_tokenizer, device=device)

    ev = LiberoEval(suite="libero_goal")

    print("=== Task 1: correct instructions ===")
    matched = ev.evaluate(policy, n_episodes=n_episodes, task_ids=task_ids)

    print("\n=== Task 2: mismatched instructions ===")
    mismatched = ev.evaluate(
        policy, n_episodes=n_episodes, task_ids=task_ids,
        instruction_fn=lambda t, ins: ins[(t + 1) % len(ins)],
    )
    # lower success under mismatch = good sign, the policy is actually using
    # the instruction (and failing when it's wrong), not ignoring it

    print("\n=== Task 2: empty instruction ===")
    empty = ev.evaluate(
        policy, n_episodes=n_episodes, task_ids=task_ids,
        instruction_fn=lambda t, ins: "",
    )

    print(f"\nmatched:    {matched['overall']:.1%}")
    print(f"mismatched: {mismatched['overall']:.1%}")
    print(f"empty:      {empty['overall']:.1%}")
    return matched, mismatched, empty


if __name__ == "__main__":
    run()
