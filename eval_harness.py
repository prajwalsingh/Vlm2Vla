import os
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import time, numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


class LiberoEval:
    """Closed-loop evaluation on a LIBERO suite, with instruction overriding built in.

    Camera images in the observations are rotated 180° before your policy sees them, so
    that they match the orientation of the frames in `lerobot/libero_goal_image`. The raw
    robosuite render comes back upside down relative to the dataset (an OpenGL artifact);
    without this fix you would train on one orientation and evaluate on the other, and
    score 0% with no error anywhere. If you have seen OpenVLA's eval code do
    `img[::-1, ::-1]` — this is that same fix, already applied. Do NOT rotate again.
    """

    def __init__(self, suite="libero_goal", img_size=224, max_steps=300, settle_steps=10):
        self.suite = benchmark.get_benchmark_dict()[suite]()
        self.img_size, self.max_steps, self.settle_steps = img_size, max_steps, settle_steps
        self.instructions = [self.suite.get_task(i).language
                             for i in range(self.suite.n_tasks)]

    def _make_env(self, task_id):
        t = self.suite.get_task(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        return OffScreenRenderEnv(bddl_file_name=bddl,
                                  camera_heights=self.img_size, camera_widths=self.img_size)

    @staticmethod
    def _orient(obs):
        # match the dataset's (human-upright) orientation — see class docstring
        for k in ("agentview_image", "robot0_eye_in_hand_image"):
            obs[k] = obs[k][::-1, ::-1].copy()
        return obs

    def rollout_task(self, policy, task_id, n_episodes=5, instruction=None, seed=0):
        """Run n_episodes on one task. `instruction` overrides the task's own text."""
        instr = self.instructions[task_id] if instruction is None else instruction
        init_states = self.suite.get_task_init_states(task_id)
        env = self._make_env(task_id)
        successes = []
        try:
            for ep in range(n_episodes):
                env.reset(); env.seed(seed + ep)
                obs = self._orient(env.set_init_state(init_states[ep % len(init_states)]))
                # let the scene settle - objects are dropped in on reset
                for _ in range(self.settle_steps):
                    obs, _, _, _ = env.step(np.zeros(7))
                obs = self._orient(obs)
                # NB: use check_success(), not the `done` flag - `done` also fires when the
                # underlying robosuite horizon (1000) is reached, so it conflates
                # success with timeout if you raise max_steps.
                success = False
                for _ in range(self.max_steps):
                    action = np.asarray(policy(obs, instr), dtype=np.float64).reshape(7)
                    obs, _, _, _ = env.step(action)
                    obs = self._orient(obs)
                    if env.check_success():
                        success = True
                        break
                successes.append(success)
        finally:
            env.close()
        return successes

    def evaluate(self, policy, n_episodes=5, task_ids=None, instruction_fn=None, verbose=True):
        """
        instruction_fn(task_id, instructions) -> str
          None                                          -> each task's own instruction
          lambda t, ins: ins[(t + 1) % len(ins)]        -> MISMATCHED (Part 2 ablation)
          lambda t, ins: ""                             -> empty instruction
          lambda t, ins: my_paraphrases[t]              -> paraphrase test
        """
        task_ids = list(range(self.suite.n_tasks)) if task_ids is None else task_ids
        per_task, t0 = {}, time.time()
        for tid in task_ids:
            instr = None if instruction_fn is None else instruction_fn(tid, self.instructions)
            succ = self.rollout_task(policy, tid, n_episodes=n_episodes, instruction=instr)
            per_task[tid] = float(np.mean(succ))
            if verbose:
                print(f"  [{tid}] {np.mean(succ):5.0%}  {self.instructions[tid][:44]:44s}"
                      f"{'' if instr is None else '  <- fed: ' + repr(instr[:30])}")
        overall = float(np.mean(list(per_task.values())))
        if verbose:
            print(f"  overall: {overall:.1%}   ({time.time()-t0:.0f}s)")
        return {"overall": overall, "per_task": per_task}


if __name__ == "__main__":
    # ---- Test: a random policy should score ~0% ----
    ev = LiberoEval()
    print(f"{ev.suite.n_tasks} tasks:")
    for i, s in enumerate(ev.instructions):
        print(f"  [{i}] {s}")

    rng = np.random.default_rng(0)
    random_policy = lambda obs, instruction: rng.uniform(-1, 1, 7)

    print("\nrandom policy, 2 tasks x 2 episodes (sanity check, expect ~0% success)")
    print("timing check: ~1-2 min on a healthy T4 GPU — ~10 min means MuJoCo is rendering "
          "on the CPU, re-run Cell 1")
    res = ev.evaluate(random_policy, n_episodes=2, task_ids=[0, 1])