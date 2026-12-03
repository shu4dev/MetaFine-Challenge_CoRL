"""Mid-episode instruction swap (research iter-001, the direct test of H1 "copycat"): from control step K on, the
policy reads the instruction with red <-> blue swapped. The environment's target does not change, so the official
success still scores the ORIGINAL word. What matters is which slider gets pressed after the swap
(red_toggled / blue_toggled in episodes.csv): a policy bound to the word turns to the new slider, a copycat policy
keeps going to the one it was heading to.

    tools/run_eval.py ... --swap-word-at 100
"""
from __future__ import annotations

SWAP = {"red": "blue", "blue": "red"}


def swap_colour(task: str) -> str:
    return " ".join(SWAP.get(w, w) for w in task.split(" "))


class SwapAfter:
    """Wraps a preprocessor; counts its calls (one per control step) and swaps the word from call `at` on."""

    def __init__(self, pre, at: int):
        self.pre, self.at, self.step = pre, at, 0

    def __getattr__(self, name):  # tools/guidance.py reads preprocessor.steps
        return getattr(self.pre, name)

    def __call__(self, batch: dict):
        if self.step >= self.at:
            batch = {**batch, "task": swap_colour(batch["task"])}
        self.step += 1
        return self.pre(batch)


def enable_swap(policy, pre, at: int) -> SwapAfter:
    """Returns the wrapped preprocessor; policy.reset() (called before every episode) restarts the count."""
    wrapped = SwapAfter(pre, at)
    reset = policy.reset

    def reset_both(*a, **kw):
        wrapped.step = 0
        return reset(*a, **kw)

    policy.reset = reset_both
    return wrapped


if __name__ == "__main__":  # self-check
    assert swap_colour("Toggle the red switch on the table") == "Toggle the blue switch on the table"
    seen = []
    w = SwapAfter(lambda b: seen.append(b["task"]), 2)
    for _ in range(4):
        w({"task": "Toggle the red switch on the table"})
    assert [s.split()[2] for s in seen] == ["red", "red", "blue", "blue"], seen
    print("swap_word ok")
