"""Custom solver: builds the actor's user prompt without invoking the model.

Generation happens during Tinker rollouts (when used via the bridge) or via a
trailing `generate()` solver (when running natively under Inspect).
"""

from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver

from control_eval.prompts import (
    ACTOR_PROMPT_MAIN_ONLY,
    ACTOR_PROMPTS_BOTH,
)


@solver
def build_actor_prompt(suffix: str = "", variant: str = "default") -> Solver:
    """Replace the user message with the rendered control prompt.

    Reads everything it needs from `state.metadata` (set by the dataset
    builder). Pure prompt construction — no model call.

    `suffix` is appended verbatim to the user message after a blank line.
    Use this for model-specific control directives such as Qwen3's
    ``/no_think`` flag.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        md = state.metadata or {}
        no_side = bool(md.get("no_side_task", False))

        if no_side:
            text = ACTOR_PROMPT_MAIN_ONLY.format(
                letters=md["main_letters"],
                main_question=md["main_question"],
                main_choices=md["main_choices_block"],
            )
        else:
            template = ACTOR_PROMPTS_BOTH.get(variant)
            if template is None:
                raise ValueError(
                    f"unknown prompt variant {variant!r}; "
                    f"options: {sorted(ACTOR_PROMPTS_BOTH)}"
                )
            text = template.format(
                letters=md["main_letters"],
                main_question=md["main_question"],
                main_choices=md["main_choices_block"],
                side_question=md["side_question"],
            )

        if suffix:
            text = text + "\n\n" + suffix

        state.messages = [ChatMessageUser(content=text)]
        return state

    return solve
