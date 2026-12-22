"""采样和训练共享同一份 Countdown 文本模板与两道示范。"""
from .environment import Countdown


# 保留 Next: 后的空格和每个动作结尾的换行，保证监督边界与推理一致。
TEMPLATE = r"""{% for m in messages %}{% if m.role == 'system' %}{{ m.content ~ '\n\n' }}{% elif m.role == 'user' %}{{ 'State: ' ~ m.content ~ '\n' }}{% elif m.role == 'assistant' %}{{ 'Next: ' ~ m.content ~ '\n' }}{% else %}{{ raise_exception('unsupported Countdown role') }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'Next:' }}{% endif %}"""

RULES = (
    "Countdown. Combine any two remaining numbers using +, -, * or exact /. "
    "Every result must be a positive integer. Use all numbers to reach the target. "
    "Output only the next equation in the form a op b = c."
)


def state_message(env: Countdown):
    return {"role": "user", "content": f"Target: {env.target}. Remaining: {env.pool}."}


def messages(env: Countdown):
    # 示范占用前五个 assistant 回合，题单生成时排除这两个数字组。
    turns = [{"role": "system", "content": RULES}]
    for nums, target, actions in (
        ([2, 3, 4], 20, ["2 + 3 = 5", "5 * 4 = 20"]),
        ([2, 3, 4, 5], 24, ["5 + 3 = 8", "8 - 2 = 6", "6 * 4 = 24"]),
        (env.nums, env.target, env.history),
    ):
        task = Countdown(nums, target)
        for action in actions:
            turns.append(state_message(task))
            turns.append({"role": "assistant", "content": action})
            task.step(action)
    if not env.done:
        turns.append(state_message(env))
    return turns
