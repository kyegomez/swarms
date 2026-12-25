import re

import swarms.prompts.agent_system_prompts as prompt_module

TIMESTAMP = re.compile(r"Current date and time: [^\n]*")


def test_constant_carries_no_timestamp():
    assert not TIMESTAMP.search(prompt_module.AGENT_SYSTEM_PROMPT_3)
