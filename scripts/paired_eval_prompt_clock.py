"""Freeze only the tokenizer's template clock to an audited reference date.

GPT-OSS embeds strftime_now in its system prompt. A resume after midnight must
render the original date; the existing full-input and BS4-key checks still apply.
No template bytes, process clock, model parameters or generation settings change.
"""
from datetime import date
from functools import wraps


def freeze_gptoss_prompt_date(tokenizer, reference_date):
    fixed = date.fromisoformat(reference_date)
    if fixed.isoformat() != reference_date:
        raise ValueError('Expected a canonical YYYY-MM-DD reference date')
    previous = getattr(tokenizer, '_paired_prompt_date', None)
    if previous is not None:
        if previous != reference_date:
            raise ValueError('Tokenizer reference date changed')
        return
    original = tokenizer.apply_chat_template

    @wraps(original)
    def render(*args, **kwargs):
        if 'strftime_now' in kwargs:
            raise ValueError('A paired prompt cannot override its reference clock')
        return original(*args, strftime_now=fixed.strftime, **kwargs)

    tokenizer.apply_chat_template = render
    tokenizer._paired_prompt_date = reference_date
