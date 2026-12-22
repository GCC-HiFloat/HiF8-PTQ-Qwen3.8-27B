"""Keep raw generations and score direct-answer format violations as incorrect."""
from paired_eval_state import digest

RESPONSE_POLICY = 'direct_nonthinking_reasoning_is_incorrect_v1'
REASONING_MARKERS = ('<think>', '</think>', '<|channel|>analysis', '<|channel>thought')


def format_errors(raw_text):
    return ['thinking_output'] if any(marker in raw_text for marker in REASONING_MARKERS) else []


def generation_record(output, tokenizer):
    """Store the complete response before applying any scoring-only mask."""
    tokens = list(output.token_ids)
    raw = tokenizer.decode(tokens, skip_special_tokens=False)
    return {'text': output.text, 'token_ids': tokens, 'finish_reason': output.finish_reason,
            'raw_text': raw, 'format_errors': format_errors(raw)}


def validate_generation(value, tokenizer):
    """Also validate older committed responses that predate explicit error fields."""
    raw = tokenizer.decode(value['token_ids'], skip_special_tokens=False)
    errors = format_errors(raw)
    if value.get('raw_text', raw) != raw or value.get('format_errors', errors) != errors:
        raise ValueError('Stored generation validation disagrees with raw token IDs')
    return errors


def scoring_generation(value, tokenizer):
    """Empty answers fail both GSM8K filters without dropping any sample."""
    errors = validate_generation(value, tokenizer)
    return {**value, 'text': '' if errors else value['text']}


def generation_validation_summary(responses, tokenizer):
    invalid = []
    questions = 0
    for gid, batch in sorted(responses.items()):
        for index, value in enumerate(batch['values']):
            questions += 1
            errors = validate_generation(value, tokenizer)
            if errors:
                invalid.append({'original_call': gid, 'response_index': index,
                                'errors': errors, 'raw_record_sha256': digest(value)})
    return {'policy': RESPONSE_POLICY, 'questions': questions, 'invalid_count': len(invalid),
            'invalid_responses': invalid, 'raw_responses_preserved': True,
            'invalid_scoring': 'Empty answer for every scoring filter; original denominator retained'}
