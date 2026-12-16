"""Validation helpers for checkpoints that use contiguous OFT action tokens."""


def extract_action_bins(logits, action_0_id):
    """Select the same 256 contiguous action bins used by the OFT student."""
    return logits[..., action_0_id:action_0_id + 256]


def get_model_embedding_rows(model):
    """Return input/output vocabulary rows across text and multimodal HF configs."""
    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None:
        raise ValueError('Model does not expose input token embeddings.')

    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None:
        output_rows = output_embeddings.weight.shape[0]
    else:
        text_config = getattr(model.config, 'text_config', model.config)
        output_rows = getattr(text_config, 'vocab_size', None)
        if output_rows is None:
            raise ValueError('Model does not expose an output vocabulary size.')
    return {
        'input': input_embeddings.weight.shape[0],
        'output': output_rows,
    }


def validate_action_token_range(
    tokenizer,
    *,
    embedding_rows=None,
    context='OFT checkpoint',
    token_count=256,
):
    """Validate trained action tokens without mutating tokenizer or embeddings."""
    vocabulary = tokenizer.get_vocab()
    action_tokens = [f'<action_{index}>' for index in range(token_count)]
    missing = [token for token in action_tokens if token not in vocabulary]
    if missing:
        raise ValueError(
            f'{context} tokenizer is missing {len(missing)} action tokens.'
        )

    action_token_ids = [vocabulary[token] for token in action_tokens]
    expected_ids = list(
        range(action_token_ids[0], action_token_ids[0] + token_count)
    )
    if action_token_ids != expected_ids:
        raise ValueError(
            f'{context} action tokens must occupy one contiguous, ordered range.'
        )

    tokenizer_size = len(tokenizer)
    maximum_token_id = max(vocabulary.values()) if vocabulary else -1
    for embedding_name, row_count in (embedding_rows or {}).items():
        row_count = int(row_count)
        if row_count < tokenizer_size:
            raise ValueError(
                f'{context} {embedding_name} embedding has {row_count} rows but '
                f'the tokenizer contains {tokenizer_size} tokens.'
            )
        if maximum_token_id >= row_count:
            raise ValueError(
                f'{context} tokenizer id {maximum_token_id} exceeds the '
                f'{embedding_name} embedding with {row_count} rows.'
            )
        if action_token_ids[-1] >= row_count:
            raise ValueError(
                f'{context} action-token range exceeds the {embedding_name} embedding.'
            )
    return action_token_ids
