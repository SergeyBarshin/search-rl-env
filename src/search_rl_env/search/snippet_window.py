"""Ограничение исходного фрагмента по токенам с сохранением символьных смещений."""


def token_prefix(text, tokenizer, limit):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if len(encoded.ids) <= limit:
        return text
    end = encoded.offsets[limit - 1][1]
    while end and len(tokenizer.encode(text[:end], add_special_tokens=False).ids) > limit:
        end -= 1
    return text[:end]
