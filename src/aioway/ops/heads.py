# Copyright (c) AIoWay Authors - All Rights Reserved

"HF `transformers` task heads as ops."

import typing

import transformers

from aioway.t import fake_mode

__all__ = ["Autos", "from_fake_pretrained"]


class Autos(typing.NamedTuple):
    "A head's HF auto classes."

    model: type
    "E.g. `transformers.AutoModelForSequenceClassification`."

    tokenizer: type
    "E.g. `transformers.AutoTokenizer`, `transformers.AutoImageProcessor`."


def from_fake_pretrained(name: str, autos: Autos) -> tuple[typing.Any, typing.Any]:
    "`(model, tokenizer)` of checkpoint `name`: real config and tokenizer, model built in fake mode (no weights)."

    config = transformers.AutoConfig.from_pretrained(name)

    with fake_mode():
        model = autos.model.from_config(config)

    tokenizer = autos.tokenizer.from_pretrained(name)
    return model, tokenizer
