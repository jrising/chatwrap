def _norm_model_key(value: str) -> str:
    value = value.lower()
    if "/" in value:
        value = value.split("/", 1)[1]
    return (
        value.replace("_", "-")
        .replace(".", "-")
        .replace(" ", "-")
        .replace("(", "")
        .replace(")", "")
    )
