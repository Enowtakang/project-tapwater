"""
Runtime check for string type.
    Raises error if a supposed string holds non-string
    data, aiding error control.
"""


def set_str(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Value must be a string")
    return value


"""
Runtime check for float type variable.
"""


def set_float(value: float) -> float:
    if not isinstance(value, float):
        raise TypeError("Value must be a floating point number")
    return value


"""
Runtime check for int type variable
"""


def set_int(value: int) -> int:
    if not isinstance(value, int):
        raise TypeError("Value must be an integer")
    return value

