"""Stable, lossless shield identifiers in the legacy source-table naming scheme."""

from math import isfinite


def shield_table_id_token(thickness_g_cm2: float) -> str:
    """Keep the original 12-digit spelling only when it identifies the exact float."""
    value = float(thickness_g_cm2)
    if not isfinite(value) or value < 0:
        raise ValueError("A shield table ID requires a finite nonnegative thickness.")
    short = format(value, ".12g")
    text = short if float(short) == value else repr(value)
    return text.replace("-", "m").replace(".", "_")
