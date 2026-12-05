"""Shared thresholds for privacy-aware aggregate count reporting."""

MINIMUM_PUBLIC_COUNT = 5


def suppress_small_count_group(counts: tuple[int, ...]) -> tuple[int | None, ...]:
    """Withhold a linked group of counts if any member is below threshold."""
    values = tuple(counts)
    if any(value < MINIMUM_PUBLIC_COUNT for value in values):
        return (None,) * len(values)
    return values


def suppress_small_cell(value: int, total: int) -> int | None:
    """Return a count only when both the cell and its complement meet threshold."""
    if value < MINIMUM_PUBLIC_COUNT or total - value < MINIMUM_PUBLIC_COUNT:
        return None
    return value
