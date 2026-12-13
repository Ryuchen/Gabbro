def prefill_step(remaining, baseline, headroom):
    # Observed extra peak was 1.41 GiB per additional 8192 rows on this checkpoint.
    # Limit workspace growth to half of the headroom and round to full chunks.
    for size in (16384, 8192):
        if (
            baseline < size
            and size // 2 < remaining <= size
            and headroom >= (size - baseline) * 2 * 192 * 1024
        ):
            return size
    return baseline
