import timeit


def print_timing(name, function):
    """Print milliseconds per call. function takes no arguments."""

    timer = timeit.Timer(function)
    loop_count, total_seconds = timer.autorange()
    seconds_per_loop = total_seconds / loop_count
    print(f"{name}: {seconds_per_loop * 1e3:.3f} ms per loop ({loop_count} loops)")

    return seconds_per_loop
