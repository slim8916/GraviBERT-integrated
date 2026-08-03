#!/usr/bin/env python3
"""
Minimal reproduction of the PyCBC noise_from_psd length reconstruction bug.

PyCBC noise_from_psd internally reconstructs the time-domain segment length as:

    int(1.0 / delta_t / psd.delta_f)

For some valid grids, floating-point roundoff makes the value slightly smaller
than the correct integer. int(...) then truncates to length - 1.

This script does not require PyCBC. It reproduces the numerical issue directly.
"""


def show_case(requested_length: int, sampling_rate: int) -> None:
    delta_t = 1.0 / sampling_rate
    psd_delta_f = 1.0 / (requested_length * delta_t)

    raw = 1.0 / delta_t / psd_delta_f
    pycbc_length = int(raw)
    safe_length = round(raw)

    print("=" * 72)
    print(f"requested_length = {requested_length}")
    print(f"sampling_rate    = {sampling_rate} Hz")
    print(f"delta_t          = {delta_t:.18g}")
    print(f"psd_delta_f      = {psd_delta_f:.18g}")
    print(f"raw              = {raw:.18f}")
    print(f"int(raw)         = {pycbc_length}")
    print(f"round(raw)       = {safe_length}")
    print(f"int matches?     = {pycbc_length == requested_length}")
    print(f"round matches?   = {safe_length == requested_length}")

    if pycbc_length != requested_length:
        print("BUG TRIGGERED: int(raw) gives requested_length - 1")
    else:
        print("No bug triggered for this case")


def main() -> None:
    # This case triggers the bug:
    show_case(requested_length=1017, sampling_rate=4096)

    # This case usually does not trigger the bug, shown as a control:
    show_case(requested_length=1024, sampling_rate=4096)


if __name__ == "__main__":
    main()
