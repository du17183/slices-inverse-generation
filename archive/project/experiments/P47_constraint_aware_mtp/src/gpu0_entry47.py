"""Pin the existing P47 controller to the user's selected compute-1 GPU0."""
import socket

import gpu47


def pinned_free():
    state, cards = original_free()
    return state, [card for card in cards if card["index"] == 0
                   and card["uuid"] == "GPU-REDACTED"]


if __name__ == "__main__":
    if socket.gethostname() != "compute-1":
        raise RuntimeError("P47 GPU0 is authorized on compute-1 only")
    original_free = gpu47.free
    gpu47.free = pinned_free
    gpu47.main()
