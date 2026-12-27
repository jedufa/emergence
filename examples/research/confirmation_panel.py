"""Print the reserved four-arm GPU confirmation design. No simulations are run."""
import hashlib
from itertools import product
import sys


def design() -> bytes:
    origins = {31000019 + 1031 * i for i in range(256)}
    retired = {23000011 + 1031 * i for i in range(256)}
    transfers = {s + 100000 for s in origins}
    if (origins & transfers or (origins | transfers) & retired
            or len(origins | transfers) != 512):
        raise ValueError("confirmation seeds overlap")
    header = ("origin,train_delay,train_cue,assay,case_id,phase_boundary,stop_frontier,"
              "reward_held,per_copy_threshold\n")
    rows = (f"{s},{d},{c},0,{i},5000,15000,2,2048\n"
            for i, (s, d, c) in enumerate(product(sorted(origins), (3, -1), (1, 2)), 1))
    data = (header + "".join(rows)).encode("ascii")
    if hashlib.sha256(data).hexdigest() != (
        "06eb82ac88fa82e77a3a8192d7951088ed5c8133234423c89df353f2f0a2871e"
    ):
        raise ValueError("confirmation manifest changed")
    return data


if __name__ == "__main__":
    sys.stdout.buffer.write(design())
