"""Check the M04 count of `sorscher_net` on the published Sorscher network against the scout's 78.9% active.

Pass (set in the rules entry before running): mean active fraction over 20 batches of 200 trials x 20 steps within
78.9 +- 1.0 percentage points, and mean decoding error between 4.4 and 5.0 cm (scout: 4.66 cm).

Usage: python sorscher_published_check.py <dir with example_trained_weights.npy and example_pc_centers.npy>
Both files come from ganguli-lab/grid-pattern-formation (sha256 5277a433... and cafa64a4...). The weights file is a
pickled object array; it is read with an unpickler that allows only the names numpy needs to rebuild arrays.
"""
import io
import pickle
import sys

import numpy as np
import torch

import sorscher_net as sn

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype")}


class _ArraysOnly(pickle.Unpickler):
    """Unpickler that refuses every global except numpy's array-rebuilding names."""

    def find_class(self, module, name):
        """Return the class for an allowed (module, name); raise for anything else.

        Args:
            module: str.  name: str.
        Returns:
            the numpy object named.
        """
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)


def load_object_npy(path):
    """Read a pickled .npy object array with `_ArraysOnly`.

    Args:
        path: str.
    Returns:
        list of np.ndarray.
    """
    with open(path, "rb") as fh:
        version = np.lib.format.read_magic(fh)
        getattr(np.lib.format, f"read_array_header_{version[0]}_{version[1]}")(fh)
        return list(_ArraysOnly(io.BytesIO(fh.read())).load())


def main(folder):
    """Count active units on 20 seeded batches and print the verdict of the pre-set check.

    Args:
        folder: str, directory holding the two published files.
    Returns:
        bool, True if the check passes.
    """
    enc, inp, rec, dec = [torch.tensor(np.asarray(a, dtype=np.float32))
                          for a in load_object_npy(f"{folder}/example_trained_weights.npy")]
    assert enc.shape == (512, 4096) and rec.shape == (4096, 4096), [enc.shape, rec.shape]
    W = dict(enc=enc, inp=inp, rec=rec, dec=dec)
    centres = torch.tensor(np.load(f"{folder}/example_pc_centers.npy"))
    fr, err = [], []
    with torch.no_grad():
        for s in range(20):
            b = sn.batch_tensors(np.random.RandomState(s), 200, 20, 2.2, centres, 0.12, 2, True, "cpu")
            r = sn.rates(W, b["v"], b["p0"])
            fr.append(100 * sn.active(sn.participation(r.numpy())).mean())
            err.append(sn.decode_err_cm(r @ W["dec"], b["pos"], centres))
    fr, err = np.array(fr), np.array(err)
    ok = abs(fr.mean() - 78.9) <= 1.0 and 4.4 <= err.mean() <= 5.0
    print(f"active {fr.mean():.2f}% (range {fr.min():.1f}-{fr.max():.1f}) of 4096; "
          f"error {err.mean():.2f} cm (range {err.min():.2f}-{err.max():.2f}); check {'PASSES' if ok else 'FAILS'}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
