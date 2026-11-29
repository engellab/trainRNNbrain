"""Read the DoG-target test networks and give the pre-registered verdict (rules entry rules-sorscher-dog-target).

  read:    python sorscher_dog_read.py read <config yaml> <out root>
           For every network <out root>/<condition>/s<seed>: at every saved read step, the M04 active count at three
           factors, the number of silent units, the cross-entropy and the decoding error, all on one fixed noise-free
           evaluation batch; at the code's default length and at the end, the removal check on a different batch.
           Writes <out root>/reads.json.
  verdict: python sorscher_dog_read.py verdict <config yaml> <out root>
           Applies the rules to reads.json; writes <out root>/verdict.json and prints the verdict.
Runs on CPU.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import yaml

import sorscher_net as sn


def eval_batch(s, seed, trials, centres):
    """A noise-free evaluation batch for one condition's place code.

    Args:
        s: dict, resolved settings of the condition.  seed: int, trajectory seed.  trials: int.
        centres: torch.Tensor (Np, 2).
    Returns:
        dict as `sorscher_net.batch_tensors`, on CPU.
    """
    return sn.batch_tensors(np.random.RandomState(seed), trials, s["sequence_length"], s["box"], centres,
                            s["place_cell_rf"], s["surround_scale"], s["DoG"], "cpu")


def removal(W, mask_active, b, centres, draws, rng):
    """Decoding error with inactive units removed, and with as many random units removed.

    Removing a unit zeroes its outgoing recurrent weights (its row of rec) and its read-out weights (its row of dec).

    Args:
        W: dict of the four matrices.  mask_active: np.ndarray (N,) bool.  b: evaluation batch (not the one used to
            classify).  centres: torch.Tensor (Np, 2).  draws: int, random sets.  rng: np.random.Generator.
    Returns:
        dict intact_cm, no_inactive_cm, random_cm (list of `draws` errors), n_removed.
    """
    def err_without(idx):
        """Decoding error (cm) on batch b after removing the units `idx` (np.ndarray of int)."""
        V = dict(W)
        keep = torch.ones(W["rec"].shape[0])
        keep[torch.as_tensor(idx, dtype=torch.long)] = 0
        V["rec"] = W["rec"] * keep[:, None]
        V["dec"] = W["dec"] * keep[:, None]
        return sn.decode_err_cm(sn.rates(V, b["v"], b["p0"]) @ V["dec"], b["pos"], centres)

    inactive = np.flatnonzero(~mask_active)
    N = len(mask_active)
    return dict(intact_cm=err_without(np.array([], int)), no_inactive_cm=err_without(inactive),
                random_cm=[err_without(rng.choice(N, len(inactive), replace=False)) for _ in range(draws)],
                n_removed=int(len(inactive)))


def read_network(folder, s, rc, final_step):
    """Read one network at every saved step.

    Args:
        folder: str, <out root>/<condition>/s<seed>.  s: dict, resolved settings.  rc: dict, the config's `read`
            block.  final_step: int, last training step.
    Returns:
        dict with steps (list of per-step dicts), removal (dict keyed by step), oracle_err_cm, and the log.
    """
    centres = torch.tensor(sn.place_centres(s["Np"], s["box"]))
    b = eval_batch(s, rc["eval_seed"], rc["eval_trials"], centres)
    b_rm = eval_batch(s, rc["removal_seed"], rc["eval_trials"], centres)
    out = dict(steps=[], removal={}, oracle_err_cm=sn.decode_err_cm(b["y"], b["pos"], centres))
    for step in s["read_steps"]:
        path = os.path.join(folder, f"w_{step}.pt")
        if not os.path.exists(path):
            continue
        W = torch.load(path)
        r = sn.rates(W, b["v"], b["p0"])
        logits = r @ W["dec"]
        p = sn.participation(r.numpy())
        row = dict(step=step, err_cm=sn.decode_err_cm(logits, b["pos"], centres),
                   ce=float(-(b["y"] * torch.log_softmax(logits, -1)).sum(-1).mean()),
                   silent=int((r.amax((0, 1)) == 0).sum()), N=int(r.shape[-1]))
        for f in rc["factors"]:
            row[f"active_{f}"] = int(sn.active(p, f).sum())
        out["steps"].append(row)
        if step in (s["code_default_steps"], final_step):
            out["removal"][str(step)] = removal(W, sn.active(p, 0.05), b_rm, centres, rc["removal_draws"],
                                                np.random.default_rng(step))
        print(f"{folder} step {step}: {100 * row['active_0.05'] / row['N']:.1f}% active, "
              f"{row['err_cm']:.2f} cm", flush=True)
    log_path = os.path.join(folder, "log.npz")
    if os.path.exists(log_path):
        lg = np.load(log_path)
        out["log"] = dict(loss=lg["loss"].tolist(), err_cm=lg["err_cm"].tolist(), every=int(lg["every"]))
    return out


def load_cfg(cfg_path):
    """Load sorscher_dog.yaml.

    Args:
        cfg_path: str.
    Returns:
        dict.
    """
    with open(cfg_path) as fh:
        return yaml.safe_load(fh)


def read_all(cfg_path, root):
    """Read every network of every condition and seed that has saved weights; write <root>/reads.json.

    Args:
        cfg_path: str.  root: str, output root of the training jobs.
    Returns:
        None.
    """
    torch.set_grad_enabled(False)
    cfg = load_cfg(cfg_path)
    reads = {}
    for cond, over in cfg["conditions"].items():
        s = {**cfg["defaults"], **over}
        for seed in cfg["seeds"]:
            folder = os.path.join(root, cond, f"s{seed}")
            if glob.glob(os.path.join(folder, "w_*.pt")):
                reads[f"{cond}/s{seed}"] = read_network(folder, s, cfg["read"], s["n_train_steps"])
    with open(os.path.join(root, "reads.json"), "w") as fh:
        json.dump(reads, fh)


def frac_at(net, step, f=0.05):
    """Active fraction (%) of one read network at a step, or None if that step was not read.

    Args:
        net: dict from `read_network`.  step: int.  f: float, factor.
    Returns:
        float or None.
    """
    for row in net["steps"]:
        if row["step"] == step:
            return 100 * row[f"active_{f}"] / row["N"]
    return None


def err_at(net, step):
    """Decoding error (cm) of one read network at a step, or None.

    Args:
        net: dict from `read_network`.  step: int.
    Returns:
        float or None.
    """
    return next((row["err_cm"] for row in net["steps"] if row["step"] == step), None)


def compare(ref, other, big=20.0, small=10.0):
    """Rule for one condition against a reference condition, on active fractions of working networks.

    Args:
        ref: list of float, reference fractions (%).  other: list of float.  big, small: float, percentage points.
    Returns:
        str: "lower" (other below ref by >= big pp in the mean and every other network below every ref network),
        "higher" (the mirror), "same" (means differ by < small pp), "unclear" otherwise, or "not testable" (fewer
        than 2 working networks on a side).
    """
    if len(ref) < 2 or len(other) < 2:
        return "not testable"
    d = np.mean(ref) - np.mean(other)
    if d >= big and max(other) < min(ref):
        return "lower"
    if -d >= big and min(other) > max(ref):
        return "higher"
    if abs(d) < small:
        return "same"
    return "unclear"


def trend(deltas):
    """Rule for the change of the active fraction between two read points, over the working networks.

    Args:
        deltas: list of float, change in percentage points per network.
    Returns:
        str: "falling" (every network <= -2 pp), "rising" (every network >= +2 pp), "flat" (every |change| < 1 pp),
        "mixed" otherwise, "not testable" if fewer than 2 networks.
    """
    if len(deltas) < 2:
        return "not testable"
    if all(d <= -2 for d in deltas):
        return "falling"
    if all(d >= 2 for d in deltas):
        return "rising"
    if all(abs(d) < 1 for d in deltas):
        return "flat"
    return "mixed"


def verdict(cfg_path, root):
    """Apply the pre-registered rules to <root>/reads.json; write <root>/verdict.json and print it.

    Args:
        cfg_path: str.  root: str.
    Returns:
        dict, the verdict.
    """
    cfg = load_cfg(cfg_path)
    with open(os.path.join(root, "reads.json")) as fh:
        reads = json.load(fh)
    t0 = cfg["defaults"]["code_default_steps"]
    t_end = cfg["defaults"]["n_train_steps"]
    V = dict(per_network={}, per_condition={})
    for key, net in reads.items():
        e = err_at(net, t0)
        V["per_network"][key] = dict(
            working=e is not None and e <= max(10.0, 2 * net["oracle_err_cm"]), err_cm=e,
            oracle_err_cm=net["oracle_err_cm"],
            frac={str(t): {str(f): frac_at(net, t, f) for f in cfg["read"]["factors"]} for t in (t0 // 2, t0, t_end)},
            removal={t: dict(ratio=r["no_inactive_cm"] / r["intact_cm"], **r) for t, r in net["removal"].items()})

    def fracs(cond, t, f=0.05):
        """Active fractions (%) at step t of the working networks of one condition."""
        return [frac_at(reads[k], t, f) for k, v in V["per_network"].items()
                if k.split("/")[0] == cond and v["working"] and frac_at(reads[k], t, f) is not None]

    for cond in cfg["conditions"]:
        keys = [k for k in V["per_network"] if k.split("/")[0] == cond and V["per_network"][k]["working"]]
        d1 = [frac_at(reads[k], t0) - frac_at(reads[k], t0 // 2) for k in keys
              if frac_at(reads[k], t0) is not None and frac_at(reads[k], t0 // 2) is not None]
        d2 = [frac_at(reads[k], t_end) - frac_at(reads[k], t0) for k in keys
              if frac_at(reads[k], t_end) is not None and frac_at(reads[k], t0) is not None]
        V["per_condition"][cond] = dict(n_working=len(keys), frac_t0=fracs(cond, t0), frac_end=fracs(cond, t_end),
                                        change_half_to_t0=d1, change_t0_to_end=d2,
                                        trend_half_to_t0=trend(d1), trend_t0_to_end=trend(d2))
    A = fracs("A", t0)
    V["sanity_A"] = bool(len(A) >= 2 and 60 <= np.mean(A) <= 90)
    V["vs_A"] = {}
    for cond in [c for c in cfg["conditions"] if c != "A"]:
        V["vs_A"][cond] = {f"{t}/{f}": compare(fracs("A", t, f), fracs(cond, t, f))
                           for t in (t0, t_end) for f in cfg["read"]["factors"]}
    primary = V["vs_A"]["B"][f"{t0}/0.05"]
    if not V["sanity_A"]:
        V["hypothesis"] = "not testable: condition A does not reproduce 60-90% active"
    else:
        V["hypothesis"] = {"lower": "supported", "same": "refuted", "higher": "refuted",
                           "unclear": "ambiguous", "not testable": "not testable"}[primary]
    with open(os.path.join(root, "verdict.json"), "w") as fh:
        json.dump(V, fh, indent=1)
    print(json.dumps({k: V[k] for k in ("sanity_A", "hypothesis", "vs_A", "per_condition")}, indent=1))
    return V


if __name__ == "__main__":
    {"read": read_all, "verdict": verdict}[sys.argv[1]](sys.argv[2], sys.argv[3])
