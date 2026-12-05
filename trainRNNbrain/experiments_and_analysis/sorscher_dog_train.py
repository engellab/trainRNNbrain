"""Train one Sorscher path-integration network for the DoG-target test (rules entry rules-sorscher-dog-target).

Reads every fixed value from configs/sorscher_dog.yaml; the launcher passes only the condition and the seed.
Training follows the original trainer.py: Adam on all weights, cross-entropy between the softmax of the output and the
place code, plus weight_decay x sum(W_hh^2). Saves the four matrices at every read step to
<out>/<condition>/s<seed>/w_<step>.pt and the logged loss and decoding error to log.npz.

Usage: python sorscher_dog_train.py <config yaml> <condition> <seed> <out root>
"""
import os
import sys
import time

import numpy as np
import torch
import yaml

import sorscher_net as sn


def settings(cfg_path, condition):
    """The resolved settings of one condition: the defaults with the condition's overrides.

    Args:
        cfg_path: str, path to sorscher_dog.yaml.  condition: str, a key of `conditions`.
    Returns:
        dict of settings.
    """
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    return {**cfg["defaults"], **cfg["conditions"][condition]}


def main(cfg_path, condition, seed, out_root):
    """Train and save one network.

    Args:
        cfg_path: str.  condition: str.  seed: int.  out_root: str.
    Returns:
        None. Writes w_<step>.pt files, log.npz and settings.yaml under <out_root>/<condition>/s<seed>/.
    """
    s = settings(cfg_path, condition)
    out = os.path.join(out_root, condition, f"s{seed}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "settings.yaml"), "w") as fh:
        yaml.safe_dump({**s, "condition": condition, "seed": seed}, fh)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    model = sn.SorscherRNN(s["Np"], s["Ng"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=s["learning_rate"])
    W = sn.torch_layout(model)
    centres = torch.tensor(sn.place_centres(s["Np"], s["box"]), device=dev)
    rs = np.random.RandomState(seed)
    gen = torch.Generator(device=dev).manual_seed(seed + 1000)
    read_steps = set(s["read_steps"])
    log_loss, log_err, buf_l, buf_e = [], [], [], []
    t0 = time.time()
    for step in range(s["n_train_steps"] + 1):
        if step in read_steps:
            torch.save({k: v.detach().cpu().clone() for k, v in W.items()}, os.path.join(out, f"w_{step}.pt"))
        if step == s["n_train_steps"]:
            break
        b = sn.batch_tensors(rs, s["batch_size"], s["sequence_length"], s["box"], centres,
                             s["place_cell_rf"], s["surround_scale"], s["DoG"], dev)
        logits = sn.rates(W, b["v"], b["p0"], s["sigma_rec"], gen) @ W["dec"]
        loss = -(b["y"] * torch.log_softmax(logits, -1)).sum(-1).mean() + s["weight_decay"] * (W["rec"] ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        buf_l.append(loss.item())
        buf_e.append(sn.decode_err_cm(logits.detach(), b["pos"], centres))
        if (step + 1) % s["log_every"] == 0:
            log_loss.append(np.mean(buf_l)); log_err.append(np.mean(buf_e)); buf_l, buf_e = [], []
            print(f"{condition} s{seed} step {step + 1}: loss {log_loss[-1]:.4f}, error {log_err[-1]:.2f} cm, "
                  f"{(time.time() - t0) / (step + 1) * 1000:.1f} ms/step", flush=True)
            np.savez(os.path.join(out, "log.npz"), loss=log_loss, err_cm=log_err, every=s["log_every"])
    print(f"done {out} in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
