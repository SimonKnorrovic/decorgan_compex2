"""Learning log for one toy experiment, called from modelAE.py train() (marked # TOY:).

losses.csv    every iteration
probe.csv     groove measurements of each probe box at the chosen iterations
snap_<iteration>_<probe>.npz   raw output, discriminator maps and one section of every generator layer
"""
import csv
import json
import os
import time

import numpy as np
import torch

from toy import shapes


class ToyHook:
    def __init__(self, model, cfg_path):
        self.m, self.cfg = model, json.load(open(cfg_path))
        self.dir = os.path.dirname(os.path.abspath(cfg_path))
        self.g = self.cfg["groove"]
        self.at = set(self.cfg["snap_at"])
        self.probes = {}
        for name, size in self.cfg["probes"].items():
            pad = np.pad(shapes.plain(size), model.mask_margin)
            inp, dmask, mask = model.get_voxel_input_Dmask_mask(pad)
            self.probes[name] = (tuple(size), self.t(inp), self.t(mask), dmask)
        self.losses = csv.writer(open(os.path.join(self.dir, "losses.csv"), "w", buffering=1))
        self.losses.writerow(["iteration", "seconds", "d_real", "d_fake", "recon", "g"])
        self.table = csv.writer(open(os.path.join(self.dir, "probe.csv"), "w", buffering=1))
        self.table.writerow(["iteration", "probe", "groove_empty", "ridge_solid", "groove_score", "groove_depth",
                             "extra_voxels", "core_solid", "iou", "d_style", "code_norm"])
        self.probe(0)
        self.t0, self.paused = time.time(), 0.0

    def t(self, a):
        return torch.from_numpy(a).to(self.m.device)[None, None].float()

    def step(self, it, d_real, d_fake, recon, g):
        vals = [x.item() for x in (d_real, d_fake, recon, g)]
        self.losses.writerow([it, "%.2f" % (time.time() - self.t0 - self.paused)] + ["%.6f" % v for v in vals])
        if not np.all(np.isfinite(vals)):
            raise RuntimeError("non-finite loss at iteration %d" % it)
        if it in self.at:
            s = time.time()
            self.probe(it)
            self.paused += time.time() - s

    def probe(self, it):
        G, D, pad = self.m.generator, self.m.discriminator, self.m.mask_margin
        for name, (size, inp, mask, dmask) in self.probes.items():
            layers, hooks = {}, []
            for k in range(9):
                def keep(_, __, out, k=k):
                    a = out.detach()[0].abs().mean(0)
                    layers["layer_%d" % k] = a[:, :, a.shape[2] // 2].cpu().numpy()
                hooks.append(getattr(G, "conv_%d" % k).register_forward_hook(keep))
            with torch.no_grad():
                out = G(inp, G.style_codes[:1].view(1, -1, 1, 1, 1), mask)
                dmap = D(out)[0].cpu().numpy()
            for h in hooks:
                h.remove()
            raw = out[0, 0].cpu().numpy()
            np.savez_compressed(os.path.join(self.dir, "snap_%05d_%s.npz" % (it, name)), raw=raw.astype(np.float16),
                                d_style=dmap[0], d_any=dmap[-1], dmask=dmask, **layers)
            r = measure(raw > self.m.sampling_threshold, size, self.g, pad)
            r.update(d_style=float(dmap[0][dmask > 0].mean()), code_norm=float(G.style_codes[0].detach().norm()))
            self.table.writerow([it, name] + ["%.4f" % r[c] for c in
                                ("groove_empty", "ridge_solid", "groove_score", "groove_depth", "extra_voxels",
                                 "core_solid", "iou", "d_style", "code_norm")])
            print("TOY %5d %-8s groove score %.2f  depth %.2f  extra %d" %
                  (it, name, r["groove_score"], r["groove_depth"], r["extra_voxels"]), flush=True)


def measure(solid, size, g, pad):
    """groove_score: 1 = every groove voxel empty and every ridge voxel solid; 0 = no groove pattern at all."""
    box = solid[tuple(slice(pad, pad + s) for s in size)]
    gm, sh = shapes.groove_mask(size, **g), shapes.shell_mask(size, g["depth"])
    want = shapes.grooved(size, **g).astype(bool)
    empty, ridge = float((~box[gm]).mean()), float(box[sh & ~gm].mean())
    # depth: empty voxels from the surface inward, at the middle of the front and back faces, in groove rows
    rows = [y for y in range(size[1]) if (y - g["offset"]) % g["period"] < g["width"]]
    c = slice(size[0] // 4, 3 * size[0] // 4)
    lines = np.concatenate([box[c][:, rows, :].reshape(-1, size[2]), box[c][:, rows, ::-1].reshape(-1, size[2])])
    half = lines[:, :size[2] // 2]
    depth = np.where(half.any(1), half.argmax(1), half.shape[1]).mean()
    inter = (box & want).sum()
    return dict(groove_empty=empty, ridge_solid=ridge, groove_score=empty + ridge - 1, groove_depth=float(depth),
                extra_voxels=int(solid.sum() - box.sum()), core_solid=float(box[~sh].mean()),
                iou=float(inter / (solid.sum() + want.sum() - inter)))
