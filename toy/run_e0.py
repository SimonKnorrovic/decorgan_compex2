"""E0: one plain box, one grooved box. Can the network memorise one feature?

.venv/bin/python toy/run_e0.py --name E0 --iterations 1000 [--device cpu|mps]
Everything goes to toy/runs/<name>/ (splits, data, checkpoints, logs).
"""
import argparse
import json
import os
import runpy
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="E0")
ap.add_argument("--iterations", type=int, default=1000)
ap.add_argument("--device", default="cpu")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
os.environ["FACADE_DEVICE"] = a.device
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from toy import shapes  # noqa: E402

W = os.path.join(R, "toy", "runs", a.name)
if os.path.exists(W):
    sys.exit("toy/runs/%s exists: choose another --name" % a.name)
os.makedirs(W + "/splits")
os.chdir(W)
size = (32, 32, 32)
shapes.write("data", "plain", shapes.plain(size))
shapes.write("data", "grooved", shapes.grooved(size, **shapes.GROOVE))
per_epoch = min(50, a.iterations)       # the content list repeats the box, like the original *_repeat lists
open("splits/style_toy.txt", "w").write("grooved\n")
open("splits/content_toy.txt", "w").write("plain\n" * per_epoch)
json.dump(dict(experiment="E0", groove=shapes.GROOVE, seed=a.seed, device=a.device, iterations=a.iterations,
               snap_at=[10, 25, 50, 100, 250, 500, 1000], probes=dict(trained=size, taller=(32, 48, 32))),
          open("experiment.json", "w"), indent=1)
os.environ["TOY_LOG"] = W + "/experiment.json"

import numpy as np  # noqa: E402
import torch  # noqa: E402
np.random.seed(a.seed)
torch.manual_seed(a.seed)
sys.argv = ["main.py", "--data_style", "style_toy", "--data_content", "content_toy", "--data_dir", "./data/",
            "--alpha", "0.5", "--beta", "10.0", "--input_size", "32", "--output_size", "128", "--asymmetry", "--train",
            "--epoch", str(a.iterations // per_epoch), "--sample_dir", "samples"]
runpy.run_path(os.path.join(R, "main.py"), run_name="__main__")
