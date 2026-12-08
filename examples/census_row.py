import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def fmt(v):
    fv = float(v)
    if fv != fv:
        return "nan"
    return f"{fv:.6f}"

def show(tag, vals):
    x = Tensor(vals)
    spread = x.var()
    center = x.mean()
    center_s = fmt(center.item())
    spread.backward()
    gs = " ".join(fmt(v) for v in x.grad.tolist())
    print(tag, "v", fmt(spread.item()), "m", center_s, "g", gs, "dtype", spread.dtype, "n", len(vals))

if __name__ == "__main__":
    show("wide", [1.0, 2.0, 3.0, 4.0])
    show("pair", [1.0, 3.0])
    show("flat", [5.0, 5.0, 5.0])
    show("one", [8.0])
