"""Pure-NumPy FP64 forward engines & streaming equivalence check (zero torch/scipy)."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_INT_RE = re.compile(r"\d+")
_IH_RE = re.compile(r"^(?P<prefix>.*?)weight_ih_l(?P<idx>\d+)$")
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_ERF_VEC = np.frompyfunc(math.erf, 1, 1)


def _f64(arr: Any) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _act(x: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        return _sigmoid(x)
    if name == "silu":
        return x * _sigmoid(x)
    if name == "gelu":
        return 0.5 * x * (1.0 + _ERF_VEC(x * _INV_SQRT2).astype(np.float64))
    if name == "gelu_tanh":
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
    if name == "identity":
        return x.copy()
    raise ValueError(f"Unsupported activation: {name!r}.")


class NumpyFP64MLP:
    """Pure-NumPy FP64 MLP with batch, step, and chunk interfaces."""

    def __init__(
        self,
        weights: Sequence[np.ndarray],
        biases: Optional[Sequence[Optional[np.ndarray]]] = None,
        activation: str = "tanh",
    ) -> None:
        if not weights:
            raise ValueError("weights must contain at least one layer.")
        _act(np.zeros(1, dtype=np.float64), activation)
        self.weights = [_f64(w).copy() for w in weights]
        self.biases: List[Optional[np.ndarray]] = (
            [None] * len(self.weights) if biases is None else [None if b is None else _f64(b).copy() for b in biases]
        )
        if len(self.biases) != len(self.weights):
            raise ValueError("biases length must match weights length.")
        self.activation = activation

    @classmethod
    def from_state_dict_numpy(cls, weights_dict: Mapping[str, Any], activation: str = "tanh") -> "NumpyFP64MLP":
        keys = sorted(
            (k for k in weights_dict if k == "weight" or k.endswith(".weight")),
            key=lambda k: (tuple(int(m) for m in _INT_RE.findall(k)), k),
        )
        if not keys:
            raise ValueError("No '*.weight' keys found in weights_dict.")
        ws = [_f64(weights_dict[k]) for k in keys]
        bs = [weights_dict.get("bias" if k == "weight" else k[:-7] + ".bias") for k in keys]
        return cls(ws, bs, activation=activation)

    def init_state(self, batch_size: int) -> Tuple[()]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return ()

    def forward(self, x: Any) -> np.ndarray:
        h, last = _f64(x), len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + (0.0 if b is None else b)
            if i < last:
                h = _act(h, self.activation)
        return h

    def step(self, x_t: Any, state: Any = None) -> Tuple[np.ndarray, Tuple[()]]:
        arr = _f64(x_t)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D step input (B, d_in), got {arr.shape}.")
        return self.forward(arr), ()

    def chunk_forward(self, x: Any, state: Any = None) -> Tuple[np.ndarray, Tuple[()]]:
        arr = _f64(x)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D chunk input (B, T, d_in), got {arr.shape}.")
        return self.forward(arr), ()


class NumpyFP64RecurrentTrunk:
    """Multi-layer pure-NumPy FP64 GRU/RNN trunk with batch, step, and chunk execution."""

    def __init__(
        self,
        layers: Sequence[Mapping[str, Any]],
        cell: str = "gru",
        head_weight: Optional[np.ndarray] = None,
        head_bias: Optional[np.ndarray] = None,
    ) -> None:
        if cell not in ("gru", "rnn") or not layers:
            raise ValueError("Expected cell in ('gru', 'rnn') and non-empty layers.")
        self.cell, mult = cell, (3 if cell == "gru" else 1)
        self.layers: List[Dict[str, Optional[np.ndarray]]] = []
        self.hidden_sizes: List[int] = []
        for idx, cfg in enumerate(layers):
            w_ih, w_hh = _f64(cfg["weight_ih"]).copy(), _f64(cfg["weight_hh"]).copy()
            d_hid = w_hh.shape[1]
            if w_hh.shape != (mult * d_hid, d_hid) or w_ih.shape[0] != mult * d_hid:
                raise ValueError(f"Layer {idx} incompatible shapes {w_ih.shape}, {w_hh.shape}.")
            b_ih = None if cfg.get("bias_ih") is None else _f64(cfg["bias_ih"]).copy()
            b_hh = None if cfg.get("bias_hh") is None else _f64(cfg["bias_hh"]).copy()
            self.layers.append({"w_ih": w_ih, "w_hh": w_hh, "b_ih": b_ih, "b_hh": b_hh})
            self.hidden_sizes.append(d_hid)
        self.d_in = int(self.layers[0]["w_ih"].shape[1])  # type: ignore[union-attr]
        self.head_weight = None if head_weight is None else _f64(head_weight).copy()
        self.head_bias = None if head_bias is None else _f64(head_bias).copy()

    @classmethod
    def random(
        cls, d_in: int, d_hid: int, n_layers: int = 3, d_out: Optional[int] = None, cell: str = "gru", seed: int = 0
    ) -> "NumpyFP64RecurrentTrunk":
        rng, mult = np.random.default_rng(seed), (3 if cell == "gru" else 1)
        layers = [
            {
                "weight_ih": rng.normal(0.0, 1.0 / math.sqrt(d_in if i == 0 else d_hid), (mult * d_hid, d_in if i == 0 else d_hid)),
                "weight_hh": rng.normal(0.0, 1.0 / math.sqrt(d_hid), (mult * d_hid, d_hid)),
                "bias_ih": rng.normal(0.0, 0.05, (mult * d_hid,)),
                "bias_hh": rng.normal(0.0, 0.05, (mult * d_hid,)),
            }
            for i in range(n_layers)
        ]
        hw = None if d_out is None else rng.normal(0.0, 1.0 / math.sqrt(d_hid), (d_out, d_hid))
        hb = None if d_out is None else rng.normal(0.0, 0.05, (d_out,))
        return cls(layers=layers, cell=cell, head_weight=hw, head_bias=hb)

    @classmethod
    def from_state_dict_numpy(cls, weights_dict: Mapping[str, Any], cell: str = "gru") -> "NumpyFP64RecurrentTrunk":
        found = sorted(
            ((int(m.group("idx")), m.group("prefix"), k) for k in weights_dict if (m := _IH_RE.match(k))),
            key=lambda item: item[0],
        )
        if not found:
            raise ValueError("No '*weight_ih_l<idx>' keys found in weights_dict.")
        layers = [
            {
                "weight_ih": weights_dict[k_ih],
                "weight_hh": weights_dict[f"{p}weight_hh_l{i}"],
                "bias_ih": weights_dict.get(f"{p}bias_ih_l{i}"),
                "bias_hh": weights_dict.get(f"{p}bias_hh_l{i}"),
            }
            for i, p, k_ih in found
        ]
        hw = hb = None
        for name in ("head", "out", "fc"):
            if f"{name}.weight" in weights_dict:
                hw, hb = weights_dict[f"{name}.weight"], weights_dict.get(f"{name}.bias")
                break
        return cls(layers=layers, cell=cell, head_weight=hw, head_bias=hb)

    def init_state(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return tuple(np.zeros((batch_size, d), dtype=np.float64) for d in self.hidden_sizes)

    def _cell_step(self, gi: np.ndarray, h: np.ndarray, layer: Dict[str, Optional[np.ndarray]]) -> np.ndarray:
        gh = h @ layer["w_hh"].T + (0.0 if layer["b_hh"] is None else layer["b_hh"])  # type: ignore[union-attr]
        if self.cell == "rnn":
            return np.tanh(gi + gh)
        d = h.shape[-1]
        r = _sigmoid(gi[:, :d] + gh[:, :d])
        z = _sigmoid(gi[:, d : 2 * d] + gh[:, d : 2 * d])
        return (1.0 - z) * np.tanh(gi[:, 2 * d :] + r * gh[:, 2 * d :]) + z * h

    def _out(self, h: np.ndarray) -> np.ndarray:
        return h if self.head_weight is None else h @ self.head_weight.T + (0.0 if self.head_bias is None else self.head_bias)

    def step(self, x_t: Any, state: Optional[Sequence[np.ndarray]] = None) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        u = _f64(x_t)
        if u.ndim != 2 or u.shape[1] != self.d_in:
            raise ValueError(f"Expected step input (B, {self.d_in}), got {u.shape}.")
        cur = self.init_state(u.shape[0]) if state is None else tuple(_f64(s).copy() for s in state)
        if len(cur) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} state arrays, got {len(cur)}.")
        nxt: List[np.ndarray] = []
        for layer, h_prev in zip(self.layers, cur):
            gi = u @ layer["w_ih"].T + (0.0 if layer["b_ih"] is None else layer["b_ih"])  # type: ignore[union-attr]
            u = self._cell_step(gi, h_prev, layer)
            nxt.append(u)
        return self._out(u), tuple(nxt)

    def chunk_forward(self, x: Any, state: Optional[Sequence[np.ndarray]] = None) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        arr = _f64(x)
        if arr.ndim != 3 or arr.shape[2] != self.d_in:
            raise ValueError(f"Expected 3D input (B, T, {self.d_in}), got {arr.shape}.")
        cur = self.init_state(arr.shape[0]) if state is None else tuple(_f64(s).copy() for s in state)
        outs = []
        for t in range(arr.shape[1]):
            y_t, cur = self.step(arr[:, t, :], cur)
            outs.append(y_t)
        return np.stack(outs, axis=1), cur

    def forward(self, x: Any) -> np.ndarray:
        arr = _f64(x)
        if arr.ndim != 3 or arr.shape[2] != self.d_in:
            raise ValueError(f"Expected 3D input (B, T, {self.d_in}), got {arr.shape}.")
        bsz, seq_len, _ = arr.shape
        u_seq = arr
        for layer, d_hid in zip(self.layers, self.hidden_sizes):
            gi_seq = u_seq @ layer["w_ih"].T + (0.0 if layer["b_ih"] is None else layer["b_ih"])  # type: ignore[union-attr]
            h = np.zeros((bsz, d_hid), dtype=np.float64)
            h_seq = np.empty((bsz, seq_len, d_hid), dtype=np.float64)
            for t in range(seq_len):
                h = self._cell_step(gi_seq[:, t, :], h, layer)
                h_seq[:, t, :] = h
            u_seq = h_seq
        return self._out(u_seq)


def verify_streaming_fp64_equivalence(
    model_np: Any, x_seq: Any, split_points: Optional[Sequence[int]] = None, atol: float = 1e-12
) -> Dict[str, Any]:
    """Verify batch vs frame-streaming and continuous vs multi-chunk FP64 equivalence."""
    x = _f64(x_seq)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"x_seq must have shape (B>=1, T>=1, d_in), got {x.shape}.")
    bsz, seq_len, _ = x.shape
    y_batch = _f64(model_np.forward(x))

    st, stream = model_np.init_state(bsz), []
    for t in range(seq_len):
        y_t, st = model_np.step(x[:, t, :], st)
        stream.append(_f64(y_t))
    diff_stream = float(np.max(np.abs(y_batch - np.stack(stream, axis=1))))

    if split_points is None:
        splits = sorted({seq_len // 4, seq_len // 2, (3 * seq_len) // 4}) if seq_len >= 4 else ([seq_len // 2] if seq_len >= 2 else [])
    else:
        splits = sorted({int(s) for s in split_points})
        if any(s <= 0 or s >= seq_len for s in splits):
            raise ValueError(f"split_points must lie strictly in (0, {seq_len}), got {splits}.")

    y_cont = _f64(model_np.chunk_forward(x, model_np.init_state(bsz))[0])
    st_c, chunks, bounds = model_np.init_state(bsz), [], [0, *splits, seq_len]
    for a, b in zip(bounds[:-1], bounds[1:]):
        y_c, st_c = model_np.chunk_forward(x[:, a:b, :], st_c)
        chunks.append(_f64(y_c))
    y_chunked = np.concatenate(chunks, axis=1)
    diff_chunk = float(max(np.max(np.abs(y_cont - y_chunked)), np.max(np.abs(y_batch - y_chunked))))
    ok_s = bool(np.isfinite(diff_stream) and diff_stream < atol)
    ok_c = bool(np.isfinite(diff_chunk) and diff_chunk < atol)
    return {
        "max_abs_diff_stream": diff_stream,
        "max_abs_diff_chunk": diff_chunk,
        "passed_stream": ok_s,
        "passed_chunk": ok_c,
        "passed": bool(ok_s and ok_c),
        "atol": float(atol),
        "split_points": splits,
    }
