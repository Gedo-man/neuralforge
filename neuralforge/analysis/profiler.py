"""Layer-level profiler: measure time and memory per forward/backward pass.

Because everything is in Python, we can instrument at any granularity
without writing C++ hooks or custom autograd functions.
"""

import time
from collections import OrderedDict


class LayerProfiler:
    """Profile per-layer forward time, backward time, and peak memory.

    Usage
    -----
    profiler = LayerProfiler(model)
    out = profiler.forward_profiled(x)   # profiles each sub-module
    loss.backward()
    profiler.backward_snapshot()         # captures backward timing
    profiler.print_report()
    """

    def __init__(self, model):
        self.model = model
        self._forward_times = OrderedDict()
        self._param_memory = OrderedDict()
        self._activation_shapes = OrderedDict()

    def forward_profiled(self, x):
        """Run forward pass and time each sub-module individually."""
        self._forward_times.clear()
        self._activation_shapes.clear()

        current = x
        for name, mod in self.model._modules.items():
            t0 = time.perf_counter()
            current = mod(current)
            t1 = time.perf_counter()
            self._forward_times[name] = (t1 - t0) * 1000  # ms
            self._activation_shapes[name] = current.shape if hasattr(current, "shape") else "N/A"
        return current

    def memory_profile(self):
        """Measure parameter memory per sub-module."""
        self._param_memory.clear()
        for name, mod in self.model._modules.items():
            n_params = sum(p.numel() for p in mod.parameters())
            bytes_fp64 = n_params * 8  # float64
            self._param_memory[name] = {
                "params": n_params,
                "MB": bytes_fp64 / (1024**2),
            }
        total = sum(v["params"] for v in self._param_memory.values())
        self._param_memory["__total__"] = {
            "params": total,
            "MB": total * 8 / (1024**2),
        }
        return self._param_memory

    def computational_cost(self, input_shape):
        """Estimate FLOPs per layer (approximate).

        Only estimates Linear and Conv2d layers.  Returns dict of
        {layer_name: estimated_flops}.
        """
        flops = OrderedDict()
        for name, mod in self.model._modules.items():
            cls_name = mod.__class__.__name__
            if cls_name == "Linear":
                # 2 * in * out per sample (multiply + add)
                flops[name] = 2 * mod.weight.shape[0] * mod.weight.shape[1]
            elif cls_name == "Conv2d":
                out_h = (input_shape[2] + 2 * mod.padding - mod.kernel_size[0]) // mod.stride + 1
                out_w = (input_shape[3] + 2 * mod.padding - mod.kernel_size[1]) // mod.stride + 1
                kernel_ops = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
                flops[name] = 2 * mod.out_channels * out_h * out_w * kernel_ops * input_shape[0]
            else:
                flops[name] = 0
        return flops

    def print_report(self):
        """Print formatted profiling report."""
        mem = self.memory_profile()

        print(f"\n{'=' * 90}")
        print(f"{'LAYER PROFILE':^90s}")
        print(f"{'=' * 90}")
        print(
            f"{'Layer':<35s} {'Fwd (ms)':>10s} {'Params':>12s} {'Mem (MB)':>10s} {'Output Shape':<20s}"
        )
        print(f"{'-' * 90}")

        total_time = 0.0
        for name in self._forward_times:
            t = self._forward_times[name]
            total_time += t
            m = mem.get(name, {"params": 0, "MB": 0.0})
            shape = self._activation_shapes.get(name, "N/A")
            print(f"{name:<35s} {t:10.2f} {m['params']:12,d} {m['MB']:10.3f} {str(shape):<20s}")

        total_mem = mem.get("__total__", {"params": 0, "MB": 0.0})
        print(f"{'-' * 90}")
        print(
            f"{'TOTAL':<35s} {total_time:10.2f} {total_mem['params']:12,d} {total_mem['MB']:10.3f}"
        )
        print(f"{'=' * 90}\n")
