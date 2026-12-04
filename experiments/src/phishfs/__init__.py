"""phishfs: feature-selection metaheuristics for phishing detection."""
# Load-bearing import order and thread count (macOS, found in Task 9).
# lightgbm, xgboost and torch each bundle an OpenMP runtime. If torch is
# imported before lightgbm/xgboost, the first xgboost fit segfaults; if
# torch runs multi-threaded in a process that has loaded lightgbm/xgboost, the
# first large torch op hangs or segfaults. So: load lightgbm and xgboost first,
# then torch, then pin torch to one thread (the experiment workers are
# single-threaded by design anyway).
import lightgbm  # noqa: F401
import xgboost  # noqa: F401
import torch

torch.set_num_threads(1)
