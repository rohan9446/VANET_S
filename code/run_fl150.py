# Federated MLP (X8) with the same 150-round cap as the LSTM; separate output folder
import types, torch
import s3lib as L, stage3_fl as F
F.ROUNDS = 150
torch.set_num_threads(8)
ctx = F.Ctx(types.SimpleNamespace(stage2="stage2", out="results_fl150", n_boot=1000, threads=8, force=False,
                                  seeds=L.SEEDS, radii=[300], tmp=None, device="cpu"))
for sc in L.SCENARIOS:
    F.exp_x8(ctx, sc, kinds=("mlp",))
print("done", flush=True)
