# X8 federated LSTM with a 150-round cap (the 50-round runs were still improving); separate output folder
import types, torch
import s3lib as L, stage3_fl as F
F.ROUNDS = 150
torch.set_num_threads(8)
ctx = F.Ctx(types.SimpleNamespace(stage2="stage2", out="results_x8_lstm150", n_boot=1000, threads=8, force=False,
                                  seeds=L.SEEDS, radii=[300], tmp=None, device="cpu"))
for sc in L.SCENARIOS:
    F.exp_x8(ctx, sc, kinds=("lstm10",))
print("done", flush=True)
