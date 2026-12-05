# %% [markdown]
# # More HMM states: 6 vs 8 vs 9 vs 10 (same regime-adaptive Kelly engine as fund_states6.py)
# Same rules, Kelly 0.25 and 0.5, with and without drawdown brake. Also reports how many states have enough
# history (≥ 60 effective days) to get their own playbook — states below that fall back to the default.

# %%
import io, contextlib, pandas as pd, numpy as np
src = open("fund_states6.py").read().split("res = {")[0]
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, g)
perf, wb, DATES, r0 = g["perf"], g["with_brake"], g["DATES"], g["r0"]
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
rows, books = {}, {}
for n in (6, 8, 9, 10):
    for c in (0.25, 0.5):
        r, W, gross, pb = g["run_states"](n, c)
        for brake in (False, True):
            rr = wb(r, pd.Series(1.0, index=DATES)) if brake else r
            name = f"{n} states, Kelly {c}{' + brake' if brake else ''}"
            for lab, (a, b) in {"design 2000-12": ("2000-01-01", "2012-12-31"), "check 2013-now": ("2013-01-01", "2100"),
                                "ALL": ("2000-01-01", "2100")}.items():
                rows[(name, lab)] = perf(rr, a, b)
        books[(n, c)] = pb
        print(f"done {n} states Kelly {c}", flush=True)
T = pd.DataFrame(rows).T
print(T)
print("\nSummary (ALL 2000-now): return % / Sharpe / worst drop %")
summ = {}
for n in (6, 8, 9, 10):
    for c in (0.25, 0.5):
        for br in ("", " + brake"):
            k = f"{n} states, Kelly {c}{br}"
            summ.setdefault(f"Kelly {c}{br}", {})[n] = f"{T.loc[(k,'ALL'),'CAGR']} / {T.loc[(k,'ALL'),'Sharpe']} / {T.loc[(k,'ALL'),'MaxDD']}"
print(pd.DataFrame(summ))
print("\nUnseen 2013-now return % / Sharpe:")
print(pd.DataFrame({f"Kelly {c}{br}": {n: f"{T.loc[(f'{n} states, Kelly {c}{br}','check 2013-now'),'CAGR']} / {T.loc[(f'{n} states, Kelly {c}{br}','check 2013-now'),'Sharpe']}"
                                       for n in (6, 8, 9, 10)} for c in (0.25, 0.5) for br in ("", " + brake")}))
for n in (8, 10):
    print(f"\nPlaybook {n} states, Kelly 0.5:"); print(books[(n, 0.5)])
