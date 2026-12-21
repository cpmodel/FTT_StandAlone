"""Run FTT and save the main results as simple CSV tables, in one go.

Run it from the FTT code folder (branch or main; the script can be saved anywhere), in the 'ftt' conda environment:
    python run_and_extract.py --tag branch232 --end 2030 --out "<folder for results>"
Optional: --inputs <folder containing S0> --utilities <Utilities folder>   (omit them if the inputs were copied into the checkout)
          --scenario S0   --pickle (also save the full output, large)
Writes <out>/<tag>/<VAR>.csv (long format: region, tech, year, value) and run_info.txt."""
import argparse, os, sys, time, pickle
sys.path.insert(0, os.getcwd())      # use the FTT code in the folder you run from
from pathlib import Path
import pandas as pd
import future_technology_transformation as ftt
from future_technology_transformation import RunFTT

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--end", default="2030"); ap.add_argument("--scenario", default="S0")
ap.add_argument("--inputs"); ap.add_argument("--utilities"); ap.add_argument("--pickle", action="store_true")
a = ap.parse_args()

VARS = [("MEWG", "T2TI"), ("MEWK", "T2TI"), ("MEWE", "T2TI"), ("TEWK", "VTTI"), ("TEWE", "VTTI")]   # power generation, capacity, emissions; transport fleet, emissions
print("code used:", Path(ftt.__file__).parent)
t0 = time.time()
m = RunFTT(inputs_path=a.inputs, utilities_path=a.utilities, settings={"scenarios": a.scenario, "simulation_end": a.end})
m.run()
print(f"run finished in {time.time() - t0:.0f} s")

out = Path(a.out) / a.tag; out.mkdir(parents=True, exist_ok=True)
saved = []
for var, dim2 in VARS:
    if var not in m.output[a.scenario]: print("not in output:", var); continue
    arr = m.output[a.scenario][var]
    idx = pd.MultiIndex.from_product([m.titles["RTI"], m.titles[dim2], m.timeline], names=["region", "tech", "year"])
    df = pd.Series(arr.ravel(), index=idx, name="value").reset_index()
    df.to_csv(out / f"{var}.csv", index=False); saved.append(f"{var}: {arr.shape}")
(out / "run_info.txt").write_text(f"tag {a.tag}\ncode {Path(ftt.__file__).parent}\ninputs {a.inputs}\nscenario {a.scenario}\nend {a.end}\nregions {len(m.titles['RTI'])}\n" + "\n".join(saved))
if a.pickle:
    with open(out / "Results.pickle", "wb") as f: pickle.dump(m.output, f)
print("saved to", out); print("\n".join(saved))
