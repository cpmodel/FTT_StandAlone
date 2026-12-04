import traceback
from ftt_source import RunFTT

settings = {
    "ftt_modules": "FTT-P, FTT-Tr",
    "scenarios": "S0, scenario_test",
    "simulation_end": "2050",
}
try:
    model = RunFTT(settings=settings)
    model.run()
except Exception:
    traceback.print_exc()