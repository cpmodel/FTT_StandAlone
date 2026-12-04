"""
Service layer shared by the GUI pages and any other front end (for example the policy platform).

The functions here contain no GUI code: they list scenarios, write policy packages, run the model and
read results.
"""
import pickle
from functools import lru_cache
from pathlib import Path

from ftt_source.paths import get_inputs_path


def list_scenarios(inputs_path=None):
    """Scenario folders under Inputs (folders starting with _ are ignored)."""
    root = Path(inputs_path) if inputs_path else Path(get_inputs_path())
    if not root.exists():
        return []
    return sorted(f.name for f in root.iterdir() if f.is_dir() and not f.name.startswith("_"))


def create_policy_scenario(package, inputs_path=None):
    """Write a policy package as a scenario folder and return its path."""
    from ftt_source.policy import write_scenario
    return write_scenario(package, inputs_path=inputs_path)


def run_model(models, scenarios, end_year, output_name="Results", output_dir="Output",
              progress_callback=None, log_callback=None, stop_callback=None):
    """Run the model and save all scenario outputs to ``<output_dir>/<output_name>.pickle``.

    Returns the path of the pickle file. Cancelling raises ``RunCancelledError``.
    """
    from ftt_source.model_class import RunFTT, RunCancelledError

    settings = {"enable_modules": ", ".join(models), "scenarios": ", ".join(scenarios),
                "simulation_end": str(end_year), "model_end": str(end_year)}
    model = RunFTT(settings=settings, progress_callback=progress_callback,
                   log_callback=log_callback, stop_callback=stop_callback)
    # Input loading cannot be cancelled, so a stop may already be pending.
    if stop_callback and stop_callback():
        raise RunCancelledError("Run cancelled by user")
    if log_callback:
        log_callback("Running model...")
    model.run()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = Path(output_name).name.strip()
    if len(safe) < 1 or safe in {".", ".."}:
        safe = "results"
    path = out_dir / f"{safe}.pickle"
    with open(path, "wb") as f:
        pickle.dump(model.output, f)
    if log_callback:
        log_callback(f"Results saved to {path.as_posix()}")
    return path


def load_results(path):
    """Load a results pickle written by :func:`run_model`."""
    with open(path, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def get_classifications():
    """Country, power technology and vehicle type labels from the classification titles."""
    from ftt_source.support import titles_functions
    titles = titles_functions.load_titles()
    return {"countries": [str(x) for x in titles["RTI"]],
            "power_technologies": [str(x) for x in titles["T2TI"]],
            "vehicle_types": [str(x) for x in titles["VTTI"]],
            "carriers": [str(x) for x in titles["JTI"]]}


def list_result_files(output_dir="Output"):
    """Result pickles in the output folder, newest first."""
    folder = Path(output_dir)
    if not folder.exists():
        return []
    return [f.name for f in sorted(folder.glob("*.pickle"), key=lambda f: f.stat().st_mtime, reverse=True)]
