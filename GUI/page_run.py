from nicegui import ui, run
import pickle
import configparser
from pathlib import Path
from queue import Queue
from threading import Event

from .shared import shared_layout
from .state import state

from ftt_source.support.data_loading import get_valid_ftt_models

# Queues and log live at module level so a run keeps reporting when the user changes page and comes back.
_progress_queue = Queue()
_log_queue = Queue()
LOG_FILE = Path('Output') / 'last_run.log'


def _log(message):
    """Add a line to the last-run log (memory and file)."""
    state.run_log.append(str(message))
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(str(message) + '\n')
    except OSError:
        pass


def _reset_log():
    state.run_log.clear()
    state.run_progress = 0.0
    try:
        LOG_FILE.unlink()
    except OSError:
        pass


def _drain():
    while not _log_queue.empty():
        _log(_log_queue.get())
    while not _progress_queue.empty():
        current, total = _progress_queue.get()
        state.run_progress = current / total if total > 0 else 0.0

def render_run_page():
    # Add shared layout (header, footer, etc.)
    shared_layout()

    # Add row for the two columns
    with ui.row().classes('items-stretch w-full no-wrap gap-6'):
        # Left col (2/3 width)
        with ui.column().classes('w-2/3'):
            with ui.card().classes('w-full h-full p-6 shadow-sm border border-gray-200'):
                ui.label('Model Configuration').classes('text-h6 mb-2')
                
                # Layout grid for inputs inside the card to look cleaner
                with ui.grid(columns=2).classes('w-full gap-4'):
                    available_models = get_valid_ftt_models()
                    model_select = ui.select(available_models, value=['FTT-P'], label='Model(s) to run', multiple=True)

                    available_scenarios = get_available_scenarios()
                    scenario_select = ui.select(available_scenarios, value=['S0'], label='Scenario(s) to run', multiple=True)

                    default_horizon = 2050
                    horizon = ui.number(label = 'End year', value=default_horizon,
                                        validation = {'Enter a valid year between 2020 and 2050.': 
                                                    lambda value: int(value) >= 2020 and
                                                        int(value) <= 2050 and
                                                        len(str(value)) > 0})

                    output_name = ui.input(label='Output name', value='Results',
                                            validation = {'Enter a valid name.':
                                                            lambda value: len(str(value)) > 0})

                ui.separator().classes('my-4')
                with ui.row().classes('w-full justify-center gap-4'):
                    run_btn = ui.button('Run', on_click=lambda: start_run()).classes('w-30 h-14 text-lg')
                    stop_btn = ui.button('Stop', on_click=lambda: request_stop(), color='red').classes('w-30 h-14 text-lg')
                    stop_btn.disable()

        # Right col (1/3 width)
        with ui.column().classes('w-1/3'):
            with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
                ui.label('Run Progress').classes('text-h6 mb-2')

                progress_bar = ui.linear_progress(value=0, show_value=False).classes('w-full h-5 mb-4').props('track-color=gray-600')

                log_console = ui.log(max_lines=2000).classes('w-full h-64 bg-slate-900 text-green-400 text-xs font-mono p-2 rounded')

    # --- Run Logic ---
    # Create queues for progress and log updates from backend thread
    progress_queue = _progress_queue
    log_queue = _log_queue
    shown = {'n': 0}

    # Show the last run again when the page is opened (also after the app was restarted)
    if not state.run_log and LOG_FILE.exists():
        try:
            state.run_log.extend(LOG_FILE.read_text(encoding='utf-8').splitlines())
        except OSError:
            pass
    for line in state.run_log:
        log_console.push(line)
    shown['n'] = len(state.run_log)
    progress_bar.set_value(state.run_progress)

    def set_inputs_enabled(enabled):
        inputs = [model_select, scenario_select, horizon, output_name]
        for input_element in inputs:
            input_element.enable() if enabled else input_element.disable()

    def request_stop():
        if state.stop_event and state.is_running:
            state.stop_event.set()
            stop_btn.disable()
            # Route through log_queue (not a direct push) so it stays in order with backend messages
            log_queue.put("Stopping run...")
    
    async def update_from_queues():
        """Pull updates from queues and update UI"""
        _drain()
        progress_bar.set_value(state.run_progress)
        progress_bar.props('instant-feedback')
        for line in state.run_log[shown['n']:]:
            log_console.push(line)
        shown['n'] = len(state.run_log)
    
    # One timer per page view keeps the log and progress bar in step with the running model
    ui.timer(0.2, update_from_queues)
    if state.is_running:
        run_btn.disable()
        stop_btn.enable()
        set_inputs_enabled(False)

    async def start_run():
        # Prepare cancellation state before making the Stop button clickable
        run_btn.disable()
        state.is_running = True
        state.stop_event = Event()
        stop_event = state.stop_event
        set_inputs_enabled(False)
        stop_btn.enable()
        progress_bar.set_value(0)
        log_console.clear()
        _reset_log()
        shown['n'] = 0
        
        try:
            # Capture values
            models_value = model_select.value
            end_year_value = int(horizon.value)
            scenarios_value = scenario_select.value
            output_value = output_name.value

            # Execute model (IO bound thread)
            _log("Initializing model run...")
            _log(f"Models: {', '.join(models_value)}")
            _log(f"Scenarios: {', '.join(scenarios_value)}")
            _log(f"End year: {end_year_value}")
            _log("-" * 40)
            
            await run.io_bound(execute_model, models_value, end_year_value,
                                scenarios_value, output_value, progress_queue, log_queue, stop_event)
            
            await update_from_queues()
            progress_bar.set_value(1.0)
            _log("-" * 40)
            _log("SUCCESS: Results written to pickle.")
            ui.notify('Run Complete', type='positive')
            
        except Exception as e:
            from ftt_source.model_class import RunCancelledError

            await update_from_queues()  # flush any pending log messages first
            _log("-" * 40)
            if isinstance(e, RunCancelledError):
                _log("Run cancelled by user.")
                ui.notify('Run cancelled', type='warning')
            else:
                _log(f"CRITICAL ERROR: {str(e)}")
                ui.notify('Error', type='negative')
        finally:
            _drain()
            state.is_running = False
            state.stop_event = None
            try:
                await update_from_queues()
                run_btn.enable()
                stop_btn.disable()
                set_inputs_enabled(True)
            except RuntimeError:
                pass   # the page was left during the run; the log is kept in state.run_log

def execute_model(models, end_year, scenarios, output_name, progress_queue, log_queue, stop_event):
    """
    Function to update settings.ini with front end selections,
    call model run, and write output to pickle file.

    Args:
        models: List of models to run
        end_year: End year for simulation
        scenarios: List of scenarios to run
        output_name: Name for output pickle file
        progress_queue: Queue for progress updates (current, total)
        log_queue: Queue for log messages
    """
    # Define callbacks to push updates to queues
    def progress_callback(current, total):
        """Called by model to report progress"""
        progress_queue.put((current, total))
    
    def log_callback(message):
        """Called by model to report log messages"""
        log_queue.put(message)

    def stop_callback():
        """Called by model to check whether the user requested cancellation."""
        return stop_event.is_set()
    
    config = configparser.ConfigParser()
    config.read('settings.ini')
    config.set('settings', 'enable_modules',", ".join(models))
    config.set('settings', 'simulation_end', str(end_year))
    config.set('settings', 'model_end', str(end_year))
    config.set('settings', "scenarios",", ".join(scenarios))
    with open('settings.ini', 'w') as configfile:
        config.write(configfile)
    
    # Import RunFTT only when needed (lazy loading for faster GUI startup)
    from ftt_source.model_class import RunFTT, RunCancelledError
    
    # Create model with callbacks
    model = RunFTT(progress_callback=progress_callback, log_callback=log_callback,
                   stop_callback=stop_callback)

    # Input loading isn't cancellable, so stop may already have been requested by now
    if stop_event.is_set():
        raise RunCancelledError("Run cancelled by user")

    log_queue.put("Running model...")
    model.run()
    
    # Save output for all scenarios to pickle
    results =  model.output

    # Create Output folder if it doesn't exist
    (Path('.') / 'Output').mkdir(parents=True, exist_ok=True)

    safe_output_name = Path(output_name).name.strip()
    if len(safe_output_name) < 1 or safe_output_name in {'.', '..'}:
        safe_output_name = 'results'

    with open(Path('.') / 'Output' / f'{safe_output_name}.pickle', 'wb') as f:
        pickle.dump(results, f)
    
    log_queue.put(f"Results saved to Output/{safe_output_name}.pickle")
    
def get_available_scenarios():
    """
    Returns a list of available scenario names based on the folders located in
    Inputs folder (exclues folders with _prefix)

    Returns:
        scenario_list: List of available scenario names
    """
    input_path = Path('Inputs')
    if not input_path.exists():
        return []
    scenario_list = [folder.name for folder in input_path.iterdir() if folder.is_dir() and not folder.name.startswith('_')]
    return scenario_list
