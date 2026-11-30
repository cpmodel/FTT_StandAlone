from nicegui import ui

from ftt_source import service
from ftt_source.support.data_loading import get_valid_ftt_models

from .shared import shared_layout
from .state import state

# Modules that have policy levers in the first version
POLICY_MODULES = {'FTT-P': 'Power', 'FTT-Tr': 'Transport'}


def render_scope_page():
    shared_layout()
    countries = service.get_classifications()['countries']
    available = [m for m in get_valid_ftt_models() if m in POLICY_MODULES]

    with ui.row().classes('items-stretch w-full no-wrap gap-6'):
        with ui.column().classes('w-2/3'):
            with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
                ui.label('Countries in scope').classes('text-h6 mb-1')
                ui.label('Policies and results apply to these countries. The model always runs for all '
                         f'{len(countries)} countries; the selection decides where policies are set and what is shown.'
                         ).classes('text-sm text-gray-500 mb-2')
                summary = ui.label().classes('text-sm font-medium mb-2')

                def refresh_summary():
                    n = len(state.selected_countries)
                    summary.set_text(f'{n} of {len(countries)} countries selected' if n else 'No countries selected')

                select = ui.select(countries, value=state.selected_countries, multiple=True, with_input=True,
                                   label='Search and select countries').props('use-chips outlined').classes('w-full')
                select.on_value_change(lambda e: (setattr(state, 'selected_countries', list(e.value)), refresh_summary()))

                with ui.row().classes('gap-2 mt-2'):
                    ui.button('Select all', on_click=lambda: select.set_value(list(countries))).props('flat dense')
                    ui.button('Clear', on_click=lambda: select.set_value([])).props('flat dense')

                ui.separator().classes('my-3')
                ui.label('Or paste a list of countries (one per line, or comma separated)').classes('text-sm')
                paste = ui.textarea(placeholder='Germany\nPoland\nIN').props('outlined dense').classes('w-full')

                def add_pasted():
                    from ftt_source.policy import resolve_countries
                    names = [x.strip() for x in paste.value.replace(',', '\n').splitlines() if x.strip()]
                    try:
                        found = resolve_countries(names, countries)
                    except ValueError as err:
                        ui.notify(str(err), type='negative')
                        return
                    select.set_value(list(dict.fromkeys(list(select.value) + found)))
                    paste.set_value('')

                ui.button('Add to selection', on_click=add_pasted).props('flat dense')
                refresh_summary()

        with ui.column().classes('w-1/3'):
            with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
                ui.label('Sectors and horizon').classes('text-h6 mb-2')
                ui.label('Sectors with policy levers').classes('text-sm font-medium')
                for module in available:
                    ui.checkbox(POLICY_MODULES[module], value=module in state.selected_modules,
                                on_change=lambda e, m=module: _toggle_module(m, e.value))
                ui.number(label='End year', value=state.end_year, format='%d', precision=0,
                          validation={'Enter a year between 2020 and 2050.': lambda v: v is not None and 2020 <= int(v) <= 2050}
                          ).props('dense outlined').classes('w-36 mt-3').bind_value(state, 'end_year')
                ui.separator().classes('my-3')
                ui.button('Next: set policies', icon='arrow_forward',
                          on_click=lambda: ui.navigate.to('/policies')).props('color=primary')


def _toggle_module(module, on):
    mods = [m for m in state.selected_modules if m != module]
    state.selected_modules = mods + [module] if on else mods
