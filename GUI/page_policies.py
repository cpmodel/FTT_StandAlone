from nicegui import ui

from ftt_source import service
from ftt_source.policy import LEVERS, describe_policy, make_policy
from ftt_source.policy.preview import policy_warnings, preview_policy

from .shared import shared_layout
from .state import state

MODE_LABELS = {'set': 'Set to value', 'add': 'Add to existing', 'multiply': 'Multiply existing'}


def render_policies_page():
    shared_layout()
    classes = service.get_classifications()
    module_of_sector = {'Power': 'FTT-P', 'Transport': 'FTT-Tr'}
    levers = {k: l for k, l in LEVERS.items() if l.module in state.selected_modules}

    if not state.selected_countries:
        with ui.card().classes('w-full p-6 border border-gray-200'):
            ui.label('Choose countries first').classes('text-h6')
            ui.label('Policies are set for the countries chosen on the Scope page.').classes('text-sm text-gray-500')
            ui.button('Go to Scope', icon='arrow_back', on_click=lambda: ui.navigate.to('/scope')).props('flat')
        return
    if not levers:
        ui.label('No sectors with policy levers are selected on the Scope page.')
        return

    with ui.row().classes('items-start w-full no-wrap gap-6'):
        # ---------------- left: add a policy ----------------
        with ui.column().classes('w-1/2'):
            with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
                ui.label('Add a policy').classes('text-h6 mb-2')
                options = {k: f'{l.sector}: {l.label}' for k, l in levers.items()}
                lever_sel = ui.select(options, value=next(iter(options)), label='Policy lever').props('outlined dense').classes('w-full')
                help_text = ui.label().classes('text-xs text-gray-500 mb-2')
                unit_text = ui.label().classes('text-sm font-medium')

                country_sel = ui.select(state.selected_countries, value=list(state.selected_countries), multiple=True,
                                        with_input=True, label='Countries').props('use-chips outlined dense').classes('w-full')
                tech_sel = ui.select([], value=[], multiple=True, with_input=True, label='Technologies or vehicle types'
                                     ).props('use-chips outlined dense').classes('w-full')
                with ui.row().classes('gap-3 w-full'):
                    start = ui.number(label='Start year', value=2026, format='%d', precision=0).props('dense outlined').classes('w-28')
                    end = ui.number(label='End year', value=state.end_year, format='%d', precision=0).props('dense outlined').classes('w-28')
                with ui.row().classes('gap-3 w-full items-end'):
                    value = ui.number(label='Value', value=0).props('dense outlined').classes('w-36')
                    mode = ui.select(MODE_LABELS, value='set', label='How').props('dense outlined').classes('w-44')
                    phase = ui.number(label='Phase-in (years)', value=0, format='%d', precision=0).props('dense outlined').classes('w-36')

                def on_lever_change():
                    lever = LEVERS[lever_sel.value]
                    help_text.set_text(lever.help)
                    unit_text.set_text(f'Unit: {lever.unit}')
                    tech_sel.set_visibility(lever.kind == 'series_tech')
                    mode.set_visibility(lever.kind != 'mandate')
                    phase.set_visibility(lever.kind != 'mandate')
                    if lever.kind == 'series_tech':
                        tech_sel.set_options(classes['power_technologies'] if lever.module == 'FTT-P'
                                             else classes['vehicle_types'], value=[])
                lever_sel.on_value_change(lambda _: on_lever_change())
                on_lever_change()

                def current_policy():
                    return make_policy(lever_sel.value, country_sel.value, start.value, end.value, value.value,
                                       mode.value, phase.value, tech_sel.value)

                @ui.refreshable
                def existing_panel():
                    try:
                        policy = current_policy()
                        table = preview_policy(policy)
                        warnings = policy_warnings(policy)
                    except (ValueError, KeyError, FileNotFoundError):
                        return    # incomplete form: nothing to compare yet
                    year = table.attrs.get('year')
                    when = f' in {year}' if year else ''
                    ui.label(f'Baseline (S0) against this policy{when}').classes('text-sm font-medium mt-3')
                    rows = [{'country': r.country.split(' ', 1)[1], 's0': f'{r.s0:,.4g}', 'new': f'{r.with_policy:,.4g}'}
                            for r in table.itertuples()]
                    cols = [{'name': 'country', 'label': 'Country', 'field': 'country', 'align': 'left'},
                            {'name': 's0', 'label': 'In S0', 'field': 's0', 'align': 'right'},
                            {'name': 'new', 'label': 'With policy', 'field': 'new', 'align': 'right'}]
                    ui.table(columns=cols, rows=rows, row_key='country', pagination=6).props('dense flat').classes('w-full')
                    for w in warnings:
                        ui.label(w).classes('text-sm text-orange-600')
                existing_panel()
                for control in (lever_sel, country_sel, tech_sel, start, end, value, mode, phase):
                    control.on_value_change(lambda _: existing_panel.refresh())

                async def add_policy():
                    try:
                        policy = current_policy()
                    except ValueError as err:
                        ui.notify(str(err), type='negative')
                        return
                    warnings = policy_warnings(policy)
                    if warnings:
                        with ui.dialog() as dialog, ui.card().classes('w-[34rem]'):
                            ui.label('This policy changes values that S0 already has').classes('text-h6')
                            for w in warnings[:8]:
                                ui.label(w).classes('text-sm')
                            if len(warnings) > 8:
                                ui.label(f'... and {len(warnings) - 8} more').classes('text-sm')
                            with ui.row().classes('gap-2 mt-2'):
                                ui.button('Add as it is', on_click=lambda: dialog.submit('keep')).props('flat')
                                if policy.get('mode') == 'set' and LEVERS[policy['lever']].kind != 'mandate':
                                    ui.button('Switch to "Add to existing"', on_click=lambda: dialog.submit('add')
                                              ).props('color=primary')
                                ui.button('Cancel', on_click=lambda: dialog.submit('cancel')).props('flat color=red')
                        choice = await dialog
                        if choice in (None, 'cancel'):
                            return
                        if choice == 'add':
                            policy['mode'] = 'add'
                            mode.set_value('add')
                    state.policies.append(policy)
                    package_list.refresh()

                ui.button('Add to package', icon='add', on_click=add_policy).props('color=primary').classes('mt-3')

        # ---------------- right: the package ----------------
        with ui.column().classes('w-1/2'):
            with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
                ui.label('Policy package').classes('text-h6 mb-2')
                name = ui.input(label='Scenario name', value=state.package_name,
                                validation={'Use letters, digits, _ or - (not S0).':
                                            lambda v: bool(v) and v.replace('_', '').replace('-', '').isalnum() and v != 'S0'}
                                ).props('dense outlined').classes('w-48').bind_value(state, 'package_name')

                @ui.refreshable
                def package_list():
                    if not state.policies:
                        ui.label('No policies yet. Add one on the left.').classes('text-sm text-gray-500')
                    for i, policy in enumerate(state.policies):
                        with ui.row().classes('items-center w-full no-wrap justify-between'):
                            with ui.column().classes('gap-0'):
                                ui.label(describe_policy(policy)).classes('text-sm')
                                for w in policy_warnings(policy)[:3]:
                                    ui.label(w).classes('text-xs text-orange-600')
                            ui.button(icon='delete', on_click=lambda _, i=i: (state.policies.pop(i), package_list.refresh())
                                      ).props('flat dense round color=red')
                package_list()

                result = ui.label().classes('text-sm mt-3')

                def create():
                    if not state.policies:
                        ui.notify('Add at least one policy first.', type='warning')
                        return
                    package = {'name': state.package_name, 'base': 'S0', 'policies': state.policies}
                    try:
                        folder = service.create_policy_scenario(package)
                    except (ValueError, KeyError, FileExistsError, FileNotFoundError) as err:
                        ui.notify(str(err), type='negative')
                        return
                    result.set_text(f'Scenario {state.package_name} written to {folder}. '
                                    'Run it from the Run page together with S0.')
                    ui.notify('Scenario created', type='positive')

                with ui.row().classes('gap-2 mt-2'):
                    ui.button('Create scenario', icon='save', on_click=create).props('color=primary')
                    ui.button('Clear package', on_click=lambda: (state.policies.clear(), package_list.refresh())).props('flat')
                    ui.button('Go to Run', icon='play_circle', on_click=lambda: ui.navigate.to('/')).props('flat')
