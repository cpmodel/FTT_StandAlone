import configparser
import json
import os
import re

import plotly.graph_objects as go
from nicegui import ui

from ftt_source import service
from ftt_source.policy import indicators as ind
from ftt_source.policy import resolve_countries

from .shared import shared_layout
from .state import state

_cache = {}   # (file, modified time) -> results
DEFAULT_FROM_YEAR = 2025


def countries_label(chosen, total):
    """Short text for titles: names for up to four countries, otherwise the count."""
    names = [re.sub(r'\s*\([A-Z]{2}\)$', '', c.split(' ', 1)[1] if ' ' in c else c) for c in chosen]
    if len(chosen) == total:
        return 'all countries'
    return ', '.join(names) if len(names) <= 4 else f'{len(names)} countries'


def _load(filename):
    path = os.path.join('Output', filename)
    key = (filename, os.path.getmtime(path))
    if key not in _cache:
        _cache.clear()
        _cache[key] = service.load_results(path)
    return _cache[key]


def _simulation_start():
    config = configparser.ConfigParser()
    config.read('settings.ini')
    try:
        return int(config.get('settings', 'simulation_start'))
    except (configparser.Error, ValueError):
        return 2010


def _line_chart(df, label, unit, where=''):
    fig = go.Figure()
    fig.add_scatter(x=df.index, y=df['baseline'], name='Baseline (S0)', line=dict(color='#9ca3af', dash='dash'))
    fig.add_scatter(x=df.index, y=df['policy'], name='Policy', line=dict(color='#2563eb', width=3))
    fig.update_layout(title=f'{label}<br><sup>{where}</sup>' if where else label, yaxis_title=unit, xaxis_title='Year', margin=dict(l=60, r=20, t=50, b=40),
                      height=380, legend=dict(orientation='h', y=-0.2))
    return fig


def _share_chart(df, sector, year, where=''):
    d = df[df.sector == sector].sort_values('baseline', ascending=False)
    fig = go.Figure()
    fig.add_bar(x=d.technology, y=100 * d.baseline, name='Baseline (S0)', marker_color='#9ca3af')
    fig.add_bar(x=d.technology, y=100 * d.policy, name='Policy', marker_color='#2563eb')
    fig.update_layout(barmode='group', title=f'{sector}: share of {"capacity" if sector == "Power" else "fleet"} in {year}' + (f'<br><sup>{where}</sup>' if where else ''),
                      yaxis_title='%', margin=dict(l=60, r=20, t=50, b=60), height=400, legend=dict(orientation='h', y=-0.3))
    return fig


def _fmt(x):
    return f'{x:,.2f}' if abs(x) < 100 else f'{x:,.0f}'


def render_impact_page():
    shared_layout()
    classes = service.get_classifications()
    files = service.list_result_files()
    if not files:
        with ui.card().classes('w-full p-6 border border-gray-200'):
            ui.label('No results yet').classes('text-h6')
            ui.label('Run a policy scenario together with S0 on the Run page, then come back here.').classes('text-sm text-gray-500')
            ui.button('Go to Run', icon='play_circle', on_click=lambda: ui.navigate.to('/')).props('flat')
        return

    all_countries = classes['countries']
    sel = {'file': files[0], 'scenario': None, 'countries': list(state.selected_countries) or list(all_countries),
           'from': DEFAULT_FROM_YEAR}

    with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
        with ui.row().classes('items-start gap-6 w-full'):
            file_sel = ui.select(files, value=sel['file'], label='Results file').props('outlined dense').classes('w-64')
            scen_sel = ui.select([], label='Policy scenario').props('outlined dense').classes('w-48')
            from_sel = ui.select(list(range(2010, 2051)), value=sel['from'], label='Show from year'
                                 ).props('outlined dense').classes('w-32')
            country_sel = ui.select(all_countries, value=sel['countries'], multiple=True, with_input=True,
                                    label='Countries shown').props('outlined dense').classes('flex-grow')
            with ui.column().classes('gap-1'):
                with ui.row().classes('gap-1'):
                    ui.button('All', on_click=lambda: country_sel.set_value(list(all_countries))).props('flat dense')
                    ui.button('Clear', on_click=lambda: country_sel.set_value([])).props('flat dense')
                    ui.button('Countries with policies', icon='flag', on_click=lambda: pick_policy_countries()
                              ).props('flat dense')
        note = ui.label().classes('text-xs text-gray-500')

    def policy_countries(scenario):
        path = os.path.join('Inputs', scenario, 'policy_package.json')
        try:
            with open(path, encoding='utf-8') as f:
                package = json.load(f)['package']
            requested = [c for pol in package['policies'] for c in pol['countries']]
            return resolve_countries(requested, all_countries)
        except (OSError, KeyError, ValueError):
            return []

    def pick_policy_countries():
        chosen = policy_countries(sel['scenario']) if sel['scenario'] else []
        if not chosen:
            ui.notify('No policy countries found for this scenario (it was not made on the Policies page).', type='warning')
            return
        country_sel.set_value(chosen)

    def show_countries():
        n, chosen = len(sel['countries']), sel['countries']
        text = ('All countries' if n == len(all_countries) else
                ', '.join(c.split(' ', 1)[1] for c in chosen) if n <= 3 else f'{n} countries')
        country_sel.props(f'display-value="{text}"')

    @ui.refreshable
    def content():
        if not sel['scenario']:
            ui.label('This results file holds only the baseline. Run a policy scenario with S0 to compare.').classes('text-sm')
            return
        if not sel['countries']:
            ui.label('Choose at least one country.').classes('text-sm')
            return
        try:
            results = _load(sel['file'])
        except Exception as err:   # unreadable file
            ui.label(f'Could not read {sel["file"]}: {err}').classes('text-negative')
            return
        ref_var = next((v for v in ('MEWE', 'TEWE') if v in results['S0']), None)
        if ref_var is None:
            ui.label('These results hold neither the Power nor the Transport module.').classes('text-negative')
            return
        n_results = results['S0'][ref_var].shape[0]
        positions = {c: i for i, c in enumerate(all_countries)}
        if n_results != len(all_countries):
            ui.label(f'This file has {n_results} regions but the classification has {len(all_countries)}. '
                     'It was run with a different country list.').classes('text-negative')
            return
        idx = [positions[c] for c in sel['countries']]
        start = _simulation_start()
        n_years = results['S0'][ref_var].shape[-1]
        years = list(range(start, start + n_years))
        shown_years = [y for y in years if y >= sel['from']] or years
        key_years = list(dict.fromkeys(y for y in (2030, 2040, years[-1]) if y in years))
        where = f'{sel["scenario"]} vs S0, {countries_label(sel["countries"], len(all_countries))}'

        # ---- Charts first, so the country selection above stays in view
        with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
            ui.label('Charts').classes('text-h6')
            with ui.tabs().classes('w-full') as tabs:
                tab_objs = {p: ui.tab(p) for p in ['Technology shares'] + [x for x in ind.PANELS if x != 'Technology shares']}
            with ui.tab_panels(tabs, value=tab_objs['Technology shares']).classes('w-full'):
                for panel, tab in tab_objs.items():
                    with ui.tab_panel(tab):
                        if panel == 'Technology shares':
                            _shares_panel(results, sel, idx, classes, start, shown_years, where)
                        else:
                            options = {i[0]: i[2] for i in ind.indicators_in(panel)}
                            chart_box = ui.column().classes('w-full')

                            def draw(iid, box=chart_box):
                                box.clear()
                                with box:
                                    try:
                                        df = ind.indicator_series(results, sel['scenario'], 'S0', idx,
                                                                  classes['carriers'], iid, start)
                                    except KeyError as err:
                                        ui.label(str(err)).classes('text-negative')
                                        return
                                    df = df[df.index >= shown_years[0]]
                                    ui.plotly(_line_chart(df, df.attrs['label'], df.attrs['unit'], where)).classes('w-full')
                            first = next(iter(options))
                            sel_ind = ui.select(options, value=first, label='Indicator').props('outlined dense').classes('w-full max-w-xl')
                            sel_ind.on_value_change(lambda e, d=draw: d(e.value))
                            draw(first)

        # ---- Tables below
        with ui.card().classes('w-full p-6 shadow-sm border border-gray-200'):
            ui.label('Tables').classes('text-h6')
            ui.label(f'Countries: {countries_label(sel["countries"], len(all_countries))}. '
                     'Every table below uses exactly the countries selected above.').classes('text-xs text-gray-500')
            names = ['Summary', 'By country'] + (['Compare scenarios'] if len([x for x in results if x != 'S0']) > 1 else [])
            with ui.tabs().classes('w-full') as ttabs:
                tt = {n: ui.tab(n) for n in names}
            with ui.tab_panels(ttabs, value=tt['Summary']).classes('w-full'):
                with ui.tab_panel(tt['Summary']):
                    _summary_table(results, sel, idx, classes, start, key_years)
                with ui.tab_panel(tt['By country']):
                    _country_card(results, sel, idx, classes, start, years)
                if 'Compare scenarios' in tt:
                    with ui.tab_panel(tt['Compare scenarios']):
                        _compare_card(results, sel, idx, classes, start, years)

    def _summary_table(results, sel, idx, classes, start, key_years):
        summary = ind.summary_table(results, sel['scenario'], 'S0', idx, classes['carriers'], start, key_years)
        with ui.row().classes('items-center justify-between w-full'):
            ui.label(f'{sel["scenario"]} against baseline, {len(idx)} countr{"y" if len(idx) == 1 else "ies"}'
                     ).classes('text-subtitle1')
            ui.button('Download CSV', icon='download',
                      on_click=lambda: ui.download(summary.to_csv(index=False).encode('utf-8'),
                                                   f'{sel["scenario"]}_vs_S0_summary.csv')).props('flat dense')
        rows = [{'indicator': r.indicator, 'unit': r.unit, 'year': r.year, 'baseline': _fmt(r.baseline),
                 'policy': _fmt(r.policy), 'change': _fmt(r.change),
                 'pct': '' if r.change_pct != r.change_pct else f'{r.change_pct:+.1f}%'}
                for r in summary.itertuples()]
        cols = [{'name': k, 'label': l, 'field': k, 'align': 'left' if k in ('indicator', 'unit') else 'right'}
                for k, l in [('indicator', 'Indicator'), ('unit', 'Unit'), ('year', 'Year'), ('baseline', 'Baseline'),
                             ('policy', 'Policy'), ('change', 'Change'), ('pct', 'Change %')]]
        ui.table(columns=cols, rows=rows, row_key='indicator').props('dense flat').classes('w-full')

    def _country_card(results, sel, idx, classes, start, years):
        if True:
            options = {i[0]: f'{i[2]} ({i[3]})' for i in ind.INDICATORS}
            with ui.row().classes('items-center gap-4'):
                ind_sel = ui.select(options, value='co2_power', label='Indicator').props('outlined dense').classes('w-96')
                yr_sel = ui.select(years, value=years[-1], label='Year').props('outlined dense').classes('w-32')
            box = ui.column().classes('w-full')

            def draw():
                box.clear()
                with box:
                    names = [c for c in sel['countries']]
                    try:
                        df = ind.country_table(results, sel['scenario'], 'S0', idx, names, classes['carriers'],
                                               start, int(yr_sel.value), ind_sel.value)
                    except (KeyError, ValueError) as err:
                        ui.label(str(err)).classes('text-negative')
                        return
                    df = df.reindex(df['change'].abs().sort_values(ascending=False).index)
                    rows = [{'country': r.country, 'baseline': _fmt(r.baseline), 'policy': _fmt(r.policy),
                             'change': _fmt(r.change), 'pct': '' if r.change_pct != r.change_pct else f'{r.change_pct:+.1f}%'}
                            for r in df.itertuples()]
                    cols = [{'name': k, 'label': l, 'field': k, 'align': 'left' if k == 'country' else 'right'}
                            for k, l in [('country', 'Country'), ('baseline', 'Baseline'), ('policy', 'Policy'),
                                         ('change', 'Change'), ('pct', 'Change %')]]
                    ui.table(columns=cols, rows=rows, row_key='country', pagination=15).props('dense flat').classes('w-full')
                    ui.button('Download CSV', icon='download',
                              on_click=lambda: ui.download(df.to_csv(index=False).encode('utf-8'),
                                                           f'{sel["scenario"]}_by_country.csv')).props('flat dense')
            ind_sel.on_value_change(lambda e: draw())
            yr_sel.on_value_change(lambda e: draw())
            draw()

    def _compare_card(results, sel, idx, classes, start, years):
        scenarios = [x for x in results if x != 'S0']
        if len(scenarios) < 2:
            return
        if True:
            ui.label('Change against S0 for the countries shown, for every scenario in this results file.'
                     ).classes('text-xs text-gray-500')
            yr_sel = ui.select(years, value=years[-1], label='Year').props('outlined dense').classes('w-32')
            box = ui.column().classes('w-full')

            def draw():
                box.clear()
                with box:
                    try:
                        df = ind.scenario_comparison(results, scenarios, 'S0', idx, classes['carriers'], start,
                                                     int(yr_sel.value))
                    except (KeyError, ValueError) as err:
                        ui.label(str(err)).classes('text-negative')
                        return
                    cols = [{'name': 'indicator', 'label': 'Indicator', 'field': 'indicator', 'align': 'left'},
                            {'name': 'unit', 'label': 'Unit', 'field': 'unit', 'align': 'left'},
                            {'name': 'baseline', 'label': 'S0', 'field': 'baseline', 'align': 'right'}]
                    for sc in scenarios:
                        cols.append({'name': sc, 'label': f'{sc}: change', 'field': sc, 'align': 'right'})
                    rows = []
                    for r in df.to_dict('records'):
                        row = {'indicator': r['indicator'], 'unit': r['unit'], 'baseline': _fmt(r['baseline'])}
                        for sc in scenarios:
                            v, p = r.get(sc), r.get(f'{sc} (%)')
                            row[sc] = '' if v is None or v != v else (
                                _fmt(v) + ('' if p is None or p != p else f' ({p:+.1f}%)'))
                        rows.append(row)
                    ui.table(columns=cols, rows=rows, row_key='indicator').props('dense flat').classes('w-full')
                    ui.button('Download CSV', icon='download',
                              on_click=lambda: ui.download(df.to_csv(index=False).encode('utf-8'),
                                                           'scenario_comparison.csv')).props('flat dense')
            yr_sel.on_value_change(lambda e: draw())
            draw()

    def _shares_panel(results, sel, idx, classes, start, years, where=''):
        year_sel = ui.select(years, value=years[-1], label='Year').props('outlined dense').classes('w-32')
        box = ui.row().classes('w-full no-wrap gap-4')

        def draw(year):
            box.clear()
            with box:
                try:
                    df = ind.technology_shares(results, sel['scenario'], 'S0', idx, classes['power_technologies'],
                                               classes['vehicle_types'], start, int(year))
                except (KeyError, ValueError) as err:
                    ui.label(str(err)).classes('text-negative')
                    return
                for sector in ('Power', 'Transport'):
                    ui.plotly(_share_chart(df, sector, year, where)).classes('w-1/2')
        year_sel.on_value_change(lambda e: draw(e.value))
        draw(years[-1])

    def scenarios_of(filename):
        try:
            return [s for s in _load(filename) if s != 'S0']
        except Exception:
            return []

    def refresh_scenarios():
        opts = scenarios_of(sel['file'])
        scen_sel.set_options(opts, value=opts[0] if opts else None)
        sel['scenario'] = scen_sel.value
        note.set_text('Baseline is always S0. The model runs all countries; this page shows and sums only the countries chosen here.')
        content.refresh()

    from_sel.on_value_change(lambda e: (sel.update(**{'from': int(e.value)}), content.refresh()))
    file_sel.on_value_change(lambda e: (sel.update(file=e.value), refresh_scenarios()))
    scen_sel.on_value_change(lambda e: (sel.update(scenario=e.value), content.refresh()))
    country_sel.on_value_change(lambda e: (sel.update(countries=list(e.value)), show_countries(), content.refresh()))
    show_countries()
    refresh_scenarios()
    content()
