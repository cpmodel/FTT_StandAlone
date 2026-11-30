import os, sys, json, shutil
import pytest
from nicegui import ui
from nicegui.testing import User
os.chdir('/home/claude/FTT_StandAlone'); sys.path.insert(0,'/home/claude/FTT_StandAlone')
pytest_plugins = ['nicegui.testing.user_plugin']

from GUI.page_scope import render_scope_page
from GUI.page_policies import render_policies_page
from GUI.page_run import render_run_page

def register():
    ui.page('/scope')(render_scope_page)
    ui.page('/policies')(render_policies_page)
    ui.page('/')(render_run_page)

@pytest.mark.asyncio
async def test_policies_page_needs_countries(user: User):
    from GUI.state import state
    register()
    state.selected_countries = []
    await user.open('/policies')
    await user.should_see('Choose countries first')

@pytest.mark.asyncio
async def test_flow_create_scenario(user: User):
    from GUI.state import state
    register()
    shutil.rmtree('Inputs/S9', ignore_errors=True)
    state.selected_countries = ['3 Germany (DE)', '23 Poland (PL)']; state.policies = []; state.package_name = 'S9'
    await user.open('/policies')
    await user.should_see('Add a policy')
    user.find('Value').type('120')
    user.find('Add to package').click()
    await user.should_see('Carbon price: 120')
    assert len(state.policies) == 1 and state.policies[0]['countries'] == ['3 Germany (DE)', '23 Poland (PL)']
    user.find('Create scenario').click()
    await user.should_see('written to')
    assert json.load(open('Inputs/S9/policy_package.json'))['package']['name'] == 'S9'
    await user.open('/')
    shutil.rmtree('Inputs/S9', ignore_errors=True)
