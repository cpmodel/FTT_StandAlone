Copy the folders and files in here over the same paths in your FTT_StandAlone repository.

New files:      GUI/page_scope.py, GUI/page_policies.py, ftt_source/service.py, ftt_source/policy/*, tests/test_policy_scenarios.py
Changed files:  run_frontend.py (two new routes), GUI/shared.py (two new menu buttons), GUI/state.py (selection state),
                ftt_source/Power/ftt_p_phase_out.py (coal phase-out now covers all regions)
Patch:          changes_to_existing_files.patch shows the exact edits to the four changed files, in case your copies differ from main.
Not touched:    GUI/page_run.py and the model run itself.

optional_gui_test/ holds a click-through test of the Policies page (needs: pip install nicegui pytest-asyncio).
