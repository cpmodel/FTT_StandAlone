Copy the folders and files in here over the same paths in your FTT_StandAlone repository, or run install_policy_ui.py from the repository root.

New files:      GUI/page_scope.py, GUI/page_policies.py, GUI/page_impact.py, ftt_source/service.py, ftt_source/policy/*,
                tests/test_policy_scenarios.py, tests/test_policy_indicators.py
Changed files:  run_frontend.py (three new routes), GUI/shared.py (three new menu buttons), GUI/state.py (selection state),
                ftt_source/Power/ftt_p_phase_out.py (coal phase-out now covers all regions)
Patch:          changes_to_existing_files.patch shows the exact edits to the four changed files.
Not touched:    GUI/page_run.py and the model run itself.
