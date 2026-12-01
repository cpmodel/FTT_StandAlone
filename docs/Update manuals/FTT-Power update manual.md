# Instructions for updating FTT:Power
Ideally, FTT:Power is updated every one or two years. Historical generation was updated in November 2026, through 2024. For costs, BNEF is very rapid, a few months behind. Unknown if GNESTE keeps updating, but the IRENA data within GNESTE does, in August or September. **You may need different start years for cost and generation in the code.**

## Frequent updates
### Historical generation
1. Build generation and capacity from [IRENA](https://pxweb.irena.org/pxweb/en/IRENASTAT) and Ember using the [support repository](https://github.com/cpmodel/FTT_Standalone-support/tree/main/FTT-Power%20updates/MEWG%20update%202026). Ember is preferred for fossil fuels; IRENA provides renewable technology splits. See the script README for gap filling, rescaling and regional mapping.
2. Copy MEWG, MEWK and MWLO to `Inputs/S0/FTT-P`. MWLO uses generation divided by the average of previous and current year capacity and the year's hours. FTT uses observed end-of-year MEWK where available, otherwise reconstructing capacity from MEWG and MEWL.
3. MEWG covers 2000-2024; MWLO starts in 2001. Set MEWG's history end to 2024 in `Utilities/titles/VariableListing.csv`. Data after 2024 are not historical observations.
4. For each region, MEWDX electricity demand from 2024 onward is scaled by 2024 MEWG generation divided by original 2024 MEWDX electricity demand (convert GWh to PJ by multiplying by 0.0036). This aligns the 2024 totals but assumes away differences such as trade and losses, and can affect 2024 load factors. MSET coupling overwrites this demand.
5. More recent capacity can be added to MWKA.
6. The current data do not seed CCS, offshore or CSP. Technologies with zero capacity may not emerge without an explicit seed.
7. Update RERY (how?)

### Costs
1. Update the costs of CAPEX, OPEX and their standard deviation using IRENA data, GNESTE and BNEF data. Prioritise the open-access data sets. Exeter has access to BNEF data and IEA database. [GNESTE data](https://github.com/iain-staffell/GNESTE) & [IRENA data](https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2024/Sep/IRENA_Renewable_power_generation_costs_in_2023.pdf) are open-access. Do not add raw data from BNEF to the repository; it is not open access! 
    1. Ensure the sources use the same currency (note that $2020USD is different from $2023USD). IRENA data doesn't require this conversion as the currency is $2023.
    2. Assume standard deviation is 40% for CAPEX and OPEX, and verify this assumption using BNEF data, which has a range per country. If the range is smaller or larger, adjust this update manual.
    3. Cost update scripts to change BCET are added to the [FTT_Standalone-support repository](https://github.com/cpmodel/FTT_Standalone-support/tree/main/FTT-Power%20updates/Cost%20update%202024).
2. Update the fuel costs
    1.  Fast update: do the same as above for fuel costs. Note that costs are higher for technologies with CCS.
    2.  The [UK data services under the International Energy Agency](https://stats2.digitalresources.jisc.ac.uk/index.aspx?r=721229&DataSetCode=IEA_CO2_AB) is down at the moment, but Exeter has access until May 2025, so ask Ian. The dataset is the World Energy Prices Yearly. Sector is Industry. Take the average of the last 5 years to account for fluctuations. Take the sample standard deviation over the last 5 years for the standard deviation of fuel costs. Convert the units for coal and for oil into MWh. 
    3.  Fuel costs of coal and gas from IEA have been averaged over 2019-2023 with appropriate conversion of units if necessary.
3. Edit the BCET "History end" in Utilities/Titles/VariableListing.csv. This is found in column J. This ensures learning-by-doing starts in the right year.
4. Verify that LCOE estimates in the model are roughly in accordance with independent estimates. You can compare for instance compare with BNEF if you have access or [Lazard prices](https://www.lazard.com/research-insights/levelized-cost-of-energyplus/).
5. Adjust the currency conversions in the code to the new currency (for instance, from 2013USD to 2023USD). Ideally, this is done automatically from histend.

Note - WB has access to Enerdata that wasn't used in the current, but might be used in the future!

### Calibration (the gamma values)
Dispatch cost dispersion is the capacity-share-weighted RMS of marginal-cost standard deviations, normalized by the total eligible share in each load band. Adding ineligible capacity (such as wind or solar) must not narrow this dispersion by itself. This does not change the input cost standard deviations or coal's load-band eligibility.

Flexible-plant load-factor calibration adjusts effective utilisation above or below representative band hours, rather than only correcting for availability. It accounts for the per-band capacity-factor cap of 1. Multipliers remain bounded to 0.1-3 and are held fixed in projections. A warning reports historical targets that cannot be matched within these bounds; historical output still retains the observed load factors.

The FTT model is calibrated to ensure a historical trends do not suddenly change in the absence of new policies. We ensure the second derivative of the shares (MEWS) variable is approximately zero. We estimate a gamma value per country and per technology. 
1. To calibrate the gamma values, first run the gamma_value_automation.py file; this will give you a starting point for gamma values.
2. Then run the model in the frontend to check if any manual adjustment need to be made
3. Pick a start date which gives you 5 years of historical data, and an end date with 5 year of future data
4. Per technology, adjust gamma values, if still necessary, to ensure historical trends continue. The gamma value is considered a "price premium". Positive gamma values will make the technology less attractive, negative values will make it more attractive. Gamma values are between -1 and 1. When you encounter larger values (above 0.5), you may need to explore structural and data issues.
5. Save the gamma values in Inputs/_MasterFiles/FTT-P/FTT-P-24x70_2021_S[0-1-2].xlsx. 

## Less frequent updates

### Technical parameters
1. Update the technical potential. The last update for the technical potential for onshore, offshore and solar was done early 2022 (see [the solar momentum paper](https://www.nature.com/articles/s41467-023-41971-7?utm_source=rct_congratemailt&utm_medium=email&utm_campaign=oa_20231017&utm_content=10.1038/s41467-023-41971-7#Sec6)) for more details. 
2. Update the cost-supply curves (`Inputs/S0/General/MCSC.csv`) for onshore, offshore and solar PV after each MWLO update. Column "1" is 1/capacity factor and sets both the projected fleet capacity factor and the decision load factor. For regions with at least 0.1 TWh of generation in the last data year, scale the whole row so that 1/column "1" equals that year's MWLO divided by (1 − MCTN), where MCTN is the model's net curtailment in that year. Observed load factors already exclude curtailment, and the model subtracts curtailment again in projections. Do not use the maximum MWLO: the best year overstates the fleet average, and MWLO values after the last data year are not observations. Keep the existing curves for other regions; these were based on BNEF data from 2022, extrapolated using latitude and proxies (ask Femke for the large CSC files).
3. You can also check efficiency and [GHG emissions](https://www.ipcc.ch/site/assets/uploads/2018/02/ipcc_wg3_ar5_annex-iii.pdf#page=7), which change with slow changes of technologies.  Note that emissions are computed bottom-up, but there is a top-down correction to ensure our overall emissions are correct in E3ME.
4. Update efficiencies of storage technologies if needed.
5. Update the learning rate. We use learning rates from literature. It may be worth revisiting every 5 to 10 years, depending on the novelty of the technology and speed of deployment. The last update was done in early 2022 for solar and wind technologies, as well as storage technologies based on [Way et al](https://www.sciencedirect.com/science/article/pii/S254243512200410X). 
6. BCET's cannibalisation factor reduces the value factor of wind and solar as their generation shares rise. Update the baseline value factors and cannibalisation factors together.

### Classification
1. Update which technologies should be included. Are there new technologies we should include? Do we have the data to split rooftop solar from utility-scale solar? Can we add storage technologies / hydrogen? And have some technologies been relegated to the dustbin?
