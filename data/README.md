# Data

## Source

Serviços Partilhados do Ministério da Saúde (SPMS), *Portal da Transparência do SNS*, https://transparencia.sns.gov.pt. CSV exports from the portal's Opendatasoft API, downloaded 29 September 2026. Each `*.meta.json` holds the dataset's metadata as the portal served it, including its last-modified date.

| File | Portal dataset | Used for |
|---|---|---|
| `raw/emergency_by_type.csv` | Atendimentos por Tipo de Urgência Hospitalar | all attendances (`total_urgencias`) |
| `raw/emergency_by_triage.csv` | Atendimentos em Urgência Hospitalar por Triagem de Manchester | emergency cases: red + orange + yellow |
| `raw/occupancy_rate.csv` | Taxa de Ocupação Hospitalar | patient days, beds |
| `raw/inpatient_activity.csv` | Atividade de Internamento Hospitalar | discharges (summed over specialty groups) |
| `raw/hospital_consultations.csv` | Evolução Mensal das Consultas Médicas Hospitalares | outpatient consultations |

## Terms of use

The portal's terms (SPMS, version of 31 August 2026, https://transparencia.sns.gov.pt/pages/termos-e-condicoes/) give free access without registration. They allow reuse under Portugal's law on the reuse of public-sector information (Lei n.º 26/2016) if the source is cited, the information is not distorted, and any changes are identified. The data are monthly totals for whole hospitals and contain no information about patients.

## Changes made to the data

The raw files are not edited. `edforecast` makes these changes when it builds the panel (`src/edforecast/data.py`):

1. **Running totals to monthly counts.** The portal publishes year-to-date totals that restart every January. Each month is the difference from the month before, within the same year.
2. **Missing months stay missing.** Every hospital gets a complete month grid first, so a gap gives a missing value and is never merged into the next month. A running total that stalls is a different fault and is handled by rule 3. Missing values are not imputed. There is one exception: inside the 12-month window the LSTM reads, a gap of up to three months is filled with the last value known at the time.
3. **A running total that did not move or fell.** The difference for that month is zero or negative, so the total was revised or not updated, and the month becomes missing. The months on either side of it in the same year become missing too. One of them usually holds activity that belongs to another month, and the totals do not say which. In 9 of the 11 such faults in emergency cases, a neighbouring month was about two to six times its usual size. A fault in December leaves the next January alone, because the running total restarts. For emergency cases the rule sets 30 hospital-months to missing: 11 faults and 19 neighbours. Three of the 30 are in the test years: Hospital de Cascais, October to December 2025. Its November has 0 emergency cases against 11,015 attendances, and its October has 10,652 cases, about twice the usual count. For all attendances the rule sets 3 hospital-months to missing (Tâmega e Sousa, June to August 2025). No general outlier check is applied beyond this rule. After it, 5 of 4,986 reported hospital-months of emergency cases are more than 1.8 times the median of the surrounding 13 months. All five are before 2020, so they are in the training data only, and they were kept.
4. **Implausible bed occupancy becomes missing.** Occupancy is patient days divided by (beds × days in the month). When it falls outside 30% to 150%, beds, patient days and occupancy for that month are set to missing. This affects 14 hospital-months, for example 10 beds reported for Santarém in January 2014.
5. **One name per hospital.** In January 2024 most hospitals became Unidades Locais de Saúde under new names. `crosswalk.csv` maps each new name to the earlier one: 7 kept their name, 13 changed only the prefix, and 15 mergers were matched by hand. `results/hospitals.csv` compares mean attendances in 2023 and 2024 for each one. All 35 ratios fall between 0.86 and 1.21.
6. **Hospital selection.** A hospital is kept if it reports total attendances from January 2013 in at least 130 of the 132 months to December 2023. 35 of the portal's 79 institutions meet this. The code checks that the rule and the crosswalk name the same 35.

## Citation

SPMS. *Portal da Transparência do SNS*: the five datasets above. https://transparencia.sns.gov.pt (accessed 29 September 2026).
