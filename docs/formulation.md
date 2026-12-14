# Problem formulation

This document defines the screening problem, the gaming model, the models and defences compared, the metrics and the experiments. The values in Table 1 are the defaults in `src/gts/experiments.py` and `src/gts/models.py`.

## 1. Setting

A program has N applicants and can fund a share k of them, measured in survey weight (10% by default). Each applicant i has:

- a true need y<sub>i</sub>, which the program cannot see at intake;
- fixed answers that can be checked against records (age, sex, province, education, ...);
- self-reported answers that cannot easily be checked (perceived health, hours worked, food security, ...);
- a Statistics Canada survey weight w<sub>i</sub>, used in every allocation metric so that results describe the Canadian population rather than the sample.

A screening model maps the answers to a score s<sub>i</sub>. The program funds applicants in score order until the funded weight reaches k × (total weight). The score of the last applicant funded is the cutoff τ. Ties are broken by a fixed random number per applicant, so results do not depend on row order (`allocation.weighted_topk`).

The best possible selection, S\*, funds applicants in order of true need, under the same budget.

## 2. Data and labels

**Table 2.** The two surveys.

| | CCHS 2022 (main) | CIS 2022 (second) |
|---|---|---|
| Framing | Care-coordination slots | Income support (proxy means test) |
| Unit | Adults (18+) in the provinces | Economic families (one record each: the major income earner) |
| Sample after cleaning | 58,036 | 43,428 |
| Need y | Number of 6 chronic conditions (diabetes, high blood pressure, high cholesterol, mood disorder, musculoskeletal condition, heart disease or stroke), 0–6, mean 1.14 | 1 if below the Market Basket Measure poverty line, else 0 (10.9%) |
| Gameable answers | 15 | 10 |
| Groups for H2 | Household income quintile 1–2 vs 3–5 | Bottom 40% of weighted after-tax family income vs the rest |
| Other groups (E2a) | Visible minority, Indigenous identity, immigrant status, sex | Visible minority, sex |

A third run, `cchs-selfrated`, uses fair or poor self-rated health as the label on CCHS (61,424 adults; 16.5% in need) to check whether the conclusions depend on the label. Perceived health is then removed from the inputs, because a label can never be an input.

The variables in each role are listed in `src/gts/specs.py`. Group variables are used only to measure outcomes, never as model inputs.


### Cleaning (`data.py`)

- **Reserved codes.** PUMFs reserve the top four codes of every field (6–9 for one character, 96–99 for two, ...). A valid skip is replaced by its meaning where the question's universe makes that clear: for example, hours worked = 0 for people not working, and heart disease = no for people under 35, who were not asked. Don't know, refusal and not stated become missing.
- **Dropped questions.** CCHS questions asked of under 3% of 2022 respondents (physical activity, screen time, sleep, fruit and vegetables) and work stress (asked only of workers) are not used. Any feature missing in more than 60% of training rows is dropped; on CIS this removes years since immigration.
- **Bands.** A continuous answer is cut into bands so that one gaming step means one band. CIS hours worked per week: 0, 1–14, 15–29, 30–39, 40–49, 50+. Weeks employed: 0, 1–12, 13–25, 26–38, 39–51, 52. Weeks unemployed: 0, 1–4, 5–12, 13–25, 26–38, 39+. Other ordered answers with more than 12 values get 6 quantile bands.
- **Re-ordered codes.** CCHS weight perception is coded 1 = overweight, 2 = underweight, 3 = about right. It is recoded to underweight < about right < overweight, so that a neighbouring code is a neighbouring answer.
- **Missing values.** Missing ordered answers are filled with the training median and get a missing-value indicator. A filled-in answer cannot be gamed.
- **No leakage.** Bands, medians, kept features and one-hot categories are learned from the 70% training rows only (`Preprocessor.fit`), then applied to the test rows.

## 3. Gaming model (`gaming.py`)

**Information.** An applicant knows the scoring rule and the honest cutoff τ (from published thresholds, word of mouth or past rounds). They do not need to know anyone else's score.

**Moves.** One step moves one self-reported answer to a neighbouring category or band. An answer can move at most c = 2 steps from the truth. Fixed answers and missing answers cannot change. True need never changes.

**Cost.** Each step costs κ; a funded slot is worth 1. An applicant games only if they can reach τ for a total cost below 1, that is, in at most ⌈1/κ⌉ − 1 steps. With κ = 0.25 that is 3 steps; with κ = 0.125 it is 7; with κ = 0.5 it is 1.

**Who games.** Only applicants not funded honestly. Each test applicant gets a fixed random number u<sub>i</sub>, and is strategic when u<sub>i</sub> < ρ. The strategic set at ρ = 0.3 therefore contains the set at ρ = 0.2. A strategic applicant who can reach τ within their allowed steps reports the gamed answers; anyone else reports the truth.

**Search.** Greedy: at each step the applicant makes the single move that raises their score most, and stops as soon as the score reaches τ. If no move raises the score, or the step limit is reached first, they do not game. Experiment E0b compares this with an exhaustive search over every allowed change for 150 unfunded applicants per model.

**Skip logic is not enforced.** The search moves each answer independently, so it can produce combinations the questionnaire never allows, such as "worked in the year" with 0 weeks and 0 hours. Defence D4 measures how much of the gaming depends on such answers (section 6).

**Timing.** One round. Applicants game against the model trained on honest data, then everyone is re-ranked. The program does not retrain on the gamed reports.

## 4. Parameters

**Table 1.** Default parameter values.

| Parameter | Meaning | Value | Why |
|---|---|---|---|
| k | Budget: share of the weighted population funded | 10%; 5% and 20% in E1 | A scarce program; E1 checks other budgets |
| ρ | Share of applicants who are strategic | 0, 0.1, …, 0.5; headline 0.3 | A minority of applicants game; 0.3 is the middle of the range |
| κ | Cost per step (slot = 1) | 0.25 (up to 3 steps); E3 also uses 0.125 and 0.5 | Small misreports are plausible, large ones are not; E3 tests a wrong κ |
| c | Max steps from the true answer, per question | 2 | Misreporting stays believable |
| Split | Train/test | 70/30, 5 seeds | Seeds give 95% t-intervals |
| E2 costs | κ for the cheap and costly group | 0.25 and 0.5 | Costly group can move 1 step, cheap group 3 |
| D2 assumed κ | Gaming cost the defence simulates | 0.25, 2 augment-refit rounds | Equal to the true κ in the headline setting |
| γ (D3) | Penalty multiplier on self-reported features | 10 | Strong enough to change the model, softer than dropping |
| M4 strength | Weight on decision regret | 2, 2 reweight rounds | Keeps M4 close to M1 in accuracy |

Hyperparameters are tuned by cross-validation on the training rows. Ridge α is chosen from 12 values between 0.01 and 1000 (efficient leave-one-out). Logistic C is chosen from 8 values, 3-fold, by AUC. LightGBM is tuned over leaves {15, 31} and trees {200, 400}, 3-fold, with learning rate 0.05, at least 50 rows per leaf, and 0.8 row and column subsampling.

## 5. Models (`models.py`)

| | Model | Trained on |
|---|---|---|
| P0 | Points checklist (no ML): every standardized answer counts +1 or −1 according to the sign of its correlation with need in the training data | Directions only |
| M1 | Ridge regression | Need y |
| M2 | Gradient-boosted trees (LightGBM) | Need y |
| M3 | Logistic regression | "In the top k by true need" |
| M4 | Decision-weighted least squares, after Lawless and Zhou (2022) | Need y, reweighted |

**M3 label.** M3 is trained on whether an applicant is in the top k by true need. When need is 0/1 and the budget is larger than the share in need (CIS at k = 20%), every tie at the cutoff would count as "in", so the label falls back to "in need".

**M4 weights.** Fit ridge regression, then give each training applicant the weight 1 + 2 × (normalized regret). An applicant's regret is |y<sub>i</sub> − y<sub>cut</sub>| if the current model puts them on the wrong side of the selection (wrongly funded or wrongly left out), else 0. Here y<sub>cut</sub> is the lowest need in the best selection. Refit with these weights, twice.

## 6. Defences

| | Defence | Implementation |
|---|---|---|
| D1 | Drop self-reports | Train on fixed answers only. Nothing can be gamed. |
| D2 | Train on gamed copies | Simulate every training applicant's best response against the current model (assumed κ = 0.25), add the gamed rows labelled with their true need, refit; 2 rounds. Needs no knowledge of who games. |
| D3 | Penalize self-reports | Linear models: self-reported columns are scaled by 1/√γ after standardizing, which is the same as multiplying their ridge penalty by γ = 10. Trees: LightGBM `feature_contri` scales their split gains by 1/γ. |
| D4 | Consistency check | The model is trained as usual. The program rejects any application whose linked answers form a combination that no honest training applicant gave. Gamers do not know about the check. |

**D4's linked answers** (`specs.py`, `linked`) are the gameable answers tied together by skip logic. On CIS these are worked in the year, paid employee, self-employed, weeks employed and hours per week; weeks and hours are compared only as zero vs non-zero, so a rare but real number of weeks or hours is never flagged. On CCHS they are takes prescription medication and skipped medication because of cost, which is asked only of people with a prescription.

**Bounds from D4.** Gamers who knew about the check would look for a consistent change instead. A search restricted to consistent answers can only find a subset of the changes the unrestricted search finds, so the true gaming penalty under skip logic lies between the penalty with D4 (all impossible forms caught, none replaced) and the penalty without it, apart from the small greedy shortfall measured in E0b.

## 7. Metrics (`allocation.py`)

Need served by a selection S is the sum of w<sub>i</sub> × y<sub>i</sub> over funded applicants.

**Benefit lost** (main metric, H1–H3):

BL(S) = 1 − need served(S) / need served(S\*)

0 means the model funds as much need as the best possible selection; 1 means it funds no need.

**Gaming penalty** (H1, H3): BL at ρ = 0.3 minus BL at ρ = 0, for the same model and split.

**Slot share by group** (H2): the survey-weighted share of funded slots that goes to each income group, at ρ = 0.3 minus at ρ = 0. `e2_groups.csv` also records each group's share under the best selection and the share of each group's deserving need that was missed.

**Who games and who pays** (H2, E2a), for each group at ρ = 0.3, all survey-weighted:

- *can game*: share of the group's unfunded members who could reach τ within their allowed steps;
- *share of funded gamers*: the group's share of gamers who got a slot;
- *share pushed out*: the group's share of honestly funded applicants who lost their slot;
- *slot share change*: as above, at equal κ.

Comparing a group's share of funded gamers with its share of those pushed out shows whether gaming moves slots towards or away from it. E2a also records, for every self-reported answer, the share of funded gamers who changed it and the mean signed change in steps (+ = towards a higher answer code).

**Price of a defence** (H3): BL at ρ = 0 with the defence minus BL at ρ = 0 without it. For D4 the price comes only from honest applicants the check rejects; E3 records their survey-weighted share (`honest_flagged`) and the share of gamers caught (`gamers_caught`).

**Defences vs no defence** (H3): each defence's gaming penalty and price are compared with the undefended model on the same seed, model and true κ (paired), with a 95% t-interval on the difference (`e3_paired_vs_none.csv`). A defence is said to change the penalty only when that interval excludes 0.

**Accuracy** (reported for context, on honest test answers): RMSE and R² on need for M1, M2 and M4; F1 for M3. Every model, and the checklist, is also given `auc_topk`, the AUC of the score for "in the top k by true need", so all of them can be compared on one scale.

**Uncertainty:** mean over 5 seeds, with a 95% interval from the t distribution with 4 degrees of freedom.

## 8. Experiments (`experiments.py`)

| | Question | Design |
|---|---|---|
| E0 | Is the gaming code correct? | Freeze every self-reported answer; BL must not change at any ρ. 2 seeds, all models. |
| E0b | Does greedy search find the cheapest change? | 150 unfunded test applicants per model, seed 0, κ = 0.25: greedy vs exhaustive search over every allowed change (4,960 candidate changes per applicant on CCHS, 1,540 on CIS). |
| BASE | Why ML? | BL of M1–M4, the points checklist and a random lottery, honest and at ρ = 0.3. |
| E1 (H1) | Which models are most gameable? | M1–M4 × ρ ∈ {0, …, 0.5} × k ∈ {5, 10, 20}%, κ = 0.25, 5 seeds. |
| E2a (H2) | With equal costs: who can game, who pays, which answers move? | κ = 0.25 for everyone, ρ = 0.3, k = 10%. M1–M4, 5 seeds, every grouping in Table 2 (section 2). Answers who is naturally positioned to game, before costs differ. |
| E2 (H2) | Who loses slots when costs differ? | Two scenarios: the lower-income group games at κ = 0.5 and the higher-income group at κ = 0.25, then the reverse. M1–M4, ρ = 0.3, 5 seeds. |
| E3 (H3) | Do defences work, even with the wrong κ? | No defence and D1–D4 on the least and most gameable models from E1 (gaming penalty at ρ = 0.3, k = 10%). D2 assumes κ = 0.25, while applicants game at a true κ of 0.125, 0.25 or 0.5. 5 seeds. |
| E3b (H1, H3) | Does D4 change the model ranking? | No defence and D4 only, on all four models, CIS, κ = 0.25, ρ = 0.3, 5 seeds; paired tests between every pair of models (`e3b_paired_models.csv`) and against no defence. |

E3 selected M4 and M2 on CCHS, and M2 and M3 on CIS.

## 9. Notes on interpreting the results

- **Greedy search slightly understates the trees' gameability.** For boosted trees on CIS, greedy finds that 15.3% of sampled applicants can game, while exhaustive search finds 19.3% (E0b). For the linear models and the classifier the two agree exactly, as expected for a score that is monotone in each answer.
- **Cheaper gaming does not always mean more lost benefit.** For the CIS classifier, κ = 0.125 and κ = 0.25 give identical results. At κ = 0.125 about twice as many applicants can game (9,328 vs 4,828 on seed 0), but the extra gamers need 4–7 steps and only just reach the old cutoff. The cheap 1–3-step gamers have already pushed the new cutoff above them, so the funded set is the same. Once the cheapest gamers fill the slots gaming can take, more gamers change nothing.
- **Who pays at equal cost (E2a).** On CIS, lower-income families are three times as likely as others to be able to game (66% vs 22% of unfunded members), but they lose 3.4 pp of slots. Most of their gaming displaces other lower-income families (85% of those pushed out are lower income), while higher-income gamers take slots from families in need. On CCHS the same direction appears but is under 1.5 pp.
- **What gamers change (E2a).** On CCHS, 78–95% of funded gamers report worse perceived health in every model, so every model relies on the same easily shaded answer; this is consistent with no model being much safer (H1). On CIS, the answers changed depend on the model (student status for M1 and M4; worked and self-employed for M3; several work answers, including hours, for trees).
- **Impossible answer combinations (D4, E3b).** On CIS, the D4 check catches 39–68% of gamers at κ = 0.25 (trees 39%, ridge 59%, classifier 64%, decision-weighted 68%) and flags no honest applicant in any seed, so its price is 0. It lowers the gaming penalty significantly for all four models: ridge 9.2 → 6.4 pp, trees 4.0 → 3.3, classifier 11.7 → 6.9, decision-weighted 9.6 → 6.8. The true penalty under skip logic lies between these pairs (section 6). With the check, trees remain significantly less gameable than every other model (paired gaps 3.2–3.6 pp), so the H1 result on CIS is not an artifact of impossible answers. On CCHS the check catches no gamers and flags no honest applicants, so the health-survey results are unaffected by the one skip-linked pair among its gameable answers.
- **Labels are proxies.** Chronic conditions, self-rated health and the poverty flag stand in for what a real program would target. The three labels do not rank the models the same way, which is why the conclusions are checked on more than one.

## 10. Limitations

- Gaming is simulated. The information, step and cost assumptions are modelling choices; κ is varied in E3.
- One round only. Repeated rounds with retraining (performative prediction) are not modelled.
- The surveys are cross-sectional and were not collected as program applications.
- Greedy search slightly understates the trees' gameability (see section 9).
- The gaming search ignores the questionnaire's skip logic, which overstates gaming wherever answers are linked (section 3). D4 bounds the effect; a search restricted to answers the skip logic allows is future work.

## References

- Lawless, C. and Zhou, A. (2022). A note on task-aware loss via reweighing prediction loss by decision-regret. arXiv:2211.05116.
- Statistics Canada. Canadian Community Health Survey: Public Use Microdata File, 2022. Catalogue no. 82M0013X.
- Statistics Canada. Canadian Income Survey: Public Use Microdata File, 2022. Catalogue no. 72M0003X.
