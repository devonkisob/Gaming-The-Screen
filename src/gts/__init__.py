"""gts ("gaming the screen"): how strategic applicants distort needs-based screening models.

Modules, in pipeline order:
    specs        which survey variables are the label, fixed inputs, gameable answers, groups
    data         read, clean and encode the survey files (fitted on training rows only)
    models       P0 checklist, M1-M4 screening models, D1-D4 defences
    gaming       each applicant's greedy best response to the model
    allocation   survey-weighted top-k selection and benefit lost
    experiments  E0, E0b, BASE, E1, E2, E2a, E3, E3b
    plots        figures and their summary tables

See README.md to run everything and docs/formulation.md for the full formulation.
"""
