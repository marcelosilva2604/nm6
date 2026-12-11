"""Positive list of predictors (study protocol): only items on record at the moment of birth.

Writes outputs/predictor_list.csv (every column of the birth table with its role) and checks that the
listed columns exist in all eight cohorts. No outcome is read.
"""
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
YEARS = range(2016, 2024)

def g(role, block, names, why):
    return [(n, role, block, why) for n in names.split()]

SPEC = (
    g("predictor", "maternal", "MAGER MBSTATE_REC", "maternal characteristics on record before delivery")
    + g("predictor", "paternal", "FAGECOMB", "paternal age")
    + g("predictor", "social", "MEDUC FEDUC PAY_REC WIC", "social variables (removed in the exploratory ablation)")
    + g("predictor", "obstetric_history", "PRIORLIVE PRIORDEAD PRIORTERM ILLB_R11 ILP_R11", "history before this pregnancy")
    + g("predictor", "prenatal", "PRECARE PREVIS", "prenatal care (removed in the exploratory ablation)")
    + g("predictor", "anthropometry_smoking", "BMI PWGT_R DWGT_R WTGAIN CIG_0 CIG_1 CIG_2 CIG_3", "before or at delivery")
    + g("predictor", "pregnancy_risk", "RF_PDIAB RF_GDIAB RF_PHYPE RF_GHYPE RF_EHYPE RF_PPB RF_INFT RF_DRG RF_ART RF_CESAR RF_CESARN", "pregnancy risk factors")
    + g("predictor", "infection", "IP_GON IP_SYPH IP_CHLAM IP_HEPB IP_HEPC", "infections present during pregnancy")
    + g("predictor", "labor_delivery", "OB_SUCC OB_FAIL LD_INDL LD_AUGM LD_STER LD_ANTB LD_CHOR LD_ANES ME_PRES ME_TRIAL RDMETH_REC BFACIL3 ATTEND", "known by the time of delivery")
    + g("predictor", "infant_at_birth", "OEGEST_COMB BRTHWGT SEX DPLURAL SETORDER_R", "measured at birth; gestation = obstetric estimate; birth weight set to missing if BWTIMP = 1")
    + g("predictor", "infant_at_birth", "APGAR5", "5-minute Apgar score")
    + g("race_block", "maternal_race", "MRACE31 MHISP_R", "specification 1 only")
    + g("race_block", "paternal_race", "FRACE31 FHISP_R", "specification 1 only")
    + g("excluded", "race_recode", "MRACE6 MRACE15 MRACEHISP FRACE6 FRACE15 FRACEHISP", "redundant recodes of the same information (MRACEHISP still defines evaluation groups)")
    + g("exploratory", "anomalies", "CA_ANEN CA_MNSB CA_CCHD CA_CDH CA_OMPH CA_GAST CA_LIMB CA_CLEFT CA_CLPAL CA_DOWN CA_DISOR CA_HYPO", "time of identification not documented")
    + g("excluded", "after_birth", "BFED AB_AVEN1 AB_AVEN6 AB_NICU AB_SURF AB_ANTI AB_SEIZ ITRAN ILIVE APGAR5R APGAR10 APGAR10R", "recorded after the prediction time")
    + g("excluded", "maternal_morbidity", "MM_MTR MM_PLAC MM_RUPT MM_UHYST MM_AICU", "protocol excludes maternal morbidity")
    + g("predictor", "labor_delivery", "MTRAN", "maternal transfer before delivery")
    + g("excluded", "marital", "DMAR MAR_P", "marital status not released for California from 2017")
    + g("excluded", "calendar", "DOB_YY DOB_MM DOB_TT DOB_WK", "calendar, used for partitions only")
    + g("flag", "imputation", "BWTIMP MRACEIMP MAGEIMP", "used to set values to missing or for sensitivity")
    + g("filter", "population", "RESTATUS", "exclude foreign residents (code 4)")
)

schemas = {y: pl.scan_parquet(ROOT / "data" / "births" / f"births_{y}.parquet").collect_schema().names() for y in YEARS}
roles = {n: (r, b, w) for n, r, b, w in SPEC}
assert len(roles) == len(SPEC), "variable listed twice"
absent = {n: [y for y in YEARS if n not in schemas[y]] for n, (r, _, _) in roles.items()}
absent = {n: v for n, v in absent.items() if v}
cols = sorted(set().union(*schemas.values()))
rows = [{"variable": c, "role": roles.get(c, ("not_listed", "", ""))[0], "block": roles.get(c, ("", "", ""))[1],
         "reason": roles.get(c, ("", "", "recode, reporting flag, unrevised item, death-side or linkage field"))[2],
         "years_absent": " ".join(map(str, absent.get(c, [])))} for c in cols]
out = ROOT / "outputs" / "predictor_list.csv"
pl.DataFrame(rows).write_csv(out)
print(pl.DataFrame(rows).group_by("role").len().sort("role"))
print("listed but absent in some year:", absent)
