"""Cohort flow (2016-2023) and group characteristics of the development (2016-2017) and test (2019-2023) cohorts. No model is involved."""
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
ga = pl.col("OEGEST_COMB").cast(pl.Int32, strict=False)
death = (pl.col("matched") & (pl.col("AGEDX").cast(pl.Int32, strict=False) <= 27)).fill_null(False)
flow, dev, test = [], [], []
for y in range(2016, 2024):
    t = pl.scan_parquet(ROOT / "data" / "births" / f"births_{y}.parquet")
    r = t.filter(pl.col("RESTATUS") != "4")
    keep = r.filter(ga.is_between(22, 47))
    flow.append({"year": y, **t.select(records=pl.len()).collect().row(0, named=True),
                 **r.select(residents=pl.len(), ga_unknown=(~ga.is_between(17, 47)).fill_null(True).sum(),
                            under_22=ga.is_between(17, 21).fill_null(False).sum()).collect().row(0, named=True),
                 **keep.select(population=pl.len(), neonatal_deaths=death.sum()).collect().row(0, named=True)})
    if y != 2018:
        (dev if y <= 2017 else test).append(keep.select("MRACEHISP", "OEGEST_COMB", "BRTHWGT", "APGAR5", death=death).collect())
pl.DataFrame(flow).write_csv(ROOT / "outputs" / "cohort_flow.csv")
group = pl.col("MRACEHISP").replace_strict({"7": "Hispanic", "1": "Non-Hispanic White", "2": "Non-Hispanic Black",
                                           "4": "Non-Hispanic Asian"}, default="Other or unknown")
w = pl.col("BRTHWGT").cast(pl.Int32, strict=False)
a5 = pl.col("APGAR5").cast(pl.Int32, strict=False)
cols = dict(births=pl.len(), deaths=pl.col("death").sum(), preterm=pl.col("preterm").mean(), lbw=pl.col("lbw").mean(),
            low_apgar=pl.col("low_apgar").mean())
for name, parts in (("development", dev), ("test", test)):
    tab = pl.concat(parts).with_columns(group=group, preterm=ga < 37, lbw=pl.when(w < 9999).then(w < 2500),
                                        low_apgar=pl.when(a5 <= 10).then(a5 < 7))
    out = pl.concat([tab.group_by("group").agg(**cols), tab.select(group=pl.lit("All"), **cols)])
    out.write_csv(ROOT / "outputs" / f"{name}_characteristics.csv")
    print(name)
    print(out.sort("births"))
pl.Config.set_tbl_cols(10)
print(pl.DataFrame(flow))

# Neonatal deaths removed by each exclusion, applied in order: residence, unknown gestational age, below 22 weeks.
excluded = []
for y in range(2016, 2024):
    t = pl.scan_parquet(ROOT / "data" / "births" / f"births_{y}.parquet")
    foreign = pl.col("RESTATUS") == "4"
    unknown = (~ga.is_between(17, 47)).fill_null(True)
    under = ga.is_between(17, 21).fill_null(False)
    excluded.append({"year": y, **t.select(deaths_all=death.sum(), foreign=(death & foreign).sum(),
                                           ga_unknown=(death & ~foreign & unknown).sum(),
                                           under_22=(death & ~foreign & under).sum()).collect().row(0, named=True)})
pl.DataFrame(excluded).write_csv(ROOT / "outputs" / "excluded_deaths.csv")
