"""Build one parquet per birth cohort (2016-2023): all live births, with infant death information.

Follows the NCHS user guide: cohort Y = denominator file of Y, merged with the numerator files of
periods Y and Y+1 (restricted to DOB_YY == Y) on CO_SEQNUM + CO_YOD. RECWT is not used.
Raw files (data/raw, from NCHS) are read only. Nothing is excluded: residence (RESTATUS) is kept as a column.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "outputs").mkdir(exist_ok=True)
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "births"
OUT.mkdir(parents=True, exist_ok=True)

DENOM = {
    2016: "2017PE2016CO/VS16LINK.DENOMUS_2026_06_04.txt",
    2017: "2018PE2017CO/VS17LINK.Public.USDENPUB_20200520",
    2018: "2019PE2018CO/VS18LINK.Public.USDENPUB_add_Seq_for2018Cohort_r2021_08_25",
    2019: "2020PE2019CO/VS19LINK.Public.USDENPUB_add_Seq_for2019Cohort_r2022_05_04_V1",
    2020: "2021PE2020CO/VS2020LINK.Public.USDENPUB_add_Seq_for2020Cohort_r2023_06_05",
    2021: "2022PE2021CO/VS2021LINK.Public.USDENPUB_add_Seq_for2021Cohort_r2024_04_15",
    2022: "2023PE2022CO/VS2022LINK.Public.USDENPUB_add_Seq_for2022Cohort_r2024_11_20",
    2023: "2024PE2023CO/VS2023LINK.Public.USDENPUB_add_Seq_for2023Cohort_r2026_01_14",
}


def numerators(year):
    folder = RAW / f"{year + 1}PE{year}CO"
    files = sorted(p for p in folder.iterdir() if "NUMPUB" in p.name)
    assert len(files) == 2, f"{folder}: expected 2 numerator files, found {[p.name for p in files]}"
    return files


layouts = defaultdict(dict)
with open(ROOT / "config" / "record_layouts.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        layouts[r["guide"]][r["variable"]] = (int(r["start"]), int(r["end"]))


def fields(path, wanted):
    lf = pl.scan_csv(path, has_header=False, separator="\x01", quote_char=None,
                     new_columns=["line"], encoding="utf8-lossy")
    out = lf.select([pl.col("line").str.slice(a - 1, b - a + 1).str.strip_chars().alias(n)
                     for n, (a, b) in wanted.items()])
    # The 2017 denominator file pads CO_SEQNUM with a space where the numerator uses a zero.
    seq = pl.col("CO_SEQNUM")
    return out.with_columns(pl.when(seq != "").then(seq.str.zfill(7)).otherwise(seq).alias("CO_SEQNUM"))


KEY = ["CO_SEQNUM", "CO_YOD"]
# Variable names that differ between guides (older name -> name used from 2018 on).
RENAME = {"AGED": "AGEDX", "AGER5": "AGER5X", "AGER22": "AGER22X", "UC0D": "UCOD"}
years = [int(a) for a in sys.argv[1:]] or list(DENOM)
summary = []
for year in years:
    lay = layouts[f"{(year + 1) % 100}PE{year % 100}CO_linkedUG"]
    base = {"CO_SEQNUM": (365, 371), "CO_YOD": (372, 375), "DOB_YY": (9, 12), "FLGND": (1346, 1346)}
    # Birth-side fields: everything in the guide up to the match flag; death-side fields come after it.
    birth = {n: p for n, p in lay.items() if p[1] <= 1345} | base
    death = {n: p for n, p in lay.items() if p[0] > 1346} | {k: base[k] for k in KEY + ["DOB_YY"]}

    dead = pl.concat([fields(p, death).filter(pl.col("DOB_YY") == str(year)) for p in numerators(year)])
    dead = dead.collect().drop("DOB_YY")
    dead = dead.rename({k: v for k, v in RENAME.items() if k in dead.columns})
    assert dead.select(pl.struct(KEY).is_duplicated().sum()).item() == 0, "duplicated death keys"

    births = fields(RAW / DENOM[year], birth)
    out = OUT / f"births_{year}.parquet"
    assert not out.exists(), f"{out} already exists"
    flagged = pl.col("CO_SEQNUM") != ""
    births.join(dead.lazy().with_columns(pl.lit(True).alias("matched")), on=KEY, how="left") \
        .with_columns(pl.col("matched").fill_null(False), flagged.alias("has_seqnum")) \
        .sink_parquet(out, compression="zstd")

    t = pl.scan_parquet(out)
    s = t.select(
        births=pl.len(),
        wrong_year=(pl.col("DOB_YY") != str(year)).sum(),
        flagged=(pl.col("FLGND") == "1").sum(),
        matched=pl.col("matched").sum(),
        neonatal=(pl.col("matched") & (pl.col("AGEDX").cast(pl.Int32, strict=False) <= 27)).sum(),
        resident_births=(pl.col("RESTATUS") != "4").sum(),
    ).collect().row(0, named=True)
    s = {"cohort": year, **s, "numerator_records": dead.height, "columns": len(t.collect_schema())}
    summary.append(s)
    print(s, flush=True)

pl.DataFrame(summary).write_csv(ROOT / "outputs" / "birth_table_counts.csv")
