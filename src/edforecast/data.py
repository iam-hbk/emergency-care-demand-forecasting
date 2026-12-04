"""Portal downloads, checksums and the hospital-month panel."""
import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd
import requests

PORTAL = "https://transparencia.sns.gov.pt/api/explore/v2.1/catalog/datasets"
DATASETS = {
    "emergency_by_type": "atendimentos-por-tipo-de-urgencia-hospitalar-link",
    "emergency_by_triage": "atendimentos-em-urgencia-triagem-manchester",
    "inpatient_activity": "atividade-de-internamento-hospitalar",
    "occupancy_rate": "ocupacao-do-internamento",
    "hospital_consultations": "01_sica_evolucao-mensal-das-consultas-medicas-hospitalares",
}
TRIAGE = {"vermelha": "red", "laranja": "orange", "amarela": "yellow", "verde": "green", "azul": "blue", "branca": "white"}
EMERGENCY = ["red", "orange", "yellow"]
FLOWS = ["all_attendances", "emergency_cases", *TRIAGE.values(), "patient_days", "discharges", "consultations"]
CHECKSUMS = "SHA256SUMS"
PLAUSIBLE_OCCUPANCY = (0.3, 1.5)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(raw_dir: Path) -> None:
    """Replace the snapshot with the portal's current exports. Results will change."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "edforecast (research; https://github.com/iam-hbk/emergency-care-demand-forecasting)"
    for name, dataset in DATASETS.items():
        meta = session.get(f"{PORTAL}/{dataset}", timeout=120)
        meta.raise_for_status()
        (raw_dir / f"{name}.meta.json").write_text(meta.text)
        csv = session.get(f"{PORTAL}/{dataset}/exports/csv", params={"delimiter": ",", "use_labels": "false"}, timeout=600)
        csv.raise_for_status()
        (raw_dir / f"{name}.csv").write_bytes(csv.content)
        print(f"{name}: {len(csv.content):,} bytes")
    write_checksums(raw_dir)
    (raw_dir / "downloaded_on.txt").write_text(f"{date.today()}\n")


def write_checksums(raw_dir: Path) -> None:
    lines = [f"{sha256(raw_dir / f'{n}.csv')}  {n}.csv" for n in DATASETS]
    (raw_dir / CHECKSUMS).write_text("\n".join(lines) + "\n")


def verify(raw_dir: Path) -> dict[str, str]:
    """Check the raw files against SHA256SUMS; the portal revises past months, so the snapshot is the input."""
    expected = {}
    for line in (raw_dir / CHECKSUMS).read_text().splitlines():
        digest, name = line.split()
        expected[name] = digest
    found = {f: sha256(raw_dir / f) for f in expected}
    bad = [f for f in expected if found[f] != expected[f]]
    if bad:
        raise ValueError(f"checksum mismatch: {', '.join(bad)}")
    return found


def dataset_info(raw_dir: Path) -> dict[str, dict]:
    info = {}
    for name in DATASETS:
        meta = json.loads((raw_dir / f"{name}.meta.json").read_text())["metas"]["default"]
        info[name] = {"portal_id": DATASETS[name], "title": meta["title"], "modified": meta["modified"], "records": meta["records_count"]}
    return info


def _read(raw_dir: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / f"{name}.csv", encoding="utf-8-sig", low_memory=False)
    return df.rename(columns={"instituicao": "hospital"}).assign(month=lambda d: pd.to_datetime(d.tempo + "-01"))


def read_portal(raw_dir: Path) -> pd.DataFrame:
    """One row per portal institution and month, still as year-to-date running totals."""
    key = ["hospital", "month"]
    types = _read(raw_dir, "emergency_by_type")[key + ["total_urgencias"]].rename(columns={"total_urgencias": "all_attendances"})
    triage = _read(raw_dir, "emergency_by_triage")
    triage = triage.rename(columns={c: TRIAGE[c.rsplit("_", 1)[-1]] for c in triage if "triagem_manchester_" in c})[key + list(TRIAGE.values())]
    triage["emergency_cases"] = triage[EMERGENCY].sum(axis=1, min_count=3)
    occupancy = _read(raw_dir, "occupancy_rate").rename(columns={"no_de_dias_de_internamento": "patient_days", "lotacao_praticada": "beds"})
    inpatient = _read(raw_dir, "inpatient_activity").groupby(key, as_index=False).agg(discharges=("doentes_saidos", lambda s: s.sum(min_count=1)))
    consults = _read(raw_dir, "hospital_consultations").rename(columns={"no_de_consultas_medicas_total": "consultations"})
    portal = (types.merge(triage, on=key, how="left")
              .merge(occupancy[key + ["patient_days", "beds"]], on=key, how="left")
              .merge(inpatient, on=key, how="left")
              .merge(consults[key + ["consultations"]], on=key, how="left"))
    if portal.duplicated(key).any():
        raise ValueError("duplicate institution-months in the portal exports")
    return portal


def apply_crosswalk(portal: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Give each hospital one name across the January 2024 reorganisation into local health units."""
    missing = set(crosswalk.name_from_2024) - set(portal.hospital)
    if missing:
        raise ValueError(f"crosswalk names not in the portal: {sorted(missing)}")
    renamed = portal.assign(hospital=portal.hospital.replace(dict(zip(crosswalk.name_from_2024, crosswalk.hospital))))
    if renamed.duplicated(["hospital", "month"]).any():
        raise ValueError("crosswalk maps two institutions onto the same hospital-month")
    return renamed


def ytd_to_monthly(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Turn running totals that restart every January into monthly counts.

    Expects a complete month grid per hospital, so a missing month gives a missing
    difference instead of silently adding two months together. A negative or zero
    difference means the running total was revised or not updated, and becomes missing.
    The months on either side of it in the same year become missing too: one of them
    holds activity that belongs to another month (a count two to six times the usual
    one in 9 of the 11 such faults in emergency cases), and the totals do not say which.
    """
    out = df.copy()
    year = [df.hospital, df.month.dt.year]
    previous = df.groupby(year)[columns].shift(1)
    monthly = df[columns] - previous
    january = df.month.dt.month == 1
    monthly[january] = df.loc[january, columns]
    fault = monthly.notna() & (monthly <= 0)
    beside = fault.groupby(year).shift(1, fill_value=False) | fault.groupby(year).shift(-1, fill_value=False)
    out[columns] = monthly.where((monthly > 0) & ~beside)
    return out


def complete_grid(df: pd.DataFrame, last_month: str) -> pd.DataFrame:
    months = pd.date_range(df.month.min(), last_month, freq="MS")
    grid = pd.MultiIndex.from_product([sorted(df.hospital.unique()), months], names=["hospital", "month"])
    return df.set_index(["hospital", "month"]).reindex(grid).reset_index()


def select_hospitals(panel: pd.DataFrame, min_months: int) -> list[str]:
    before = panel[panel.month <= "2023-12-01"]
    first = before.dropna(subset=["all_attendances"]).groupby("hospital").month.min()
    months = before.groupby("hospital").all_attendances.count()
    return sorted(h for h in first.index if first[h] == pd.Timestamp("2013-01-01") and months[h] >= min_months)


def build_panel(raw_dir: Path, crosswalk_path: Path, last_month: str, min_months: int) -> pd.DataFrame:
    crosswalk = pd.read_csv(crosswalk_path)
    portal = apply_crosswalk(read_portal(raw_dir), crosswalk)
    portal = portal[portal.month <= last_month]
    panel = ytd_to_monthly(complete_grid(portal, last_month), FLOWS)
    keep = select_hospitals(panel, min_months)
    if set(keep) != set(crosswalk.hospital):
        raise ValueError(f"selection rule and crosswalk disagree: {sorted(set(keep) ^ set(crosswalk.hospital))}")
    panel = panel[panel.hospital.isin(keep)].reset_index(drop=True)
    panel["days"] = panel.month.dt.days_in_month
    panel["occupancy"] = panel.patient_days / (panel.beds * panel.days)
    # 15 months report impossible bed counts (10 beds for a district hospital); occupancy exposes them
    implausible = panel.occupancy.notna() & ~panel.occupancy.between(*PLAUSIBLE_OCCUPANCY)
    panel.loc[implausible, ["beds", "patient_days", "occupancy"]] = float("nan")
    return panel


def continuity(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean monthly attendances in 2023 and 2024 per hospital: a renaming that joined the wrong units shows as a jump."""
    year = panel.month.dt.year
    means = panel[year.isin([2023, 2024])].groupby(["hospital", year]).all_attendances.mean().unstack()
    means.columns = ["mean_2023", "mean_2024"]
    return means.assign(ratio=lambda m: m.mean_2024 / m.mean_2023).round(3).reset_index()

