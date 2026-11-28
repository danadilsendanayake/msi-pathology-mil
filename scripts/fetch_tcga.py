"""Build the TCGA colorectal slide list + MSI labels, and optionally download slides.

Data sources (both public, no login):
- GDC API  -> diagnostic H&E slides (.svs) for TCGA-COAD and TCGA-READ
- cBioPortal (TCGA PanCancer Atlas) -> MSI scores per sample (MANTIS, MSIsensor)

Labels: MSI-H = 1 if MANTIS score >= 0.4 (the threshold from the MANTIS paper),
else 0 (MSS). If MANTIS is missing for a sample, MSIsensor >= 10 is used instead.

Usage:
    python scripts/fetch_tcga.py                         # labels + manifest only
    python scripts/fetch_tcga.py --download 40           # + 40 slides (balanced)
    python scripts/fetch_tcga.py --download 40 --max-gb 30

Each slide is ~0.2-3 GB, so start small. The full cohort (~600 slides) is
several hundred GB; for that, use NCI's gdc-client with data/gdc_manifest.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests

GDC = "https://api.gdc.cancer.gov"
CBIO = "https://www.cbioportal.org/api"
STUDY = "coadread_tcga_pan_can_atlas_2018"


def gdc_slides(projects: list[str]) -> pd.DataFrame:
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
            {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
            {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
            {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
        ],
    }
    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,file_size,md5sum,state,cases.submitter_id,cases.project.project_id",
        "format": "JSON",
        "size": "10000",
    }
    r = requests.get(f"{GDC}/files", params=params, timeout=120)
    r.raise_for_status()
    rows = []
    for h in r.json()["data"]["hits"]:
        name = h["file_name"]
        rows.append({
            "file_id": h["file_id"],
            "file_name": name,
            "slide_id": name.rsplit(".svs", 1)[0],
            "patient_id": h["cases"][0]["submitter_id"],
            "sample_id": name[:15],  # e.g. TCGA-AA-3511-01
            "project": h["cases"][0]["project"]["project_id"],
            "file_size": int(h["file_size"]),
            "md5sum": h.get("md5sum", ""),
            "state": h.get("state", "released"),
        })
    return pd.DataFrame(rows)


def cbio_msi() -> pd.DataFrame:
    """Per-sample MSI label from cBioPortal. Finds MSI attributes by name so it
    keeps working if attribute IDs are renamed."""
    attrs = requests.get(f"{CBIO}/studies/{STUDY}/clinical-attributes", timeout=60).json()
    ids = [a["clinicalAttributeId"] for a in attrs]
    mantis = next((i for i in ids if "MANTIS" in i.upper()), None)
    sensor = next((i for i in ids if "SENSOR" in i.upper()), None)
    if not (mantis or sensor):
        sys.exit(f"No MSI attribute found in {STUDY}. Attributes: {ids}")
    print(f"[cbio] using MSI attributes: MANTIS={mantis}  MSIsensor={sensor}")

    data = requests.get(
        f"{CBIO}/studies/{STUDY}/clinical-data",
        params={"clinicalDataType": "SAMPLE", "projection": "SUMMARY"}, timeout=120,
    ).json()
    df = pd.DataFrame(data)
    df = df[df.clinicalAttributeId.isin([a for a in (mantis, sensor) if a])]
    wide = df.pivot_table(index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first")
    wide = wide.apply(pd.to_numeric, errors="coerce")

    def label(row):
        if mantis and pd.notna(row.get(mantis)):
            return int(row[mantis] >= 0.4)
        if sensor and pd.notna(row.get(sensor)):
            return int(row[sensor] >= 10)
        return None

    out = pd.DataFrame({"sample_id": wide.index, "label": wide.apply(label, axis=1)})
    return out.dropna().astype({"label": int})


def download(row, out_dir: Path) -> Path:
    dest = out_dir / row.file_name
    if dest.exists() and dest.stat().st_size == row.file_size:
        return dest
    tmp = dest.with_suffix(".part")
    with requests.get(f"{GDC}/data/{row.file_id}", stream=True, timeout=600) as r:
        r.raise_for_status()
        from tqdm import tqdm

        bar = tqdm(total=row.file_size, unit="B", unit_scale=True, desc=row.file_name[:40], leave=False)
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
        bar.close()
    tmp.replace(dest)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects", nargs="+", default=["TCGA-COAD", "TCGA-READ"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--download", type=int, default=0, help="number of slides to download (0 = none)")
    ap.add_argument("--max-gb", type=float, default=50.0, help="stop downloading past this many GB")
    ap.add_argument("--msi-frac", type=float, default=0.5,
                    help="fraction of MSI-H slides in the download subset (MSI-H is rare, so oversample)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[gdc] querying diagnostic slides ...")
    slides = gdc_slides(args.projects)
    print(f"[gdc] {len(slides)} slides from {slides.patient_id.nunique()} patients")
    print("[cbio] fetching MSI labels ...")
    msi = cbio_msi()

    df = slides.merge(msi, on="sample_id", how="inner")
    df = df[df.sample_id.str[13:15] == "01"]  # primary tumour samples only
    print(f"[labels] {len(df)} labelled slides | MSI-H {int(df.label.sum())} | MSS {int((df.label == 0).sum())}")

    df[["slide_id", "patient_id", "label", "project", "file_id", "file_name", "file_size"]].to_csv(
        out / "labels_all.csv", index=False)
    # gdc-client manifest for bulk download
    df.rename(columns={"file_id": "id", "file_name": "filename", "md5sum": "md5", "file_size": "size"})[
        ["id", "filename", "md5", "size", "state"]].to_csv(out / "gdc_manifest.txt", sep="\t", index=False)
    print(f"[write] {out/'labels_all.csv'} and {out/'gdc_manifest.txt'}")

    if args.download <= 0:
        print("Done. Re-run with --download N to fetch slides.")
        return

    # Balanced subset, one slide per patient, smallest files first within class
    # (keeps the first experiment fast).
    one = df.sort_values("file_size").drop_duplicates("patient_id")
    n_pos = min(int(round(args.download * args.msi_frac)), int(one.label.sum()))
    n_neg = args.download - n_pos
    pos = one[one.label == 1].sample(frac=1, random_state=args.seed).head(n_pos)
    neg = one[one.label == 0].sample(frac=1, random_state=args.seed).head(n_neg)
    subset = pd.concat([pos, neg]).sort_values("file_size")

    slide_dir = out / "slides"
    slide_dir.mkdir(exist_ok=True)
    budget, used, got = args.max_gb * 1e9, 0, []
    for row in subset.itertuples():
        if used + row.file_size > budget:
            print(f"[download] stopping at {used/1e9:.1f} GB budget")
            break
        try:
            download(row, slide_dir)
            used += row.file_size
            got.append(row.slide_id)
            print(f"[download] {len(got)}/{len(subset)}  {row.file_name}  ({row.file_size/1e9:.2f} GB)")
        except Exception as e:  # keep going on a single bad file
            print(f"[download] FAILED {row.file_name}: {e}")
    sub = df[df.slide_id.isin(got)][["slide_id", "patient_id", "label"]]
    sub.to_csv(out / "labels.csv", index=False)
    print(f"[write] {out/'labels.csv'}: {len(sub)} slides ({int(sub.label.sum())} MSI-H)")


if __name__ == "__main__":
    main()
