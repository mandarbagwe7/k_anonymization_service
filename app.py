import time
import zipfile
from pathlib import Path
from typing import List, Dict

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from kanonymization.kanonymity import KAnonimity

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "resources" / "uploads"
OUTPUTS_DIR = BASE_DIR / "resources" / "outputs"
PLOTS_DIR = BASE_DIR / "static" / "plots"
for d in (UPLOADS_DIR, OUTPUTS_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"csv"}

app = Flask(__name__)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("Please choose a CSV file.")
            return redirect(request.url)
        if not allowed_file(file.filename):
            flash("Only .csv files are allowed.")
            return redirect(request.url)

        ts = time.strftime("%Y%m%d-%H%M%S")
        filename = secure_filename(f"{Path(file.filename).stem}_{ts}.csv")
        filepath = UPLOADS_DIR / filename
        file.save(filepath)

        try:
            df = pd.read_csv(filepath)
        except Exception as e:
            flash(f"Failed to read CSV: {e}")
            return redirect(request.url)

        cols = list(df.columns)
        numeric_guess = list(df.select_dtypes(include=["number"]).columns)
        return render_template(
            "upload.html",
            step="configure",
            saved_name=filename,
            columns=cols,
            numeric_guess=numeric_guess,
        )

    return render_template("upload.html", step="upload")


@app.route("/run", methods=["POST"])
def run():
    saved_name = request.form.get("saved_name")
    filepath = UPLOADS_DIR / saved_name
    if not filepath.exists():
        flash("Uploaded file not found. Please upload again.")
        return redirect(url_for("upload"))

    df = pd.read_csv(filepath)

    feature_cols: List[str] = request.form.getlist("feature_cols")
    sensitive_col: str = request.form.get("sensitive_col")

    categorical_cols: List[str] = request.form.getlist("categorical_cols")
    numerical_cols: List[str] = request.form.getlist("numerical_cols")

    k_values_raw = request.form.get("k_values", "3,5,10")
    try:
        k_values = sorted({int(k.strip()) for k in k_values_raw.split(",") if k.strip()})
    except ValueError:
        flash("Invalid k list. Use comma-separated integers, e.g., 3,5,10")
        return redirect(url_for("upload"))

    needed = list(dict.fromkeys(feature_cols + [sensitive_col]))
    try:
        df = df[needed].copy()
    except KeyError as e:
        flash(f"Missing columns in CSV: {e}")
        return redirect(url_for("upload"))

    base = Path(saved_name).stem
    results: Dict[int, Dict] = {}
    csv_files: List[str] = []

    for k in k_values:
        k_object = KAnonimity(
            dataframe = df.copy(),
            k = k,
            quasi_identifiers = feature_cols,
            sensitive_column_name = sensitive_col,
            categorical_columns = categorical_cols,
            numerical_columns = numerical_cols,
        )
        df_k = k_object.anonymize()

        out_name = f"{base}_k{k}.csv"
        out_path = OUTPUTS_DIR / out_name
        df_k.to_csv(out_path, index=False)
        csv_files.append(out_name)

        dm = k_object.compute_discernibility_metric()
        aecs = k_object.compute_aecs()
        ncp = k_object.compute_ncp()

        results[k] = {
            "csv_name": out_name,
            "dm": dm,
            "aecs": aecs,
            "ncp": ncp,
            "preview": df_k.head(25).to_html(classes="table table-sm table-striped", index=False),
        }

    metrics_df = pd.DataFrame(
        [{"k": k, "DM": v["dm"], "AECS": v["aecs"], "NCP": v["ncp"]} for k, v in results.items()]
    ).sort_values("k")

    ts = time.strftime("%Y%m%d-%H%M%S")
    plot_path = PLOTS_DIR / f"metrics_{base}_{ts}.png"

    fig_dm, ax_dm = plt.subplots()
    ax_dm.plot(metrics_df["k"], metrics_df["DM"], marker="o")
    ax_dm.set_xlabel("k"); ax_dm.set_ylabel("DM"); ax_dm.set_title("DM vs k")
    fig_dm.savefig(PLOTS_DIR / f"dm_{base}_{ts}.png", bbox_inches="tight")
    plt.close(fig_dm)

    fig_aecs, ax_aecs = plt.subplots()
    ax_aecs.plot(metrics_df["k"], metrics_df["AECS"], marker="o")
    ax_aecs.set_xlabel("k"); ax_aecs.set_ylabel("AECS"); ax_aecs.set_title("AECS vs k")
    fig_aecs.savefig(PLOTS_DIR / f"aecs_{base}_{ts}.png", bbox_inches="tight")
    plt.close(fig_aecs)

    fig_ncp, ax_ncp = plt.subplots()
    ax_ncp.plot(metrics_df["k"], metrics_df["NCP"], marker="o")
    ax_ncp.set_xlabel("k"); ax_ncp.set_ylabel("NCP"); ax_ncp.set_title("NCP vs k")
    fig_ncp.savefig(PLOTS_DIR / f"ncp_{base}_{ts}.png", bbox_inches="tight")
    plt.close(fig_ncp)

    zip_name = f"{base}_outputs_{ts}.zip"
    zip_path = OUTPUTS_DIR / zip_name
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in csv_files:
            zf.write(OUTPUTS_DIR / name, arcname=name)

    return render_template(
        "results.html",
        uploaded_name=saved_name,
        feature_cols=feature_cols,
        sensitive_col=sensitive_col,
        categorical_cols=categorical_cols,
        numerical_cols=numerical_cols,
        results=results,
        metrics_table=metrics_df.to_html(classes="table table-sm table-striped", index=False),
        dm_plot=url_for("static", filename=f"plots/dm_{base}_{ts}.png"),
        aecs_plot=url_for("static", filename=f"plots/aecs_{base}_{ts}.png"),
        ncp_plot=url_for("static", filename=f"plots/ncp_{base}_{ts}.png"),
        zip_name=zip_name,
    )


@app.route("/download/<path:filename>")
def download(filename):
    return send_from_directory(OUTPUTS_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    # export FLASK_APP=app.py  (Linux/Mac)
    # set FLASK_APP=app.py     (Windows)
    # flask run --reload
    app.run(debug=True)
