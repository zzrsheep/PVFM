"""Build baseline training options from the catalog and shared settings."""

import csv
from functools import cache
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent


@cache
def _read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


@cache
def _index():
    variants = {
        variant: (model, mode)
        for model, spec in _read("configs/models.json").items()
        for variant, mode in spec["variants"].items()
    }
    stations = {s.split("__", 1)[1]: s for s in _read("australia_stations.json")}
    tasks = _read("configs/tasks.json")["tasks"]
    protocols = _read("protocols.json")["protocols"]
    jobs = {}
    with (BASE / "catalog.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["id"]
            if (
                key in jobs
                or row["protocol"] not in protocols
                or row["task"] not in tasks
            ):
                raise ValueError(f"Invalid or duplicate catalog entry: {key}")
            if not re.fullmatch(r"[0-9a-f]{12}", row["data_root"]):
                raise ValueError(f"Invalid data root for {key}")
            for field in ("variant", "task", "station"):
                if not re.fullmatch(r"[A-Za-z0-9_]+", row[field]):
                    raise ValueError(f"Invalid {field} for {key}")
            model, mode = variants[row["variant"]]
            jobs[key] = dict(
                row,
                model=model,
                mode=mode,
                seed=int(row["seed"]),
                station_dir=stations[row["station"]],
            )
    return jobs


def catalog():
    """Return the supported station and seed combinations in catalog order."""
    return [job.copy() for job in _index().values()]


def _validate(job):
    if _index().get(job["id"]) != job:
        raise ValueError(f"Catalog/config mismatch for {job['id']}")


def run_directory(job, output):
    _validate(job)
    return (
        Path(output)
        / job["variant"]
        / job["task"]
        / job["station"]
        / f"seed{job['seed']}"
    )


def _options(job):
    common = _read("configs/common.json")
    tasks = _read("configs/tasks.json")
    task, station, seed = job["task"], job["station"], job["seed"]
    model, mode = job["model"], job["mode"]
    spec = _read("configs/models.json")[model]
    resolution = tasks["tasks"][task]["resolution"]
    inputs = tasks["resolutions"][resolution]
    root = "{PACKAGE}/datasets/australia/" + job["data_root"]
    fusion = model == "FusionSFNoSpatial"
    wrapped = mode in ("feature_concat", "time_concat")

    overrides = spec.get("overrides", {})
    params = {
        **spec["options"],
        **overrides.get(resolution, {}),
        **overrides.get(task, {}),
    }
    training = dict(common["training"], seed=seed)
    if "num_workers" in params:
        training["num_workers"] = params.pop("num_workers")
    # Some models use the parser defaults for seed and dimensions.
    if seed == 2021 and task in spec.get("use_default_seed_for", []):
        del training["seed"]
    if (
        seed == 2021
        and resolution == "1h"
        and spec.get("use_default_dimensions_for_hourly_2021")
    ):
        for name, default in dict(
            d_model=512, d_ff=2048, n_heads=8, e_layers=2
        ).items():
            if params.get(name) == default:
                del params[name]

    opts = dict(
        task_name="long_term_forecast",
        is_training=1,
        model_id=f"{station}__{job['variant']}",
        model="NWPFusionBaseline" if wrapped else model,
        data="pv_multires",
        root_path=root,
        target="power",
        freq=inputs["freq"],
        manifest_path=f"{{PACKAGE}}/baselines/manifests/{resolution}/{station}.csv",
        station_data_root=root,
        station_dir_filter=job["station_dir"],
        data_file_name=inputs["data_file_name"],
        task_spec_name=task,
    )
    # The original FusionSF commands put resampling after the QC options.
    resample = dict(resample_to_1h=True, hourly_resample_mode="exact")
    late_resample = fusion and task in ("1h_dayahead_24h", "1h_week_168h")
    if resolution == "1h" and not late_resample:
        opts.update(resample)
    opts.update(common["quality"])
    opts.update(
        enc_in=1 if fusion else 7,
        dec_in=7,
        c_out=1 if fusion or mode == "dag_external_direct" else 7,
    )
    opts.update(training)
    opts.update(
        des=inputs["des"],
        disable_test_visuals=True,
        gpu=0,
        enable_station_cache=True,
        features="MS",
        nwp_mode=mode,
        lradj="type1",
        eval_sample_stride=inputs["eval_sample_stride"],
        audit_mode="original",
        data_qc_version="original-aligned-qc",
    )
    if late_resample:
        opts.update(resample)
    if windows := tasks["tasks"][task].get("eval_windows"):
        opts["eval_origin_manifest"] = (
            f"{{PACKAGE}}/baselines/eval_windows/{windows}/{station}.csv"
        )
    weather = common["weather_columns"]
    if not fusion:
        opts.update(
            history_covariate_file_name=inputs["history_covariate_file_name"],
            history_covariate_time_col="datetime",
            history_covariate_cols=weather,
            feature_cols=weather + ",power",
        )
    opts.update(
        future_covariate_file_name=inputs["future_covariate_file_name"],
        future_covariate_time_col="datetime",
        future_covariate_cols=weather,
        future_covariate_align_to_hour="none",
    )
    if wrapped:
        opts["base_model_name"] = model
    opts.update(params)
    opts.update(common["prediction"])
    if fusion:
        opts["quantile_parameterization"] = "independent"
    return {"--" + k: [] if v is True else [str(v)] for k, v in opts.items()}


def load_config(job):
    """Expand a catalog entry into the configuration used by the launcher."""
    _validate(job)
    config = {k: job[k] for k in ("id", "model", "mode", "task", "station_dir", "seed")}
    config["options"] = options = _options(job)
    if "--eval_origin_manifest" in options:
        config["reference_eval_origins"] = options["--eval_origin_manifest"][
            0
        ].removeprefix("{PACKAGE}/")
    config["protocol"] = job["protocol"]
    return config
