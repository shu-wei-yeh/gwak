import os
import tempfile
import shutil
import logging

from pathlib import Path
from typing import Optional

from access.osdf_io import pelican_read_latest_project_image

from machinery import (
    gwak_logger,
    gwak_output_dir,
    gwak_container_output_dir,
)
from machinery.condor_tools import (
    submit_condor_job,
    write_trainer_bash_file,
    write_container_condor_sub,
    wait_for_condor_job,
)


def condor_train_wrapper(
    ifo_mode: str,
    data_ver: str,
    data_tag: str,
    cl_config: str,
    coh_mode: str,
    fm_config: str,
    condor_kwargs: dict,
    project: str = "train",
    image_version: Optional[str] = None,
    wandb_mode: str = "offline",
    max_concurrent_node: int = 1,
    omicron_osdf_root: Optional[str] = None,
):
    """ Submit the snakemake rules as a container universe Condor
    job and wait for the trained models to be transferred back.

    Arguments:
        ifo_mode -- Detector combination, e.g. HL.
        data_ver -- Data version wildcard, e.g. O4b_cat1-chunked.
        data_tag -- Dataset directory of data_ver, e.g. O4_MDC_background-chunked.

    Keyword Arguments:
        omicron_osdf_root -- Optional OSDF directory containing Segs_*/glitch_info.h5.
    """

    username = os.environ.get("USER")
    prefix = f"{ifo_mode}/{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
    osdf_data_root = f"osdf:///igwn/cit/staging/{username}/Data/GWAK/{ifo_mode}/{data_tag}"
    job_dir = gwak_container_output_dir(suffix=f"condor/train/{prefix}")()
    output = gwak_container_output_dir(suffix=f"Outputs/models/{prefix}")()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    job_dir.mkdir(parents=True, exist_ok=True)
    job_dir = Path(tempfile.mkdtemp(dir=job_dir))
    gwak_logger(log_file=job_dir / "train.log")

    bash_file = write_trainer_bash_file(
        job_dir=job_dir,
        ifo_mode=ifo_mode,
        data_tag=data_tag,
        prefix=prefix,
        osdf_data_root=osdf_data_root,
        wandb_mode=wandb_mode,
        num_cores=condor_kwargs.get("request_cpus", 4),
        omicron_osdf_root=omicron_osdf_root,
    )

    condor_subs = write_container_condor_sub(
        job_dir=job_dir,
        image=pelican_read_latest_project_image(project_name="train"),
        condor_kwargs=condor_kwargs,
        initialdir=job_dir,
        executable=bash_file,
    )
    logging.info(f"Submitting Condor job with submit file:")
    logging.info(f"    {condor_subs}")
    job_id = submit_condor_job(condor_subs)
    wait_for_condor_job(job_dir, job_id)
    models = job_dir / "Outputs/models" / prefix
    if not (models / "combination/model_JIT.pt").is_file():
        raise FileNotFoundError(f"Missing combined model from job {job_id}")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(models, output)
    (job_dir.parent / "train.done").touch()


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(condor_train_wrapper, as_positional=False)
