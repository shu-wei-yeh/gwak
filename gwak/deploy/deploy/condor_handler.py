from machinery.find_gpus import gpu_selector
import os 

import tempfile
import yaml
import shutil
import logging

from access.osdf_io import pelican_read_latest_project_image

from pathlib import Path
from typing import Optional
from contextlib import nullcontext
from hermes.aeriel.serve import serve
from hermes.aeriel.monitor import ServerMonitor

from infer_modules import get_ip_address 
from machinery import gwak_logger, Pathfinder
from machinery import (
    gwak_dir,
    gwak_container_output_dir,
    gwak_output_dir,
    O4_bbc_short_0_data_dir,
    O4_bbc_short_1_data_dir
)
from machinery.condor_tools import (
    submit_condor_job,
    wait_for_condor_job,
    write_deploy_bash_file,
    write_export_config,
    write_infer_core_config,
    write_container_condor_sub
)
from deploy.infer_data import get_shifts_meta_data
from transforms import cohmode_to_dim

def condor_infer_wrapper(
    condor_nodes: int,
    condor_kwargs: dict,
    run_name: str,
    ifos: list[str],
    psd_length: float,
    Tb: int,
    stride_batch_size: int,
    sample_rate: int,
    data_format: str,
    shifts: list[float], 
    project: str,
    grpc_port: int = 8001,
    image: str = None,
    fname: Optional[Pathfinder] = None, 
    ana_data: Optional[str] = None,
    model_repo_dir: Optional[Pathfinder] = None,
    result_dir: Optional[Pathfinder] = None,
    server_patients: int=3, 
    monitor_patients: Optional[int]=3,
    max_concurrent_node: int = 8,
    job_rate_limit: int = 1,
    inference_rate: float = 2,
    inj_type: Optional[str]=None,
    singularity_path: Optional[str]=None,
    ana_ver: str="O4b_cat1",
    data_ver: str="O4b_cat12",
    cl_config: str='S4_SimCLR_multiSignalAndBkg',
    coh_mode: str="real",
    fm_config: str='NF_onlyBkg',

    **kwargs,
):
    """ Timeslide and Hermes(Triton) handeler to generate test result for GWAK model. 

    Arguments:
        ifos -- The detectors strain to read in. 
        psd_length -- Seconds of data required to estimate the PSD. 
        Tb -- The amount of time slide duration to run on. Unit (Second). 
        stride_batch_size -- Number of kernels analysised by one PSD.
        sample_rate -- Amount of strain data in second frame of a single detector. 
        fname -- Directory that stores the strain data to produce time slides. 
        data_format -- The file format to look up for in the fname. 
        ccsn_repo -- The path to look up simulated CCSN.
        shifts -- The unit shift per timeslide apply to each detector. 
        project -- The GWAK to look up to.
        image -- Triton image to look up to.

    Keyword Arguments:
        model_repo_dir -- Automatic resolve to gwak/gwak/output/export if equals to None. (default: {None})
        result_dir -- Automatic resolve to gwak/gwak/output/infer if equals to None (default: {None})
        condor_nodes -- Number of Condor jobs used to split the input files.
        max_concurrent_node -- Maximum number of Condor jobs running at the same time.
        job_rate_limit -- Maximum number of inference workers inside each Condor job.
        monitor_patients -- The addtional waiting time wating for monitor to return messages. (default: {3})
        inference_sampling_rate -- Numbers of kernel to run in one second. (default: {2})
        inj_type -- Class of wavform to inject on timeslide. (default: {None})
    """
    patients = 5
    Tb = int(Tb)
    output_dir = gwak_container_output_dir(suffix=f"condor")
    deploy_dir = gwak_dir(suffix="gwak/deploy")()
    export_config_file = deploy_dir / "configs/export.yaml"

    # Shell commnands
    cli = "$GWAK_ROOT/gwak/deploy/deploy/cli.py"
    cmds = [
        f"python {cli} export --config $SCRATCH/export.yaml",
        # Hermes bind-mounts the Triton log directory. Resolve it on the worker.
        'mkdir -p "$GWAK_LOG_DIR"',
        f'python {cli} infer --config "$SCRATCH/infer.yaml" --config "job_dir: $GWAK_LOG_DIR"',
    ]
    ifo_mode = ''.join(ifo[0] for ifo in ifos)
    prefix = f"{data_ver}/{cl_config}_{coh_mode}_{fm_config}"
    username = os.environ.get("USER")
    osdf_image_root = f"osdf:///igwn/cit/staging/{username}/Container/GWAK"
    osdf_triton_image = f"{osdf_image_root}/triton_image/{image}"
    job_dir = gwak_container_output_dir(
        suffix=f"condor/deploy/{ifo_mode}/{ana_ver}/{prefix}/{run_name}"
    )()
    job_dir.mkdir(parents=True, exist_ok=True)
    model_to_transfer = gwak_container_output_dir(
        suffix=f"Outputs/models/{ifo_mode}/{prefix}/{project}"
    )(append_path="model_JIT.pt")

    dim_split = [6, cohmode_to_dim(coh_mode), 1]
    fm_path = gwak_dir(suffix=f"gwak/train/configs/{fm_config}.yaml")()
    if fm_path.is_file():
        args = yaml.safe_load(fm_path.read_text())["model"]["init_args"]
        if "feats_mode" in args:
            dim_split[0] = args["embedding_dim"]
            if not args["apply_context"]:
                # CombinedModel returns only its input and the NF score.
                dim_split[1 if args["feats_mode"] == "embedding" else 0] = 0

    if result_dir is None:
        result_dir = gwak_output_dir(suffix=f"infer/{ifo_mode}/{ana_ver}/{prefix}/{run_name}")
    infer_result_dir = result_dir()
    for name in ("inference_result", "cluster_result"):
        if (infer_result_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite {infer_result_dir / name}")

    # Define fname
    fname = fname(append_path=f"{ifo_mode}/{ana_data}")
    if run_name == "bbc-short-0":
        fname = O4_bbc_short_0_data_dir(suffix=ifo_mode)()
    if run_name == "bbc-short-1":
        fname = O4_bbc_short_1_data_dir(suffix=ifo_mode)()
    # The OSDF mirror must be the same folder the file list is built from,
    # bbc-short dirs are laid out as {data_tag}/{ifo_mode} instead
    # ToDo: The data_tag should be resolve upfront not in here.
    # Better to resolve at snakemake level.
    data_tag = fname.parent.name if fname.name == ifo_mode else fname.name
    osdf_data_root = f"osdf:///igwn/cit/staging/{username}/Data/GWAK/{ifo_mode}/{data_tag}"

    log_file = job_dir / "log.log"
    gwak_logger(log_file)

    logging.info(f"")
    logging.info(f"Generating timeslide data from:")
    logging.info(f"    {fname}")
    logging.info(f"")

    # Sequence preperation
    logging.info(f"Estimating required time slide to apply.")
    num_shifts, fnames, segments = get_shifts_meta_data(
        fname, Tb, shifts, data_format
    )
    fnames = [f"{osdf_data_root}/{p.name}" for p in fnames]

    if not fnames or condor_nodes < 1:
        raise ValueError("Inference requires files and at least one Condor node")
    if condor_nodes > len(fnames):
        condor_nodes = len(fnames)
    files_per_node = int(len(fnames)/condor_nodes)
    extra = len(fnames)%condor_nodes
    kernel_size = int(sample_rate * stride_batch_size / inference_rate)

    idx = 0
    width = len(str(condor_nodes))
    node_job_dir, node_fnames, node_segments = [], [], []
    for i in range(condor_nodes):
        _job_dir = Path(tempfile.mkdtemp(prefix=f"Node_{i:0{width}d}_", dir=job_dir))
        node_job_dir.append(_job_dir)
        size = files_per_node + (1 if i < extra else 0)
        node_fnames.append(fnames[idx:idx+size])
        node_segments.append(segments[idx:idx+size])
        idx += size

    jobs = []
    deploy_image = pelican_read_latest_project_image(project_name="deploy")
    for node in range(condor_nodes):

        _job_dir = node_job_dir[node]
        export_job_dir = _job_dir / "export"
        infer_job_dir = _job_dir / "infer"
        export_job_dir.mkdir(parents=True, exist_ok=True)
        infer_job_dir.mkdir(parents=True, exist_ok=True)

        # Each node exports to its own repo to avoid racing on a shared one
        export_dir = {
            "class_path": "gwak_condor_stratch_dir",
            "init_args": {"suffix": "export"},
        }
        triton_image_condor_loc = {
            "class_path": "gwak_condor_stratch_dir",
            "init_args": {"suffix": f'{image}'},
        }
        # Resolve on the condor node to where export_dir writes the model,
        # a submit host path doesn't exist there and can't be bind mounted
        node_model_repo_dir = model_repo_dir or {
            "class_path": "gwak_condor_stratch_dir",
            "init_args": {"suffix": f"export/{ifo_mode}/{prefix}/{project}"},
        }

        export_config = write_export_config(
            export_config_file=export_config_file,
            model_dir="model_JIT.pt", # This design lacks of arg passing verification 
            # The condor node will transfer the model named with the name "model_JIT.pt",
            # and the funtion it will accept whatever model that condor transferd. 
            export_job_dir=export_job_dir,
            project=project,
            export_dir=export_dir,
            stride_batch_size=stride_batch_size,
            ifos=ifos,
            psd_length=psd_length,
            sample_rate=sample_rate,
            inference_rate=inference_rate,
            data_ver=data_ver,
            cl_config=cl_config,
            coh_mode=coh_mode,
            fm_config=fm_config,
        )

        # Keys must match deploy.infer_module.infer()
        infer_config = write_infer_core_config(
            run_name=run_name,
            config_dir=infer_job_dir,
            job_dir='.',
            result_dir='Outputs',
            project=project,
            model_repo_dir=node_model_repo_dir,
            image=triton_image_condor_loc, # Watch out this.
            grpc_port=grpc_port,
            patients=server_patients,
            ifos=ifos,
            fnames=node_fnames[node],
            num_shifts=num_shifts,
            data_format=data_format,
            segments=node_segments[node],
            shifts=shifts,
            Tb=Tb,
            psd_length=psd_length,
            stride_batch_size=stride_batch_size,
            kernel_size=kernel_size,
            sample_rate=sample_rate,
            inference_sampling_rate=int(inference_rate),
            dim_split=dim_split,
            job_rate_limit=job_rate_limit,
            singularity_path=singularity_path,
            keep_fname_dir=True, # Slurm reads strain in place, no scratch copy
        )


        bash_file = write_deploy_bash_file(
            bash_root=node_job_dir[node],
            ifo_mode=ifo_mode,
            data_tag=data_tag,
            image=image,
            osdf_triton_image=osdf_triton_image,
            files=node_fnames[node],
            commands=cmds
        )

        condor_subs = write_container_condor_sub(
            job_dir=node_job_dir[node],
            image=deploy_image,
            transfer_model=model_to_transfer,
            export_config=export_config,
            infer_config=infer_config,
            condor_kwargs=condor_kwargs,
            initialdir=_job_dir,
            executable=bash_file,
        )

        logging.info(f"Submitting Condor job with submit file:")
        logging.info(f"    {condor_subs}")
        jobs.append(submit_condor_job(condor_subs))
        grpc_port += 3

    for node_dir, job_id, intervals in zip(node_job_dir, jobs, node_segments):
        wait_for_condor_job(node_dir, job_id)
        # run_infer skips shifts at least as long as the segment.
        expected = sum(
            1 for start, stop in intervals for i in range(1, num_shifts + 1)
            if Tb == 0 or i * shifts[1] < stop - start
        )
        outputs = node_dir / "Outputs"
        results = {p.name for p in (outputs / "inference_result").glob("*.h5") if p.is_file()}
        clusters = {p.name for p in (outputs / "cluster_result").glob("*.h5") if p.is_file()}
        if len(results) != expected:
            raise RuntimeError(f"Incomplete inference_result from job {job_id}")
        if results != clusters:
            raise RuntimeError(f"Unpaired inference and cluster files from job {job_id}")

    for name in ("inference_result", "cluster_result"):
        dest = infer_result_dir / name
        dest.mkdir(parents=True)
        for node_dir in node_job_dir:
            for path in (node_dir / "Outputs" / name).glob("*.h5"):
                shutil.move(path, dest)
    (job_dir / "infer.done").touch()
