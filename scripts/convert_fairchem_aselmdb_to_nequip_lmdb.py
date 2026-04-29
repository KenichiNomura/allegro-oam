#!/usr/bin/env python3
"""Convert FAIRChem ASE-LMDB datasets to NequIP LMDB.

OMat24 and sAlex are distributed as directories containing ``*.aselmdb`` files.
This script reads those directories with ``fairchem.core.datasets.AseDBDataset``,
converts each ASE ``Atoms`` object to a NequIP ``AtomicDataDict``, and writes a
NequIP LMDB file for each requested split.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import threading
from collections.abc import Iterable, Iterator
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any

from fairchem.core.datasets import AseDBDataset
from nequip.data import AtomicDataDict, from_ase
from nequip.data.dataset import NequIPLMDBDataset


_PROCESS_DATASET: AseDBDataset | None = None
_THREAD_LOCAL = threading.local()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def discover_sources(src_root: Path, split: str) -> list[Path]:
    split_dir = src_root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"split directory does not exist: {split_dir}")

    direct_files = sorted(
        path for path in split_dir.iterdir() if path.is_file() and path.suffix == ".aselmdb"
    )
    nested_dirs = sorted(
        path
        for path in split_dir.iterdir()
        if path.is_dir() and (path / f"{split}.aselmdb").is_file()
    )

    sources = direct_files + nested_dirs
    if not sources:
        raise FileNotFoundError(
            f"no *.aselmdb files or subdataset directories containing "
            f"{split}.aselmdb under {split_dir}"
        )
    return sources


def source_name(path: Path) -> str:
    return path.stem if path.suffix == ".aselmdb" else path.name


def make_dataset(source_paths: Iterable[Path]) -> AseDBDataset:
    sources = [str(path) for path in source_paths]
    return AseDBDataset(config={"src": sources})


def close_dataset(dataset: AseDBDataset) -> None:
    for db in getattr(dataset, "dbs", []):
        close = getattr(db, "close", None)
        if callable(close):
            close()


def dataset_length(source_paths: Iterable[Path]) -> int:
    dataset = make_dataset(source_paths)
    try:
        return len(dataset)
    finally:
        close_dataset(dataset)


def init_process_worker(source_paths: list[str]) -> None:
    global _PROCESS_DATASET
    _PROCESS_DATASET = AseDBDataset(config={"src": source_paths})


def convert_index_process(idx: int) -> AtomicDataDict.Type:
    if _PROCESS_DATASET is None:
        raise RuntimeError("process worker dataset was not initialized")
    return from_ase(_PROCESS_DATASET.get_atoms(idx))


def init_thread_worker(source_paths: list[str]) -> None:
    _THREAD_LOCAL.dataset = AseDBDataset(config={"src": source_paths})


def convert_index_thread(idx: int) -> AtomicDataDict.Type:
    dataset = getattr(_THREAD_LOCAL, "dataset", None)
    if dataset is None:
        raise RuntimeError("thread worker dataset was not initialized")
    return from_ase(dataset.get_atoms(idx))


def iter_serial_nequip_data(
    source_paths: list[Path],
    n_total: int,
    *,
    limit: int | None,
    progress_interval: int,
) -> Iterator[AtomicDataDict.Type]:
    dataset = make_dataset(source_paths)
    n_write = min(n_total, limit) if limit is not None else n_total
    try:
        for idx in range(n_write):
            if idx and idx % progress_interval == 0:
                print(f"  converted {idx:,}/{n_write:,} frames", flush=True)
            yield from_ase(dataset.get_atoms(idx))
        print(f"  converted {n_write:,}/{n_write:,} frames", flush=True)
    finally:
        close_dataset(dataset)


def iter_parallel_nequip_data(
    source_paths: list[Path],
    n_total: int,
    *,
    limit: int | None,
    progress_interval: int,
    workers: int,
    worker_chunksize: int,
    parallel_backend: str,
    mp_context: str,
) -> Iterator[AtomicDataDict.Type]:
    n_write = min(n_total, limit) if limit is not None else n_total
    source_strings = [str(path) for path in source_paths]

    if parallel_backend == "threads":
        pool = ThreadPool(
            processes=workers,
            initializer=init_thread_worker,
            initargs=(source_strings,),
        )
        convert_fn = convert_index_thread
    elif parallel_backend == "processes":
        context = mp.get_context(mp_context)
        pool = context.Pool(
            processes=workers,
            initializer=init_process_worker,
            initargs=(source_strings,),
        )
        convert_fn = convert_index_process
    else:
        raise ValueError(f"unknown parallel backend: {parallel_backend}")

    with pool:
        converted = pool.imap(convert_fn, range(n_write), chunksize=worker_chunksize)
        for count, data in enumerate(converted, start=1):
            if count != n_write and count % progress_interval == 0:
                print(f"  converted {count:,}/{n_write:,} frames", flush=True)
            yield data
    print(f"  converted {n_write:,}/{n_write:,} frames", flush=True)


def iter_nequip_data(
    source_paths: list[Path],
    n_total: int,
    *,
    limit: int | None,
    progress_interval: int,
    workers: int,
    worker_chunksize: int,
    parallel_backend: str,
    mp_context: str,
) -> Iterator[AtomicDataDict.Type]:
    if workers <= 1:
        yield from iter_serial_nequip_data(
            source_paths,
            n_total,
            limit=limit,
            progress_interval=progress_interval,
        )
    else:
        yield from iter_parallel_nequip_data(
            source_paths,
            n_total,
            limit=limit,
            progress_interval=progress_interval,
            workers=workers,
            worker_chunksize=worker_chunksize,
            parallel_backend=parallel_backend,
            mp_context=mp_context,
        )


def remove_existing_lmdb(path: Path) -> None:
    if path.is_dir():
        raise IsADirectoryError(
            f"{path} is a directory, but NequIP LMDB output should be a file"
        )
    lock_path = Path(f"{path}-lock")
    for lmdb_path in (path, lock_path):
        if lmdb_path.exists():
            lmdb_path.unlink()


def describe_frame(data: dict[str, Any]) -> str:
    keys = sorted(data.keys())
    parts = [f"keys={keys}"]
    for key in (
        AtomicDataDict.TOTAL_ENERGY_KEY,
        AtomicDataDict.FORCE_KEY,
        AtomicDataDict.STRESS_KEY,
    ):
        if key in data:
            parts.append(f"{key}.shape={tuple(data[key].shape)}")
    return ", ".join(parts)


def verify_lmdb(path: Path) -> None:
    dataset = NequIPLMDBDataset(str(path))
    first = dataset[0]
    print(f"  verified {path}: {len(dataset):,} frames; {describe_frame(first)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert OMat24/sAlex FAIRChem ASE-LMDB directories to NequIP LMDB."
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        required=True,
        help="Root containing split directories, e.g. data/extracted/omat24_1m.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory for output NequIP LMDB files.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Splits to convert. Default: train val.",
    )
    parser.add_argument(
        "--subdatasets",
        nargs="+",
        default=None,
        help=(
            "Optional subdataset names to include. For OMat24 use directory names "
            "like rattled-relax; for sAlex use file stems like alex_go_aab_000. "
            "Default: all sources in each split."
        ),
    )
    parser.add_argument(
        "--limit",
        type=positive_int,
        default=None,
        help="Convert only the first N frames from each split. Use for smoke tests.",
    )
    parser.add_argument(
        "--map-size-gb",
        type=positive_int,
        default=64,
        help="LMDB map size per output file in GB. Increase for full OMat24.",
    )
    parser.add_argument(
        "--write-frequency",
        type=positive_int,
        default=1000,
        help="LMDB transaction commit frequency.",
    )
    parser.add_argument(
        "--progress-interval",
        type=positive_int,
        default=10000,
        help="Print progress every N converted frames.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of workers for reading and ASE-to-NequIP conversion. "
            "The LMDB writer remains single-process. Default: 1."
        ),
    )
    parser.add_argument(
        "--worker-chunksize",
        type=positive_int,
        default=128,
        help="Number of frame indices assigned to each worker task chunk.",
    )
    parser.add_argument(
        "--parallel-backend",
        choices=("threads", "processes"),
        default="threads",
        help=(
            "Parallel backend for conversion workers. Threads avoid PyTorch tensor "
            "IPC issues on clusters; processes may be faster if your system allows "
            "tensor transfer between processes. Default: threads."
        ),
    )
    parser.add_argument(
        "--mp-context",
        choices=("fork", "spawn", "forkserver"),
        default="fork",
        help="Python multiprocessing start method, used only with --parallel-backend processes.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output LMDB file.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Do not reopen the output LMDB after writing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    src_root = args.src_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    map_size = args.map_size_gb * 1024**3

    for split in args.splits:
        source_paths = discover_sources(src_root, split)
        if args.subdatasets is not None:
            requested = set(args.subdatasets)
            source_paths = [path for path in source_paths if source_name(path) in requested]
            missing = requested - {source_name(path) for path in source_paths}
            if missing:
                raise FileNotFoundError(
                    f"requested subdatasets not found for split {split}: "
                    + ", ".join(sorted(missing))
                )

        output_path = out_dir / f"{split}.nequip.lmdb"
        lock_path = Path(f"{output_path}-lock")
        if output_path.exists() or lock_path.exists():
            if not args.overwrite:
                raise FileExistsError(
                    f"output exists: {output_path}; pass --overwrite to replace it"
                )
            remove_existing_lmdb(output_path)

        print(f"[{split}] reading {len(source_paths)} sources")
        for source_path in source_paths:
            print(f"  {source_path}")

        n_total = dataset_length(source_paths)
        n_write = min(n_total, args.limit) if args.limit is not None else n_total
        print(f"[{split}] writing {n_write:,}/{n_total:,} frames to {output_path}")
        if args.workers > 1:
            print(
                f"[{split}] using {args.workers} conversion workers "
                f"(backend={args.parallel_backend}, "
                f"chunksize={args.worker_chunksize}, mp-context={args.mp_context})"
            )

        NequIPLMDBDataset.save_from_iterator(
            file_path=str(output_path),
            iterator=iter_nequip_data(
                source_paths,
                n_total,
                limit=args.limit,
                progress_interval=args.progress_interval,
                workers=args.workers,
                worker_chunksize=args.worker_chunksize,
                parallel_backend=args.parallel_backend,
                mp_context=args.mp_context,
            ),
            map_size=map_size,
            write_frequency=args.write_frequency,
        )

        if not args.no_verify:
            verify_lmdb(output_path)


if __name__ == "__main__":
    main()
