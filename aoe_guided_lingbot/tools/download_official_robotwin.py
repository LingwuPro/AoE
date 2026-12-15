"""Download selected official LingBot RoboTwin repositories without changing their contents."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

TASK_SUFFIXES = ("-demo_", "-piper_", "-aloha-agilex_")


# Input is an official repository directory; output is its RoboTwin task identifier.
def repository_task_id(directory: str) -> str:
    """Strip every official clean and augmented collection suffix."""
    task_id = directory.rsplit("/", maxsplit=1)[-1]
    for suffix in TASK_SUFFIXES:
        task_id = task_id.split(suffix, maxsplit=1)[0]
    return task_id


# Input is an official repository directory; output is every file path below it.
def repository_files(api: HfApi, dataset_id: str, directory: str) -> list[str]:
    """List one task repository without scanning unrelated task payloads."""
    entries = api.list_repo_tree(dataset_id, repo_type="dataset", path_in_repo=directory, recursive=True)
    return [entry.path for entry in entries if isinstance(entry, RepoFile)]


# Input is a task-list file; output is the exact selected official dataset on local storage.
def main() -> None:
    """Download clean and augmented native LingBot data for selected RoboTwin tasks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-list", type=Path, required=True)
    parser.add_argument("--dataset-id", default="robbyant/robotwin-clean-and-aug-lerobot")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    tasks = {line.strip() for line in args.task_list.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not tasks:
        raise ValueError("RoboTwin task list is empty")
    api = HfApi()
    roots = [entry.path for entry in api.list_repo_tree(args.dataset_id, repo_type="dataset", recursive=False)]
    collection_roots = [root for root in roots if root.startswith("lerobot_robotwin_eef_")]
    selected_directories = []
    for collection in collection_roots:
        entries = api.list_repo_tree(args.dataset_id, repo_type="dataset", path_in_repo=collection, recursive=False)
        selected_collection = [
            entry.path
            for entry in entries
            if repository_task_id(entry.path) in tasks
        ]
        discovered = {repository_task_id(directory) for directory in selected_collection}
        if discovered != tasks:
            raise FileNotFoundError(f"official LingBot {collection} is missing tasks: {sorted(tasks - discovered)}")
        selected_directories.extend(selected_collection)
    files = ["empty_emb.pt"]
    for directory in selected_directories:
        files.extend(repository_files(api, args.dataset_id, directory))
    args.output.mkdir(parents=True, exist_ok=True)

    # Input is a repository-relative path; output is its local downloaded path.
    def download(path: str) -> str:
        return hf_hub_download(
            args.dataset_id,
            path,
            repo_type="dataset",
            local_dir=args.output,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for completed, _ in enumerate(executor.map(download, files), start=1):
            if completed % 100 == 0 or completed == len(files):
                print(f"downloaded={completed}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
