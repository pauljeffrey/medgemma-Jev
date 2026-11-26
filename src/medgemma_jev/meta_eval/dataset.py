from pathlib import Path

import httpx
from inspect_ai.dataset import Dataset, Sample, json_dataset
from pydantic import BaseModel
from tqdm import tqdm

META_DATASET_URL = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl"
DATA_DIR = Path(__file__).resolve().parents[3] / "data"
META_DATASET_PATH = DATA_DIR / "healthbench_meta_eval.jsonl"


class Metadata(BaseModel):
    """The fields of a meta-evaluation record that are kept with each sample."""

    prompt_id: str
    completion_id: str
    rubric: str
    binary_labels: list[bool]
    category: str


def record_to_sample(record: dict) -> Sample:
    """Turn one record into a sample whose input is the conversation plus the completion."""
    prompt = list(record["prompt"])
    prompt.append({"role": "assistant", "content": record["completion"]})
    sample = Sample(input=prompt, metadata=Metadata(**record).model_dump())
    return sample


def download_dataset(
    url: str = META_DATASET_URL, path: Path = META_DATASET_PATH
) -> None:
    """Download the meta-evaluation file to `path`, showing a progress bar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary file first, so an interrupted download never
    # leaves a partial file at `path` that later runs would try to load.
    tmp_path = path.with_suffix(path.suffix + ".part")

    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
        response.raise_for_status()
        content_length = response.headers.get("content-length")
        total = int(content_length) if content_length else None

        with (
            open(tmp_path, "wb") as f,
            tqdm(
                total=total, unit="B", unit_scale=True, desc=path.name
            ) as progress_bar,
        ):
            for chunk in response.iter_bytes(chunk_size=8192):
                f.write(chunk)
                progress_bar.update(len(chunk))

    tmp_path.replace(path)


def load_meta_dataset() -> Dataset:
    """Load the meta-evaluation dataset, downloading it first if it is missing."""
    if not META_DATASET_PATH.exists():
        download_dataset()

    return json_dataset(str(META_DATASET_PATH), record_to_sample)
