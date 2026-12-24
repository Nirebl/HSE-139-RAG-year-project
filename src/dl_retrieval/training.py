"""Fine-tune BGE on train-only weak positives and evaluate on validation."""

import argparse
import hashlib
import itertools
import json
import platform
import random
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn.functional import cross_entropy
from transformers import AutoModel

from .augmentation import verified_variants
from .baselines import _chunk_scores, _source_hashes
from .bge import frozen_embeddings, load_bge, normalized_cls, tokenize_bge
from .data import CONFIG_PATH, ROOT, Snapshot, load_snapshot
from .evaluation import evaluate
from .metrics import select_metrics
from .splits import MANIFEST_PATH, SPLITS
from .subsets import SUBSETS_PATH, read_subsets


@dataclass(frozen=True)
class PositivePair:
    question_id: str
    page_id: str
    chunk_id: str


def _read_manifest(path: Path, expected_digest: str, snapshot: Snapshot) -> dict:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise ValueError(f"Unexpected frozen split SHA-256: {path}")
    manifest = json.loads(payload)
    if manifest["snapshot"] != {"revision": snapshot.revision, "sha256": snapshot.sha256}:
        raise ValueError("Frozen split belongs to another data snapshot")
    all_ids = [qid for split in SPLITS for qid in manifest["splits"][split]]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != snapshot.questions.keys():
        raise ValueError("Frozen split must partition the snapshot questions")
    return manifest


def select_positive_pairs(
    snapshot: Snapshot, train_ids: Sequence[str], token_pattern: str,
) -> list[PositivePair]:
    """Choose one chunk per train question and labeled page by TF-IDF cosine."""
    pairs = []
    for domain, chunks in snapshot.chunks.items():
        questions = [snapshot.questions[qid] for qid in train_ids if snapshot.questions[qid].domain == domain]
        if not questions:
            continue
        tfidf = TfidfVectorizer(token_pattern=token_pattern)
        document_vectors = tfidf.fit_transform([chunk.text for chunk in chunks])
        query_vectors = tfidf.transform([question.query for question in questions])
        indices = defaultdict(list)
        for index, chunk in enumerate(chunks):
            indices[chunk.page_id].append(index)
        for question, vector in zip(questions, query_vectors, strict=True):
            scores = (vector @ document_vectors.T).toarray()[0]
            for page_id in question.targets:
                if page_id not in indices:
                    raise ValueError(f"Missing positive page {page_id} for {question.id}")
                best = min(indices[page_id], key=lambda index: (-scores[index], chunks[index].id))
                pairs.append(PositivePair(question.id, page_id, chunks[best].id))
    return pairs


def known_positive_pages(
    snapshot: Snapshot, train_ids: Sequence[str], groups: dict[str, list[str]],
) -> dict[str, frozenset[str]]:
    """Union known page labels within each train group without reading held-out labels."""
    known = {qid: frozenset(snapshot.questions[qid].targets) for qid in train_ids}
    for members in groups.values():
        if not known.keys().isdisjoint(members):
            if not all(qid in known for qid in members):
                raise ValueError("A question group crosses the training boundary")
            targets = frozenset().union(*(known[qid] for qid in members))
            for qid in members:
                known[qid] = targets
    return known


def excluded_negatives(
    pairs: Sequence[PositivePair], known: dict[str, frozenset[str]],
) -> torch.Tensor:
    """Mark off-diagonal pages known to be relevant to each query in the batch."""
    return torch.tensor([
        [i != j and candidate.page_id in known[query.question_id]
         for j, candidate in enumerate(pairs)]
        for i, query in enumerate(pairs)
    ], dtype=torch.bool)


def contrastive_loss(
    query_vectors: torch.Tensor, passage_vectors: torch.Tensor, mask: torch.Tensor, temperature: float,
) -> torch.Tensor:
    """Use assigned positives on the diagonal and mask false negatives in both directions."""
    scores = (query_vectors @ passage_vectors.T) / temperature
    scores = scores.masked_fill(mask, -torch.inf)
    labels = torch.arange(len(query_vectors), device=query_vectors.device)
    return (cross_entropy(scores, labels) + cross_entropy(scores.T, labels)) / 2


def epoch_batches(
    pairs: Sequence[PositivePair], snapshot: Snapshot, batch_size: int, rng: random.Random,
) -> Iterator[list[PositivePair]]:
    """Shuffle within domains and rebalance a singleton final batch."""
    if batch_size < 3:
        raise ValueError("Batch size must allow rebalancing a singleton tail")
    by_domain = defaultdict(list)
    for pair in pairs:
        by_domain[snapshot.questions[pair.question_id].domain].append(pair)
    batches = []
    for domain in sorted(by_domain):
        domain_pairs = by_domain[domain]
        if len(domain_pairs) < 2:
            raise ValueError(f"At least two positive pairs required in {domain}")
        rng.shuffle(domain_pairs)
        domain_batches = [domain_pairs[i:i + batch_size] for i in range(0, len(domain_pairs), batch_size)]
        if len(domain_batches[-1]) == 1:
            domain_batches[-1].insert(0, domain_batches[-2].pop())
        batches.extend(domain_batches)
    rng.shuffle(batches)
    yield from batches


def _training_steps(
    model, tokenizer, snapshot: Snapshot, pairs: list[PositivePair], known: dict,
    settings: dict, bge: dict, device: torch.device, seed: int, smoke: bool,
) -> tuple[list[dict], list[PositivePair]]:
    training = settings["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"],
    )
    rng = random.Random(seed)
    chunks = {chunk.id: chunk.text for domain in snapshot.chunks.values() for chunk in domain}
    batches = (
        (epoch, batch) for epoch in range(1, settings["epochs"] + 1)
        for batch in epoch_batches(pairs, snapshot, settings["batch_size"], rng)
    )
    if smoke:
        batches = itertools.islice(batches, settings["smoke_steps"])
    model.train()
    logs = []
    used_pairs = {}
    for step, (epoch, batch) in enumerate(batches, 1):
        queries = [snapshot.questions[pair.question_id].query for pair in batch]
        documents = [chunks[pair.chunk_id] for pair in batch]
        query_tokens = tokenize_bge(tokenizer, queries, bge, queries=True).to(device)
        passage_tokens = tokenize_bge(tokenizer, documents, bge, queries=False).to(device)
        mask = excluded_negatives(batch, known).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            query_vectors = normalized_cls(model(**query_tokens).last_hidden_state)
            passage_vectors = normalized_cls(model(**passage_tokens).last_hidden_state)
        loss = contrastive_loss(query_vectors, passage_vectors, mask, settings["temperature"])
        if not loss.isfinite().item():
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), training["max_grad_norm"], error_if_nonfinite=True,
        )
        optimizer.step()
        logs.append({
            "step": step, "epoch": epoch, "domain": snapshot.questions[batch[0].question_id].domain,
            "pairs": len(batch), "masked_off_diagonal": int(mask.sum().item()),
            "loss": loss.item(), "grad_norm_before_clipping": grad_norm.item(),
        })
        used_pairs.update((pair, None) for pair in batch)
    return logs, list(used_pairs)


def evaluate_bge(model, tokenizer, snapshot: Snapshot, ids: list[str], settings: dict,
                 device: torch.device, selection: dict) -> dict:
    """Evaluate an encoder on explicit query IDs and their complete domain corpora."""
    scores = {}
    for domain, chunks in snapshot.chunks.items():
        domain_ids = [qid for qid in ids if snapshot.questions[qid].domain == domain]
        if not domain_ids:
            continue
        query_vectors = frozen_embeddings(
            model, tokenizer, [snapshot.questions[qid].query for qid in domain_ids],
            settings, device, queries=True,
        )
        passage_vectors = frozen_embeddings(
            model, tokenizer, [chunk.text for chunk in chunks], settings, device, queries=False,
        )
        scores.update(_chunk_scores(domain_ids, [chunk.id for chunk in chunks], query_vectors @ passage_vectors.T))
    metrics = select_metrics(selection["primary"], selection["secondary"])
    return asdict(evaluate(snapshot, ids, scores, metrics=metrics))


def _save_checkpoint(model, checkpoint: Path, sample_name: str, sample: torch.Tensor) -> str:
    checkpoint.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(checkpoint)
    loaded = AutoModel.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, add_pooling_layer=False,
    )
    if not torch.equal(sample, loaded.get_parameter(sample_name).detach()):
        raise ValueError("Reloaded checkpoint does not match the trained parameters")
    with (checkpoint / "model.safetensors").open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--run-id", help="Unique ID for a separately recorded run")
    series = parser.add_mutually_exclusive_group()
    series.add_argument("--train-percent", type=int, help="Train on a frozen learning-curve subset")
    series.add_argument("--augmentation", help="Train with one reviewed prose-augmentation variant")
    parser.add_argument(
        "--allow-provisional-metric", action="store_true",
        help="Record an explicitly authorized main run before metric confirmation",
    )
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    settings = config["training"]
    selection = config["metric_selection"]
    select_metrics(selection["primary"], selection["secondary"])
    if args.seed not in settings["seeds"]:
        parser.error("Seed is outside the configured series")
    status = selection["status"]
    if not args.smoke and status != "confirmed" and not (
        status == "provisional" and args.allow_provisional_metric
    ):
        parser.error("Main runs require a confirmed metric or explicit provisional authorization")
    device = torch.device(args.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
        or settings["cuda_precision"] != "bfloat16"
    ):
        parser.error("This CUDA training configuration requires BF16 support")
    condition = "smoke" if args.smoke else "full"
    run_label = condition
    if args.train_percent is not None:
        curve = config["learning_curve"]
        if args.smoke or args.seed != curve["seed"] or args.train_percent not in curve["percentages"][:-1]:
            parser.error("Use a configured reduced percentage and the learning-curve seed")
        condition = "learning_curve"
        run_label = f"curve-{args.train_percent}pct"
    if args.augmentation is not None:
        augmentation = config["augmentation"]
        if args.smoke or args.seed != augmentation["seed"] or args.augmentation not in augmentation["variants"]:
            parser.error("Use a configured augmentation variant and its study seed")
        condition = "augmentation"
        run_label = f"aug-{args.augmentation}"
    run_id = args.run_id or f"bge-{run_label}-seed{args.seed}-v1"
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", run_id):
        parser.error("Invalid run ID")
    checkpoint = ROOT / "models" / "checkpoint-3-dl-retrieval" / run_id
    output = MANIFEST_PATH.with_name(f"{run_id}.json")
    if checkpoint.exists() or output.exists():
        parser.error(f"Artifacts already exist for {run_id}")

    start_utc = datetime.now(timezone.utc).isoformat()
    snapshot = load_snapshot(config)
    baseline = config["baselines"]
    manifest = _read_manifest(MANIFEST_PATH, baseline["manifest_sha256"], snapshot)
    train_ids = manifest["splits"]["train"]
    subset = None
    curve_details = {}
    if args.train_percent is not None:
        subsets, digest = read_subsets(SUBSETS_PATH, snapshot, manifest, config)
        subset = subsets[str(args.train_percent)]
        train_ids = subset["question_ids"]
        curve_details = {
            "train_percent": args.train_percent, "train_question_ids": train_ids,
            "subset_manifest_sha256_lf": digest,
        }
    pairs = select_positive_pairs(snapshot, train_ids, baseline["token_pattern"])
    if subset is not None and len(pairs) != subset["positive_pairs"]:
        raise ValueError("Selected pairs differ from the frozen learning-curve budget")
    known = known_positive_pages(snapshot, train_ids, manifest["groups"])
    training_snapshot = snapshot
    augmentation_details = {}
    if args.augmentation is not None:
        replacements, audit_digest = verified_variants(snapshot, manifest, config, args.augmentation)
        training_snapshot = replace(snapshot, questions={**snapshot.questions, **replacements})
        augmentation_details = {
            "augmentation": args.augmentation, "augmentation_audit_sha256_lf": audit_digest,
        }
    torch.manual_seed(args.seed)
    tokenizer, model = load_bge(baseline["bge"], device)
    if any(not parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("BGE parameters must all be trainable")
    sample_name, parameter = next(iter(model.named_parameters()))
    before = parameter.detach().cpu().clone()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start_train = time.perf_counter()
    logs, used_pairs = _training_steps(
        model, tokenizer, training_snapshot, pairs, known, settings, baseline["bge"], device, args.seed, args.smoke,
    )
    duration = time.perf_counter() - start_train
    if subset is not None and len(logs) != subset["steps"]:
        raise ValueError("Actual steps differ from the frozen learning-curve budget")
    after = parameter.detach().cpu()
    if not logs or torch.equal(before, after):
        raise ValueError("Training did not update the checked parameter")
    peak_memory = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    digest = _save_checkpoint(model, checkpoint, sample_name, after)
    source_hashes = _source_hashes()
    directory = Path(__file__).resolve().parent
    names = ["training.py"]
    if curve_details:
        names.append("subsets.py")
    if augmentation_details:
        names.append("augmentation.py")
    for name in names:
        source = directory / name
        source_hashes[source.relative_to(ROOT).as_posix()] = hashlib.sha256(
            source.read_text(encoding="utf-8").encode()
        ).hexdigest()
    report = {
        "run_id": run_id, "condition": condition, "seed": args.seed, "started_utc": start_utc,
        "command": ["python", "-B", "-m", "src.dl_retrieval.training", *sys.argv[1:]],
        "data": manifest["snapshot"], "split_sha256": baseline["manifest_sha256"],
        "source_sha256_lf": source_hashes, "metric_selection": selection,
        "allow_provisional_metric": args.allow_provisional_metric,
        **curve_details,
        **augmentation_details,
        "training": {**settings, "actual_steps": len(logs), "log": logs},
        "bge": baseline["bge"], "positive_token_pattern": baseline["token_pattern"],
        "positive_algorithm": "max_tfidf_cosine_per_labeled_page_then_chunk_id",
        "available_train_pairs": len(pairs), "used_positive_pairs": [asdict(pair) for pair in used_pairs],
        "train_seconds": round(duration, 3), "peak_vram_bytes_reserved": peak_memory,
        "checkpoint": {"directory": checkpoint.relative_to(ROOT).as_posix(),
                       "weights_sha256": digest, "verified_parameter": sample_name},
        "environment": {
            "python": platform.python_version(), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "packages": {name: version(name) for name in (
                "torch", "transformers", "tokenizers", "safetensors", "scikit-learn", "numpy",
            )},
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "validation": None if args.smoke else evaluate_bge(
            model, tokenizer, snapshot, manifest["splits"]["validation"], baseline["bge"], device, selection,
        ),
    }
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(f"{run_id}: {len(logs)} optimizer steps, {len(used_pairs)} unique pairs, {duration:.3f}s")
    if report["validation"] is not None:
        print(json.dumps(report["validation"]["metrics"]))


if __name__ == "__main__":
    main()
