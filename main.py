import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

NUM_POS_CLASSES = 17  # UPOS tags 0..16, see util/prepare_babylm_pos.py
PAD_POS_ID = 16  # UPOS_MAP["X"]

# Loss modes:
#   standard      plain cross-entropy (epsilon = 0)
#   partial       (1-eps) * CE(gold) + eps * CE(uniform over tokens sharing the gold token's *contextual* POS)
#   class_only    CE(uniform over the contextual POS class) only (epsilon = 1)
#   static_pos    like partial, but the class is the gold token's *static* (out-of-context) POS from vocab_pos_map
#   random_class  like static_pos, but over a random partition of the vocab with the same class sizes
#   label_smooth  standard label smoothing with weight eps (uniform over the whole vocab)
# --credit_positions word_initial (partial / static_pos / random_class): credit only at word starts;
#   continuation subwords ("iev", "able" in "Ġunbel|iev|able") get plain CE, and pools hold only word-start tokens.
MODES = ["standard", "partial", "class_only", "static_pos", "random_class", "label_smooth"]

# Defaults of the original runs; a run that changes one of them gets a suffix in its name
DEFAULT_EPOCHS = 10
DEFAULT_WARMUP_STEPS = 500
DEFAULT_VOCAB_MAP = "vocab_pos_map.pt"
DEFAULT_MODEL_CONFIG = "gpt2"
DEFAULT_LR = 5e-4
GPT2_CONFIGS = ["gpt2", "gpt2-medium", "gpt2-large"]


@dataclass
class POSDataCollator:
    pad_token_id: int
    pad_pos_id: int = PAD_POS_ID

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Find the max length in this specific batch
        max_length = max(len(feature["input_ids"]) for feature in features)

        batch = {"input_ids": [], "pos_tags": []}
        if "attention_mask" in features[0]:
            batch["attention_mask"] = []

        for feature in features:
            pad_len = max_length - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + [self.pad_token_id] * pad_len)
            batch["pos_tags"].append(feature["pos_tags"] + [self.pad_pos_id] * pad_len)
            if "attention_mask" in feature:
                batch["attention_mask"].append(feature["attention_mask"] + [0] * pad_len)

        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


def alnum_edges(tokenizer, vocab_size):
    """Per token id: does its text start / end with a letter or digit?

    A target is a word *continuation* when it starts alphanumeric (no leading space or
    punctuation) and the previous token ends alphanumeric: "Ġunbel" + "iev" + "able".
    Every other position starts a word, including a word after a newline or a quote.
    """
    starts = torch.zeros(vocab_size, dtype=torch.bool)
    ends = torch.zeros(vocab_size, dtype=torch.bool)
    for token_id in range(vocab_size):
        text = tokenizer.decode([token_id])
        if text:
            starts[token_id] = text[0].isalnum()
            ends[token_id] = text[-1].isalnum()
    return starts, ends


class ContextualPOSAwareLoss(nn.Module):
    def __init__(self, vocab_class_map, epsilon=0.1, word_initial_only=False, starts_alnum=None, ends_alnum=None):
        super().__init__()
        self.epsilon = epsilon
        self.word_initial_only = word_initial_only
        vocab_class_map = vocab_class_map.long()
        vocab_size = vocab_class_map.numel()
        # UPOS maps have 17 classes; POS x feature maps (static modes only) have more
        num_classes = max(NUM_POS_CLASSES, int(vocab_class_map.max()) + 1)

        # With word-initial credit, pools hold only tokens that can start a word (leading space or
        # punctuation): at a word start, a continuation piece like "able" is never a valid alternative.
        pool_ok = torch.ones(vocab_size, dtype=torch.bool)
        if word_initial_only:
            if starts_alnum is None or ends_alnum is None:
                raise ValueError("word_initial_only needs starts_alnum and ends_alnum")
            pool_ok = ~starts_alnum
            self.register_buffer("starts_alnum", starts_alnum)
            self.register_buffer("ends_alnum", ends_alnum)

        # Normalized "class-only" target distribution for each class, computed once.
        precomputed = torch.zeros((num_classes, vocab_size), dtype=torch.float32)
        for class_id in range(num_classes):
            mask = ((vocab_class_map == class_id) & pool_ok).float()
            precomputed[class_id] = mask / mask.sum().clamp(min=1.0)

        # Buffers move to the GPU with the module.
        self.register_buffer("precomputed_class_dists", precomputed)
        self.register_buffer("vocab_class_map", vocab_class_map)
        # A class with no vocab members has an all-zero target, i.e. zero soft loss (as F.cross_entropy gives)
        self.register_buffer("class_nonempty", (precomputed.sum(dim=1) > 0).float())
        # Fraction of target positions that got partial credit in the last training call (for logging)
        self.last_credit_rate = None

    def forward(self, logits, targets, context_tags, mode="partial", prev_tokens=None):
        vocab_size = logits.size(-1)
        targets = targets.reshape(-1)

        if mode == "standard":
            return F.cross_entropy(logits.reshape(-1, vocab_size), targets)

        if mode == "label_smooth":
            # Equivalent to (1-eps) * CE(gold) + eps * CE(uniform over vocab)
            return F.cross_entropy(logits.reshape(-1, vocab_size), targets, label_smoothing=self.epsilon)

        if mode in ("static_pos", "random_class"):
            # Class comes from the token identity, not from context
            class_ids = self.vocab_class_map[targets]
        else:
            class_ids = torch.clamp(context_tags.reshape(-1), min=0, max=NUM_POS_CLASSES - 1)

        # Memory-light form of the same loss. With z = logits and lse = logsumexp(z):
        #   CE(gold)                      = lse - z[gold]
        #   CE(uniform over class c)      = lse - mean_{j in c} z[j] = lse - (z @ class_dists.T)[c]
        # This avoids materializing a [tokens, vocab] target tensor and a second log-softmax.
        # Computed in fp32 with autocast off: one fp32 copy of the logits, shared by every term.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            z = logits.float().reshape(-1, vocab_size)
            lse = torch.logsumexp(z, dim=-1)
            class_mean = (z @ self.precomputed_class_dists.T).gather(1, class_ids.unsqueeze(1)).squeeze(1)
            loss_soft = (lse - class_mean) * self.class_nonempty[class_ids]

            if not self.word_initial_only:
                self.last_credit_rate = self.class_nonempty[class_ids].mean().detach()
                if mode == "class_only":
                    return loss_soft.mean()
                # partial / static_pos / random_class
                loss_hard = lse - z.gather(1, targets.unsqueeze(1)).squeeze(1)
                return ((1.0 - self.epsilon) * loss_hard + self.epsilon * loss_soft).mean()

            # Word-initial credit: word starts get (1-eps) * CE(gold) + eps * CE(class),
            # continuation pieces get plain CE(gold)
            continuation = self.starts_alnum[targets] & self.ends_alnum[prev_tokens.reshape(-1)]
            initial = (~continuation).float()
            self.last_credit_rate = (initial * self.class_nonempty[class_ids]).mean().detach()
            loss_hard = lse - z.gather(1, targets.unsqueeze(1)).squeeze(1)
            return (loss_hard + initial * self.epsilon * (loss_soft - loss_hard)).mean()


class POSAwareTrainer(Trainer):
    def __init__(self, *args, vocab_class_map=None, mode="partial", epsilon=0.1,
                 eps_window=(0.0, 1.0), word_initial_only=False, starts_alnum=None, ends_alnum=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_loss = ContextualPOSAwareLoss(
            vocab_class_map, epsilon, word_initial_only=word_initial_only,
            starts_alnum=starts_alnum, ends_alnum=ends_alnum).to(self.args.device)
        self._credit_sum, self._credit_n = 0.0, 0
        self.mode = mode
        self.epsilon = epsilon
        # epsilon applies only while start <= (fraction of training done) < end; 0 (plain CE) otherwise
        self.eps_window = eps_window

    def current_epsilon(self):
        start, end = self.eps_window
        if (start, end) == (0.0, 1.0) or not self.state.max_steps:
            return self.epsilon
        progress = self.state.global_step / self.state.max_steps
        return self.epsilon if start <= progress < end else 0.0

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels", inputs["input_ids"].clone())
        pos_tags = inputs.pop("pos_tags")

        outputs = model(**inputs)
        logits = outputs.logits

        # Shift for next-token prediction. No .contiguous() on the logits: the loss copies them
        # once (to fp32) anyway, so an extra bf16 copy would only cost memory.
        shift_logits = logits[..., :-1, :]
        shift_labels = labels[..., 1:].contiguous()
        shift_pos_tags = pos_tags[..., 1:].contiguous()
        prev_tokens = labels[..., :-1]  # the token before each target, for word-initial credit

        # Train with the chosen objective, but always *evaluate* with plain gold-token CE,
        # so eval_loss (and exp(eval_loss) = perplexity) is comparable across modes and epsilons.
        mode = self.mode if model.training else "standard"
        if model.training:
            self.custom_loss.epsilon = self.current_epsilon()
            if self.custom_loss.epsilon == 0.0:
                mode = "standard"  # identical to (1-0)*CE + 0*soft, and cheaper
        self.custom_loss.last_credit_rate = None
        loss = self.custom_loss(shift_logits, shift_labels, shift_pos_tags, mode=mode, prev_tokens=prev_tokens)
        if model.training and self.custom_loss.last_credit_rate is not None:
            self._credit_sum = self._credit_sum + self.custom_loss.last_credit_rate
            self._credit_n += 1

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        # credit_rate: fraction of target positions that got partial credit since the last log
        if self._credit_n and "loss" in logs:
            logs["credit_rate"] = float(self._credit_sum / self._credit_n)
            self._credit_sum, self._credit_n = 0.0, 0
        super().log(logs, *args, **kwargs)


class LogSpacedCheckpointCallback(TrainerCallback):
    """Save (and evaluate) at log-spaced steps plus every epoch boundary, for learning curves.

    Trainer saves at a step whenever control.should_save is set, regardless of save_strategy.
    """

    def __init__(self, num_log_points=20, first_step=10, every_n_epochs=1):
        self.num_log_points = num_log_points
        self.first_step = first_step
        self.every_n_epochs = every_n_epochs  # 0 = no epoch-boundary checkpoints
        self.save_steps = set()

    def on_train_begin(self, args, state, control, **kwargs):
        max_steps = state.max_steps
        steps = set()
        if self.num_log_points > 0 and max_steps >= self.first_step:
            pts = np.geomspace(self.first_step, max_steps, self.num_log_points)
            steps.update(int(round(p)) for p in pts)
        if self.every_n_epochs and state.num_train_epochs:
            per_epoch = max_steps / state.num_train_epochs
            n_epochs = int(math.ceil(state.num_train_epochs))
            steps.update(int(round(per_epoch * e)) for e in range(self.every_n_epochs, n_epochs + 1, self.every_n_epochs))
        steps.add(max_steps)
        self.save_steps = {s for s in steps if 0 < s <= max_steps}
        print(f"Checkpoint steps ({len(self.save_steps)}): {sorted(self.save_steps)}")
        with open(os.path.join(args.output_dir, "checkpoint_steps.json"), "w") as f:
            json.dump(sorted(self.save_steps), f)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.save_steps:
            control.should_save = True
            control.should_evaluate = True
        return control


class PeakMemoryCallback(TrainerCallback):
    """Print peak GPU memory early in training and write it to peak_memory.json at the end,
    to choose the largest micro-batch that fits."""

    def __init__(self, report_steps=(1, 10, 50)):
        self.report_steps = set(report_steps)

    def _peak_gb(self):
        return torch.cuda.max_memory_allocated() / 1024 ** 3

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available() and state.global_step in self.report_steps:
            total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            print(f"[step {state.global_step}] peak GPU memory: {self._peak_gb():.2f} / {total:.1f} GiB "
                  f"(micro-batch {args.per_device_train_batch_size}, "
                  f"gradient checkpointing {args.gradient_checkpointing})")

    def on_train_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            with open(os.path.join(args.output_dir, "peak_memory.json"), "w") as f:
                json.dump({"peak_gib": self._peak_gb(),
                           "per_device_train_batch_size": args.per_device_train_batch_size,
                           "gradient_checkpointing": args.gradient_checkpointing}, f, indent=2)


def make_run_name(args):
    """e.g. partial_eps0.1_seed42. Non-default settings add suffixes, so a variant never
    overwrites the default run, e.g. partial_eps0.1_win0-0.5_wi_ep30_wu0.05_100M_seed42,
    static_pos_eps0.1_map-pos_number_gender_seed42, standard_gpt2-medium_lr0.0003_seed42."""
    if args.mode == "standard":
        name = "standard"
    elif args.mode == "class_only":
        name = "class_only"
    else:
        name = f"{args.mode}_eps{args.epsilon}"
    if (args.eps_start_frac, args.eps_end_frac) != (0.0, 1.0):
        name += f"_win{args.eps_start_frac:g}-{args.eps_end_frac:g}"
    if args.credit_positions == "word_initial":
        name += "_wi"
    map_name = os.path.basename(args.vocab_map_path)
    if map_name != DEFAULT_VOCAB_MAP:
        stem = os.path.splitext(map_name)[0]
        stem = stem[len("vocab_"):] if stem.startswith("vocab_") else stem
        stem = stem[:-len("_map")] if stem.endswith("_map") else stem
        name += f"_map-{stem}"  # vocab_pos_number_gender_map.pt -> _map-pos_number_gender
    if args.model_config != DEFAULT_MODEL_CONFIG:
        name += f"_{args.model_config}"
    if args.lr != DEFAULT_LR:
        name += f"_lr{args.lr:g}"
    if args.epochs != DEFAULT_EPOCHS:
        name += f"_ep{args.epochs}"
    if args.warmup_ratio is not None:
        name += f"_wu{args.warmup_ratio:g}"
    elif args.warmup_steps != DEFAULT_WARMUP_STEPS:
        name += f"_wu{args.warmup_steps}steps"
    if args.run_tag:
        name += f"_{args.run_tag}"
    return f"{name}_seed{args.seed}"


def build_class_map(vocab_pos_map, mode, partition_seed):
    """The vocab -> class map the loss uses. For random_class, a random relabeling of
    vocab_pos_map, which keeps every class's size but destroys its POS meaning."""
    if mode != "random_class":
        return vocab_pos_map
    g = torch.Generator().manual_seed(partition_seed)
    perm = torch.randperm(vocab_pos_map.numel(), generator=g)
    return vocab_pos_map[perm].clone()


def main():
    parser = argparse.ArgumentParser(description="BabyLM Partial Credit Training")

    # Ablation arguments
    parser.add_argument("--mode", type=str, default="partial", choices=MODES,
                        help="Loss function mode (see MODES in main.py)")
    parser.add_argument("--epsilon", type=float, default=0.5,
                        help="Weight of the soft target (partial / static_pos / random_class / label_smooth)")
    parser.add_argument("--partition_seed", type=int, default=None,
                        help="Seed for the random_class partition (default: --seed, so each seed gets its own partition)")
    parser.add_argument("--eps_start_frac", type=float, default=0.0,
                        help="Apply epsilon only from this fraction of training on (plain CE before)")
    parser.add_argument("--eps_end_frac", type=float, default=1.0,
                        help="Apply epsilon only up to this fraction of training (plain CE after)")
    parser.add_argument("--credit_positions", type=str, default="all", choices=["all", "word_initial"],
                        help="word_initial: partial credit only where a word starts (continuation subwords get "
                             "plain CE), over pools of word-start tokens only")

    # Model/data paths
    parser.add_argument("--model_config", type=str, default=DEFAULT_MODEL_CONFIG, choices=GPT2_CONFIGS,
                        help="GPT-2 architecture to train from scratch (same tokenizer for all). "
                             "Larger models usually want a lower --lr, e.g. 3e-4 (medium), 2.5e-4 (large)")
    parser.add_argument("--dataset_path", type=str, default="./babylm_packed_1024")
    parser.add_argument("--vocab_map_path", type=str, default=DEFAULT_VOCAB_MAP,
                        help="vocab -> class map; a POS x feature map from "
                             "'util/prepare_babylm_pos.py vocab_feat_map' works with static_pos / random_class")
    parser.add_argument("--output_root", type=str, default="/home/scratch/jm3743/partial-credit-lm/results",
                        help="Where every run folder (checkpoints, logs, run_config.json, ...) is written")
    parser.add_argument("--run_tag", type=str, default="",
                        help="Extra label in the run name, e.g. 100M for the 100M-word track")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow writing into a run folder that already has checkpoints")

    # Held-out data (used only if the dataset has no "validation" split)
    parser.add_argument("--val_fraction", type=float, default=0.02,
                        help="Fraction of packed train blocks held out when no validation split exists")
    parser.add_argument("--heldout_seed", type=int, default=0,
                        help="Seed for the held-out split; keep it fixed across runs so all runs share it")

    # Hyperparameters
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--warmup_steps", type=int, default=DEFAULT_WARMUP_STEPS)
    parser.add_argument("--warmup_ratio", type=float, default=None,
                        help="Warmup as a fraction of all optimizer steps (overrides --warmup_steps)")
    parser.add_argument("--batch_size", type=int, default=8, help="Per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Recompute layer activations in backward: ~25%% slower, saves only the "
                             "transformer-layer activations (not the logits). Off by default.")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=42)

    # Checkpointing for learning curves
    parser.add_argument("--num_log_checkpoints", type=int, default=10,
                        help="Number of log-spaced checkpoints (in addition to one per epoch)")
    parser.add_argument("--first_checkpoint_step", type=int, default=10)
    parser.add_argument("--checkpoint_every_n_epochs", type=int, default=1,
                        help="Also checkpoint every N epochs (0 = only the log-spaced ones and the last step)")
    parser.add_argument("--save_optimizer", action="store_true",
                        help="Also save optimizer state (needed to resume; ~2x disk per checkpoint)")

    args = parser.parse_args()

    if args.mode == "standard":
        args.epsilon = 0.0
    elif args.mode == "class_only":
        args.epsilon = 1.0
    if args.partition_seed is None:
        args.partition_seed = args.seed
    if not 0.0 <= args.eps_start_frac < args.eps_end_frac <= 1.0:
        parser.error("need 0 <= --eps_start_frac < --eps_end_frac <= 1")
    if (args.eps_start_frac, args.eps_end_frac) != (0.0, 1.0) and args.mode in ("standard", "class_only"):
        parser.error("an epsilon window needs a mode with an epsilon (partial, static_pos, random_class, label_smooth)")
    if args.credit_positions == "word_initial" and args.mode not in ("partial", "static_pos", "random_class"):
        parser.error("--credit_positions word_initial needs --mode partial, static_pos or random_class")

    # Seeds python, numpy and torch before model init
    set_seed(args.seed)

    # 1. Data, with a held-out split shared by every run
    dataset = load_from_disk(args.dataset_path)
    if "validation" in dataset:
        train_dataset, eval_dataset = dataset["train"], dataset["validation"]
    else:
        split = dataset["train"].train_test_split(
            test_size=args.val_fraction, seed=args.heldout_seed, shuffle=True)
        train_dataset, eval_dataset = split["train"], split["test"]
        print(f"WARNING: no 'validation' split in {args.dataset_path}; holding out "
              f"{len(eval_dataset)} packed blocks ({args.val_fraction:.1%}, seed {args.heldout_seed}).")

    # 2. Vocab -> class map
    vocab_pos_map = torch.load(args.vocab_map_path)
    num_map_classes = int(vocab_pos_map.max()) + 1
    if num_map_classes > NUM_POS_CLASSES and args.mode in ("partial", "class_only"):
        raise SystemExit(f"{args.vocab_map_path} has {num_map_classes} classes, but --mode {args.mode} takes its "
                         f"classes from the data's contextual UPOS tags (17). Use --mode static_pos or random_class.")
    vocab_class_map = build_class_map(vocab_pos_map, args.mode, args.partition_seed)

    # 3. Model
    # Architecture only (randomly initialized). Every GPT-2 size shares the tokenizer and vocab map.
    config = AutoConfig.from_pretrained(args.model_config, vocab_size=50257, n_positions=1024)
    model = AutoModelForCausalLM.from_config(config)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    starts_alnum = ends_alnum = None
    if args.credit_positions == "word_initial":
        starts_alnum, ends_alnum = alnum_edges(tokenizer, vocab_class_map.numel())
        print(f"Word-initial credit: {int((~starts_alnum).sum())} of {starts_alnum.numel()} tokens can start a word")

    custom_collator = POSDataCollator(pad_token_id=tokenizer.pad_token_id, pad_pos_id=PAD_POS_ID)

    run_name = make_run_name(args)
    output_dir = os.path.join(args.output_root, run_name)
    if os.path.isdir(output_dir) and any(d.startswith("checkpoint-") for d in os.listdir(output_dir)) \
            and not args.overwrite:
        raise SystemExit(f"{output_dir} already has checkpoints; pass --overwrite to train into it anyway.")
    os.makedirs(output_dir, exist_ok=True)

    # Warmup, as steps (computed here rather than with TrainingArguments' ratio, which varies by version)
    steps_per_epoch = max(math.ceil(len(train_dataset) / args.batch_size) // args.grad_accum, 1)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(args.warmup_ratio * total_steps)) if args.warmup_ratio is not None else args.warmup_steps
    args.total_steps_estimate, args.warmup_steps_used = total_steps, warmup_steps

    # Record the run's settings, so eval scripts can tag results by mode / epsilon / seed
    with open(os.path.join(output_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    if args.mode == "random_class":
        torch.save(vocab_class_map, os.path.join(output_dir, "class_map.pt"))

    # 4. Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        run_name=run_name,
        num_train_epochs=args.epochs,
        seed=args.seed,
        data_seed=args.seed,

        # Effective batch size = batch_size * grad_accum (default 8 * 16 = 128)
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.gradient_checkpointing,

        label_names=["input_ids", "pos_tags"],
        dataloader_num_workers=4,

        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.1,
        bf16=True,

        # Saving and evaluation are driven by LogSpacedCheckpointCallback; keep every checkpoint
        eval_strategy="no",
        save_strategy="no",
        save_total_limit=None,
        save_only_model=not args.save_optimizer,
        load_best_model_at_end=False,

        remove_unused_columns=False,
        logging_steps=50,
    )

    # 5. Trainer
    trainer = POSAwareTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        vocab_class_map=vocab_class_map,
        mode=args.mode,
        epsilon=args.epsilon,
        eps_window=(args.eps_start_frac, args.eps_end_frac),
        word_initial_only=args.credit_positions == "word_initial",
        starts_alnum=starts_alnum,
        ends_alnum=ends_alnum,
        data_collator=custom_collator,
        callbacks=[
            LogSpacedCheckpointCallback(
                num_log_points=args.num_log_checkpoints,
                first_step=args.first_checkpoint_step,
                every_n_epochs=args.checkpoint_every_n_epochs,
            ),
            PeakMemoryCallback(),
        ],
    )

    print("--- Starting Experiment ---")
    print(f"Mode:    {args.mode}")
    print(f"Epsilon: {args.epsilon}" + (f" (only during {args.eps_start_frac:g}-{args.eps_end_frac:g} of training)"
                                        if (args.eps_start_frac, args.eps_end_frac) != (0.0, 1.0) else ""))
    print(f"Credit:  {args.credit_positions} positions")
    print(f"Steps:   ~{total_steps} ({args.epochs} epochs), warmup {warmup_steps}")
    print(f"Seed:    {args.seed}" + (f" (partition seed {args.partition_seed})" if args.mode == "random_class" else ""))
    print(f"Output:  {output_dir}")
    print("---------------------------")

    # Step-0 checkpoint and eval: the untrained starting point of every learning curve
    # (train() starts a fresh log history, so the step-0 eval is saved to its own file)
    trainer.save_model(os.path.join(output_dir, "checkpoint-0"))
    step0_metrics = trainer.evaluate()
    with open(os.path.join(output_dir, "eval_step0.json"), "w") as f:
        json.dump({"step": 0, **step0_metrics}, f, indent=2)

    trainer.train()


if __name__ == "__main__":
    main()
