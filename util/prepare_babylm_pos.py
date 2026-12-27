"""Tag a BabyLM dataset with contextual POS tags aligned to GPT-2 tokens, and build the static vocab map.

  # contextual tags (Strict-Small, the original setup)
  python util/prepare_babylm_pos.py tag

  # the 100M-word track (check the dataset's exact name on the Hugging Face hub)
  python util/prepare_babylm_pos.py tag --dataset_name <hub name of the 100M dataset> \
      --output_dir /home/scratch/jm3743/partial-credit-lm/data/babylm100M_contextual_tagged --num_proc 16

  # static vocab -> POS map (depends only on the GPT-2 vocab, so one map serves every dataset)
  python util/prepare_babylm_pos.py vocab_map

  # static vocab -> POS x Number x Gender map (classes like NOUN-Number=Plur)
  python util/prepare_babylm_pos.py vocab_feat_map
"""
import argparse

import spacy
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

TOKENIZER_NAME = "gpt2"

# UPOS Tags mapped to integers
UPOS_MAP = {
    "ADJ": 0, "ADP": 1, "ADV": 2, "AUX": 3, "CCONJ": 4, "DET": 5,
    "INTJ": 6, "NOUN": 7, "NUM": 8, "PART": 9, "PRON": 10, "PROPN": 11,
    "PUNCT": 12, "SCONJ": 13, "SYM": 14, "VERB": 15, "X": 16
}


def align_tags(offsets, spans):
    """POS id for each subword: the tag of the spaCy token containing the subword's first character.

    offsets: the tokenizer's (start_char, end_char) per subword, in order.
    spans:   (start_char, end_char, pos_id) per spaCy token, in order and non-overlapping.
    Special tokens (start == end) and subwords starting in whitespace get X.

    A single forward pass over both sequences (linear time). The previous version scanned all
    spaCy tokens for every subword (quadratic per row), which gives the same tags but is too
    slow for long rows at 100M words.
    """
    tags = []
    j, n = 0, len(spans)
    for start_char, end_char in offsets:
        if start_char == end_char:
            tags.append(UPOS_MAP["X"])
            continue
        while j < n and spans[j][1] <= start_char:
            j += 1
        if j < n and spans[j][0] <= start_char < spans[j][1]:
            tags.append(spans[j][2])
        else:
            tags.append(UPOS_MAP["X"])
    return tags


def prepare_babylm_pos(dataset_name, output_dir, num_proc, batch_size, max_length):
    print(f"Loading tokenizer '{TOKENIZER_NAME}' and spaCy...")
    # The fast tokenizer gives character offsets
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    # Only the tagger is needed: disabling the rest speeds spaCy up a lot
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])

    print(f"Downloading dataset '{dataset_name}'...")
    dataset = load_dataset(dataset_name)

    def add_contextual_tags(examples):
        texts = examples["text"]

        # 1. GPT-2 subwords and their character offsets. Rows are packed into blocks later,
        #    so truncation only drops text (max_length=None keeps whole rows).
        tokenized_inputs = tokenizer(
            texts,
            truncation=max_length is not None,
            max_length=max_length,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )

        # 2. spaCy tokens of the same texts
        spacy_docs = nlp.pipe(texts)

        # 3. Align subwords to spaCy tokens
        all_pos_tags = []
        for doc, offsets in zip(spacy_docs, tokenized_inputs["offset_mapping"]):
            spans = [(t.idx, t.idx + len(t.text), UPOS_MAP.get(t.pos_, UPOS_MAP["X"])) for t in doc]
            all_pos_tags.append(align_tags(offsets, spans))

        tokenized_inputs["pos_tags"] = all_pos_tags
        # HF Datasets cannot easily store tuples of varying lengths
        del tokenized_inputs["offset_mapping"]
        return tokenized_inputs

    print("Processing and aligning dataset (this may take a while)...")
    processed_dataset = dataset.map(
        add_contextual_tags,
        batched=True,
        batch_size=batch_size,
        num_proc=num_proc,
        remove_columns=dataset["train"].column_names,
        desc="Aligning POS tags to BPE tokens",
    )

    print(f"Saving processed dataset to '{output_dir}'...")
    processed_dataset.save_to_disk(output_dir)
    for split, ds in processed_dataset.items():
        print(f"  {split}: {len(ds)} rows")
    print("Complete! Next: util/pack_data.py")


def build_static_vocab_map(output_path):
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    vocab = tokenizer.get_vocab()  # {string: id}
    vocab_size = tokenizer.vocab_size

    # Initialize map with 'X' (Unknown)
    vocab_pos_map = torch.full((vocab_size,), UPOS_MAP["X"], dtype=torch.long)

    print(f"Mapping {vocab_size} tokens to POS tags...")
    for token_str, token_id in tqdm(vocab.items()):
        # GPT-2 cleanup: 'Ġ' represents a space prefix
        clean_token = token_str.replace('Ġ', '').strip()
        if not clean_token:
            continue

        # Heuristic for punctuation
        if not any(char.isalnum() for char in clean_token):
            vocab_pos_map[token_id] = UPOS_MAP["PUNCT"]
            continue

        # spaCy's tag for the isolated token
        doc = nlp(clean_token)
        if len(doc) > 0:
            vocab_pos_map[token_id] = UPOS_MAP.get(doc[0].pos_, UPOS_MAP["X"])

    torch.save(vocab_pos_map, output_path)
    print(f"Success! '{output_path}' created.")


def feature_class_name(pos, morph, features):
    """e.g. NOUN-Number=Plur, PRON-Number=Sing-Gender=Fem, VERB (no listed feature present)."""
    parts = [pos]
    for feat in features:
        values = morph.get(feat)
        if values:
            parts.append(f"{feat}={'|'.join(values)}")
    return "-".join(parts)


def build_vocab_feature_map(output_path, features):
    """Like build_static_vocab_map, but each class is UPOS plus morphological features
    (default Number and Gender): NOUN-Number=Sing and NOUN-Number=Plur become different classes,
    so partial credit no longer flows between singular and plural (or masculine and feminine) forms.

    Writes the [vocab] class-id tensor to output_path and the class names to <output_path>.json.
    Use with main.py --mode static_pos (or random_class) --vocab_map_path <output_path>.
    """
    import json
    from collections import Counter

    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    vocab = tokenizer.get_vocab()

    names = ["X"] * tokenizer.vocab_size
    print(f"Mapping {tokenizer.vocab_size} tokens to POS + {'/'.join(features)} classes...")
    for token_str, token_id in tqdm(vocab.items()):
        clean_token = token_str.replace('Ġ', '').strip()
        if not clean_token:
            continue
        if not any(char.isalnum() for char in clean_token):
            names[token_id] = "PUNCT"
            continue
        doc = nlp(clean_token)
        if len(doc) > 0:
            pos = doc[0].pos_ if doc[0].pos_ in UPOS_MAP else "X"
            names[token_id] = feature_class_name(pos, doc[0].morph, features)

    # Class ids: UPOS order first, then feature values alphabetically, so ids are stable across rebuilds
    class_names = sorted(set(names), key=lambda n: (UPOS_MAP[n.split("-")[0]], n))
    ids = {n: i for i, n in enumerate(class_names)}
    torch.save(torch.tensor([ids[n] for n in names], dtype=torch.long), output_path)
    with open(output_path + ".json", "w") as f:
        json.dump(class_names, f, indent=1)

    counts = Counter(names)
    print(f"{len(class_names)} classes:")
    for n in class_names:
        print(f"  {ids[n]:3d} {n:40s} {counts[n]:6d} tokens")
    print(f"Saved '{output_path}' and '{output_path}.json'.")


def main():
    parser = argparse.ArgumentParser(description="POS tagging for partial-credit training")
    sub = parser.add_subparsers(dest="command", required=True)

    tag = sub.add_parser("tag", help="Tokenize a BabyLM dataset and add aligned contextual POS tags")
    tag.add_argument("--dataset_name", default="BabyLM-community/BabyLM-2026-Strict-Small")
    tag.add_argument("--output_dir", default="./babylm_contextual_tagged")
    tag.add_argument("--num_proc", type=int, default=4)
    tag.add_argument("--batch_size", type=int, default=1000, help="Rows per map() batch")
    tag.add_argument("--max_length", type=int, default=1024,
                     help="Truncate each row to this many GPT-2 tokens, as the original setup did; "
                          "0 keeps whole rows")

    vm = sub.add_parser("vocab_map", help="Build the static vocab -> POS map")
    vm.add_argument("--output_path", default="vocab_pos_map.pt")

    fm = sub.add_parser("vocab_feat_map", help="Build a static vocab -> POS+features map (e.g. NOUN-Number=Plur)")
    fm.add_argument("--output_path", default="vocab_pos_number_gender_map.pt")
    fm.add_argument("--features", nargs="+", default=["Number", "Gender"],
                    help="UD morphological features that split POS classes")

    args = parser.parse_args()
    if args.command == "tag":
        prepare_babylm_pos(args.dataset_name, args.output_dir, args.num_proc, args.batch_size,
                           args.max_length or None)
    elif args.command == "vocab_feat_map":
        build_vocab_feature_map(args.output_path, args.features)
    else:
        build_static_vocab_map(args.output_path)


if __name__ == "__main__":
    main()
