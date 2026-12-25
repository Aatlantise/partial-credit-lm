"""Pack a POS-tagged dataset into fixed-length blocks for training.

  python util/pack_data.py                      # ./babylm_contextual_tagged -> ./babylm_packed_1024
  python util/pack_data.py --input_dir /home/scratch/jm3743/partial-credit-lm/data/babylm100M_contextual_tagged \
      --output_dir /home/scratch/jm3743/partial-credit-lm/data/babylm100M_packed_1024
"""
import argparse
import multiprocessing
from itertools import chain

from datasets import load_from_disk


def make_packer(block_size):
    def pack_sequences(examples):
        # Concatenate the batch's rows into one stream (chain: linear time, unlike sum(lists, []))
        concatenated_ids = list(chain.from_iterable(examples["input_ids"]))
        concatenated_pos = list(chain.from_iterable(examples["pos_tags"]))

        # Whole blocks only: the remainder of each batch is dropped
        total_length = (len(concatenated_ids) // block_size) * block_size
        return {
            "input_ids": [concatenated_ids[i: i + block_size] for i in range(0, total_length, block_size)],
            "pos_tags": [concatenated_pos[i: i + block_size] for i in range(0, total_length, block_size)],
        }
    return pack_sequences


def main():
    parser = argparse.ArgumentParser(description="Pack tagged rows into fixed-length blocks")
    parser.add_argument("--input_dir", default="./babylm_contextual_tagged")
    parser.add_argument("--output_dir", default="./babylm_packed_1024")
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--num_proc", type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args()

    dataset = load_from_disk(args.input_dir)

    print(f"Packing sequences into {args.block_size}-token blocks...")
    packed_dataset = dataset.map(
        make_packer(args.block_size),
        batched=True,
        batch_size=1000,
        num_proc=args.num_proc,
        remove_columns=dataset["train"].column_names,
        desc="Packing dataset",
    )

    for split in packed_dataset:
        print(f"{split}: {len(dataset[split])} rows -> {len(packed_dataset[split])} blocks "
              f"({len(packed_dataset[split]) * args.block_size / 1e6:.1f}M tokens)")

    packed_dataset.save_to_disk(args.output_dir)
    print(f"Done! Point main.py's --dataset_path to {args.output_dir}")


if __name__ == "__main__":
    main()
