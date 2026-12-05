import os

ROOT = os.environ.get("CLIP_DOD_DATA_ROOT", "data/flickr30k")


def main():
    if not os.path.exists(os.path.join(ROOT, "index.json")):
        print("test_data SKIP (index.json missing)")
        return
    from clipdod.data import EvalTextDataset, TrainDataset, build_eval_transform, build_train_transform, load_index

    index = load_index(ROOT)
    assert len(index["train"]) == 29000
    assert len(index["val"]) == 1014
    assert len(index["test"]) == 1000
    assert all(len(item["captions"]) == 5 for split in index.values() for item in split)

    ds = TrainDataset(index["val"], os.path.join(ROOT, "images"), build_train_transform(), seed=0)
    image, caption = ds[0]
    assert tuple(image.shape) == (3, 224, 224) and isinstance(caption, str)
    texts = EvalTextDataset(index["val"])
    assert len(texts) == 1014 * 5 and texts[7] == index["val"][1]["captions"][2]

    from open_clip import get_tokenizer

    tokens = get_tokenizer("ViT-B-16")(["a photo of a dog", "two people"])
    assert tokens.shape == (2, 77)
    print("test_data OK")


if __name__ == "__main__":
    main()
