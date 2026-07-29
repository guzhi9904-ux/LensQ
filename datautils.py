import pdb
from transformers import AutoTokenizer
import numpy as np
import torch
import random
from pathlib import Path


_PTB_TEXT_URLS = {
    "train": "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.train.txt",
    "validation": "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.valid.txt",
    "test": "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt",
}
_PTB_TEXT_FILES = {
    "train": "ptb.train.txt",
    "validation": "ptb.valid.txt",
    "test": "ptb.test.txt",
}


def _load_dataset(*args, **kwargs):
    from datasets import load_dataset

    return load_dataset(*args, **kwargs)


def _load_local_wikitext_split(split):
    dataset_root = (
        Path(__file__).resolve().parent.parent
        / "PTQ"
        / "RTN"
        / "assets"
        / "datasets"
        / "wikitext-2-raw-v1"
        / split
    )
    arrow_files = sorted(dataset_root.glob("data-*.arrow"))
    if not arrow_files:
        return None
    try:
        import pyarrow.ipc as pa_ipc
    except ImportError:
        return None

    texts = []
    for arrow_file in arrow_files:
        with pa_ipc.open_stream(str(arrow_file)) as reader:
            table = reader.read_all()
            texts.extend(table["text"].to_pylist())
    return texts


def _load_local_ptb_text_split(split):
    dataset_root = (
        Path(__file__).resolve().parent.parent
        / "PTQ"
        / "RTN"
        / "assets"
        / "datasets"
        / "ptb_text_only"
    )
    text_file = dataset_root / _PTB_TEXT_FILES[split]
    if not text_file.exists():
        return None
    return text_file.read_text(encoding="utf-8").splitlines()


def _load_ptb_text_split(split):
    local_text = _load_local_ptb_text_split(split)
    if local_text is not None:
        return local_text

    try:
        dataset = _load_dataset(
            "text",
            data_files={split: _PTB_TEXT_URLS[split]},
            split=split,
        )
        return dataset["text"]
    except Exception as raw_error:
        import datasets

        datasets_major = int(datasets.__version__.split(".")[0])
        if datasets_major >= 4:
            raise RuntimeError(
                "Failed to load PTB from raw text files. datasets>=4 no longer "
                "supports the legacy ptb_text_only dataset script. Either make "
                "raw.githubusercontent.com reachable, download ptb.train.txt/"
                "ptb.valid.txt/ptb.test.txt into "
                "../PTQ/RTN/assets/datasets/ptb_text_only, or use datasets<4 "
                "in this environment."
            ) from raw_error

        legacy_split = "validation" if split == "validation" else split
        dataset = _load_dataset("ptb_text_only", "penn_treebank", split=legacy_split)
        return dataset["sentence"]


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)




def get_pile(nsamples, seed, seqlen, model):
    print("get_pile")
    traindata = _load_dataset("json", data_files='/cpfs01/user/chenmengzhao/prompt_quantization/val.jsonl.zst', split="train")

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tokenizer("\n\n".join(traindata['text'][:1000]), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, None


def get_wikitext2(nsamples, seed, seqlen, model):
    print("get_wikitext2")
    train_text = _load_local_wikitext_split("train")
    test_text = _load_local_wikitext_split("test")
    if train_text is None or test_text is None:
        traindata = _load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train')
        testdata = _load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
        train_text = traindata["text"]
        test_text = testdata["text"]

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tokenizer("\n\n".join(train_text), return_tensors='pt')
    testenc = tokenizer("\n\n".join(test_text), return_tensors='pt')

    
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, model):
    print("get_ptb")
    train_text = _load_ptb_text_split("train")
    val_text = _load_ptb_text_split("validation")


    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)

    trainenc = tokenizer("\n\n".join(train_text), return_tensors='pt')
    testenc = tokenizer("\n\n".join(val_text), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, model):
    print("get_c4")
    traindata = _load_dataset(
        'allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train'
    )
    valdata = _load_dataset(
        'allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation'
    )


    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    random.seed(0)
    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            if tmp.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        valenc.append(tmp.input_ids[:, i:j])
    valenc = torch.hstack(valenc)

    return trainloader, valenc 

def get_ptb_new(nsamples, seed, seqlen, model):
    print("get_ptb_new")
    train_text = _load_ptb_text_split("train")
    test_text = _load_ptb_text_split("test")


    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)

    trainenc = tokenizer(" ".join(train_text), return_tensors="pt")
    testenc = tokenizer(" ".join(test_text), return_tensors="pt")

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc


def get_c4_new(nsamples, seed, seqlen, model):
    print("get_c4_new")
    traindata = _load_dataset(
        'allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train'
    )
    valdata = _load_dataset(
        'allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation'
    )

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(" ".join(valdata[:1100]["text"]), return_tensors="pt")
    valenc = valenc.input_ids[:, : (256 * seqlen)]
    return trainloader, valenc


def get_loaders(
    name, nsamples=128, seed=0, seqlen=2048, model='',
):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model)
    if 'pile' in name:
        return get_pile(nsamples, seed, seqlen, model)
    if 'ptb' in name:
        if 'new' in name:
            return get_ptb_new(nsamples, seed, seqlen, model)  
        return get_ptb(nsamples, seed, seqlen, model)
    if 'c4' in name:
        if 'new' in name:
            return get_c4_new(nsamples, seed, seqlen, model)  
        return get_c4(nsamples, seed, seqlen, model)
    if 'mix' in name:
        wiki_train,wiki_val=get_wikitext2(nsamples//3, seed, seqlen, model)
        ptb_train,ptb_val=get_ptb(nsamples//3, seed, seqlen, model)
        c4_train,c4_val=get_c4(nsamples//3, seed, seqlen, model)
        train=wiki_train+ptb_train+c4_train
        val=None
        return train,val
