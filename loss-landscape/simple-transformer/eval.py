import torch
import torch.nn as nn
import torch.optim as optim
import torchtext
from torchtext.legacy.data import Field, BucketIterator, TabularDataset
from pathlib import Path
from torchtext.legacy.data import Dataset
import numpy as np
import random
import math
import time
import dill
import os
import argparse
# import pandas as pd

import sys
sys.path.insert(0, "../../../")
from utils.utils import open_file, write_file
from transformer import Encoder, Decoder, Seq2Seq
from data_paths import *
from util_functions import tokenize_gl_en, epoch_time, initialize_weights, translate_sentence, calculate_bleu


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# define fields
SRC_TRG = Field(tokenize = tokenize_gl_en, 
            init_token = '<sos>', 
            eos_token = '<eos>', 
            lower = True, 
            batch_first = True)

data_fields = [('src', SRC_TRG), ('trg', SRC_TRG)]


# load datasets and build vocabulary
def load_dataset(path):
    if not isinstance(path, Path):
        path = Path(path)
    examples = torch.load(path/"examples.pkl", pickle_module=dill)
    fields = torch.load(path/"fields.pkl", pickle_module=dill)
    return Dataset(examples, data_fields)

train_data = load_dataset("data/train_data/")
valid_data = load_dataset("data/valid_data/")
test_data = load_dataset("data/test_data/")

train_iterator = BucketIterator(train_data,
                            batch_size=70,
                            sort_key=lambda x: len(x.trg),
                            shuffle=True, device = device)
valid_iterator = BucketIterator(valid_data,
                            batch_size=70,
                            sort_key=lambda x: len(x.trg),
                            shuffle=True, device = device)
test_iterator = BucketIterator(test_data,
                            batch_size=70,
                            sort_key=lambda x: len(x.trg),
                            shuffle=True, device = device)


SRC_TRG.build_vocab(train_data, min_freq = 2)
SRC = SRC_TRG
TRG = SRC_TRG


# build model
INPUT_DIM = len(SRC.vocab)
OUTPUT_DIM = len(TRG.vocab)

HID_DIM = 256
ENC_LAYERS = 3
DEC_LAYERS = 3
ENC_HEADS = 8
DEC_HEADS = 8
ENC_PF_DIM = 512
DEC_PF_DIM = 512
ENC_DROPOUT = 0.1
DEC_DROPOUT = 0.1

enc = Encoder(INPUT_DIM, 
              HID_DIM, 
              ENC_LAYERS, 
              ENC_HEADS, 
              ENC_PF_DIM, 
              ENC_DROPOUT, 
              device)

dec = Decoder(OUTPUT_DIM, 
              HID_DIM, 
              DEC_LAYERS, 
              DEC_HEADS, 
              DEC_PF_DIM, 
              DEC_DROPOUT, 
              device)

SRC_PAD_IDX = SRC.vocab.stoi[SRC.pad_token]
TRG_PAD_IDX = TRG.vocab.stoi[TRG.pad_token]


def eval_bleu(modelname):
    checkpoints = sorted([f for f in os.listdir(f"models/{modelname}") if ".tar" in f],
                         key=lambda x: int(x.replace(".tar", "")))
    
    print(len(checkpoints))

    for i in checkpoints:
        tick = time.perf_counter()
        model = Seq2Seq(enc, dec, SRC_PAD_IDX, TRG_PAD_IDX, device).to(device)
        checkpoint = torch.load(f"models/{modelname}/{i}")
        model.load_state_dict(checkpoint['model_state_dict'])

        dev_bleu = calculate_bleu(valid_data, SRC, TRG, model, device)
        test_bleu = calculate_bleu(test_data, SRC, TRG, model, device)
        # dev_bleu, test_bleu = 1, 1

        print(f"Epoch {checkpoint['epoch']}")
        print(f'Dev BLEU: {dev_bleu} | Test BLEU: {test_bleu} |')
                
        with open(f"models/{modelname}/train_log.csv", "r") as f:
            rows = f.read().split("\n")
        
        row = rows[checkpoint['epoch']]
        new_row = row.replace(",,", f",{dev_bleu},{test_bleu}")
        rows[checkpoint['epoch']] = new_row
        str_ = "\n".join(rows)
        with open(f"models/{modelname}/train_log.csv", "w") as f:
            f.write(str_)
        tock = time.perf_counter()
        print(round((tock-tick)/60,2))
        print()
            
        del model
        del checkpoint
            
        
        
    
if __name__ == '__main__':  
    parser = argparse.ArgumentParser()
    
    parser.add_argument('-m', "--modelname")
    args = parser.parse_args()
        
    MODELNAME = args.modelname
    
    eval_bleu (MODELNAME)