import subprocess
import os
import sys
try: # weird error in thai?
    import matplotlib.pyplot as plt
    import pandas as pd
except:
    pass
import numpy as np
import pyonmttok
from sacremoses import MosesTokenizer, MosesDetokenizer
import re
import warnings
warnings.filterwarnings('ignore')
import time


def run (command, shell=False):
    """ To get real time output. Example: run(['ls', '-a']) """
        
    process = subprocess.Popen(command,
                               shell=shell,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
       
    for line in iter(process.stdout.readline, b""):
        print(line.decode("utf-8")[:-1])

        
def open_file(file, split_lines=False):
    with open(file, "r") as f:
        raw = f.read()
    if not split_lines:
        return raw
    else:
        return raw.split("\n")


def write_file (content, path):
    with open(path, "w") as f:
        f.write(content)

        
def display_df(df):
    with pd.option_context('display.max_rows', None,
                           'display.max_columns', None,
                           'display.width', 2000,
                           'display.float_format', '{:20,.2f}'.format,
                           'display.max_colwidth', None):
        display(df)
        
        
def get_elapsed_time(prev, current):
    elapsed_time = current - prev
    secs = round(elapsed_time,2)
    mins = round(elapsed_time/60,2)
    return print(f"Time: {secs} seconds ({mins} minutes)\n\n")


def tokenize_sent (sentence, language=None, return_as_string=False):
    """Tokenizes a sentence with MosesTokenizer
    """
    
    if language:
        tokenizer = MosesTokenizer(lang=language)
    else:
        tokenizer = MosesTokenizer()
    
    tokens = tokenizer.tokenize(sentence)
    raw = " ".join(tokens)
    
    return raw if return_as_string else tokens


def detokenize_sent (tokens):
    """Detokenizes a sentence with MosesDetokenizer
    """
    
    raw = moses_detokenizer.detokenize(tokens)
    
    return raw


def spm_tokenize_text(text, model_path, nbest_size, alpha, vocab_path):
    tokenizer = pyonmttok.Tokenizer(mode="none",
                                    sp_model_path=model_path,
                                    sp_nbest_size=nbest_size,
                                    sp_alpha=alpha,
                                    vocabulary_path=vocab_path)      
    toks = []
    for s in text.split("\n"):
        toks.extend(tokenizer.tokenize(s)[0])
    
    return toks


def spm_detokenize_text(tokens, model_path, nbest_size, alpha, vocab_path):
    tokenizer = pyonmttok.Tokenizer(mode="none",
                                    sp_model_path=model_path,
                                    sp_nbest_size=nbest_size,
                                    sp_alpha=alpha,
                                    vocabulary_path=vocab_path)      
    text = []
    for s in tokens:
        text.extend(tokenizer.detokenize(s))
    text = "\n".join(text)
    
    return text


def spm_tokenize(file, output, model_path, nbest_size, alpha, vocab_path=None):
    """Loads the sentencepiece model and gets a file (the SRC).
    Tokenized data is stored in data/processed/{spm_modelname}, along with a log file with
    spm params used for tokenization.
    """
    tokenizer = pyonmttok.Tokenizer(mode="none",
                                    sp_model_path=model_path,
                                    sp_nbest_size=nbest_size,
                                    sp_alpha=alpha,
                                    vocabulary_path=vocab_path)
    
    print(f"tokenizing {file} with {model_path} to {output}")
    
    tokenizer.tokenize_file(file, output)
    
    
def spm_detokenize(prediction, output, model_path, nbest_size, alpha, vocab_path=None):
    """Loads the same spmodel, detokenizes the prediction in modelname/{...}_pred and stores the detokenized
    prediction as modelname/{...}_pred_detok.
    """
    tokenizer = pyonmttok.Tokenizer(mode="none",
                                    sp_model_path=model_path,
                                    sp_nbest_size=nbest_size,
                                    sp_alpha=alpha,
                                    vocabulary_path=vocab_path)
    
    print(f"detokenizing to {output}")
    
    tokenizer.detokenize_file(prediction, output)
