import os
import pandas as pd
import numpy as np
import pyonmttok
from sacremoses import MosesTokenizer, MosesDetokenizer
import re
import datetime
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '..')
from utils.utils import *


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# criteria filter_function(l1, N)

def non_alpha_percentage (line, threshold):
    """If not at doc level, returns True if line has a smaller percentage
    of non-alphabetic characters than threshold (not counting whitespace).
    If at doc level, same but for whole paragraph/chunk. Assumes paragraphs
    are separated by "\n", and no "\n" inside chunks.
    """
    
    raw_line = line

    # if len(line) == 0:
    #     print("get_percentage_non_alpha: this line is empty!")
    
    line_no_whitespace = line.replace(" ", "")
    line_no_whitespace_nb = len(line_no_whitespace) 
    if line_no_whitespace_nb == 0: 
        line_no_whitespace_nb = 1
    non_alpha = "".join(re.findall(r'[\W_\d]', line_no_whitespace)) # no alpha but yes numbers
    # non_alpha = "".join(re.findall(r'[\W_]', line_no_whitespace)) # no alpha and no numbers
    non_alpha_nb = len(non_alpha)
    percentage = round(((non_alpha_nb / line_no_whitespace_nb) * 100),2)

    # if percentage > threshold:
    #     print(f"\ntoo many non-alphabetic chars found:\n{line}")
    
    return True if percentage < threshold else False


def filter_length (line, tokenizer=None, threshold=[2, 300]):
    """Returns True if line is in threshold.
    Tokenizer should be some subword model or moses. Feed it like 
    moses = MosesTokenizer(), then tokenizer=moses.tokenize.
    If at doc level, same but for whole paragraph/chunk. Assumes paragraphs
    are separated by "\n", and no "\n" inside chunks.
    """
    # print("Tokenizer:", tokenizer)
    
    tokenized_line = tokenizer(line)
    # print(len(tokenized_line), tokenized_line)
    if len(tokenized_line) >= threshold[0] and len(tokenized_line) <= threshold[1]:
        return True
            
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# clean functions

def clean_mono_corpus(corpus, outfilename, 
                      filter_function, threshold=None, **kwargs):
    """Get only sentences that make filter_function(sentence, N) == True
    """
    
    text = open_file(corpus)
    lines = text.split("\n")
    
    new_text = [l for l in lines if filter_function(l, threshold=threshold, **kwargs)]

    print(f"\nOriginal no. sentences: {len(lines)}, New corpus: {len(new_text)}")
    perc = round((1-(len(new_text) / len(lines)))*100, 2)
    print(f"Deleted {perc}% of the corpus\n")

    print(f"Writing in {outfilename}")
    write_file("\n".join(new_text), outfilename)

        
def clean_parallel_corpus(src_path, tgt_path, 
                          src_outfilename, tgt_outfilename,
                          filter_function, threshold=None, **kwargs):
    """Get only pairs of sentences where both make filter_function(sentence, N) == True
    """
    
    text1 = open_file(src_path)
    text2 = open_file(tgt_path)
    
    lines1 = text1.split("\n") # lines or chunks if doc level
    lines2 = text2.split("\n")
    
    lines = list(zip(lines1, lines2))
    
    new_text = [(l1, l2) for l1, l2 in lines if 
                filter_function(l1, threshold=threshold, **kwargs) and
                filter_function(l2, threshold=threshold, **kwargs)]
    

    corpus1 = [l1 for l1, l2 in new_text]
    corpus2 = [l2 for l1, l2 in new_text]
    
    assert len(lines1) == len(lines2)
    assert len(corpus1) == len(corpus2)
    
    print(f"Original no. sentences: {len(lines)}, New corpus: {len(new_text)}")
    perc = round((1-(len(new_text) / len(lines)))*100, 2)
    print(f"Deleted {perc}% of the corpus\n")
    
    print(f"Writing in {src_outfilename}")
    write_file("\n".join(corpus1), src_outfilename)
    print(f"Writing in {tgt_outfilename}")
    write_file("\n".join(corpus2), tgt_outfilename)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# subsampling, upsampling, joining, shuffling

def join_mono_corpora(corpora_paths, outfilename):
    """Merges different corpora into same file
    """
    
    corpora = [open_file(c) for c in corpora_paths]
    
    joined_corpus = "".join(corpora)

    if joined_corpus[-1] != "\n":
        joined_corpus += "\n"
        
    print(f"Writing in {outfilename}")
    with open(outfilename, "w") as f:
        f.write(joined_corpus) 
        
        
def upsample_mono_corpora(corpus_path, collate_times, outfilename):
    """Collates collate_times times a corpus into outfilename.
    """
    
    corpus = open_file(corpus_path)
    
    # check if it ends in newline
    if corpus[-1] == "\n":
        upsampled = corpus * collate_times
    else:
        corpus += "\n"
        upsampled = corpus * collate_times
    
    # check result is original len x collate_times 
    upsampled_lines = upsampled.split("\n")
    corpus_lines = corpus.split("\n")
    assert len(upsampled_lines) == len(corpus_lines)
    
    # write into outfilename
    print(f"Writing in {outfilename}")
    write_file(upsampled, outfilename)
    

def join_parallel_corpus(list_of_pairs, src_outfilename, tgt_outfilename):
    """Merges pairs of parallel corpora into one src and one tgt file.
    list_of_pairs (paths): [(src1, tgt1), (src2, tgt2), ...]
    """
    
    with open(src_outfilename, 'w') as src_out, open(tgt_outfilename, 'w') as tgt_out:

        for src_path, tgt_path in list_of_pairs:
            
            # check all pairs are same length
            src = open_file (src_path)
            tgt = open_file (tgt_path)
            lines1 = src.split("\n")
            lines2 = tgt.split("\n")
            assert len(lines1) == len(lines2)
    
            # write into outfiles
            src_out.write(src)
            tgt_out.write(tgt)
    
    # check final src and tgt are same length
    src_lines = open_file(src_outfilename).split("\n")
    tgt_lines = open_file(tgt_outfilename).split("\n")
    assert len(src_lines) == len(tgt_lines)


def join_subword_random_sample(corpora_paths, size, outfilename):
    """Gets a sample for each of the given corpora as big as the size (in sentences), to have a same size subword learning file.
    """
       
    corpora = [open_file(c) for c in corpora_paths]
    joined_subword_sample = ""
    
    for pos, corpus in enumerate(corpora):
        corpus_sample = int(size / len(corpora))
        
        if len(corpus.split("\n")) < corpus_sample:
            
            return print(f"corpus {corpora_paths[pos].split('/')[-1]} is smaller than {corpus_sample}")
            
        print(f"Getting {corpus_sample} sentences of {corpora_paths[pos].split('/')[-1]}")
        
        sample = np.random.choice(corpus.split("\n"), size=corpus_sample).tolist()
        sample_raw = "\n".join(sample)
        sample_raw += "\n"
        
        joined_subword_sample += sample_raw
    
    print(f"Writing in {outfilename}")
    with open(outfilename, "w") as f:
        f.write(joined_subword_sample)

    
def subsample_parallel_corpus(src_path, tgt_path, subsample_size, 
                              src_outfilename, tgt_outfilename):
    """Get subsample of parallel corpus (in # sentences)
    """
    
    print(f"Subsample size: {subsample_size}")
    
    text1 = open_file(src_path)
    text2 = open_file(tgt_path)
    lines1 = text1.split("\n")
    lines2 = text2.split("\n")
    
    lines = list(zip(lines1, lines2))
    indices = np.random.choice(list(range(len(lines))), size=subsample_size)
    sample = np.array(lines)[indices]

    corpus1 = [l1 for l1, l2 in sample]
    corpus2 = [l2 for l1, l2 in sample]    
    
    assert len(lines1) == len(lines2)
    assert len(corpus1) == len(corpus2)
        
    print(f"Original no. sentences: {len(lines)}, New corpus: {len(sample)}")
    perc = round((1-(len(sample) / len(lines)))*100, 2)
    print(f"Deleted {perc}% of the corpus\n")
    
    print(f"Writing in {src_outfilename}")
    write_file("\n".join(corpus1), src_outfilename)
    print(f"Writing in {tgt_outfilename}")
    write_file("\n".join(corpus2), tgt_outfilename)

    
def shuffle_mono_corpus(corpus_path, outfilename):
    """Shuffles corpus_path into outfilename.
    """
    
    corpus = open_file(corpus_path)
    
    # check if it ends in newline
    if corpus[-1] == "\n":
        corpus = corpus[:-1]
        
        
    lines = corpus.split("\n")
    np.random.shuffle(lines)
    new_corpus = "\n".join(lines) + "\n"

    # write into outfilename
    print(f"Writing in {outfilename}")
    write_file(new_corpus, outfilename)
    
    
def shuffle_parallel_corpus(src_path, tgt_path, 
                            src_outfilename, tgt_outfilename):
    """Shuffles corpora into outfilenames.
    """
    
    text1 = open_file(src_path)
    text2 = open_file(tgt_path)
    lines1 = text1.split("\n")
    lines2 = text2.split("\n")
    assert len(lines1) == len(lines2)
    
    # check if last line is "\n"
    if len(lines1[-1]) == 0:
        lines1 = lines1[:-1]
        lines2 = lines2[:-1]
    
    lines = list(zip(lines1, lines2))
    
    np.random.shuffle(lines)
    corpus1 = [l1 for l1, l2 in lines]
    corpus2 = [l2 for l1, l2 in lines]
    assert len(corpus1) == len(corpus2)

    # write into outfilename
    print(f"Writing in {src_outfilename}")
    write_file("\n".join(corpus1), src_outfilename)
    print(f"Writing in {tgt_outfilename}")
    write_file("\n".join(corpus2), tgt_outfilename)

    
def split_mono_corpus(src_path, N, 
                      src_outfilenames):
    """Splits a mono corpus sequentially in N equal parts into outfilenames
    """

    assert len(src_outfilenames) == N
    
    lines = open_file(src_path, "true")
    split_n = int(len(lines) / N)
    
    for pos, file in enumerate(src_outfilenames):
        if pos == 0:
            print(f"writing {file}...")
            write_file("\n".join(lines[:split_n]),
                       file)
        else:
            print(f"writing {file}...")
            write_file("\n".join(lines[split_n*pos:split_n*(pos+1)]),
                      file)
            
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# measures and sizes

def get_corpus_sizes (corpus_path, subword_model, check_subwords=False, print_sizes=False, doc_separated=False):
    """Prints & returns amount of characters, lines, words(moses) and spm tokens of a corpus.
    If doc-separated, assumes "\n\n" separating chunks and "\n" separating lines inside chunks.
    """
    
    corpus_name = corpus_path.split("/")[-1]
    
    raw = open_file(corpus_path)
    
    lines = raw.split("\n")[:-1]
#     words = tokenize_text_moses(raw)
    words = [tokenize_sent(s) for s in raw.split("\n")[:-1]]
    
    char_len = len(raw)
    lines_len = len(lines)
    words_len = sum([len(s) for s in words])
    
    if print_sizes:
        print(corpus_name, "\n")
        print(f"Chars: {char_len:,}")
        print(f"Words: {words_len:,}")
        print(f"Lines: {lines_len:,}")
    
    result = [char_len, words_len, lines_len]
    
    if check_subwords:
        subwords = tokenize_text_spm(raw, subword_model)
        subwords_len = sum([len(s) for s in subwords])
        
        if print_sizes:
            print(f"Subwords: {subwords_len:,}")
        
        result += [subwords_len]
        
    if doc_separated:
        docs_len = len(raw.split("\n\n"))
        if print_sizes:
            print(f"Documents: {docs_len:,}")
            
        result += [docs_len]

    return result