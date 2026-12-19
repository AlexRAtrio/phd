import sys
sys.path.insert(0, '..')
from utils.utils import *
from utils.dfs2plot import dfs2plot
import pyonmttok
import io
import os
import re
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import yaml
# from sklearn.metrics import accuracy_score, f1_score
import argparse


def get_scores (pred_path, gold_path):
    """Calculates BLEU, chrF and TER scores between pred and gold.
    """
    
    cmd = f"sacrebleu {gold_path} -i {pred_path} -m bleu chrf ter -w 2 "
    
    # get stdout
    old_stdout = sys.stdout
    new_stdout = io.StringIO()
    sys.stdout = new_stdout
    
    # run sacrebleu
    run(cmd.split())
    
    # get printed results
    output = new_stdout.getvalue()
    sys.stdout = old_stdout
    # match for start and end of list (brackets)
    start, end = [m.span()[0] for m in re.finditer("\[|\]", output)]
    
    out = eval(output[start:end+1])
    
    # get metric, scores and signatures
    bleu = out[0]["name"], out[0]["score"], out[0]["signature"]
    chrf = out[1]["name"], out[1]["score"], out[1]["signature"]
    ter = out[2]["name"], out[2]["score"], out[2]["signature"]
    
    signatures = f"\n{bleu}\n{chrf}\n{ter}\n"
    
    print("BLEU:", bleu[1])
    
    return bleu[1], chrf[1], ter[1], signatures


##################################
"""To run quick and dirty predictions.
Into scores/{MODELNAME}/alt_preds, it will save tokenized SRC, pred, pred_detok, score_pred_detok
Needs the following four arguments, doesn't do ensembling.
"""

MODELNAME = "simple_multilingual/hsb_de_usersymbols"
CHECKPOINT = 2500
# data files starting from data/ folder
# SRC = "raw/test/hsb-dsb-de/tagged_devel_test.hsb-de.hsb"
SRC = "raw/test/hsb-dsb-de/devel_test.hsb-de.de"
GOLD = "raw/test/hsb-dsb-de/devel_test.hsb-de.hsb"


##################################
# get actual name of the model for checkpoint
model_name = MODELNAME.split("/")[-1]
# get source name for outfilename
file_name = SRC.split("/")[-1]
# get config file
with open(f"configs/{MODELNAME}.yaml", 'r') as stream:
    config = yaml.safe_load(stream)
##################################

# create scores/{MODELNAME}/alt_preds if it doesn't exist
if not os.path.exists(f"scores/{MODELNAME}/alt_preds"):
    os.makedirs(f"scores/{MODELNAME}/alt_preds")
    print(f"created directory scores/{MODELNAME}/alt_preds\n")

spm_tokenize(f"$WORKSPACE/data/{SRC}", 
             f"scores/{MODELNAME}/alt_preds/{file_name}_tokenized",
             config["src_subword_model"],
             config["subword_nbest"],
             config["subword_alpha"],
             config["src_vocab"])

cmd = f"onmt_translate \
-model models/{MODELNAME}/{model_name}_step_{CHECKPOINT}.pt \
-src scores/{MODELNAME}/alt_preds/{file_name}_tokenized \
-output scores/{MODELNAME}/alt_preds/{file_name}_pred \
-gpu 0 -batch_type tokens -batch_size 4000 -beam_size 7 -report_time".split()
run(cmd)

spm_detokenize(f"scores/{MODELNAME}/alt_preds/{file_name}_pred", 
               f"scores/{MODELNAME}/alt_preds/{file_name}_pred_detok",
               config["src_subword_model"],
               config["subword_nbest"],
               config["subword_alpha"],
               config["src_vocab"])

values = get_scores (f"scores/{MODELNAME}/alt_preds/{file_name}_pred_detok",
                     f"$WORKSPACE/data/{GOLD}")

print(values)

write_file (str(values),
            f"scores/{MODELNAME}/alt_preds/scores_{file_name}_pred_detok")
