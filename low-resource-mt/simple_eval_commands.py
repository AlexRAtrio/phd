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
from sklearn.metrics import accuracy_score, f1_score
import argparse

import sentencepiece as spm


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



# spm_tokenize("$WORKSPACE/data/raw/dev/europarl_jw300_nc.cs-de.cs", 
#              "$WORKSPACE/alexmt/models/models_all_backup_07.07.22/cs_de_mftrans/new_preds/europarl_jw300_nc.cs-de.cs_tokenized",
#              "$WORKSPACE/data/spm/dsb_cs_hsb_de.sp.model",
#              1,
#              0,
#              "$WORKSPACE/data/spm/dsb_cs_hsb_de.sp.vocab.converted")

# os.system("onmt_translate -model models/models_all_backup_07.07.22/cs_de_mftrans/cs_de_mftrans_step_30000.pt -src models/models_all_backup_07.07.22/cs_de_mftrans/new_preds/europarl_jw300_nc.cs-de.cs_tokenized -output models/models_all_backup_07.07.22/cs_de_mftrans/new_preds/europarl_jw300_nc.cs-de.cs_tokenized_pred -gpu 0 -batch_type tokens -batch_size 4000 -beam_size 5 -report_time")

# spm_detokenize("models/models_all_backup_07.07.22/cs_de_mftrans/new_preds/europarl_jw300_nc.cs-de.cs_tokenized_pred",
#                "models/models_all_backup_07.07.22/cs_de_mftrans/new_preds/europarl_jw300_nc.cs-de.cs_tokenized_pred_detok",
#                "$WORKSPACE/data/spm/dsb_cs_hsb_de.sp.model",
#                1,
#                0,
#                "$WORKSPACE/data/spm/dsb_cs_hsb_de.sp.vocab.converted")

# values = get_scores ("models/models_all_backup_07.07.22/cs_de_mftrans/new_preds/europarl_jw300_nc.cs-de.cs_tokenized_pred_detok",
#             "$WORKSPACE/data/raw/dev/europarl_jw300_nc.cs-de.de")
# write_file (str(values), "models/models_all_backup_07.07.22/cs_de_mftrans/new_preds/europarl_jw300_nc.cs-de.cs_tokenized_pred_detok_scores")
