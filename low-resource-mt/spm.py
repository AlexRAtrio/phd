import sys
sys.path.insert(0, '..')
from utils.utils import *
import pyonmttok
import os
import time

##########################################################

# local
# DATA = f"{os.environ['HOME']}/data-local/data"

# workspace
DATA = f"{os.environ['HOME']}/workspace/data"


SPM_CONFIG = {
              'test': [[10000, 1.00], 
                                    [f"{DATA}/cleaned/train/spm_data/hsb-de-dsb-cs/spm.cs",
                                    f"{DATA}/cleaned/train/spm_data/hsb-de-dsb-cs/spm.de",
                                    # f"{DATA}/cleaned/train/spm_data/hsb-de-dsb-cs/spm.hsb",
                                    # f"{DATA}/cleaned/train/spm_data/hsb-de-dsb-cs/spm.dsb",
                               ]],
             }


OVERWRITE = True

##########################################################
# def build_onmt_build_vocab_config ():
    # open_template
    


def sentencepiece (SPM_CONFIG):
    """Gets a dictionary with keys being the name of the spmodel, and values a list of text files as training data.
    Saves the spmodel as data/spm/model.model, as well as a data/spm/model.model_log with the vocabulary size, char_coverage, and
    data used for training.
    """
    
    for model, arguments in SPM_CONFIG.items():
        
        # if spm folder doesn't exist create it
        if not os.path.exists(f"{DATA}/spm/{model}"):
            os.makedirs(f"{DATA}/spm/{model}")
            print(f"created directory spm/{model}")
        
        if f"{model}.model" in os.listdir(f"{DATA}/spm/{model}") and not OVERWRITE:
            print(f"\n{spm}.model already in {DATA}/spm/{model}!\n")
            break
            
        t = time.perf_counter()
        
        spm_vocab = arguments[0][0]
        char_coverage = arguments[0][1]
        data = arguments[1]
        
        learner = pyonmttok.SentencePieceLearner(vocab_size=spm_vocab, character_coverage=char_coverage, keep_vocab=True)
        outfilename = f"{DATA}/spm/{model}/{model}"
        
        print(model, data, "\n")
        
        for file in data:
            learner.ingest_file(file)
            
        tokenizer = learner.learn(outfilename)
        
        print("converting spm vocab in frequencies into onmt's vocab in pseudocount")
        os.system(f"python OpenNMT-py/tools/spm_to_vocab.py < ../data/spm/{model}/{model}.vocab \
        > ../data/spm/{model}/{model}.vocab.pseudo")      
       
        # write log
        log = f"SPM_VOCAB: {spm_vocab}\n\nCHAR_COVERAGE: {char_coverage}\n\nmodel:{model}.model\n\ndata:{data}"
        with open(f"{DATA}/spm/{model}/{model}.model_log", "w") as f:
            f.write(log)
        print(f"sentencepiece model saved at {outfilename}\n")
        
        elapsed_time = time.perf_counter() - t
        secs = round(elapsed_time,2)
        mins = round(elapsed_time/60,2)
        print(f"spmodel trained in {secs} seconds ({mins} minutes)\n\n")     


print("start learning spm")
sentencepiece(SPM_CONFIG)