import sys
sys.path.insert(0, '..')
from utils.utils import *
# import pyonmttok
import time
import sentencepiece as spm
import os

##########################################################

# local
# DATA = f"{os.environ['HOME']}/data-local/data"

# workspace
DATA = f"{os.environ['HOME']}/workspace/data"


SPM_CONFIG = {
              # 'hsb_de_en_tagged_gen_10': [[10000, 1.00, ["<GEN>", "<HSB>", "<DE>", "<EN>"]], 
              #                       [f"{DATA}/cleaned/train/hsb-dsb-de/parallel/train.hsb-de.hsb",
              #                        f"{DATA}/cleaned/train/hsb-dsb-de/parallel/train.hsb-de.de",
              #                        f"{DATA}/cleaned/train/de-en/parallel/train120k_nc13_cleaned_de-en.de",
              #                        f"{DATA}/cleaned/train/de-en/parallel/train120k_nc13_cleaned_de-en.en",
              #                  ]],
              # 'gl_en_tagged_10': [[10000, 1.00, ["<t1>", "<t2>", "<t3>", "<t4>"]], 
              #                       [f"{DATA}/old/cleaned/train/old/gl-en/train.gl-en.gl",
              #                        f"{DATA}/old/cleaned/train/old/gl-en/train.gl-en.en",
              #                  ]],
              # 'de_multi30_10': [[5000, 1.00, []], 
              #                       [f"$WORKSPACE/loss/_LOSS_nbs/new_framework/train_src.txt",
              #                  ]],
              # 'en_multi30_10': [[5000, 1.00, []], 
              #                       [f"$WORKSPACE/loss/_LOSS_nbs/new_framework/train_trg.txt",
              #                  ]],
              'de_en_multi30_5': [[5000, 1.00, []], 
                                    [f"$WORKSPACE/loss/_LOSS_nbs/new_framework/train_src.txt",
                                     f"$WORKSPACE/loss/_LOSS_nbs/new_framework/train_trg.txt",
                               ]],
             }


OVERWRITE = True

##########################################################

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
        special_tokens = arguments[0][2]
        data = arguments[1]
        outfilename = f"{DATA}/spm/{model}/{model}"
        print(model, data, "\n")
        
        # learner = pyonmttok.SentencePieceLearner(vocab_size=spm_vocab, character_coverage=char_coverage, keep_vocab=True)
        # for file in data:
            # learner.ingest_file(file)
        # tokenizer = learner.learn(outfilename)
        
        spm.SentencePieceTrainer.train(input=data,
                               model_prefix=outfilename,
                               vocab_size=spm_vocab,
                               model_type="unigram",
                               character_coverage=char_coverage,
                               # control_symbols=["<DE>"],
                               user_defined_symbols=special_tokens)
                
        print("converting spm vocab in frequencies into onmt's vocab in pseudocount")
        cmd = f"python OpenNMT-py/tools/spm_to_vocab.py < ../data/spm/{model}/{model}.vocab > ../data/spm/{model}/{model}.vocab.pseudo"
        os.system(cmd)
        # run(cmd.split())
       
        # write log
        log = f"SPM_VOCAB: {spm_vocab}\n\nCHAR_COVERAGE: {char_coverage}\n\nmodel:{model}.model\n\ndata:{data}\n\nspecial_tokens:{special_tokens}"
        with open(f"{DATA}/spm/{model}/{model}.model_log", "w") as f:
            f.write(log)
        print(f"sentencepiece model saved at {outfilename}\n")
        
        elapsed_time = time.perf_counter() - t
        secs = round(elapsed_time,2)
        mins = round(elapsed_time/60,2)
        print(f"spmodel trained in {secs} seconds ({mins} minutes)\n\n")


print("start learning spm")
os.environ["MKL_THREADING_LAYER"] = "GNU"
sentencepiece(SPM_CONFIG)