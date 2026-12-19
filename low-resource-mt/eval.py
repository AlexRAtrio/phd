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



def write_translation_log(file, log, outfile):
    """Creates a scores/modelname/translation_log file with relevant translation parameters.
    Log is a dictionary of name: [value].
    """

    written_log = ""
    for key, vals in log.items():
        if isinstance(vals, list) and len(vals) > 1:
            vals = "\n".join([str(v) for v in vals])
        written_log += f"{key}: {vals}\n\n"

    write_file (written_log, outfile)


def get_training_set_size (config):
    
    train_corpora = []
    train_tokens = 0
    
    for corpus in config["data"]:
        if corpus != "valid":
            corpus_path = config["data"][corpus]["path_src"]
            gpath, spath = corpus_path.split("data")
            alternative = f"{gpath}data/old{spath}"
            if os.path.isfile(corpus_path):
                train_corpora += [corpus_path]
            elif os.path.isfile(alternative):
                train_corpora += [alternative]
            else:
                print(f"path doesn't exist: {corpus_path}\nandneither {alternative}")
                sys.exit()
            
    for train_corpus in train_corpora:
        with open(train_corpus, "r") as f:
            raw = f.read()
        
        train_tokens += len(spm_tokenize_text(raw,
                                             config["src_subword_model"],
                                             config["subword_nbest"],
                                             config["subword_alpha"],
                                             config["src_vocab"]))
        
    return train_tokens

    
def translate (ensemble, tokenized_source, output, beam_size=7, batch_size=1000*4):
    """Gets a string of checkpoints separated by whitespace and translates source into output.
    """

    cmd = f"onmt_translate -model {ensemble} \
    -src {tokenized_source} -output {output} -gpu 0 \
    -batch_type tokens -batch_size {batch_size} \
    -beam_size {beam_size} -report_time ".split()

    print(f"\n\n {' '.join(cmd)}\n\n")
    run(cmd)


def organize_ensembles(modelname, ensemble_nb, checkpoints):

    print(f"Selecting {checkpoints} of checkpoints with ensemble {ensemble_nb}.")
    
    all_models = sorted(
        [f"models/{MODELNAME}/{i}" for i in os.listdir(f"models/{MODELNAME}") if ".pt" in i],
        key=lambda x: int(x.split("_")[-1][:-3]))
    
    ensembles = []
    for pos, model in enumerate(all_models):
        if pos < ensemble_nb:
            ensembles.append(" ".join(all_models[:pos+1]))
        else:
            ensembles.append(" ".join(all_models[pos-ensemble_nb:pos+1]))

    # in case we only want a selection of checkpoints
    if checkpoints != "all":
        indices = np.array(eval(checkpoints))
        ensembles = np.array(ensembles)[indices]
    
    ensembles_len = len(ensembles)
    ensembles_printable = "\n".join(ensembles)
    
    print(f"Evaluating {ensembles_len} models out of {len(all_models)}\n")
    
    return ensembles
   
    
def get_checkpoint_log (modelname, checkpoint):
    """Gets an integer (number of steps of checkpoint), and looks at {MODELNAME}/train_log to get relevant scores from that checkpoint'
    """
    
    logfile = open_file(f"models/{modelname}/train_log")
    
    # add "models/"?
    # checkpoint = f"{modelname}/{modelname}_step_{checkpoint}.pt"
    temp = modelname.split("/")[-1]
    checkpoint = f"{temp}/{temp}_step_{checkpoint}.pt"
    
    
    step = checkpoint.split("_")[-1][:-3]

    chunk = re.search(f"Step {step}[\s\S]+{checkpoint}\n", logfile)
    chunk = chunk.group(0)

    val_ppl = re.search("Validation perplexity.+", chunk).group(0)
    val_ppl = float(re.search("[\d.]+", val_ppl).group(0))
    
    val_acc = re.search("Validation accuracy.+", chunk).group(0)
    val_acc = float(re.search("[\d.]+", val_acc).group(0))
    
    line = chunk.split("\n")[0].split(";")
    tr_acc, tr_ppl, xent, lr, _, seconds = [float(re.search(r"[\d.]+", line[i]).group(0)) for i in range(1,7)]
    tok_sec = re.search(r"[\d\./]+", line[-2]).group(0)
    
    # turn into a dictionary to turn it into a df later
    keys = ["Tr_acc", "Tr_ppl", "Xent", "Lr", "Toks/sec", "Seconds", "Val_ppl", "Val_acc"]
    data = [tr_acc, tr_ppl, xent, lr, tok_sec, seconds, val_ppl, val_acc]
    values = dict(zip(keys, data))

    return values
    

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
    
    
def write_metrics_file (modelname, filename, metrics_file, checkpoint, metrics):
    
    with open(metrics_file, "a") as f:
        f.write(f"{checkpoint}\n{filename}\n{metrics}\n")
        
        
def get_epoch (config, Nsize, step):
    
    batch_size = config["batch_size"]
    grad_accumulation = config["accum_count"]
    nb_gpus = config["world_size"]
    effective_batch_size = batch_size * grad_accumulation * nb_gpus

    epoch = int(effective_batch_size * step / Nsize)
    
    return epoch


def organize_all_scores(checkpoint, bleu, chrf, ter, epochs, values_log):

    # get hours from seconds
    hours = round((float(values_log["Seconds"]) / 3600),2)
    
    # tokens x second in number form
    s = values_log["Toks/sec"]
    toks_sec = round(
                ((int(s.split("/")[0]) + int(s.split("/")[1])) / 2)
                ,2)

    scores_dict = {"Step": checkpoint, 
                   "BLEU": bleu,
                   "chrF": chrf,
                   "TER": ter,
                   "Epochs": epochs,
                   "Hours": hours,
                   "Toks_sec": toks_sec,
                  }
    
    
    all_scores = dict(scores_dict, **values_log)
    df = pd.DataFrame(all_scores, index=np.arange(1))
    
    return df 

    
def write_scores_file (scores_file, all_scores):
    
    df = pd.read_csv(scores_file)
    df = df.append(all_scores)
    df.to_csv(scores_file, index=False)

    
def add_initial_row_zeros (scores_file):
    
    df = pd.read_csv(scores_file)
    
    # add 0s first row
    df.loc[-1] = [0]*len(df.keys())
    df.index = df.index + 1
    df = df.sort_index()

    df.to_csv(scores_file, index=False)
    
    
def fix_seconds_scores (scores_file):
    
    scores = pd.read_csv(scores_file)
    
    idxs = []
    vals_sec = []
    vals_hour = []
    
    for i in range(len(scores)):
        current_value_seconds = scores["Seconds"].iloc[i]
        previous_value_seconds = scores["Seconds"].iloc[i-1]
        current_value_hours = scores["Hours"].iloc[i]
        previous_value_hours = scores["Hours"].iloc[i-1]
        
        if i > 1 and current_value_seconds < previous_value_seconds:
            print(f"Found a mismatch in logged seconds in {i}! {previous_value_seconds} -> {current_value_seconds}")
            idxs.append(i)
            vals_sec.append(previous_value_seconds)
            vals_hour.append(previous_value_hours)
    
    print(idxs, vals_sec, vals_hour)
    
    for pos, idx in enumerate(idxs):
        scores["Seconds"][idx:] += vals_sec[pos]
        scores["Hours"][idx:] += vals_hour[pos]
        
    scores.to_csv(scores_file, index=False)


    
def organize_test_dev_files(src_, tgt_, test_flag):
        """Gets all, dev, or test
        Returns paths from SRC and GOLD.

        # devel.hsb-de.{hsb,de}
        # devel_test.hsb-de.{hsb,de}

        # nc13_dev_de-en.{de, en}
        # nc13_test_de-en.{de, en}

        # dev_europarl.cs-de.{cs, de}
        # europarl_jw300_nc.cs-de.{cs,de}

        # devel.dsb-de.{dsb, de}
        # devel_test.dsb-de.{dsb, de}
        
        # dev.ro-en.{en, ro}
        # test.ro-en.{en, ro}
        
        """
        
        SRCs = []
        TGTs = []

        if test_flag == "test" or test_flag == "all":
            if src_ + tgt_ in ["hsbde", "dehsb"]:
                SRC = f"test/devel_test.hsb-de.{src_}"
                TGT = f"test/devel_test.hsb-de.{tgt_}"

            elif src_ + tgt_ in ["deen", "ende"]:
                SRC = f"test/nc13_test_de-en.{src_}"
                TGT = f"test/nc13_test_de-en.{tgt_}" 
            
            # elif src_ + tgt_ in ["deen", "ende"]:
            #     SRC = f"test/tedtalks_test.de-en.{src_}"
            #     TGT = f"test/tedtalks_test.de-en.{tgt_}"

            elif src_ + tgt_ in ["csde", "decs"]:
                SRC = f"test/newstest2019-csde.{src_}"
                TGT = f"test/newstest2019-csde.{tgt_}"

            elif src_ + tgt_ in ["dsbde", "dedsb"]:
                SRC = f"test/devel_test.dsb-de.{src_}"
                TGT = f"test/devel_test.dsb-de.{tgt_}"
                
            elif src_ + tgt_ in ["roen", "enro"]:
                SRC = f"test/test.ro-en.{src_}"
                TGT = f"test/test.ro-en.{tgt_}"
                
            elif src_ + tgt_ in ["glen", "engl"]:
                SRC = f"test/test.gl-en.{src_}"
                TGT = f"test/test.gl-en.{tgt_}"
                
            elif src_ + tgt_ in ["slen", "ensl"]:
                SRC = f"test/test.sl-en.{src_}"
                TGT = f"test/test.sl-en.{tgt_}"
                
            elif src_ + tgt_ in ["sken", "ensk"]:
                SRC = f"test/test.sk-en.{src_}"
                TGT = f"test/test.sk-en.{tgt_}"
            
            SRCs.append(SRC)
            TGTs.append(TGT)
            

        if test_flag == "dev" or test_flag == "all":
            if src_ + tgt_ in ["hsbde", "dehsb"]:
                SRC = f"dev/devel.hsb-de.{src_}"
                TGT = f"dev/devel.hsb-de.{tgt_}"

            elif src_ + tgt_ in ["deen", "ende"]:
                SRC = f"dev/nc13_dev_de-en.{src_}"
                TGT = f"dev/nc13_dev_de-en.{tgt_}"
                
            # elif src_ + tgt_ in ["deen", "ende"]:
            #     SRC = f"dev/tedtalks_dev.de-en.{src_}"
            #     TGT = f"dev/tedtalks_dev.de-en.{tgt_}"

            # elif src_ + tgt_ in ["csde", "decs"]:
            #     SRC = f"dev/europarl_jw300_nc.cs-de.{src_}"
            #     TGT = f"dev/europarl_jw300_nc.cs-de.{tgt_}"
                
            elif src_ + tgt_ in ["csde", "decs"]:
                SRC = f"dev/newstest2012.{src_}"
                TGT = f"dev/newstest2012.{tgt_}"

            elif src_ + tgt_ in ["dsbde", "dedsb"]:
                SRC = f"dev/devel.dsb-de.{src_}"
                TGT = f"dev/devel.dsb-de.{tgt_}"
            
            elif src_ + tgt_ in ["roen", "enro"]:
                SRC = f"dev/dev.ro-en.{src_}"
                TGT = f"dev/dev.ro-en.{tgt_}"
                
            elif src_ + tgt_ in ["glen", "engl"]:
                SRC = f"dev/dev.gl-en.{src_}"
                TGT = f"dev/dev.gl-en.{tgt_}"
                
            elif src_ + tgt_ in ["slen", "ensl"]:
                SRC = f"dev/dev.sl-en.{src_}"
                TGT = f"dev/dev.sl-en.{tgt_}"
                
            elif src_ + tgt_ in ["sken", "ensk"]:
                SRC = f"dev/dev.sk-en.{src_}"
                TGT = f"dev/dev.sk-en.{tgt_}"
                
            SRCs.append(SRC)
            TGTs.append(TGT)



        main_path = f"$WORKSPACE/data/raw"

        SRC_path = [f"{main_path}/{s}" for s in SRCs]
        TGT_path = [f"{main_path}/{t}" for t in TGTs]

        assert all([os.path.isfile(i) for i in SRC_path])
        assert all([os.path.isfile(i) for i in TGT_path])

        return SRC_path, TGT_path

    
    
if __name__ == '__main__':
    
    # example of call
    # CUDA_VISIBLE_DEVICES=0 python eval.py -m MODELNAME -s hsb_de

    parser = argparse.ArgumentParser()
    
    parser.add_argument('-m', "--modelname")
    parser.add_argument('-s', "--src_tgt", help="src and tgt languages, example: hsb_de")
    parser.add_argument('-t', "--test_dev", default="all", help="defaults to all, if test or dev only translate/eval that one")
    parser.add_argument('-e', "--ensemble", default="3", help="defaults to 3, for each checkpoint how many of the previous ones to include as ensemble.")
    parser.add_argument('-c', "--checkpoints", default='all', help="defaults to all saved checkpoints of the model, if not give a list of indices of checkpoints to eval, i.e. '[-3, -2, -1]'")
    parser.add_argument('-bs', "--beam_size", default="7", help="defaults to 7, decoding beam size")
    parser.add_argument('-tr', "--translate", default="True", help="defaults to True, whether to perform (and maybe overwrite) translations or assume they already exist.")
    parser.add_argument('-o', "--overwrite_scores", default="True", help="defaults to True, if False, only prints scores")

    
    args = parser.parse_args()

    MODELNAME = args.modelname
    SRC_LANG, TGT_LANG  = (args.src_tgt).split("_")
    TEST_DEV_FLAG = args.test_dev
    ENSEMBLE = eval(args.ensemble)
    CHECKPOINTS = args.checkpoints
    BEAM_SIZE = eval(args.beam_size)
    DO_TRANSLATION = eval(args.translate)
    OVERWRITE_SCORES = eval(args.overwrite_scores)
    
    print(f"\nEvaling {MODELNAME} on {SRC_LANG}-{TGT_LANG} for {TEST_DEV_FLAG} files.")
    
    
    # check if folders exist
    # if MODELNAME not in os.listdir(f"scores"):
    #     os.mkdir(f"scores/{MODELNAME}")
    # if "preds" not in os.listdir(f"scores/{MODELNAME}"):
    #         os.mkdir(f"scores/{MODELNAME}/preds")

    if not os.path.exists(f"scores/{MODELNAME}"):
        os.makedirs(f"scores/{MODELNAME}")
    if not os.path.exists(f"scores/{MODELNAME}/preds"):
        os.makedirs(f"scores/{MODELNAME}/preds")
    
    
    ensembles = organize_ensembles(MODELNAME, ENSEMBLE, CHECKPOINTS) # list of strings wih whitespace separated checkpoints
    with open(f"{os.environ['HOME']}/workspace/alexmt/configs/{MODELNAME}.yaml", 'r') as stream:
        config = yaml.safe_load(stream)
    source_files, target_files = organize_test_dev_files(SRC_LANG, TGT_LANG, TEST_DEV_FLAG)

    print("Calculating training set size...")
    N = get_training_set_size (config)
    print(f"{N:,} tokens")
    
    
    # loop through dev and test files to translate
    for source_file, target_file in zip(source_files, target_files):
        print()
        
        filename = source_file.split("/")[-1]
        outputs = [f"scores/{MODELNAME}/preds/step_{m.split(' ')[-1].split('_')[-1][:-3]}_{filename}_pred" for m in ensembles]
        assert len(outputs) == len(ensembles)
        
        # write translation log of dictionary of hyper-parameters
        if OVERWRITE_SCORES and DO_TRANSLATION:
            log_params = {"Modelname": MODELNAME, "Ensembles": ensembles, "Src": source_file, "Tgt": target_file,
                         "Beam size": BEAM_SIZE, "Nb of models in ensemble": ENSEMBLE, "Spm": config["src_subword_model"],
                         "Nbest": config["subword_nbest"], "Alpha": config["subword_alpha"], "Vocab":config["src_vocab"]}
            print(f"Writing translation log to scores/{MODELNAME}/translation_log_{filename}")
            write_translation_log(filename, log_params, f"scores/{MODELNAME}/translation_log_{filename}")


        spm_tokenize(source_file, 
                     f"scores/{MODELNAME}/preds/{filename}_tokenized",
                     config["src_subword_model"],
                     config["subword_nbest"],
                     config["subword_alpha"],
                     config["src_vocab"])
        print()

        # delete old scores and metrics files unless not overwrite
        if OVERWRITE_SCORES:
            cmd_metrics = f"rm scores/{MODELNAME}/{filename}_signatures".split()
            cmd_scores = f"rm scores/{MODELNAME}/{filename}_scores.csv".split()
            if f"{filename}_signatures" in os.listdir(f"scores/{MODELNAME}"):
                run(cmd_metrics)
            if f"{filename}_scores" in os.listdir(f"scores/{MODELNAME}"):
                run(cmd_scores)
            write_file("Step,BLEU", f"scores/{MODELNAME}/{filename}_scores.csv")
        

        # loop through list of ensembles
        for ensemble in ensembles:

            # get logged values from checkpoint
            checkpoint_number = int(ensemble.split(" ")[-1].split("_")[-1][:-3])
            try:
                logged_values = get_checkpoint_log(MODELNAME, checkpoint_number)
            except:
                print(f"Problem when retrieving logged values from checkpoint {checkpoint_number}")
                logged_values = {'Tr_acc': 0, 'Tr_ppl': 0, 'Xent': 0, 'Lr': 0, 'Toks/sec': '0/0', 'Seconds': 0, 'Val_ppl': 0, 'Val_acc': 0}


            # check size of model for max batch size
            batch_size_max = 1000*3 if config["rnn_size"] == 512 else 500 # 1000*3

            # if not overrwiting, save to temp file
            # if OVERWRITE_SCORES:
            #     output_prediction = f"scores/{MODELNAME}/preds/{MODELNAME}_step_{checkpoint_number}_{filename}_pred"
            # else:
            #     output_prediction = f"scores/{MODELNAME}/preds/{MODELNAME}_{filename}_pred_temp"
            temp = MODELNAME.split("/")[-1]
            if OVERWRITE_SCORES:
                output_prediction = f"scores/{MODELNAME}/preds/{temp}_step_{checkpoint_number}_{filename}_pred"
            else:
                output_prediction = f"scores/{MODELNAME}/preds/{temp}_{filename}_pred_temp"
                
            # translate source file with ensemble
            if DO_TRANSLATION:
                
                translate (ensemble,
                           f"scores/{MODELNAME}/preds/{filename}_tokenized",
                           output_prediction,
                           beam_size=BEAM_SIZE,
                           batch_size=batch_size_max)

                # detokenize prediction
                spm_detokenize(output_prediction,
                               f"{output_prediction}_detok",
                               config["src_subword_model"] if "tgt_subword_model" not in config else config["tgt_subword_model"],
                               config["subword_nbest"],
                               config["subword_alpha"],
                               config["src_vocab"] if "tgt_vocab" not in config else config["tgt_vocab"])

            # score detokenized prediction
            bleu, chrf, ter, signatures = get_scores (f"{output_prediction}_detok",
                                                      target_file)

            # write scores signatures into file
            if OVERWRITE_SCORES:
                write_metrics_file (MODELNAME, filename,
                                    f"scores/{MODELNAME}/{filename}_signatures",
                                    ensemble, signatures)

            # get epochs
            epochs = get_epoch (config, N, checkpoint_number)

            # write scores and logged values to csv
            all_scores = organize_all_scores(checkpoint_number, bleu, chrf, ter, epochs, logged_values)
            if OVERWRITE_SCORES:
                write_scores_file (f"scores/{MODELNAME}/{filename}_scores.csv",
                                   all_scores)
            
        # fix initial row of zeros and mismatch in seconds and hours if training was picked up in score file
        if OVERWRITE_SCORES:
            add_initial_row_zeros(f"scores/{MODELNAME}/{filename}_scores.csv")
            fix_seconds_scores(f"scores/{MODELNAME}/{filename}_scores.csv")
            
            
        # make a bleu x epochs plot if overwriting
        if OVERWRITE_SCORES:
            df = pd.read_csv(f"scores/{MODELNAME}/{filename}_scores.csv")
            dfs2plot([[MODELNAME, df]], ["Epochs", "BLEU"],
                     marker="s",
                    outfilename=f"scores/{MODELNAME}/{filename}")