- mt.ipynb is the first nb with the training and evaling functions (mt_safecopy.ipynb is just an older, working, copy of it).

- train.py and eval.py are to be used for training and evaling, not mt.ipynb. The evaling is saved in models/{modelname}/train_log.csv

- data and tokenizer paths are in data_paths.py, and some utility functions in util_functions.py; the model-building code is in transformer.py

- eval_plot.ipynb is for visualizing the train and test logs of the models.