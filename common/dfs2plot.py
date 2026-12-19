import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


def get_cmap(n, name='hsv'):
    '''Returns a function that maps each index in 0, 1, ..., n-1 to a distinct 
    RGB color; the keyword argument name must be a standard mpl colormap name.'''
    return plt.cm.get_cmap(name, n)


def closest(lst, K):
    """Get closest number from K in lst.
    """
    lst = np.asarray(lst)
    idx = (np.abs(lst - K)).argmin()
    return lst[idx]


def dfs2plot (scores, params, 
              kind="line",
              colors={},
              linestyles={},
              figsize=(25,10),
              fontsize=32,
              mark_points=None,
              repeat_legend=True, 
              legend_loc=4, legend_prop={'size': 32},
              linewidth=3.,
              outfilename=None,
              **kwargs):
    
    """scores: list of [name, df]. 
    params: list of keys from dfs we want to plot.

    colors: dictionary of {name: 'color string'}. Some cool colors: (#1cc6bd-turquoise, #00d14d-brightgreen, #ff3347-brightred),
    #fda156-orange, #a20537-darkred, #00a4ef-skyblue, #004444-darkgreen, #fda2d6-pink. If empty it asigns them randomly.
    
    mark_points: dictionary of {name: [list of values to mark]}. At the moment it needs to have an entry for each model in the plot.
    It needs to be called together with marker: "s", "d", etc. for shape of marker points.
    
    figsize: (width, heigth)
    
    xlim and ylim: lists of [min, max] values for each dimension
    xticks and yticks: list of x and y ticks locations
    
    grid: bool
    """
    
    dfs = []
    for name, csv in scores:
        
        df = csv.copy()
    
        # select params - try/except if we don't have the param and print it clearly
        try:
            # columns to numeric in order to plot them
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
#             df.dropna(inplace=True)
            # df = df[[params[0], params[1]]].copy()
            df = df[params].copy()
            dfs.append([name, df])
            
        except Exception as e: 
            print(f"ERROR ({name}): {e}")            
    

    # If colors is empty or not enough are given, tries to use some handpicked ones, otherwise random.
    original_colors = colors
    # check if len not designed colors is larger than handpicked
    colors_handpicked = ["lime", "cornflowerblue", "red", "black", "orange", "blue", "green", "darkred", "cyan"]
    # remove the ones we have designed
    colors_handpicked = [c for c in colors_handpicked if c not in [val for _,val in colors.items()]]
    # check if there's enough remaining to finish dictionary of colors
    if len(colors_handpicked) >= (len(scores) - len(colors)):
        # assign remaining cols in dic randomly
        colors = {scores[pos][0]:colors_handpicked[pos] for pos in range(len(scores)) if scores[pos][0] not in original_colors}
        colors.update(original_colors)
    # if there's not enough handpicked colors, get them randomly
    else:
        colors_random = [get_cmap(len(scores))(i) for i in range(len(scores) - len(colors))]
        colors = {scores[pos][0]:colors_random[pos] for pos in range(len(scores)) if scores[pos][0] not in original_colors}
        colors.update(original_colors)
        
    # Same with linestyles
    original_linestyles = linestyles
    linestyles = {scores[pos][0]:"-" for pos in range(len(scores))}
    linestyles.update(original_linestyles)
        
    
    # Iterate through list of (models, scores)
    plotted_names = []
    for pos, lst in enumerate(dfs):
        name = lst[0]
        df = lst[1]
        
        # color dictionary
        try:
            color = colors[name]
        except:
            color = colors[pos]
            
        # linestyles dictionary
        try:
            linestyle = linestyles[name]
        except:
            linestyle = "-"

        
        # To print markers, check the closest value in the df to the ones given, and get their indices.
        if mark_points and name in mark_points.keys():
            model_mark_points = mark_points[name]
            closest_model_mark_points = [closest(df[params[0]].values, point) for point in model_mark_points]
            model_markers_idxs = [df[df[params[0]] == i].index[0] for i in closest_model_mark_points]
            print(f"From {name} {model_mark_points} take closest and idx: {list(zip(closest_model_mark_points, model_markers_idxs))}\n")
        # If no markers, set model_markers_idxs to None
        else:
            model_markers_idxs = None
            
            
        
        # rename column for legend in plot
        df = df.rename(columns={params[1]: name})
        
        # If more than one name is the same, print them regardless
        if not repeat_legend:
            if name in plotted_names:
                name = '_nolegend_'
              
        
        # If using line plot
        if kind == "line":

            # First model of the list
            if pos == 0:
                # ax = df.plot(x=params[0], y=df.columns[1], ylabel=params[1], 
                ax = df.plot(x=params[0], ylabel=params[1], 
                            color=color,
                            linestyle=linestyle,
                            # label=name,
                            # label=name,
                            markevery=model_markers_idxs,
                            linewidth=linewidth,
                            figsize=figsize,
                            **kwargs)
                ax.legend(loc=legend_loc, prop=legend_prop)
                plt.rcParams["font.size"] = str(fontsize)

            # Remaining models of the list
            else:
                # ax = df.plot(ax=ax, x=params[0], y=df.columns[1], ylabel=params[1], 
                ax = df.plot(ax=ax, x=params[0], ylabel=params[1], 
                             color=color, 
                             linestyle=linestyle,
                             # label=name,
                             markevery=model_markers_idxs,
                             linewidth=linewidth,
                            **kwargs)
                ax.legend(loc=legend_loc, prop=legend_prop)


        # If using scatter plot or other
        else:
            
            # First model of the list
            if pos == 0:
                ax = df.plot(x=params[0], y=df.columns[1], ylabel=params[1], 
                            kind=kind,
                            color=color, 
                            label=name, 
                            linewidth=linewidth,
                            figsize=figsize,
                            **kwargs)
                ax.legend(loc=legend_loc, prop=legend_prop)

            # Remaining models of the list
            else:
                ax = df.plot(ax=ax, x=params[0], y=df.columns[1], ylabel=params[1], 
                             kind=kind,
                             color=color, 
                             label=name,
                             linewidth=linewidth,
                            **kwargs)
                ax.legend(loc=legend_loc, prop=legend_prop)
                plt.rcParams["font.size"] = str(fontsize)
            

        plotted_names.append(name)

        # if given outfilename, save plot to there
        if outfilename:
            fig = ax.get_figure()
            fig.savefig(f'{outfilename}.png')