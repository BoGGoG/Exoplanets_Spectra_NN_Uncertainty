"""
Diagnostic plots logged to TensorBoard at the end of testing.

All functions take the LightningModule (``model``) first; they use
``model.labels_names`` for titles and ``model.logger.experiment`` to log figures.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from source.utils import var_names


def plot_indiv_values(model, y_test):
    """
    For the individual variables, simply plot the histograms to get a sense of scale for them
    """
    n_vars = y_test.shape[1]
    fig, ax = plt.subplots(n_vars, 1, figsize=(8, 3 * n_vars))
    for i in range(n_vars):
        ax[i].hist(y_test[:, i], bins=100, density=True)
        var_name = model.labels_names[i] if model.labels_names else f"variable_{i}"
        ax[i].set_title(f"Histogram of true values for {var_name}")
        ax[i].set_xlabel(f"{var_name}")
        ax[i].set_ylabel("Density")
        ax[i].grid()
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.suptitle("Histogram of True Values per Variable")

    model.logger.experiment.add_figure("true_values_hist_per_variable", fig)
    plt.close(fig)


def plot_true_vs_pred(model, y_test, y_pred, sigmas2_pred):
    # plot all true vs predicted values for each variable
    # the color of the dots should be the absolute difference between true and predicted
    # on a colormap from blue (small difference) to red (large difference)
    n_vars = y_test.shape[1]
    abs_diffs = np.abs(y_pred - y_test)
    # fig, axs = plt.subplots(2, n_vars // 2, figsize=(2.5 * n_vars, 7))
    fig, axs = plt.subplots(1, n_vars, figsize=(4 * n_vars, 4))
    # axs = axs.flatten()

    norm_first = Normalize(vmin=abs_diffs[:, 0].min(), vmax=abs_diffs[:, 0].max())
    norm_last = Normalize(vmin=abs_diffs[:, -1].min(), vmax=abs_diffs[:, -1].max())
    y_lims = [-9, -3]

    for i_pred_var in range(n_vars):
        colors = abs_diffs[:, i_pred_var]
        if i_pred_var == 0:
            norm = norm_first
        else:
            norm = norm_last
        sc = axs[i_pred_var].scatter(
            y_test[:, i_pred_var],
            y_pred[:, i_pred_var],
            c=colors,
            # cmap="coolwarm",
            cmap="jet",
            norm=norm,
            s=0.5,
            # alpha=0.5,
        )
        axs[i_pred_var].set_xlabel(r"$y_\text{t}$")
        # if i_pred_var == 0 or i_pred_var == 1:
        #     axs[i_pred_var].set_ylabel(r"$y_\text{p}$")
        # axs[i_pred_var].xaxis.set_major_locator(plt.MaxNLocator(9))
        # axs[i_pred_var].xaxis.set_minor_locator(plt.MaxNLocator(9))
        axs[i_pred_var].set_title(f"{var_names[i_pred_var]}")
        # Add colorbar for first and last variable
        if i_pred_var == 0 or i_pred_var == n_vars - 1:
            cbar = fig.colorbar(sc, ax=axs[i_pred_var])
            # cbar.set_label("Absolute Error", fontsize=12)
        if i_pred_var == 0:
            y_lims_T = [y_test[:, i_pred_var].min(), y_test[:, i_pred_var].max()]
            axs[i_pred_var].set_ylim(y_lims_T)
            axs[i_pred_var].set_xlim(y_lims_T)
        else:
            axs[i_pred_var].set_ylim(y_lims)
            axs[i_pred_var].set_xlim(y_lims)
        if i_pred_var > 1:  # no ytick labels for all but first two plots
            axs[i_pred_var].set_yticklabels([])

    plt.suptitle(r"$n_\text{test}=$" + f"{y_test.shape[0]}")

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.2)
    model.logger.experiment.add_figure("true_vs_pred", fig)
    plt.close(fig)


def plot_errors_means_and_stds(model, y_test, y_pred, sigmas2_pred):
    """
    For each variable, calculate the MAE in in bins based on the true value of that variable.
    Also calculate the mean predicted sigma in those bins and plot as error bar on the mean.
    """
    y_test = y_test.detach().cpu().numpy()
    y_pred = y_pred.detach().cpu().numpy()
    sigmas2_pred = sigmas2_pred.detach().cpu().numpy()
    n_vars = y_test.shape[1]

    fig, axs = plt.subplots(1, n_vars, figsize=(4 * n_vars, 5))

    y_lims = [
        [0, 2000],
        [0, 3.0],
        [0, 3.0],
        [0, 3.0],
        [0, 3.0],
        [0, 3.0],
        [0, 3.0],
    ]
    n_bins = 25

    for i_pred_var in range(n_vars):
        bins = np.linspace(
            min(y_test[:, i_pred_var]), max(y_test[:, i_pred_var]), n_bins
        )
        bins_centers = 0.5 * (bins[:-1] + bins[1:])
        bins_maes = []
        bins_sigmas = []
        diffs = np.abs(y_test[:, i_pred_var] - y_pred[:, i_pred_var])
        for i in range(len(bins) - 1):
            bin_mask = (y_test[:, i_pred_var] >= bins[i]) & (
                y_test[:, i_pred_var] < bins[i + 1]
            )
            if np.any(bin_mask):
                bins_sigmas.append(np.mean(sigmas2_pred[bin_mask, i_pred_var]))
                bins_maes.append(np.mean(diffs[bin_mask]))
            else:
                bins_maes.append(np.nan)
                bins_sigmas.append(np.nan)
        bins_maes = np.array(bins_maes)
        bins_sigmas = np.array(bins_sigmas)
        bins_stds = np.sqrt(bins_sigmas)

        plt.sca(axs[i_pred_var])
        var_name = (
            model.labels_names[i_pred_var]
            if model.labels_names
            else f"variable_{i_pred_var}"
        )
        plt.errorbar(
            bins_centers,
            bins_maes,
            yerr=bins_stds,
            color="red",
            label=f"Predicted std of {var_name}",
            # capthick=2,
            capsize=4,
            elinewidth=1,
            fmt="none",  # disable connecting lines between error bars
        )

        plt.plot(
            bins_centers,
            bins_maes,
            label=f"MAE {var_name}",
            color="blue",
            marker="o",
        )
        plt.ylim(y_lims[i_pred_var])
        plt.xlabel(f"True Values of {var_name}")
        plt.ylabel("Mean Absolute Error with Predicted Standard Deviation")
        plt.grid()
        plt.legend()
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.suptitle("Errors vs Sigma Predictions with Error Bars")
    model.logger.experiment.add_figure("plot_errors_means_and_stds", fig)
    plt.close(fig)


def plot_std_vs_pred_std(model, y_test, y_pred, sigmas2_pred):
    y_test = y_test.detach().cpu().numpy()
    y_pred = y_pred.detach().cpu().numpy()
    sigmas2_pred = sigmas2_pred.detach().cpu().numpy()
    n_vars = y_test.shape[1]

    fig, axs = plt.subplots(n_vars, 1, figsize=(8, 3 * n_vars))
    n_bins = 30

    for i_pred_var in range(n_vars):
        bins = np.linspace(
            min(y_test[:, i_pred_var]), max(y_test[:, i_pred_var]), n_bins
        )
        bin_stds = []
        bin_sigmas = []
        bin_errors = []
        diffs = y_test[:, i_pred_var] - y_pred[:, i_pred_var]
        for i in range(len(bins) - 1):
            bin_mask = (y_test[:, i_pred_var] >= bins[i]) & (
                y_test[:, i_pred_var] < bins[i + 1]
            )
            if np.any(bin_mask):
                # BUGFIX (2026-11): was the mean predicted *variance*, plotted as "Predicted Std".
                # Now: RMS of predicted sigma, comparable to the std of the errors.
                bin_sigmas.append(np.sqrt(np.mean(sigmas2_pred[bin_mask, i_pred_var])))
                bin_stds.append(np.std(diffs[bin_mask]))
            else:
                bin_stds.append(np.nan)
                bin_sigmas.append(np.nan)
        bin_stds = np.array(bin_stds)
        bin_sigmas = np.array(bin_sigmas)

        plt.sca(axs[i_pred_var])
        var_name = (
            model.labels_names[i_pred_var]
            if model.labels_names
            else f"variable_{i_pred_var}"
        )
        plt.scatter(
            bins[:-1], bin_stds, label=f"True Std {var_name}", color="blue", marker="o"
        )
        plt.scatter(
            bins[:-1],
            bin_sigmas,
            label=f"Predicted Std {var_name}",
            color="orange",
            marker="x",
        )
        plt.xlabel(f"True Values of {var_name}")
        plt.ylabel("Standard Deviation")
        plt.grid()
        plt.legend()
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.suptitle("Errors vs Sigma Predictions")

    model.logger.experiment.add_figure("std_vs_pred_std_indiv_variables", fig)
    plt.close(fig)


def plot_indiv_losses_hists(
    model,
    indiv_losses,
    lossname="Loss",
    y_scale: str = "linear",
    x_scale: str = "linear",
):
    # histogram of individual losses
    fig, ax = plt.subplots(figsize=(10, 5))
    plt.hist(indiv_losses, bins=200, density=True)
    plt.yscale(y_scale)
    plt.xscale(x_scale)
    plt.xlabel(lossname)
    plt.ylabel("Count")
    plt.title("Histogram of Individual Losses")
    model.logger.experiment.add_figure(
        f"{lossname}_hist_xscale_{x_scale}_yscale_{y_scale}", fig
    )
    plt.close(fig)


def plot_indiv_losses_hists_per_variable(
    model,
    indiv_losses_per_var,
    lossname="Loss",
    y_scale: str = "linear",
    x_scale: str = "linear",
):
    # for each variable, plot the loss histogram
    n_vars = indiv_losses_per_var.shape[1]

    ranges = [
        [0, 100],  # T
        [0, 0.6],  # X_H2O
        [0, 0.25],  # X_CO2
        [0, 0.8],  # X_CH4
        [0, 0.2],  # X_CO
        [0, 0.75],  # X_NH3
    ]

    fig, axs = plt.subplots(n_vars, 1, figsize=(8, 3 * n_vars))
    for i in range(n_vars):
        if y_scale == "linear" and lossname == "RMSE":
            axs[i].hist(
                indiv_losses_per_var[:, i],
                bins=200,
                label=f"{model.labels_names[i] if model.labels_names else i}",
                density=True,
                range=ranges[i],
            )
        else:
            axs[i].hist(
                indiv_losses_per_var[:, i],
                bins=200,
                label=f"{model.labels_names[i] if model.labels_names else i}",
                density=True,
            )
        axs[i].set_xscale(x_scale)
        axs[i].set_yscale(y_scale)
        axs[i].set_xlabel(lossname if i == n_vars - 1 else "")
        axs[i].set_ylabel("Count")
        axs[i].legend(fontsize="large")
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.suptitle("Histogram of Individual Losses per Variable")
    model.logger.experiment.add_figure(
        f"{lossname}_per_var_hist_xscale_{x_scale}_yscale_{y_scale}", fig
    )
    plt.close(fig)
