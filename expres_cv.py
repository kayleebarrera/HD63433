import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import copy
from scipy.optimize import minimize
import jax
from scipy.stats import kurtosis
from scipy.stats import kurtosistest

sys.path.append("/Users/kayleebarrera/Desktop/eurydice/repository/eurydice")

from CV import CrossValidation
from input import read_data
import kernel

jax.config.update("jax_enable_x64", True)


class MultiInstQuasiPer(kernel.Kernel):
    def __init__(self, hyperparams):
        self.covmatrix = None
        self.hparams = {}

        for key, val in hyperparams.items():
            if key.startswith("amp_"):
                inst_name = key[4:]
                self.hparams[f"amp_{inst_name}"] = val
            elif key.startswith("explength"):
                self.hparams["explength"] = val
            elif key.startswith("perlength"):
                self.hparams["perlength"] = val
            elif key.startswith("per") and "length" not in key:
                self.hparams["per"] = val

        for param in ["explength", "per", "perlength"]:
            if param not in self.hparams:
                raise ValueError(f"Missing required kernel parameter: '{param}'.")

        if not any(k.startswith("amp_") for k in hyperparams):
            raise ValueError(
                "Must provide at least one instrument-specific amplitude (amp_<instrument>)."
            )

    @property
    def name(self):
        return "MultiInstrumentSquaredExponential"

    def __repr__(self):
        amp_keys = [k for k in self.hparams if k.startswith("amp_")]
        amps = {k: self.hparams[k] for k in amp_keys}
        explength = self.hparams["explength"]
        per = self.hparams["per"]
        perlength = self.hparams["perlength"]
        return (
            f"MultiInstrumentQuasiPer Kernel with explength={explength}, per={per}, perlength={perlength}, "
            f"amps={amps}"
        )

    def calc_covmatrix(self, x1, x2, errors, inst1, inst2, **kwargs):
        """
            Vectorized computation of the covariance matrix for a multi-instrument quasi-periodic kernel.

        Args:
            x1, x2 (array-like): Time values.
            errors (array-like or float): Observational errors for x1 (added to diagonal if square).
            inst1, inst2 (array-like): Instrument labels for each x1 and x2 point (required).

        Returns:
            np.ndarray: Covariance matrix of shape (len(x1), len(x2))
        """

        x1 = np.asarray(x1).reshape(-1, 1)
        x2 = np.asarray(x2).reshape(-1, 1)
        inst1 = np.asarray(inst1)
        inst2 = np.asarray(inst2)

        if len(x1) != len(inst1):
            raise ValueError(
                f"Length of x1 ({len(x1)}) and inst1 ({len(inst1)}) must match."
            )
        if len(x2) != len(inst2):
            raise ValueError(
                f"Length of x2 ({len(x2)}) and inst2 ({len(inst2)}) must match."
            )

        dist = cdist(x1, x2, "euclidean")
        sq_dist = cdist(x1, x2, "sqeuclidean")

        lam = self.hparams["explength"]
        theta = self.hparams["per"]
        omega = self.hparams["perlength"]
        gamma = 1.0 / (2.0 * omega**2)

        exp_squared = np.exp(-sq_dist / lam**2)
        sin_term = np.sin(np.pi * dist / theta)
        exp_sine = np.exp(-gamma * sin_term**2)

        N, M = len(x1), len(x2)
        K = np.zeros((N, M))

        amps1 = np.array([self.hparams[f"amp_{inst}"] for inst in inst1])
        amps2 = np.array([self.hparams[f"amp_{inst}"] for inst in inst2])
        amp_matrix = np.outer(amps1, amps2)

        K = amp_matrix * exp_squared * exp_sine

        if len(x1) == len(x2):
            if np.isscalar(errors):
                K += (errors**2) * np.eye(len(x1))
            else:
                errors = np.asarray(errors)
                K += np.diag(errors**2)

        self.covmatrix = K
        return K


maps = {
    "RVDRS": "rv",
    "sig_DMS": "err",
    "rv_err": "err",
    "rjd": "times",
    "vrad": "rv",
    "svrad": "err",
}

carmenes_data = read_data(
    "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/CARMENES_RV.txt",
    "CARMENES",
    maps,
)

harps_data = read_data(
    "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/damasso_rv.txt",
    "HARPS-N",
    maps,
    delimiter="\s+",
)

combined_train_data = pd.concat([harps_data, carmenes_data]).reset_index(drop=True)

expres_data = read_data(
    "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/expres.txt",
    "EXPRES",
    maps,
    delimiter="\s+",
)
expres_data["times"] += 2400000

np.mean(expres_data["err"].values)

# 2 planet model fit, no eccentricity

my_inst_params = {
    "CARMENES": [2.60387, 0.75653],
    "HARPS-N": [-15805.40185, 3.27070],
}

my_hyperparams = {
    "amp_CARMENES": 18.70837,
    "amp_HARPS-N": 25.49563,
    "explength": 19.50296,
    "per": 6.38200,
    "perlength": 0.20954,
}
my_orbits = {
    "planet_b": {"T0": 2458916.45286, "P": 7.10793, "e": 0, "omega": 0, "K": 2.16579},
    "planet_c": {"T0": 2458844.05971, "P": 20.54378, "e": 0, "omega": 0, "K": 4.37270},
}

my_kernel = MultiInstQuasiPer(my_hyperparams)


def neg_log_likelihood(params):
    amp_expres, offset_expres = params

    jitter_expres = 1e-6
    my_kernel.hparams["amp_EXPRES"] = amp_expres

    current_offsets = my_inst_params.copy()
    current_offsets["EXPRES"] = [offset_expres, jitter_expres]

    cv = CrossValidation(
        training_data=combined_train_data,
        test_data=expres_data,
        inst_params=current_offsets,
        kernel=my_kernel,
        include_keplerian=True,
        orbit_params=my_orbits,
    )

    try:
        cv.run_CV()
        mu_pred, var_pred = cv.predict(expres_data.times.values, "EXPRES")
        residuals = expres_data["rv"] - mu_pred
        total_var = var_pred + expres_data["err"] ** 2 + jitter_expres**2
        nll = 0.5 * np.sum(np.log(2 * np.pi * total_var) + residuals**2 / total_var)
    except Exception as e:
        print("GP error:", e)
        return np.inf

    return nll


initial_guess = [
    1.0,
    0.0,
]  # amp, offset, jitter
bounds = [(1e-3, 100.0), (-200.0, 200.0)]

result = minimize(neg_log_likelihood, initial_guess, bounds=bounds)

if result.success:
    best_amp, best_offset = result.x
#     print("Best amp:", best_amp)
#     print("Best offset:", best_offset)
else:
    print("Optimization failed:", result.message)

new_inst_params = {
    "CARMENES": [2.60387, 0.75653],
    "HARPS-N": [-15805.40185, 3.27070],
    "EXPRES": [best_offset, 1e-6],
}

new_hyperparams = {
    "amp_CARMENES": 18.70837,
    "amp_HARPS-N": 25.49563,
    "explength": 19.50296,
    "per": 6.38200,
    "perlength": 0.20954,
    "amp_EXPRES": best_amp,
}

new_kernel = MultiInstQuasiPer(new_hyperparams)

my_cv = CrossValidation(
    combined_train_data, expres_data, new_inst_params, new_kernel, True, my_orbits
)

my_cv.run_CV()

my_cv.plot_CV(
    include_Gaussian=True,
    labels={"train": "CARMENES + HARPS-N (training)", "test": "EXPRES (test)"},
    colors={"train": "#1c68b1", "test": "#cb3627"},
    prediction_plot_axis_kwargs={
        "title": "CARMENES and HARPS-N Joint Likelihood Prediction, 2 Planet Circular Model."
    },
    legend_kwargs={"loc": "upper left"},
)
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/0_CV_jointfit_2planet_TOTAL.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )
plt.show()


# # 2 planet model fit, eccentricity

my_inst_params = {
    "CARMENES": [2.72052, 0.81207],
    "HARPS-N": [-15804.90357, 3.53101],
}

my_hyperparams = {
    "amp_CARMENES": 18.75205,
    "amp_HARPS-N": 25.43424,
    "explength": 19.48443,
    "per": 6.38778,
    "perlength": 0.22006,
}


def secosw_sesinw_to_ecc_w(secosw, sesinw):
    e = sesinw**2 + secosw**2
    omega = np.arctan2(sesinw, secosw)

    return e, omega


e1, w1 = secosw_sesinw_to_ecc_w(0.04439, -0.18002)
e2, w2 = secosw_sesinw_to_ecc_w(-0.30455, 0.41020)

my_orbits = {
    "planet_b": {"T0": 2458916.45261, "P": 7.10794, "e": e1, "omega": w1, "K": 2.08344},
    "planet_c": {
        "T0": 2458844.05973,
        "P": 20.54379,
        "e": e2,
        "omega": w2,
        "K": 5.32550,
    },
}

my_kernel = MultiInstQuasiPer(my_hyperparams)


def neg_log_likelihood(params):
    amp_expres, offset_expres = params

    jitter_expres = 1e-6
    my_kernel.hparams["amp_EXPRES"] = amp_expres

    current_offsets = my_inst_params.copy()
    current_offsets["EXPRES"] = [offset_expres, jitter_expres]

    cv = CrossValidation(
        training_data=combined_train_data,
        test_data=expres_data,
        inst_params=current_offsets,
        kernel=my_kernel,
        include_keplerian=True,
        orbit_params=my_orbits,
    )

    try:
        cv.run_CV()
        mu_pred, var_pred = cv.predict(expres_data.times.values, "EXPRES")
        residuals = expres_data["rv"] - mu_pred
        total_var = var_pred + expres_data["err"] ** 2 + jitter_expres**2
        nll = 0.5 * np.sum(np.log(2 * np.pi * total_var) + residuals**2 / total_var)
    except Exception as e:
        print("GP error:", e)
        return np.inf

    return nll


initial_guess = [1.0, 0.0]  # amp, offset, jitter
bounds = [(1e-3, 100.0), (-200.0, 200.0)]

result = minimize(neg_log_likelihood, initial_guess, bounds=bounds)

if result.success:
    best_amp, best_offset = result.x
    # print("Best amp:", best_amp)
    # print("Best offset:", best_offset)
else:
    print("Optimization failed:", result.message)


new_inst_params = {
    "CARMENES": [2.72052, 0.81207],
    "HARPS-N": [-15804.90357, 3.53101],
    "EXPRES": [best_offset, 1e-6],
}

new_hyperparams = {
    "amp_CARMENES": 18.75205,
    "amp_HARPS-N": 25.43424,
    "explength": 19.48443,
    "per": 6.38778,
    "perlength": 0.22006,
    "amp_EXPRES": best_amp,
}

new_kernel = MultiInstQuasiPer(new_hyperparams)

my_cv = CrossValidation(
    combined_train_data, expres_data, new_inst_params, new_kernel, True, my_orbits
)

my_cv.run_CV()
# my_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "CARMENES + HARPS-N (training)", "test": "EXPRES (test)"},
#     colors={"train": "#1c68b1", "test": "#cb3627"},
#     prediction_plot_axis_kwargs={
#         "title": "CARMENES and HARPS-N Joint Likelihood Prediction, 2 Planet Eccentric Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/1_CV_jointfit_2planet_ecc_TOTAL.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )


# # 3 model fit, eccentricity
# my_inst_params = {
#     "CARMENES": [2.71036, 0.79039],
#     "HARPS-N": [-15804.98384, 3.53136],
# }

# my_hyperparams = {
#     "amp_CARMENES": 19.59601,
#     "amp_HARPS-N": 25.35511,
#     "explength": 19.30121,
#     "per": 6.39231,
#     "perlength": 0.22052,
# }


# def secosw_sesinw_to_ecc_w(secosw, sesinw):
#     e = sesinw**2 + secosw**2
#     omega = np.arctan2(sesinw, secosw)

#     return e, omega


# e1, w1 = secosw_sesinw_to_ecc_w(0.07209, -0.18519)
# e2, w2 = secosw_sesinw_to_ecc_w(-0.27931, 0.43610)
# e3, w3 = secosw_sesinw_to_ecc_w(-0.25963, 0.26866)

# my_orbits = {
#     "planet_b": {"T0": 2458916.45263, "P": 7.10794, "e": e1, "omega": w1, "K": 2.23265},
#     "planet_c": {
#         "T0": 2458844.05972,
#         "P": 20.54379,
#         "e": e2,
#         "omega": w2,
#         "K": 5.34181,
#     },
#     "planet_d": {"T0": 2459373.82349, "P": 4.20908, "e": e3, "omega": w3, "K": 1.88303},
# }

# my_kernel = MultiInstQuasiPer(my_hyperparams)


# def neg_log_likelihood(params):
#     amp_expres, offset_expres = params

#     jitter_expres = 1e-6

#     my_kernel.hparams["amp_EXPRES"] = amp_expres

#     current_offsets = my_inst_params.copy()
#     current_offsets["EXPRES"] = [offset_expres, jitter_expres]

#     cv = CrossValidation(
#         training_data=combined_train_data,
#         test_data=expres_data,
#         inst_params=current_offsets,
#         kernel=my_kernel,
#         include_keplerian=True,
#         orbit_params=my_orbits,
#     )

#     try:
#         cv.run_CV()
#         mu_pred, var_pred = cv.predict(expres_data.times.values, "EXPRES")
#         residuals = expres_data["rv"] - mu_pred
#         total_var = var_pred + expres_data["err"] ** 2 + jitter_expres**2
#         nll = 0.5 * np.sum(np.log(2 * np.pi * total_var) + residuals**2 / total_var)
#     except Exception as e:
#         print("GP error:", e)
#         return np.inf

#     return nll


# initial_guess = [1.0, 0.0]  # amp, offset, jitter
# bounds = [(1e-3, 100.0), (-200.0, 200.0)]

# result = minimize(neg_log_likelihood, initial_guess, bounds=bounds)

# if result.success:
#     best_amp, best_offset = result.x
# else:
#     print("Optimization failed:", result.message)


# # 3 model fit, eccentricity

# new_hyperparams = {
#     "amp_EXPRES": best_amp,
#     "amp_CARMENES": 19.59601,
#     "amp_HARPS-N": 25.35511,
#     "explength": 19.30121,
#     "per": 6.39231,
#     "perlength": 0.22052,
# }
# new_inst_params = {
#     "CARMENES": [2.71036, 0.79039],
#     "HARPS-N": [-15804.98384, 3.53136],
#     "EXPRES": [best_offset, 1e-6],
# }

# new_kernel = MultiInstQuasiPer(new_hyperparams)

# my_cv = CrossValidation(
#     combined_train_data, expres_data, new_inst_params, new_kernel, True, my_orbits
# )


# my_cv.run_CV()
# my_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "CARMENES + HARPS-N (training)", "test": "EXPRES (test)"},
#     colors={"train": "rebeccapurple", "test": "hotpink"},
#     prediction_plot_axis_kwargs={
#         "title": "CARMENES and HARPS-N Joint Likelihood Prediction, 3 Planet Eccentric Model"
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/3_CV_jointfit_3planet_ecc_TOTAL.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )

# # 3 planet model fit, no eccentricity

# my_inst_params = {
#     "CARMENES": [2.61565, 0.72949],
#     "HARPS-N": [-15805.51484, 3.52194],
# }

# my_hyperparams = {
#     "amp_CARMENES": 18.71066,
#     "amp_HARPS-N": 25.43827,
#     "explength": 19.31365,
#     "per": 6.38573,
#     "perlength": 0.21039,
# }

# my_orbits = {
#     "planet_b": {"T0": 2458916.45286, "P": 7.10793, "e": 0, "omega": 0, "K": 2.36222},
#     "planet_c": {"T0": 2458844.05971, "P": 20.54378, "e": 0, "omega": 0, "K": 4.41333},
#     "planet_d": {"T0": 2459373.82337, "P": 4.20908, "e": 0, "omega": 0, "K": 1.11685},
# }

# my_kernel = MultiInstQuasiPer(my_hyperparams)


# def neg_log_likelihood(params):
#     amp_expres, offset_expres = params

#     jitter_expres = 1e-6
#     my_kernel.hparams["amp_EXPRES"] = amp_expres

#     current_offsets = my_inst_params.copy()
#     current_offsets["EXPRES"] = [offset_expres, jitter_expres]

#     cv = CrossValidation(
#         training_data=combined_train_data,
#         test_data=expres_data,
#         inst_params=current_offsets,
#         kernel=my_kernel,
#         include_keplerian=True,
#         orbit_params=my_orbits,
#     )

#     try:
#         cv.run_CV()
#         mu_pred, var_pred = cv.predict(expres_data.times.values, "EXPRES")
#         residuals = expres_data["rv"] - mu_pred
#         total_var = var_pred + expres_data["err"] ** 2 + jitter_expres**2
#         nll = 0.5 * np.sum(np.log(2 * np.pi * total_var) + residuals**2 / total_var)
#     except Exception as e:
#         print("GP error:", e)
#         return np.inf

#     return nll


# initial_guess = [1.0, 0.0]  # amp, offset, jitter
# bounds = [(1e-3, 100.0), (-200.0, 200.0)]

# result = minimize(neg_log_likelihood, initial_guess, bounds=bounds)

# if result.success:
#     best_amp, best_offset = result.x
# else:
#     print("Optimization failed:", result.message)


# new_inst_params = {
#     "CARMENES": [2.61565, 0.72949],
#     "HARPS-N": [-15805.51484, 3.52194],
#     "EXPRES": [best_offset, 1e-6],
# }

# new_hyperparams = {
#     "amp_CARMENES": 18.71066,
#     "amp_HARPS-N": 25.43827,
#     "explength": 19.31365,
#     "per": 6.38573,
#     "perlength": 0.21039,
#     "amp_EXPRES": best_amp,
# }

# new_kernel = MultiInstQuasiPer(new_hyperparams)

# my_cv = CrossValidation(
#     combined_train_data,
#     expres_data,
#     new_inst_params,
#     new_kernel,
#     True,
#     my_orbits,
# )

# my_cv.run_CV()
# my_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "CARMENES + HARPS-N (training)", "test": "EXPRES (test)"},
#     colors={"train": "rebeccapurple", "test": "hotpink"},
#     prediction_plot_axis_kwargs={
#         "title": "CARMENES and HARPS-N Joint Likelihood Prediction, 3 Planet Circular Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/2_CV_jointfit_3planet_TOTAL.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )
# plt.show()

# means, vars, insts = my_cv.get_CV_results()

# all_times = np.concatenate(
#     [
#         harps_data["times"].values,
#         carmenes_data["times"].values,
#         expres_data["times"].values,
#     ]
# )

# all_errs = np.concatenate(
#     [
#         harps_data["err"].values,
#         carmenes_data["err"].values,
#         expres_data["err"].values,
#     ]
# )
# all_rvs = np.concatenate(
#     [
#         harps_data["rv"].values,
#         carmenes_data["rv"].values,
#         expres_data["rv"].values,
#     ]
# )

# unique_insts = np.unique(insts)
# colors = {"CARMENES": "#cb3627", "HARPS-N": "#1c68b1", "EXPRES": "#009988"}

# plt.figure(figsize=(10, 6))

# plot_times = np.linspace(np.min(all_times) - 10, np.max(all_times + 10), int(1e4))
# plot_means, plot_variance = my_cv.predict(plot_times, inst_predict=insts[0])
# pred_std_dev = np.sqrt(plot_variance)
# predictive_means_zero = plot_means - my_cv.inst_params[insts[0]][0]

# plt.plot(plot_times, predictive_means_zero, color="k", label="Mean Prediction", lw=1.5)
# plt.fill_between(
#     plot_times,
#     predictive_means_zero - pred_std_dev,
#     predictive_means_zero + pred_std_dev,
#     color="gray",
#     alpha=0.3,
# )
# plt.fill_between(
#     plot_times,
#     predictive_means_zero - 2 * pred_std_dev,
#     predictive_means_zero + 2 * pred_std_dev,
#     color="lightgray",
#     alpha=0.5,
# )

# markers = {
#     "CARMENES": "o",
#     "HARPS-N": "v",
#     "EXPRES": "s",
# }

# for i in unique_insts:
#     mask = insts == i

#     gamma = my_cv.inst_params[i][0]

#     plt.errorbar(
#         all_times[mask],
#         all_rvs[mask] - gamma,
#         yerr=all_errs[mask],
#         label=i,
#         marker=markers.get(i, "o"),
#         color=colors.get(i, "gray"),
#         capsize=2,
#         ls="",
#         markersize=6,
#     )

# plt.xlabel("Time (BJD)")
# plt.ylabel("Predicted RV (m/s)")
# plt.title("GP Predictive Mean by Instrument")
# plt.legend()
# plt.show()
