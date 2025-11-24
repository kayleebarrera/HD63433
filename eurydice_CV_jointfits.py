import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.stats import kurtosis
from scipy.stats import kurtosistest

sys.path.append("/Users/kayleebarrera/Desktop/eurydice/repository/eurydice")


from CV import CrossValidation
from input import read_data
import kernel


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

expres_data = read_data(
    "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/expres.txt",
    "EXPRES",
    maps,
    delimiter="\s+",
)
expres_data["times"] += 2400000


# # 2 model fit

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

carm_cv = CrossValidation(
    carmenes_data, harps_data, my_inst_params, my_kernel, True, my_orbits
)

carm_cv.run_CV()
carm_cv.plot_CV(
    include_Gaussian=True,
    labels={"train": "CARMENES (training)", "test": "HARPS-N (test)"},
    colors={"train": "rebeccapurple", "test": "hotpink"},
    prediction_plot_axis_kwargs={
        "title": "CARMENES Joint Likelihood Prediction, 2 Circular Planet Model."
    },
    legend_kwargs={"loc": "upper left"},
)


N_train = len(carmenes_data)

res, _ = carm_cv.get_CV_results()
test_resids = res["normalized_residual"][N_train:]
train_resids = res["normalized_residual"][:N_train]

print("testing for 2 planet, circular, CARMENES training")
train_fisher = kurtosis(train_resids)
print(f"kurtosis training: {train_fisher}")

test_fisher = kurtosis(test_resids)
print(f"kurtosis, test: {test_fisher}")
print("___________________________________________")

# hypothesis test for train set
stat, pvalue = kurtosistest(train_resids)

print(f"kurtosis Training p-value: {pvalue}")


alpha = 0.05
if pvalue < alpha:
    print(
        "Reject the null: The training set kurtosis is significantly different from a normal distribution."
    )
else:
    print(
        "Fail to reject the null: The training set kurtosis is not significantly different from a normal distribution."
    )

print("___________________________________________")
# hypothesis test for test set
stat, pvalue = kurtosistest(test_resids)

print(f"kurtosis test p-val: {pvalue}")


alpha = 0.05
if pvalue < alpha:
    print(
        "Reject the null: The test set kurtosis is significantly different from a normal distribution."
    )
else:
    print(
        "Fail to reject the null: The test set kurtosis is not significantly different from a normal distribution."
    )

# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/0_CV_jointfit_2planet_CARMENES.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )
harp_cv = CrossValidation(
    harps_data, carmenes_data, my_inst_params, my_kernel, True, my_orbits
)
harp_cv.run_CV()
harp_cv.plot_CV(
    include_Gaussian=True,
    labels={"train": "HARPS-N (training)", "test": "CARMENES (test)"},
    colors={"train": "hotpink", "test": "rebeccapurple"},
    prediction_plot_axis_kwargs={
        "title": "HARPS-N Joint Likelihood Prediction, 2 Circular Planet Model."
    },
    legend_kwargs={"loc": "upper left"},
)
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/0_CV_jointfit_2planet_HARPS.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )


N_train = len(harps_data)

res, _ = harp_cv.get_CV_results()
test_resids = res["normalized_residual"][N_train:]
train_resids = res["normalized_residual"][:N_train]

print("--------------------------------------------")
print("testing for 2 planet, circular, HARPS-N training")
train_fisher = kurtosis(train_resids)
print(f"kurtosis training: {train_fisher}")

test_fisher = kurtosis(test_resids)
print(f"kurtosis, test: {test_fisher}")
print("___________________________________________")

# hypothesis test for train set
stat, pvalue = kurtosistest(train_resids)

print(f"kurtosis Training p-value: {pvalue}")


alpha = 0.05
if pvalue < alpha:
    print(
        "Reject the null: The training set kurtosis is significantly different from a normal distribution."
    )
else:
    print(
        "Fail to reject the null: The training set kurtosis is not significantly different from a normal distribution."
    )

print("___________________________________________")
# hypothesis test for test set
stat, pvalue = kurtosistest(test_resids)

print(f"kurtosis test p-val: {pvalue}")


alpha = 0.05
if pvalue < alpha:
    print(
        "Reject the null: The test set kurtosis is significantly different from a normal distribution."
    )
else:
    print(
        "Fail to reject the null: The test set kurtosis is not significantly different from a normal distribution."
    )


plt.show()


# # # 2 model fit with ecc

# my_inst_params = {
#     "CARMENES": [2.72052, 0.81207],
#     "HARPS-N": [-15804.90357, 3.53101],
# }

# my_hyperparams = {
#     "amp_CARMENES": 18.75205,
#     "amp_HARPS-N": 25.43424,
#     "explength": 19.48443,
#     "per": 6.38778,
#     "perlength": 0.22006,
# }


# def secosw_sesinw_to_ecc_w(secosw, sesinw):
#     e = sesinw**2 + secosw**2
#     omega = np.arctan2(sesinw, secosw)

#     return e, omega


# e1, w1 = secosw_sesinw_to_ecc_w(0.04439, -0.18002)
# e2, w2 = secosw_sesinw_to_ecc_w(-0.30455, 0.41020)

# my_orbits = {
#     "planet_b": {"T0": 2458916.45261, "P": 7.10794, "e": e1, "omega": w1, "K": 2.08344},
#     "planet_c": {
#         "T0": 2458844.05973,
#         "P": 20.54379,
#         "e": e2,
#         "omega": w2,
#         "K": 5.32550,
#     },
# }

# my_kernel = MultiInstQuasiPer(my_hyperparams)

# carm_cv = CrossValidation(
#     carmenes_data, harps_data, my_inst_params, my_kernel, True, my_orbits
# )

# carm_cv.run_CV()
# carm_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "CARMENES (training)", "test": "HARPS-N (test)"},
#     colors={"train": "rebeccapurple", "test": "hotpink"},
#     prediction_plot_axis_kwargs={
#         "title": "CARMENES Joint Likelihood Prediction, 2 Planet Eccentric Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/1_CV_jointfit_2planet_ecc_CARMENES.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )

# harp_cv = CrossValidation(
#     harps_data, carmenes_data, my_inst_params, my_kernel, True, my_orbits
# )
# harp_cv.run_CV()
# harp_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "HARPS-N (training)", "test": "CARMENES (test)"},
#     colors={"train": "hotpink", "test": "rebeccapurple"},
#     prediction_plot_axis_kwargs={
#         "title": "HARPS-N Joint Likelihood Prediction, 2 Planet Eccentric Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/1_CV_jointfit_2planet_ecc_HARPS.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )

# # plt.show()


# # 3 model fit, no eccentricity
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

# carm_cv = CrossValidation(
#     carmenes_data, harps_data, my_inst_params, my_kernel, True, my_orbits
# )

# carm_cv.run_CV()
# carm_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "CARMENES (training)", "test": "HARPS-N (test)"},
#     colors={"train": "rebeccapurple", "test": "hotpink"},
#     prediction_plot_axis_kwargs={
#         "title": "CARMENES Joint Likelihood Prediction, 3 Planet Circular Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/2_CV_jointfit_3planet_CARMENES.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )

# harp_cv = CrossValidation(
#     harps_data, carmenes_data, my_inst_params, my_kernel, True, my_orbits
# )
# harp_cv.run_CV()
# harp_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "HARPS-N (training)", "test": "CARMENES (test)"},
#     colors={"train": "hotpink", "test": "rebeccapurple"},
#     prediction_plot_axis_kwargs={
#         "title": "HARPS-N Joint Likelihood Prediction, 3 Planet Circular Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/2_CV_jointfit_3planet_HARPS.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )

# # plt.show()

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

# carm_cv = CrossValidation(
#     carmenes_data, harps_data, my_inst_params, my_kernel, True, my_orbits
# )

# carm_cv.run_CV()
# carm_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "CARMENES (training)", "test": "HARPS-N (test)"},
#     colors={"train": "rebeccapurple", "test": "hotpink"},
#     prediction_plot_axis_kwargs={
#         "title": "CARMENES Joint Likelihood Prediction, 3 Planet Eccentric Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/3_CV_jointfit_3planet_ecc_CARMENES.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )

# harp_cv = CrossValidation(
#     harps_data, carmenes_data, my_inst_params, my_kernel, True, my_orbits
# )
# harp_cv.run_CV()
# harp_cv.plot_CV(
#     include_Gaussian=True,
#     labels={"train": "HARPS-N (training)", "test": "CARMENES (test)"},
#     colors={"train": "hotpink", "test": "rebeccapurple"},
#     prediction_plot_axis_kwargs={
#         "title": "HARPS-N Joint Likelihood Prediction, 3 Planet Eccentric Model."
#     },
#     legend_kwargs={"loc": "upper left"},
# )
# plt.savefig(
#     "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/cross_validation_plots/3_CV_jointfit_3planet_ecc_HARPS.png",
#     dpi=600,
#     bbox_inches="tight",
#     pad_inches=0.1,
# )

# # plt.show()
