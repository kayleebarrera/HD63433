import numpy as np
import emcee
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm, uniform
import pandas as pd
import matplotlib.pyplot as plt
from tinygp import kernels, GaussianProcess
from functools import partial
import corner
import h5py
from jaxoplanet.orbits import keplerian
import os

jax.config.update("jax_enable_x64", True)


# import data
def load_data(path, time_col, rv_col, err_col, inst_index, sep=None):
    """
    input
        path (str): path to the data file (CSV or whitespace-delimited TXT)
        time_col (str): column name for time
        rv_col (str): column name for radial velocity
        err_col (str): column name for RV uncertainties
        inst_index (int): instrument index to assign to all rows (default 0)

    returns
        X: jnp.ndarray of shape (N, 2) with [time, inst_index]
        y: jnp.ndarray of RV values
        yerr: jnp.ndarray of RV uncertainties
    """
    df = pd.read_csv(path, comment="#", sep=sep, dtype=jnp.float64)

    times = jnp.array(df[time_col].values)
    rvs = jnp.array(df[rv_col].values)
    errs = jnp.array(df[err_col].values)
    inst_ids = jnp.full_like(times, inst_index)

    X = jnp.stack([times, inst_ids], axis=-1)
    return X, rvs, errs


harps_times, harps_data, harps_errs = load_data(
    "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/damasso_rv.txt",
    "Time",
    "RVDRS",
    "sig_DMS",
    0,
    sep="\s+",
)

carmv_times, carmv_data, carmv_err = load_data(
    "/Users/kayleebarrera/Desktop/research/new_HD63433_fit/CARMENES_RV.txt",
    "bjd",
    "rv",
    "rv_err",
    1,
    sep=",",
)

times_all = jnp.concatenate([harps_times, carmv_times], axis=0)
data_all = jnp.concatenate([harps_data, carmv_data])
err_all = jnp.concatenate([harps_errs, carmv_err])

sigma_carmv_data = np.std(carmv_data)  # for later bounds
sigma_harps_data = np.std(harps_data)


# orbit params from Capistrant+
# HARPS fits from Damasso+ Table 3 and CARMENES fits from Mallorquin+ Table B.1
# k3 estimated from a 1 earth mass planet

# theta = {
#     "gp_amp_harps": 26.0,  # [m/s], harps amplitude
#     "gp_amp_carmv": 21.03105174,  # [m/s], carmenes vis amplitude
#     "jitter_harps": 6.6,  # [m/s]
#     "jitter_carmv": 0.658,
#     "omega_rv": 0.23,
#     "theta_prot": 6.39,  # [d]; ~6d rotation period
#     "lambda_gp": 45.7,  # [d] decay timescale
#     "gamma_harps": -15806.1,  # [m/s]
#     "gamma_carmv": 1.577,
#     "tc1": 2441916.953,
#     "per1": 7.1079342,
#     "k1": 0.8,
#     "tc2": 2441844.56,
#     "per2": 20.543784,
#     "k2": 4.5,
#     "tc3": 2442374.323,
#     "per3": 4.209078,
#     "k3": 0.5,
# }

theta = {
    "gp_amp_harps": 26.0,  # [m/s], harps amplitude
    "gp_amp_carmv": 21.03105174,  # [m/s], carmenes vis amplitude
    "jitter_harps": 6.6,  # [m/s]
    "jitter_carmv": 0.658,
    "omega_rv": 0.23,
    "theta_prot": 6.39,  # [d]; ~6d rotation period
    "lambda_gp": 45.7,  # [d] decay timescale
    "gamma_harps": -15806.1,  # [m/s]
    "gamma_carmv": 1.577,
    "tc1": 2458916.453,
    "per1": 7.1079342,
    "k1": 0.8,
    "tc2": 2458844.06,
    "per2": 20.543784,
    "k2": 4.5,
    "tc3": 2459373.823,
    "per3": 4.209078,
    "k3": 0.488,
}


param_names = list(theta.keys())
true_params = np.array([theta[key] for key in param_names], dtype=np.float64)


# create custom multi instrument kernel
class MultiInstrumentQuasiPeriodic(kernels.Kernel):
    lambda_gp: jax.Array
    theta_prot: jax.Array
    omega_rv: jax.Array
    amps: jax.Array

    def evaluate(self, x1, x2):
        t1, i1 = x1
        t2, i2 = x2

        # instrument amplitudes
        amp1 = self.amps[jnp.asarray(i1, dtype=jnp.int32)]
        amp2 = self.amps[jnp.asarray(i2, dtype=jnp.int32)]

        # base kernel
        gamma = 1.0 / (2.0 * self.omega_rv**2)
        base_kernel = kernels.ExpSquared(scale=self.lambda_gp) * kernels.ExpSineSquared(
            scale=self.theta_prot, gamma=gamma
        )

        return amp1 * amp2 * base_kernel.evaluate((t1), (t2))


# define Keplerian signal function using jaxoplanet
@jax.jit
def keplerian_signal(t, tc, per, k):

    planet = keplerian.Body(
        time_transit=tc,
        period=per,
        eccentricity=0,
        omega_peri=0,
        radial_velocity_semiamplitude=k,
    )
    system = keplerian.System().add_body(body=planet)

    return system.radial_velocity(t)[0]


@jax.jit
def mean_function(theta, x):
    print("Input x:", x)
    t, inst_id = x
    print("t:", t)
    print("inst_id:", inst_id)

    s1 = keplerian_signal(t, theta["tc1"], theta["per1"], theta["k1"])
    s2 = keplerian_signal(t, theta["tc2"], theta["per2"], theta["k2"])
    s3 = keplerian_signal(t, theta["tc3"], theta["per3"], theta["k3"])

    gamma_array = jnp.array([theta["gamma_harps"], theta["gamma_carmv"]])

    offset = gamma_array[jnp.int32(inst_id)]

    return (s1 + s2 + s3).magnitude + offset


@jax.jit
def build_gp(theta, X, obs_errs=1e-5):

    kernel = MultiInstrumentQuasiPeriodic(
        lambda_gp=theta["lambda_gp"],
        theta_prot=theta["theta_prot"],
        omega_rv=theta["omega_rv"],
        amps=jnp.array([theta["gp_amp_harps"], theta["gp_amp_carmv"]]),
    )

    inst_id = X[:, 1].astype(jnp.int32)

    jitter_array = jnp.array([theta["jitter_harps"], theta["jitter_carmv"]])

    jitter = jitter_array[inst_id]

    diag = jnp.sqrt(obs_errs**2 + jitter**2)

    return GaussianProcess(kernel, X, diag=diag, mean=partial(mean_function, theta))


my_gp = build_gp(theta, times_all, err_all)


# inititalize priors + likelihoods
@jax.jit
def log_prior(theta):
    logp = 0.0

    # instrument dependent
    logp += uniform.logpdf(theta["gp_amp_harps"], 0, 500)  # ~ U(0, 500)
    logp += uniform.logpdf(theta["gp_amp_carmv"], 0, 500)  # ~ U(0, 500)

    logp += uniform.logpdf(
        theta["jitter_harps"], 0, 3 * sigma_harps_data
    )  # ~ U(0, 3*sig_carmv
    logp += uniform.logpdf(
        theta["jitter_carmv"], 0, 3 * sigma_carmv_data
    )  # ~ U(0, 3*sig_carmv)

    logp += uniform.logpdf(theta["gamma_harps"], -16000, 500)  # ~ U(-16000, -15500)
    logp += uniform.logpdf(
        theta["gamma_carmv"], -3 * sigma_carmv_data, 6 * sigma_carmv_data
    )  # ~ U(-3*sig_carmv, 3*sig_carmv)

    # hyperparams
    logp += uniform.logpdf(theta["omega_rv"], 0, 1)  # ~ U(0, 1)
    logp += uniform.logpdf(theta["theta_prot"], 5.4, 1.2)  # ~ U(5.4, 6.6)
    logp += uniform.logpdf(theta["lambda_gp"], 0, 500)  # ~ U(0, 500)

    # keplerian
    logp += uniform.logpdf(theta["k1"], 0, 30)  # ~ U(0, 30)
    logp += uniform.logpdf(theta["k2"], 0, 30)  # ~ U(0, 30)
    logp += uniform.logpdf(theta["k3"], 0, 3)  # ~ U(0,  1.083)

    logp += norm.logpdf(theta["tc1"], 2458916.453, 0.00042)  # ~ N(2458916.453, 0.00042)
    logp += norm.logpdf(
        theta["per1"], 7.1079342, 0.0000049
    )  # ~ N(7.1079342, 0.0000049)
    logp += norm.logpdf(theta["tc2"], 2458844.06, 0.00052)  # ~ N(2458844.06, 0.00052)
    logp += norm.logpdf(theta["per2"], 20.543784, 0.000016)  # ~ N(20.543784, 0.000016)
    logp += norm.logpdf(
        theta["tc3"], 2459373.823, 0.001042
    )  # ~ N(2459373.82, 0.001042)
    logp += norm.logpdf(theta["per3"], 4.209078, 0.000022)  # ~ N(20.543784, 0.000022)

    return logp


def log_prob(theta_array, t, meas, errs):
    theta = dict(zip(param_names, theta_array))

    logp = log_prior(theta)
    if not jnp.isfinite(logp):
        return -jnp.inf

    gp = build_gp(theta, t, errs)
    return gp.log_probability(meas) + logp


# empirical jitter per instrument
def emp_jitter_for_inst(resids, errs, inst_ids, uid):
    mask = inst_ids == uid
    r = jnp.array(resids[mask])
    e = jnp.array(errs[mask])
    var_r = jnp.var(r, ddof=1)
    med_e2 = jnp.median(e**2)
    return jnp.sqrt(jnp.maximum(0.0, var_r - med_e2))


inst_id_all = jnp.concatenate(
    [jnp.zeros_like(harps_data), jnp.ones_like(carmv_data)]
).astype(jnp.int32)
print(inst_id_all)
# Evaluate baseline mean (use theta baseline) and compute residuals
theta_baseline = dict(zip(param_names, true_params))
mean_vals = jax.vmap(lambda t, iid: mean_function(theta_baseline, (t, iid)))(
    times_all[:, 0], times_all[:, 1]
)
resids = data_all - mean_vals


# empirical jitter per instrument
def emp_jitter_for_inst(resids, errs, inst_ids, uid):
    mask = inst_ids == uid
    r = jnp.array(resids[mask])
    e = jnp.array(errs[mask])
    var_r = jnp.var(r, ddof=1)
    med_e2 = jnp.median(e**2)
    return jnp.sqrt(jnp.maximum(0.0, var_r - med_e2))


emp_h = emp_jitter_for_inst(resids, err_all, inst_id_all, 0)
emp_c = emp_jitter_for_inst(resids, err_all, inst_id_all, 1)
print("empirical jitter HARPS (m/s):", float(emp_h))
print("empirical jitter CARMENES (m/s):", float(emp_c))

# # running mcmc
# ndim = len(param_names)
# nwalkers = 2 * ndim
# p0 = true_params + 1e-4 * np.random.randn(nwalkers, ndim)

# sampler = emcee.EnsembleSampler(
#     nwalkers, ndim, log_prob, args=(times_all, data_all, err_all)
# )

# sampler.run_mcmc(p0, 10000, progress=True)

# tau = sampler.get_autocorr_time(tol=0)
# burnin = int(2 * np.max(tau))
# thin = int(0.5 * np.min(tau))

# samples = sampler.get_chain(discard=burnin, flat=True, thin=thin)

# chain_dir = "chains"
# chain_path = os.path.join(chain_dir, "chain30_jointLL_planet_d.h5")

# with h5py.File(chain_path, "w") as hf:
#     hf.create_dataset("samples", data=samples)

# with h5py.File(chain_path, "r") as hf:
#     samples = hf["samples"][:]


# # plotting mcmc results
# figure = corner.corner(
#     samples,
#     labels=param_names,
#     quantiles=[0.16, 0.5, 0.84],
#     levels=(0.68,),
#     label_kwargs={"fontsize": 24},
#     title_fmt="g",
#     truths=true_params,
# )

# for ax in figure.get_axes():
#     ax.tick_params(axis="both", labelsize=18)

# plot_dir = "corners"
# plot_path = os.path.join(plot_dir, "chain30corner_jointLL_planet_d.png")
# plt.savefig(plot_path, dpi=300)

# best_fit = np.median(samples, axis=0)
# quantiles = jnp.percentile(samples, jnp.array([16, 50, 84]), axis=0)

# median = quantiles[1]
# lower_1sigma = median - quantiles[0]
# upper_1sigma = quantiles[2] - median

# print("-------")
# print("Optimized parameters:")

# for i, name in enumerate(param_names):
#     print(f"{name}: {median[i]:.5f} +{upper_1sigma[i]:.5f} -{lower_1sigma[i]:.5f}")


# damasso_truth = [
#     26.0,
#     -10000,
#     6.6,
#     -10000,
#     0.23,
#     6.39,
#     45.7,
#     -15806.1,
#     -10000,
#     2459584.5991,
#     7.10794,
#     0.8,
#     2459583.6367,
#     20.54379,
#     4.5,
# ]

# damasso_truth = np.array(damasso_truth)

# mallorquin_truth = [
#     -10000,
#     21.03105174,
#     -10000,
#     0.658,
#     0.253,
#     6.404494439,
#     19.55048316,
#     -10000,
#     1.577,
#     -10000,
#     7.1079475,
#     7.412,
#     -10000,
#     20.5438281,
#     3.737,
# ]

# mallorquin_truth = np.array(mallorquin_truth)

# ndim = len(damasso_truth)
# fig = corner.corner(samples, labels=param_names, show_titles=True)
# axes = np.array(fig.axes).reshape((ndim, ndim))


# def overlay_truth(truth, color, marker, label=None):
#     for i in range(ndim):
#         ax = axes[i, i]
#         ax.axvline(
#             truth[i],
#             color=color,
#             linestyle="--",
#             alpha=0.6,
#             label=label if i == 0 else None,
#         )

#         for j in range(i):
#             ax = axes[i, j]
#             ax.plot(
#                 truth[j],
#                 truth[i],
#                 marker=marker,
#                 color=color,
#                 label=label if (i == ndim - 1 and j == 0) else None,
#             )
#             ax.axvline(truth[j], color=color, linestyle="--", alpha=0.6)
#             ax.axhline(truth[i], color=color, linestyle="--", alpha=0.6)


# # Overlay both sets
# overlay_truth(damasso_truth, color="red", marker="o", label="Damasso")
# overlay_truth(mallorquin_truth, color="blue", marker="x", label="Mallorquin")

# # Add legend to one subplot
# axes[-1, 0].legend(loc="upper right")

# plot_dir = "plots"
# plot_path = os.path.join(plot_dir, "chain25corner_periodpriortest_2.png")
# plt.savefig(plot_path, dpi=300)
